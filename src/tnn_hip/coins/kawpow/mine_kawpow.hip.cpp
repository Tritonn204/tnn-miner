#ifdef TNN_KAWPOW

#include <coins/miners.hpp>
#include <net/net.hpp>
#include <stratum/kawpow-stratum.h>
#include <hex.h>
#include <algo_definitions.h>
#include <tnn_log.hpp>

#include "../../common/gpu_compat.hpp"
#include "../../common/gpu_rtc.hpp"
#include "../../common/gpu_miner.hpp"
#include "../../common/hip_algo_registry.hpp"
#include "../../common/gpu_submit_queue.hpp"
#include "../../common/gpu_device_filter.hpp"
#include <job_safe.hpp>
#include "../../crypto/kawpow/kawpow_proggen.hpp"
#include <kawpow.hip.hpp>
#include <kawpow_embedded_headers.hpp>
#include <ethash-dag-gen.hip.hpp>
#include <ethash/ethash.hpp>
#include <ethash/ethash-internal.hpp>
#include <ethash/kawpow_coins.h>

#include <chrono>
#include <algorithm>
#include <cstdlib>
#include <random>
#include <vector>
#include <cstring>
#include <cstdio>
#include <string>
#include <thread>

// ============================================================================
// Helpers
// ============================================================================

#define KP_CHECK(expr)                                                       \
    do {                                                                      \
        oroError_t _e = (expr);                                               \
        if (_e != oroSuccess) {                                               \
            fprintf(stderr, "[KawPow] GPU error at %s:%d: %s\n",             \
                    __FILE__, __LINE__, tnn_error_string(_e));                 \
            return -1;                                                        \
        }                                                                     \
    } while (0)

#define KP_CHECK_VOID(expr)                                                  \
    do {                                                                      \
        oroError_t _e = (expr);                                               \
        if (_e != oroSuccess) {                                               \
            fprintf(stderr, "[KawPow] GPU error at %s:%d: %s\n",             \
                    __FILE__, __LINE__, tnn_error_string(_e));                 \
            return;                                                           \
        }                                                                     \
    } while (0)

static std::string hash256_hex(const ethash::hash256& h)
{
    static const char hx[] = "0123456789abcdef";
    std::string s;
    s.reserve(64);
    for (int i = 0; i < 32; i++) {
        s.push_back(hx[h.bytes[i] >> 4]);
        s.push_back(hx[h.bytes[i] & 0xf]);
    }
    return s;
}

static std::string words_hex(const uint32_t* w, int n)
{
    static const char hx[] = "0123456789abcdef";
    std::string s;
    s.reserve(n * 8);
    for (int i = 0; i < n; i++) {
        uint32_t v = w[i];
        for (int b = 0; b < 4; b++) {
            uint8_t byte = (uint8_t)(v & 0xFF);
            s.push_back(hx[byte >> 4]);
            s.push_back(hx[byte & 0xf]);
            v >>= 8;
        }
    }
    return s;
}

// ============================================================================
// Compile KawPow kernel with program + padding injection
// ============================================================================

static int compile_kawpow_kernel(
    int block_number,
    const kawpow_coin_padding_t& padding,
    bool is_amd,
    const oroDeviceProp_t& props,
    oroFunction_t& out_func,
    oroModule_t* out_module = nullptr,
    uint32_t dag_num_items_div = 1,
    uint32_t barrett_m = 1,
    uint32_t barrett_shift = 0,
    const uint32_t* l1_words = nullptr,
    const std::vector<std::string>& extra_opts = {},
    const char* variant_tag = nullptr,
    uint32_t fused_width = 2u)
{
    std::string src(hip_kawpow_source::SRC_TNN_HIP_CRYPTO_KAWPOW_KAWPOW_HIP_SOURCE);
    src = kawpow_proggen::inject_coin_padding(src, padding);
    src = kawpow_proggen::inject_dag_constants(src, dag_num_items_div, barrett_m, barrett_shift);

    if (l1_words) {
        src = kawpow_proggen::inject_constant_l1_table(src, l1_words, 4096);
    }

    src = kawpow_proggen::inject_program(src, block_number);

    bool fused_grouped = false;
    for (const auto& opt : extra_opts) {
        if (opt == "-DTNN_KAWPOW_FUSED_GROUPED=1") {
            fused_grouped = true;
        }
    }
    if (fused_grouped) {
        src = kawpow_proggen::inject_fused_schedule(src, fused_width);
        kawpow_dump_fused_source_if_requested(src, block_number, (int)fused_width);
    }

    auto& compiler = RTCCompiler::instance();

    std::vector<std::string> opts;
    if (is_amd) {
        opts = {"-O3", "-mno-cumode", "-ffast-math"};
        if (props.gcnArchName[0] != '\0')
            opts.push_back(std::string("--gpu-architecture=") + props.gcnArchName);
    } else {
        opts = {"--dopt=on", "--use_fast_math"};
        char buf[32];
        std::snprintf(buf, sizeof(buf), "sm_%d%d", props.major, props.minor);
        opts.push_back(std::string("--gpu-architecture=") + buf);
    }
    opts.insert(opts.end(), extra_opts.begin(), extra_opts.end());

    uint64_t period = (uint64_t)block_number / 3;
    std::string name = "kawpow_p" + std::to_string(period) + ".hip";
    if (variant_tag && variant_tag[0] != '\0') {
        name = "kawpow_study_p" + std::to_string(period) + "_" + variant_tag + ".hip";
    }

    auto ck = compiler.compile_from_source(src, name, "kawpow_hash_kernel", opts);
    out_func = ck.function;
    if (out_module) *out_module = ck.module;
    return 0;
}

// ============================================================================
// GPU Test: compile kernel, generate DAG on GPU, compare GPU vs CPU reference
// ============================================================================

struct KawPowDAG {
    uint32_t* d_dag = nullptr;        // device pointer
    uint32_t* d_l1_cache = nullptr;   // device pointer (first 16KB of DAG)
    uint32_t  num_items_2048;
    uint32_t  dag_num_items_div;
    size_t    size_bytes;
};

struct KPTestVec {
    int         block_number;
    const char* header_hex;
    const char* nonce_hex;
};

static const KPTestVec gpu_test_vecs[] = {
    {0,  "0000000000000000000000000000000000000000000000000000000000000000", "0000000000000000"},
    {49, "63155f732f2bf556967f906155b510c917e48e99685ead76ea83f4eca03ab12b", "0000000007073c07"},
    {50, "9e7248f20914913a73d80a70174c331b1d34f260535ac3631d770e656b5dd922", "00000000076e482e"},
    {99, "de37e1824c86d35d154cf65a88de6d9286aec4f7f10c3fc9f0fa1bcc2687188d", "000000003917afab"},
};
static const int NUM_GPU_TESTS = sizeof(gpu_test_vecs) / sizeof(gpu_test_vecs[0]);

static ethash::hash256 hex_to_h256(const char* hex)
{
    ethash::hash256 h = {};
    for (size_t i = 0; i < 64 && hex[i] && hex[i + 1]; i += 2) {
        auto nib = [](char c) -> int { return c <= '9' ? (c - '0') : (c - 'a' + 10); };
        h.bytes[i / 2] = (uint8_t)((nib(hex[i]) << 4) | nib(hex[i + 1]));
    }
    return h;
}

static uint64_t hex_to_u64(const char* hex)
{
    uint64_t v = 0;
    for (int i = 0; hex[i]; i++) {
        v <<= 4;
        v |= (hex[i] <= '9') ? (hex[i] - '0') : (hex[i] - 'a' + 10);
    }
    return v;
}

int kawpow_gpu_test()
{
    const char* fused_bench_env = std::getenv("TNN_KAWPOW_FUSED_BENCH");
    const char* legacy_stage05_bench_env = std::getenv("TNN_KAWPOW_STAGE05_BENCH");
    const char* dump_fused_block_env = std::getenv("TNN_KAWPOW_DUMP_FUSED_BLOCK");
    const bool dump_fused_block_only = dump_fused_block_env && dump_fused_block_env[0];
    const int dump_fused_block = dump_fused_block_only
        ? std::atoi(dump_fused_block_env) : -1;
    const bool run_fused_bench_only =
        (fused_bench_env && fused_bench_env[0] == '1') ||
        (legacy_stage05_bench_env && legacy_stage05_bench_env[0] == '1');
    const char* study_bench_env = std::getenv("TNN_KAWPOW_STUDY_BENCH");
    const bool run_study_bench = !run_fused_bench_only &&
        study_bench_env && study_bench_env[0] == '1';

    printf("\n========================================\n");
    printf("[KawPow] GPU Kernel Validation (batched)\n");
    printf("========================================\n\n");
    fflush(stdout);

    // ---- Init GPU ----
    int devCount = 0;
    KP_CHECK(oroGetDeviceCount(&devCount));
    if (devCount == 0) { fprintf(stderr, "No GPU found\n"); return 1; }

    oroDeviceProp_t props;
    KP_CHECK(oroGetDeviceProperties(&props, tnn_get_device(0)));

    oroCtx gpu_ctx;
    KP_CHECK(oroCtxCreate(&gpu_ctx, 0, tnn_get_device(0)));

    bool is_amd = tnn_is_amd_device(0);
    printf("[KawPow] Device: %s (%s)\n", props.name, is_amd ? "AMD" : "NVIDIA");
    printf("[KawPow] sharedMemPerBlock = %zu\n\n", props.sharedMemPerBlock);
    fflush(stdout);

    // ---- Compile helpers (same for all epochs) ----
    auto& compiler = RTCCompiler::instance();
    for (const auto& h : hip_embedded::KAWPOW_HEADERS)
        compiler.add_header_source(std::string(h.path), std::string(h.source));
    for (const auto& h : hip_embedded::COMMON_HEADERS)
        compiler.add_header_source(std::string(h.path), std::string(h.source));

    std::vector<std::string> dag_opts;
    if (is_amd) {
        dag_opts = {"-O3", "-mno-cumode", "-ffast-math"};
        if (props.gcnArchName[0] != '\0')
            dag_opts.push_back(std::string("--gpu-architecture=") + props.gcnArchName);
    } else {
        dag_opts = {"--dopt=on", "--use_fast_math"};
        char buf[32];
        std::snprintf(buf, sizeof(buf), "sm_%d%d", props.major, props.minor);
        dag_opts.push_back(std::string("--gpu-architecture=") + buf);
    }

    // ================================================================
    // Launch-config constants — respect __launch_bounds__ on each kernel
    // ================================================================
    constexpr uint32_t SEED_FINAL_TPB     = 128;
    constexpr uint32_t PROGPOW_TPB        = 256;
    constexpr uint32_t MONO_TPB           = 256;
    constexpr uint32_t LANES_PER_HASH     = 16;

    constexpr uint32_t HASHES_PER_BLOCK_2WAY =
        kawpow_2way_hashes_per_block(PROGPOW_TPB); // 32
    constexpr uint32_t HASHES_PER_BLOCK_4WAY = (PROGPOW_TPB / LANES_PER_HASH) * 4; // 64
    constexpr uint32_t HASHES_PER_BLOCK_MONO = (MONO_TPB / LANES_PER_HASH);         // 16

    constexpr uint32_t NUM_BLOCKS_PP = 32;
    constexpr uint32_t BATCH_SIZE_MONO  = NUM_BLOCKS_PP * HASHES_PER_BLOCK_MONO;     // 512
    constexpr uint32_t BATCH_SIZE_SPLIT = NUM_BLOCKS_PP * HASHES_PER_BLOCK_2WAY;     // 1024
    constexpr uint32_t BATCH_SIZE_SPLIT_4WAY = NUM_BLOCKS_PP * HASHES_PER_BLOCK_4WAY; // 2048

    const uint32_t SEED_FINAL_GRID_MONO  = (BATCH_SIZE_MONO  + SEED_FINAL_TPB - 1) / SEED_FINAL_TPB;
    const uint32_t SEED_FINAL_GRID_SPLIT = (BATCH_SIZE_SPLIT + SEED_FINAL_TPB - 1) / SEED_FINAL_TPB;

    printf("[KawPow] Mono:  TPB=%u, grid=%u blocks, batch=%u hashes\n",
           MONO_TPB, NUM_BLOCKS_PP, BATCH_SIZE_MONO);
    printf("[KawPow] Split: seed/final TPB=%u, progpow TPB=%u, grid=%u blocks, batch=%u hashes\n",
           SEED_FINAL_TPB, PROGPOW_TPB, NUM_BLOCKS_PP, BATCH_SIZE_SPLIT);
    printf("[KawPow] Split4Way: seed/final TPB=%u, progpow TPB=%u, grid=%u blocks, batch=%u hashes\n",
           SEED_FINAL_TPB, PROGPOW_TPB, NUM_BLOCKS_PP, BATCH_SIZE_SPLIT_4WAY);
    fflush(stdout);

    // The optimized 2-way path uses 8 words/hash; legacy 4-way uses 16.
    constexpr uint32_t MAX_BATCH = (BATCH_SIZE_SPLIT_4WAY > BATCH_SIZE_SPLIT)
                                   ? BATCH_SIZE_SPLIT_4WAY : BATCH_SIZE_SPLIT;
    // Sizes per hash
    const size_t inter_per_hash_u32  = 16;  // reserve for legacy seed[0..7] + digest[0..7]
    const size_t result_per_hash_u32 = 16;  // d_results: mix[0..7] + final[0..7]

    const size_t intermediate_bytes = (size_t)MAX_BATCH * inter_per_hash_u32  * sizeof(uint32_t);
    const size_t results_bytes      = (size_t)MAX_BATCH * result_per_hash_u32 * sizeof(uint32_t);

    AlignedDevAlloc header_alloc{}, target_alloc{}, solutions_alloc{}, results_alloc{}, intermediate_alloc{};
    AlignedDevAlloc dag_alloc{};

    uint32_t* d_header       = nullptr;
    uint64_t* d_target       = nullptr;
    uint64_t* d_solutions    = nullptr;
    uint32_t* d_results      = nullptr;
    uint32_t* d_intermediate = nullptr;

    KP_CHECK(oroMallocAligned(header_alloc,       32,            64));
    KP_CHECK(oroMallocAligned(target_alloc,       32,            64));
    KP_CHECK(oroMallocAligned(solutions_alloc,    8 + 1024 * 40, 64));
    KP_CHECK(oroMallocAligned(results_alloc,      results_bytes,      64));
    KP_CHECK(oroMallocAligned(intermediate_alloc, intermediate_bytes, 64));

    d_header       = reinterpret_cast<uint32_t*>(header_alloc.aligned);
    d_target       = reinterpret_cast<uint64_t*>(target_alloc.aligned);
    d_solutions    = reinterpret_cast<uint64_t*>(solutions_alloc.aligned);
    d_results      = reinterpret_cast<uint32_t*>(results_alloc.aligned);
    d_intermediate = reinterpret_cast<uint32_t*>(intermediate_alloc.aligned);

    uint64_t max_target[4] = {~0ULL, ~0ULL, ~0ULL, ~0ULL};
    KP_CHECK(oroMemcpy(d_target, max_target, 32, oroMemcpyHostToDevice));

    std::vector<uint32_t> host_results(MAX_BATCH * result_per_hash_u32);

    auto build_samples = [&](uint32_t batch_size, uint32_t hashes_per_block) {
        std::set<uint32_t> s;
        uint32_t nblocks = (batch_size + hashes_per_block - 1) / hashes_per_block;
        for (uint32_t b = 0; b < nblocks; b++) {
            uint32_t base = b * hashes_per_block;
            s.insert(base);
            s.insert(std::min(base + 1, batch_size - 1));
            s.insert(std::min(base + 2, batch_size - 1));
            s.insert(std::min(base + hashes_per_block / 2, batch_size - 1));
            s.insert(std::min(base + hashes_per_block - 1, batch_size - 1));
        }
        s.insert(batch_size - 1);
        return std::vector<uint32_t>(s.begin(), s.end());
    };

    auto samples_mono  = build_samples(BATCH_SIZE_MONO,  HASHES_PER_BLOCK_MONO);
    auto samples_split = build_samples(BATCH_SIZE_SPLIT, HASHES_PER_BLOCK_2WAY);
    auto samples_split4 = build_samples(BATCH_SIZE_SPLIT_4WAY, HASHES_PER_BLOCK_4WAY);

    auto validate_batch = [&](const char* tag, int tnum,
                              const ethash::epoch_context& ctx,
                              const ethash::hash256& header,
                              uint64_t nonce_start, int block_number,
                              uint32_t batch_size,
                              const std::vector<uint32_t>& samples,
                              int& pass_ctr, int& fail_ctr)
    {
        size_t bytes = (size_t)batch_size * result_per_hash_u32 * sizeof(uint32_t);
        KP_CHECK(oroMemcpy(host_results.data(), d_results, bytes, oroMemcpyDeviceToHost));

        int local_fail = 0;
        for (uint32_t hi : samples) {
            if (hi >= batch_size) continue;
            uint64_t n = nonce_start + (uint64_t)hi;
            auto cpu = progpow::hash(ctx, block_number, header, n);

            const uint32_t* gpu = &host_results[(size_t)hi * result_per_hash_u32];
            const bool mix_ok = kawpow_hash_words_match(gpu, cpu.mix_hash);
            const bool final_ok = kawpow_hash_words_match(gpu + 8, cpu.final_hash);
            if (!mix_ok || !final_ok) {
                if (local_fail == 0)
                    printf("[%s %d] \033[31mFAIL\033[0m at sampled indices:\n", tag, tnum);
                const uint32_t hashes_per_log_block =
                    std::max(1u, (batch_size + NUM_BLOCKS_PP - 1u) / NUM_BLOCKS_PP);
                uint32_t blk = hi / hashes_per_log_block;
                printf("    hash_id=%4u (block~%2u, nonce=+%u)\n", hi, blk, hi);
                if (!mix_ok) {
                    const std::string cpu_mix = hash256_hex(cpu.mix_hash);
                    const std::string gpu_mix = words_hex(gpu, 8);
                    printf("      mix cpu: %s\n      mix gpu: %s\n",
                           cpu_mix.c_str(), gpu_mix.c_str());
                }
                if (!final_ok) {
                    const std::string cpu_final = hash256_hex(cpu.final_hash);
                    const std::string gpu_final = words_hex(gpu + 8, 8);
                    printf("      fin cpu: %s\n      fin gpu: %s\n",
                           cpu_final.c_str(), gpu_final.c_str());
                }
                local_fail++;
                if (local_fail >= 10) { printf("    ... (truncated)\n"); break; }
            }
        }
        if (local_fail == 0) {
            printf("[%s %d] \033[32mPASS\033[0m (%zu samples across %u hashes)\n",
                   tag, tnum, samples.size(), batch_size);
            pass_ctr++;
        } else {
            fail_ctr++;
        }
        fflush(stdout);
        return 0;
    };

    auto validate_fused_solution_records = [&](const char* tag,
                                                const ethash::epoch_context& ctx,
                                                const ethash::hash256& header,
                                                uint64_t nonce_start,
                                                int block_number,
                                                uint32_t batch_size,
                                                const std::vector<uint32_t>& samples,
                                                int& pass_ctr, int& fail_ctr)
    {
        uint64_t solution_count = 0;
        KP_CHECK(oroMemcpy(&solution_count, d_solutions, sizeof(solution_count),
                           oroMemcpyDeviceToHost));

        int local_fail = 0;
        if (solution_count > batch_size || solution_count > 1024) {
            printf("[%s solutions] FAIL: invalid record count %llu for batch %u\n",
                   tag, (unsigned long long)solution_count, batch_size);
            ++local_fail;
        }

        const size_t count = (size_t)std::min<uint64_t>(solution_count, 1024);
        std::vector<uint64_t> records(count * 5);
        if (count > 0) {
            KP_CHECK(oroMemcpy(records.data(), d_solutions + 1,
                               count * 5 * sizeof(uint64_t), oroMemcpyDeviceToHost));
        }

        std::vector<uint32_t> check_ids;
        std::vector<ethash::hash256> expected_mix;
        for (uint32_t hash_id : samples) {
            if (hash_id >= batch_size || check_ids.size() == 8) continue;
            const auto cpu = progpow::hash(ctx, block_number, header,
                                           nonce_start + hash_id);
            const bool final_is_max = std::all_of(
                std::begin(cpu.final_hash.bytes), std::end(cpu.final_hash.bytes),
                [](uint8_t byte) { return byte == 0xFF; });
            if (final_is_max) continue;
            check_ids.push_back(hash_id);
            expected_mix.push_back(cpu.mix_hash);
        }

        std::vector<bool> found(check_ids.size(), false);
        std::vector<uint8_t> extracted_hashes(count * 32);
        for (size_t i = 0; i < count; ++i) {
            const uint64_t nonce = records[i * 5];
            const uint64_t hash_offset = nonce - nonce_start;
            if (hash_offset >= batch_size) {
                printf("[%s solutions] FAIL: nonce outside batch: %016llx\n",
                       tag, (unsigned long long)nonce);
                ++local_fail;
                continue;
            }

            const uint32_t hash_id = (uint32_t)hash_offset;
            uint8_t* extracted = extracted_hashes.data() + i * 32;
            std::memcpy(extracted, &records[i * 5 + 1], 32);
            for (size_t j = 0; j < check_ids.size(); ++j) {
                if (hash_id != check_ids[j]) continue;
                found[j] = true;
                if (std::memcmp(extracted, expected_mix[j].bytes, 32) != 0) {
                    printf("[%s solutions] FAIL: mix digest mismatch at hash %u\n",
                           tag, hash_id);
                    ++local_fail;
                }
            }
        }

        for (size_t j = 0; j < found.size(); ++j) {
            if (!found[j]) {
                printf("[%s solutions] FAIL: expected hash %u missing from solution records\n",
                       tag, check_ids[j]);
                ++local_fail;
            }
        }

        if (local_fail == 0) {
            printf("[%s solutions] PASS (%zu records, %zu mix digests checked)\n",
                   tag, count, check_ids.size());
            ++pass_ctr;
        } else {
            ++fail_ctr;
        }
        fflush(stdout);
        return 0;
    };

    struct SynthTV {
        int epoch;
        int block_number;
        const char* header_hex;
        uint64_t nonce;
    };

    static const SynthTV test_vecs[] = {
        { 0,     0, "0000000000000000000000000000000000000000000000000000000000000000", 0x0ULL },
        { 0,     1, "1111111111111111111111111111111111111111111111111111111111111111", 0x100ULL },
        { 0,     2, "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff", 0xdeadbeefULL },
        { 1, KAWPOW_VALIDATION_BLOCK, KAWPOW_VALIDATION_HEADER_HEX,
          KAWPOW_VALIDATION_NONCE },
        { 500, 2250000, "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff", 0x0ULL },
        { 500, 2250001, "ffeeddccbbaa99887766554433221100ffeeddccbbaa99887766554433221100", 0x123456789abcdef0ULL },
        { 500, 2253750, "deadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeefdeadbeef", 0x0f0f0f0f0f0f0f0fULL },
        { 500, 2257499, "0000000000000000000000000000000000000000000000000000000000000001", 0xffffffffffffff00ULL },
        { 618, 4640942, "00112233445566778899aabbccddeeff00112233445566778899aabbccddeeff", 0x123456789abcdef0ULL },
    };
    constexpr int NUM_VECS = sizeof(test_vecs) / sizeof(test_vecs[0]);

    int total_pass = 0, total_fail = 0;
    int dag_total_pass = 0, dag_total_fail = 0;

    int prev_epoch = -1;
    KawPowDAG dag{};

    for (int vi = 0; vi < NUM_VECS; ) {
        int epoch = test_vecs[vi].epoch;
        if (dump_fused_block_only &&
            epoch != ethash::get_epoch_number(dump_fused_block)) {
            while (vi < NUM_VECS && test_vecs[vi].epoch == epoch) vi++;
            continue;
        }
        if (run_fused_bench_only && epoch != 1) {
            while (vi < NUM_VECS && test_vecs[vi].epoch == epoch) vi++;
            continue;
        }
        if (epoch == prev_epoch) { vi++; continue; }

        printf("\n========================================\n");
        printf("[KawPow] Epoch %d\n", epoch);
        printf("========================================\n\n");
        fflush(stdout);

        auto ctx = ethash::create_epoch_context(epoch);
        if (!ctx) {
            fprintf(stderr, "[KawPow] Failed to create epoch %d context\n", epoch);
            return 1;
        }

        // ---- DAG generation on GPU ----
        oroFreeAligned(dag_alloc);
        dag.d_dag = nullptr;
        dag.d_l1_cache = nullptr;

        dag.num_items_2048    = (uint32_t)(ctx->full_dataset_num_items / 2);
        dag.dag_num_items_div = dag.num_items_2048;

        constexpr size_t DAG_WORDS_PER_ITEM = 64; // 2048-bit item = 256 bytes
        size_t dag_words = (size_t)dag.num_items_2048 * DAG_WORDS_PER_ITEM;

        dag.size_bytes = dag_words * sizeof(uint32_t);

        printf("[KawPow] Generating DAG: %u items (%.1f MB)...\n",
               dag.num_items_2048, dag.size_bytes / (1024.0 * 1024.0));
        fflush(stdout);

        KP_CHECK(oroMallocAligned(dag_alloc, dag.size_bytes, 256));
        dag.d_dag = reinterpret_cast<uint32_t*>(dag_alloc.aligned);

        std::string dag_src(hip_ethash_dag_source::SRC_TNN_HIP_CRYPTO_KAWPOW_ETHASH_DAG_GEN_HIP_SOURCE);
        auto dag_ck = compiler.compile_from_source(dag_src, "ethash-dag-gen.hip",
                                                   "ethash_dag_gen_kernel", dag_opts);
        if (!dag_ck.function) {
            fprintf(stderr, "[KawPow] DAG gen kernel compile failed\n");
            oroFreeAligned(dag_alloc);
            return 1;
        }

        double dag_gen_seconds = 0.0;
        if (!kawpow_generate_dag(dag_ck.function, *ctx, dag.d_dag,
                                 0, "", &dag_gen_seconds)) {
            (void)oroModuleUnload(dag_ck.module);
            oroFreeAligned(dag_alloc);
            return 1;
        }
        printf("[KawPow] DAG generated in %.2fs\n", dag_gen_seconds);

        // ---- DAG spot check ----
        printf("\n[DAG] Spot check:\n");
        const uint32_t chk[] = { 0, 1, 100, 1000, dag.num_items_2048/2, dag.num_items_2048-1 };
        for (uint32_t idx : chk) {
            if (idx >= dag.num_items_2048) continue;
            uint32_t gpu_item[64];
            KP_CHECK(oroMemcpy(gpu_item, (uint8_t*)dag.d_dag + (size_t)idx*256,
                               256, oroMemcpyDeviceToHost));
            ethash::hash2048 cpu_item = ethash::calculate_dataset_item_2048(*ctx, idx);
            bool ok = (memcmp(gpu_item, &cpu_item, 256) == 0);
            printf("  [%u] %s\n", idx, ok ? "\033[32mPASS\033[0m" : "\033[31mFAIL\033[0m");
            if (ok) dag_total_pass++; else dag_total_fail++;
        }
        // if (dag_total_fail > 0) {
        //     fprintf(stderr, "\n[KawPow] DAG validation FAILED, aborting\n");
        //     return 1;
        // }

        dag.d_l1_cache = dag.d_dag;

        uint32_t* d_dag      = dag.d_dag;
        uint32_t* d_l1_cache = dag.d_l1_cache;

        uint32_t dag_div   = dag.dag_num_items_div;
        uint32_t barrett_m = (uint32_t)((1ULL << 32) / dag_div);
        uint32_t barrett_s = 0;

        int last_period = -1;
        oroFunction_t mono_func = nullptr;
        oroFunction_t seed_fn = nullptr, progpow_fn = nullptr, final_fn = nullptr;
        oroFunction_t fused_fns[KAWPOW_FUSED_WIDTH_COUNT] = {};
        oroFunction_t legacy_seed_fn = nullptr, progpow4_fn = nullptr, legacy_final_fn = nullptr;
        oroModule_t split_module = nullptr;
        oroModule_t fused_modules[KAWPOW_FUSED_WIDTH_COUNT] = {};

        for (int t = vi; t < NUM_VECS && test_vecs[t].epoch == epoch; t++) {
            const auto& tv = test_vecs[t];
            if (dump_fused_block_only && tv.block_number != dump_fused_block)
                continue;
            int period = tv.block_number / 3;

            ethash::hash256 header = hex_to_h256(tv.header_hex);
            uint64_t nonce_start   = tv.nonce;
            uint32_t block_num     = (uint32_t)tv.block_number;

            if (period != last_period) {
                printf("\n  Compiling period %d (block %d)...\n", period, tv.block_number);
                fflush(stdout);

                oroFunction_t mono_fn_tmp = nullptr;
                if (compile_kawpow_kernel(tv.block_number, *currentKawpowPadding,
                                          is_amd, props, mono_fn_tmp, &split_module,
                                          dag_div, barrett_m, barrett_s, reinterpret_cast<const uint32_t*>(ctx->light_cache)
                                        ) != 0) {
                    fprintf(stderr, "  Compile FAILED\n");
                    total_fail += 2;
                    continue;
                }
                mono_func = mono_fn_tmp;
                oroError_t e1 = oroModuleGetFunction(&seed_fn,    split_module, "kawpow_seed_kernel_seed64");
                oroError_t e2 = oroModuleGetFunction(&progpow_fn, split_module, "kawpow_progpow_kernel_2way_seed64_digest");
                oroError_t e3 = oroModuleGetFunction(&final_fn,   split_module, "kawpow_final_kernel_reseed_seed64_digest");
                oroError_t e4 = oroModuleGetFunction(&legacy_seed_fn, split_module, "kawpow_seed_kernel");
                oroError_t e5 = oroModuleGetFunction(&progpow4_fn, split_module, "kawpow_progpow_kernel_4way");
                oroError_t e6 = oroModuleGetFunction(&legacy_final_fn, split_module, "kawpow_final_kernel");

                if (e1 != oroSuccess || e2 != oroSuccess || e3 != oroSuccess ||
                    !seed_fn || !progpow_fn || !final_fn) {
                    fprintf(stderr, "  Failed to extract split kernels (e1=%d e2=%d e3=%d)\n",
                            e1, e2, e3);
                    seed_fn = progpow_fn = final_fn = nullptr;
                }
                if (e4 != oroSuccess || e5 != oroSuccess || e6 != oroSuccess ||
                    !legacy_seed_fn || !progpow4_fn || !legacy_final_fn) {
                    fprintf(stderr, "  Failed to extract legacy 4-way kernels (e4=%d e5=%d e6=%d)\n",
                            e4, e5, e6);
                    legacy_seed_fn = progpow4_fn = legacy_final_fn = nullptr;
                }

                for (int wi = 0; wi < KAWPOW_FUSED_WIDTH_COUNT; ++wi) {
                    if (fused_modules[wi]) (void)oroModuleUnload(fused_modules[wi]);
                    fused_modules[wi] = nullptr;
                    fused_fns[wi] = nullptr;
                    const int width = KAWPOW_FUSED_WIDTHS[wi];
                    const std::vector<std::string> fused_opts = {
                        "-DTNN_KAWPOW_FUSED_GROUPED=1"
                    };
                    oroFunction_t fused_entry = nullptr;
                    const std::string tag = "fused-w" + std::to_string(width);
                    if (compile_kawpow_kernel(tv.block_number, *currentKawpowPadding,
                            is_amd, props, fused_entry, &fused_modules[wi], dag_div,
                            barrett_m, barrett_s,
                            reinterpret_cast<const uint32_t*>(ctx->light_cache),
                            fused_opts, tag.c_str(), (uint32_t)width) != 0 || !fused_modules[wi] ||
                        oroModuleGetFunction(&fused_fns[wi], fused_modules[wi],
                            "kawpow_hash_kernel_fused_grouped") != oroSuccess ||
                        !fused_fns[wi]) {
                        fprintf(stderr, "  Fused width %d compile unavailable\n", width);
                        fused_fns[wi] = nullptr;
                    }
                }
                last_period = period;
            }

            // Validate the fused path before using it as a throughput
            // comparator. It is not the production dispatch path.
            if (mono_func) {
                uint32_t batch_size = BATCH_SIZE_MONO;
                KP_CHECK(oroMemcpy(d_header, header.word32s, 32, oroMemcpyHostToDevice));
                KP_CHECK(oroMemcpy(d_target, max_target, sizeof(max_target),
                                   oroMemcpyHostToDevice));
                KP_CHECK(oroMemset((oroDeviceptr)d_solutions, 0, 8));
                KP_CHECK(oroMemset((oroDeviceptr)d_results, 0, results_bytes));
                uint32_t* d_solution_flag = nullptr;

                void* args[] = {
                    &d_header, &d_dag, &nonce_start, &batch_size,
                    &d_target, &d_solutions, &d_solution_flag, &block_num,
                    &d_results, &d_l1_cache,
                };
                size_t smem = kawpow_shared_mem_mono(MONO_TPB);
                KP_CHECK(oroModuleLaunchKernel(mono_func,
                    NUM_BLOCKS_PP, 1, 1, MONO_TPB, 1, 1,
                    smem, nullptr, args, nullptr));
                KP_CHECK(oroDeviceSynchronize());

                validate_batch("Mono", t + 1, *ctx, header, nonce_start,
                               tv.block_number, batch_size, samples_mono,
                               total_pass, total_fail);
            } else {
                printf("[Mono %d] SKIPPED (kernel extraction failed)\n", t + 1);
                total_fail++;
            }

            // Validate each compiled fused width against the CPU reference.
            for (int wi = 0; wi < KAWPOW_FUSED_WIDTH_COUNT; ++wi) {
                oroFunction_t fused_fn = fused_fns[wi];
                const int fused_width = KAWPOW_FUSED_WIDTHS[wi];
                if (!fused_fn) {
                    printf("[Fused width %d] SKIPPED (compile unavailable)\n", fused_width);
                    continue;
                }
                const uint32_t batch_size = BATCH_SIZE_SPLIT;
                KP_CHECK(oroMemcpy(d_header, header.word32s, 32, oroMemcpyHostToDevice));
                KP_CHECK(oroMemcpy(d_target, max_target, sizeof(max_target),
                                   oroMemcpyHostToDevice));
                for (int ti = 0; ti < KAWPOW_TPB_CANDIDATE_COUNT; ++ti) {
                    const int block = KAWPOW_TPB_CANDIDATES[ti];
                    const auto samples = build_samples(batch_size, (uint32_t)block);
                    KP_CHECK(oroMemset((oroDeviceptr)d_solutions, 0, 8 + 1024 * 40));
                    KP_CHECK(oroMemset((oroDeviceptr)d_results, 0,
                        (size_t)batch_size * result_per_hash_u32 * sizeof(uint32_t)));
                    const int grid = kawpow_fused_grid_for_batch(batch_size, block);
                    const auto launch_err = kawpow_launch_fused_grouped(
                        fused_fn, d_header, d_dag, nonce_start, batch_size,
                        d_target, d_solutions, nullptr, block_num, d_results,
                        d_l1_cache, grid, nullptr, block);
                    if (launch_err != oroSuccess || oroDeviceSynchronize() != oroSuccess) {
                        fprintf(stderr, "[Fused width %d TPB %d %d] launch failed\n",
                                fused_width, block, t + 1);
                        total_fail++;
                        continue;
                    }
                    const std::string fused_label = "Fused-w" +
                        std::to_string(fused_width) + "-tpb" + std::to_string(block);
                    validate_batch(fused_label.c_str(), t + 1, *ctx, header,
                        nonce_start, tv.block_number, batch_size, samples,
                        total_pass, total_fail);
                    validate_fused_solution_records(
                        fused_label.c_str(), *ctx, header, nonce_start,
                        tv.block_number, batch_size, samples,
                        total_pass, total_fail);

                    // Validate partial CTA and 16-lane-group tails for every TPB.
                    constexpr uint32_t tail_batch = BATCH_SIZE_SPLIT + 3u;
                    const auto tail_samples = build_samples(tail_batch, (uint32_t)block);
                    KP_CHECK(oroMemset((oroDeviceptr)d_solutions, 0, 8 + 1024 * 40));
                    KP_CHECK(oroMemset((oroDeviceptr)d_results, 0,
                        (size_t)tail_batch * result_per_hash_u32 * sizeof(uint32_t)));
                    const int tail_grid = kawpow_fused_grid_for_batch(tail_batch, block);
                    const auto tail_err = kawpow_launch_fused_grouped(
                        fused_fn, d_header, d_dag, nonce_start, tail_batch,
                        d_target, d_solutions, nullptr, block_num, d_results,
                        d_l1_cache, tail_grid, nullptr, block);
                    if (tail_err != oroSuccess || oroDeviceSynchronize() != oroSuccess) {
                        fprintf(stderr, "[Fused width %d TPB %d %d] tail launch failed\n",
                                fused_width, block, t + 1);
                        total_fail++;
                    } else {
                        const std::string tail_label = fused_label + "-tail";
                        validate_batch(tail_label.c_str(), t + 1, *ctx, header,
                            nonce_start, tv.block_number, tail_batch, tail_samples,
                            total_pass, total_fail);
                    }
                }
            }

            // Fixed-size A/B mode shares the autotuner's epoch, program,
            // header, and starting nonce. It remains opt-in and offline.
            if (run_fused_bench_only && tv.epoch == 1 &&
                tv.block_number == test_vecs[vi].block_number && fused_fns[1] &&
                seed_fn && progpow_fn && final_fn) {
                const oroFunction_t fused_fn = fused_fns[1];
                constexpr uint32_t bench_hashes = 1u << 22;
                constexpr int bench_pairs = 30;
                constexpr int bench_warmups = 1;
                constexpr uint32_t fused_grid =
                    (bench_hashes + 255u) / 256u;
                constexpr uint32_t split_seed_grid =
                    (bench_hashes + SEED_FINAL_TPB - 1u) / SEED_FINAL_TPB;
                constexpr uint32_t split_progpow_grid =
                    (bench_hashes + HASHES_PER_BLOCK_2WAY - 1u) /
                    HASHES_PER_BLOCK_2WAY;

                AlignedDevAlloc bench_intermediate_alloc{};
                const size_t bench_intermediate_bytes =
                    (size_t)bench_hashes * 16u * sizeof(uint32_t);
                if (oroMallocAligned(bench_intermediate_alloc,
                        bench_intermediate_bytes, 64) != oroSuccess) {
                    fprintf(stderr, "[Fused A/B] scratch allocation failed\n");
                    total_fail++;
                } else {
                    uint32_t* bench_intermediate =
                        reinterpret_cast<uint32_t*>(bench_intermediate_alloc.aligned);
                    uint32_t batch = bench_hashes;
                    uint64_t zero_target[4] = {};
                    uint64_t bench_nonce = nonce_start;
                    KP_CHECK(oroMemcpy(d_target, zero_target, sizeof(zero_target),
                                       oroMemcpyHostToDevice));
                    KP_CHECK(oroMemcpy(d_header, header.word32s, 32,
                                       oroMemcpyHostToDevice));

                    auto run_stage05_once = [&](uint64_t nonce) -> bool {
                        const auto err = kawpow_launch_fused_grouped(
                            fused_fn, d_header, d_dag, nonce, batch,
                            d_target, d_solutions, nullptr, block_num,
                            nullptr, d_l1_cache, (int)fused_grid, nullptr);
                        return err == oroSuccess &&
                               oroDeviceSynchronize() == oroSuccess;
                    };

                    auto run_split_once = [&](uint64_t nonce) -> bool {
                        void* seed_args[] = {
                            &d_header, &nonce, &batch, &bench_intermediate
                        };
                        if (oroModuleLaunchKernel(seed_fn,
                                split_seed_grid, 1, 1, SEED_FINAL_TPB, 1, 1,
                                0, nullptr, seed_args, nullptr) != oroSuccess)
                            return false;
                        size_t pp_smem = kawpow_shared_mem_split(PROGPOW_TPB);
                        void* pp_args[] = {
                            &d_dag, &batch, &d_l1_cache, &bench_intermediate
                        };
                        if (oroModuleLaunchKernel(progpow_fn,
                                split_progpow_grid, 1, 1, PROGPOW_TPB, 1, 1,
                                pp_smem, nullptr, pp_args, nullptr) != oroSuccess)
                            return false;
                        uint32_t* no_solution_flag = nullptr;
                        uint32_t* no_result_hashes = nullptr;
                        void* final_args[] = {
                            &d_header, &nonce, &batch, &d_target, &d_solutions,
                            &no_solution_flag, &no_result_hashes,
                            &bench_intermediate
                        };
                        if (oroModuleLaunchKernel(final_fn,
                                split_seed_grid, 1, 1, SEED_FINAL_TPB, 1, 1,
                                0, nullptr, final_args, nullptr) != oroSuccess)
                            return false;
                        return oroDeviceSynchronize() == oroSuccess;
                    };

                    auto time_rate = [&](auto&& run, uint64_t nonce,
                                         double& rate_mhs) -> bool {
                        if (oroMemset((oroDeviceptr)d_solutions, 0, 8) != oroSuccess)
                            return false;
                        const auto begin = std::chrono::steady_clock::now();
                        if (!run(nonce)) return false;
                        const double elapsed = std::chrono::duration<double>(
                            std::chrono::steady_clock::now() - begin).count();
                        if (elapsed <= 0.0) return false;
                        rate_mhs = (double)bench_hashes / (elapsed * 1e6);
                        return true;
                    };

                    printf("\n[Fused A/B] epoch 1, block 7500, %u hashes, zero target, 1 warmup + %d alternating pairs\n",
                           bench_hashes, bench_pairs);
                    bool bench_ok = true;
                    for (int warm = 0; warm < bench_warmups && bench_ok; ++warm) {
                        bench_nonce = nonce_start + (uint64_t)warm * bench_hashes;
                        bench_ok = run_stage05_once(bench_nonce) &&
                                   run_split_once(bench_nonce);
                    }

                    double stage05_rates[bench_pairs] = {};
                    double split_rates[bench_pairs] = {};
                    double paired_delta[bench_pairs] = {};
                    for (int pair = 0; pair < bench_pairs && bench_ok; ++pair) {
                        bench_nonce = nonce_start + (uint64_t)(pair + 1) * bench_hashes;
                        if ((pair & 1) == 0) {
                            bench_ok = time_rate(run_stage05_once, bench_nonce,
                                                stage05_rates[pair]) &&
                                       time_rate(run_split_once, bench_nonce,
                                                split_rates[pair]);
                        } else {
                            bench_ok = time_rate(run_split_once, bench_nonce,
                                                split_rates[pair]) &&
                                       time_rate(run_stage05_once, bench_nonce,
                                                stage05_rates[pair]);
                        }
                        if (bench_ok) {
                            paired_delta[pair] = 100.0 *
                                (stage05_rates[pair] / split_rates[pair] - 1.0);
                            printf("  pair %02d: Fused-w2 %.2f | Split2Way %.2f MH/s | delta %+.2f%%\n",
                                   pair + 1, stage05_rates[pair], split_rates[pair],
                                   paired_delta[pair]);
                        }
                    }

                    if (bench_ok) {
                        double sorted_stage05[bench_pairs];
                        double sorted_split[bench_pairs];
                        std::copy(stage05_rates, stage05_rates + bench_pairs,
                                  sorted_stage05);
                        std::copy(split_rates, split_rates + bench_pairs,
                                  sorted_split);
                        std::sort(sorted_stage05, sorted_stage05 + bench_pairs);
                        std::sort(sorted_split, sorted_split + bench_pairs);
                        std::sort(paired_delta, paired_delta + bench_pairs);
                        const double median_delta =
                            (paired_delta[14] + paired_delta[15]) * 0.5;

                        std::mt19937 rng(0x53543035u);
                        std::uniform_int_distribution<int> pick(0, bench_pairs - 1);
                        double bootstrap[2000] = {};
                        for (double& estimate : bootstrap) {
                            double resample[bench_pairs];
                            for (double& value : resample)
                                value = paired_delta[pick(rng)];
                            std::sort(resample, resample + bench_pairs);
                            estimate = (resample[14] + resample[15]) * 0.5;
                        }
                        std::sort(bootstrap, bootstrap + 2000);
                        printf("[Fused A/B] median: Fused-w2 %.2f | Split2Way %.2f MH/s | paired delta %+.2f%% | bootstrap 95%% CI [%+.2f%%, %+.2f%%]\n\n",
                               (sorted_stage05[14] + sorted_stage05[15]) * 0.5,
                               (sorted_split[14] + sorted_split[15]) * 0.5,
                               median_delta, bootstrap[49], bootstrap[1949]);
                    } else {
                        fprintf(stderr, "[Fused A/B] launch failed; discard comparison\n");
                        total_fail++;
                    }
                    oroFreeAligned(bench_intermediate_alloc);
                    KP_CHECK(oroMemcpy(d_target, max_target, sizeof(max_target),
                                       oroMemcpyHostToDevice));
                }
            }

            // ==== SPLIT 2-WAY test ====
            if (seed_fn && progpow_fn && final_fn) {
                uint32_t batch_size = BATCH_SIZE_SPLIT;

                KP_CHECK(oroMemcpy(d_header, header.word32s, 32, oroMemcpyHostToDevice));
                uint64_t zero = 0;
                KP_CHECK(oroMemcpy(d_solutions, &zero, 8, oroMemcpyHostToDevice));
                KP_CHECK(oroMemset((oroDeviceptr)d_results,      0, results_bytes));
                KP_CHECK(oroMemset((oroDeviceptr)d_intermediate, 0, intermediate_bytes));

                {
                    void* args[] = { &d_header, &nonce_start, &batch_size, &d_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(seed_fn,
                        SEED_FINAL_GRID_SPLIT, 1, 1,
                        SEED_FINAL_TPB, 1, 1,
                        0, nullptr, args, nullptr));
                    KP_CHECK(oroDeviceSynchronize());
                    printf("  [Split %d] seed kernel OK\n", t+1);
                }

                {
                    uint32_t tmp[16];
                    KP_CHECK(oroMemcpy(tmp, d_intermediate, 64, oroMemcpyDeviceToHost));
                    printf("    seed[0] z,w: %s\n", words_hex(tmp, 2).c_str());       // [0..1]
                    printf("    seed[1] z,w: %s\n", words_hex(tmp + 8, 2).c_str());   // [8..9]
                    bool all_zero = !tmp[0] && !tmp[1];

                    // After progpow: digest overwrites to [0..7] per hash
                    KP_CHECK(oroMemcpy(tmp, d_intermediate, 64, oroMemcpyDeviceToHost));
                    printf("    digest[0]: %s\n", words_hex(tmp, 8).c_str());          // [0..7]
                    printf("    digest[1]: %s\n", words_hex(tmp + 8, 8).c_str());      // [8..15]
                    all_zero = true;
                    for (int i = 0; i < 8; i++) if (tmp[i]) all_zero = false;
                    if (all_zero)
                        printf("    \033[33mWARNING: seed output is all zeros!\033[0m\n");
                }

                {
                    size_t smem = kawpow_shared_mem_split(PROGPOW_TPB);
                    printf("    progpow: grid=%u, TPB=%u, smem=%zu, batch=%u\n",
                           NUM_BLOCKS_PP, PROGPOW_TPB, smem, batch_size);
                    fflush(stdout);

                    void* args[] = { &d_dag, &batch_size, &d_dag, &d_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(progpow_fn,
                        NUM_BLOCKS_PP, 1, 1,
                        PROGPOW_TPB, 1, 1,
                        smem, nullptr, args, nullptr));
                    KP_CHECK(oroDeviceSynchronize());
                    printf("  [Split %d] progpow kernel OK\n", t+1);
                }

                {
                    uint32_t tmp[32];
                    KP_CHECK(oroMemcpy(tmp, d_intermediate, 128, oroMemcpyDeviceToHost));
                    printf("    digest[0]: %s\n", words_hex(tmp + 8, 8).c_str());
                    printf("    digest[1]: %s\n", words_hex(tmp + 24, 8).c_str());
                    bool all_zero = true;
                    for (int i = 8; i < 16; i++) if (tmp[i]) all_zero = false;
                    if (all_zero)
                        printf("    \033[33mWARNING: progpow digest is all zeros!\033[0m\n");
                }

                {
                    uint32_t* d_solution_flag = nullptr;
                    void* args[] = { &d_header, &nonce_start, &batch_size, &d_target, &d_solutions,
                                     &d_solution_flag, &d_results, &d_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(final_fn,
                        SEED_FINAL_GRID_SPLIT, 1, 1,
                        SEED_FINAL_TPB, 1, 1,
                        0, nullptr, args, nullptr));
                    KP_CHECK(oroDeviceSynchronize());
                    printf("  [Split %d] final kernel OK\n", t+1);
                }

                validate_batch("Split", t+1, *ctx, header, nonce_start, tv.block_number,
                               batch_size, samples_split, total_pass, total_fail);
            } else {
                printf("  [Split %d] SKIPPED (kernel extraction failed)\n", t+1);
                total_fail++;
            }

            {
                uint64_t sol_count = 0;
                KP_CHECK(oroMemcpy(&sol_count, d_solutions, 8, oroMemcpyDeviceToHost));
                printf("  [Split %d] solutions found: %llu\n", t+1, (unsigned long long)sol_count);

                if (sol_count > 0 && sol_count <= 1024) {
                    uint32_t num_check = (uint32_t)std::min(sol_count, (uint64_t)8);
                    std::vector<uint64_t> sols(1 + num_check * 5);
                    KP_CHECK(oroMemcpy(sols.data(), d_solutions,
                                      (1 + num_check * 5) * sizeof(uint64_t),
                                      oroMemcpyDeviceToHost));

                    for (uint32_t si = 0; si < num_check; si++) {
                        uint64_t sol_nonce = sols[1 + si * 5 + 0];
                        uint32_t hash_id   = (uint32_t)(sol_nonce - nonce_start);

                        const uint64_t* sol_mix64 = &sols[1 + si * 5 + 1];
                        const uint8_t*  sol_mix_bytes = (const uint8_t*)sol_mix64;

                        const uint32_t* res_mix32 = &host_results[(size_t)hash_id * 16];
                        const uint8_t*  res_mix_bytes = (const uint8_t*)res_mix32;

                        auto cpu = progpow::hash(*ctx, tv.block_number, header, sol_nonce);

                        printf("    sol[%u] nonce=%016llx hash_id=%u\n",
                              si, (unsigned long long)sol_nonce, hash_id);

                        bool sol_vs_res = (memcmp(sol_mix_bytes, res_mix_bytes, 32) == 0);
                        printf("      d_solutions vs d_results mix: %s\n",
                              sol_vs_res ? "\033[32mMATCH\033[0m"
                                          : "\033[31mMISMATCH\033[0m");

                        if (!sol_vs_res) {
                            printf("      d_solutions mix: ");
                            for (int b = 0; b < 32; b++) printf("%02x", sol_mix_bytes[b]);
                            printf("\n");
                            printf("      d_results   mix: ");
                            for (int b = 0; b < 32; b++) printf("%02x", res_mix_bytes[b]);
                            printf("\n");
                        }

                        bool sol_vs_cpu = (memcmp(sol_mix_bytes, cpu.mix_hash.bytes, 32) == 0);
                        printf("      d_solutions vs CPU mix:      %s\n",
                              sol_vs_cpu ? "\033[32mMATCH\033[0m"
                                          : "\033[31mMISMATCH\033[0m");

                        if (!sol_vs_cpu) {
                            printf("      d_solutions mix: ");
                            for (int b = 0; b < 32; b++) printf("%02x", sol_mix_bytes[b]);
                            printf("\n");
                            printf("      CPU         mix: ");
                            for (int b = 0; b < 32; b++) printf("%02x", cpu.mix_hash.bytes[b]);
                            printf("\n");
                        }
                    }
                }
            }

            // Match the startup tuner fixture and screen every split ProgPoW
            // block size before it is eligible for a throughput sweep.
            if (tv.block_number == KAWPOW_VALIDATION_BLOCK && seed_fn &&
                progpow_fn && final_fn) {
                static constexpr uint32_t split_tpb_candidates[] = {
                    32u, 64u, 96u, 128u, 160u, 192u, 224u, 256u
                };
                KP_CHECK(oroMemcpy(d_target, max_target, sizeof(max_target),
                                   oroMemcpyHostToDevice));
                for (uint32_t validation_batch : KAWPOW_VALIDATION_BATCHES) {
                    std::vector<uint32_t> all_hashes(validation_batch);
                    for (uint32_t i = 0; i < validation_batch; ++i)
                        all_hashes[i] = i;

                    for (uint32_t pp_tpb : split_tpb_candidates) {
                        const int pp_grid =
                            kawpow_2way_grid_for_batch(validation_batch, pp_tpb);
                        KP_CHECK(oroMemset((oroDeviceptr)d_solutions, 0, 8));
                        KP_CHECK(oroMemset((oroDeviceptr)d_results, 0,
                            (size_t)validation_batch * result_per_hash_u32 * sizeof(uint32_t)));

                        kawpow_launch_split(seed_fn, progpow_fn, final_fn,
                            d_header, d_dag, nonce_start, validation_batch,
                            d_target, d_solutions, nullptr, d_results, d_l1_cache,
                            d_intermediate, pp_grid, (int)pp_tpb,
                            SEED_FINAL_TPB, SEED_FINAL_TPB, nullptr);

                        if (oroDeviceSynchronize() != oroSuccess) {
                            fprintf(stderr,
                                "[KawPow split shape] launch failed: batch=%u pp_tpb=%u\n",
                                validation_batch, pp_tpb);
                            total_fail++;
                            continue;
                        }

                        char label[48];
                        std::snprintf(label, sizeof(label), "Split2Way-tpb%u-b%u",
                                      pp_tpb, validation_batch);
                        validate_batch(label, t + 1, *ctx, header, nonce_start,
                            tv.block_number, validation_batch, all_hashes,
                            total_pass, total_fail);
                    }
                }
            }

            // ==== LEGACY SPLIT 4-WAY correctness test ====
            // This path intentionally uses the 16-word seed+digest layout,
            // separate from the optimized 8-word Split2Way scratch contract.
            if (legacy_seed_fn && progpow4_fn && legacy_final_fn) {
                uint32_t batch_size = BATCH_SIZE_SPLIT_4WAY;
                const uint32_t seed_final_grid =
                    (batch_size + SEED_FINAL_TPB - 1) / SEED_FINAL_TPB;
                const uint32_t progpow_grid =
                    (batch_size + HASHES_PER_BLOCK_4WAY - 1) / HASHES_PER_BLOCK_4WAY;

                KP_CHECK(oroMemcpy(d_header, header.word32s, 32, oroMemcpyHostToDevice));
                KP_CHECK(oroMemset((oroDeviceptr)d_solutions, 0, 8));
                KP_CHECK(oroMemset((oroDeviceptr)d_results, 0,
                                   (size_t)batch_size * result_per_hash_u32 * sizeof(uint32_t)));
                KP_CHECK(oroMemset((oroDeviceptr)d_intermediate, 0,
                                   (size_t)batch_size * inter_per_hash_u32 * sizeof(uint32_t)));

                {
                    void* args[] = { &d_header, &nonce_start, &batch_size, &d_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(legacy_seed_fn,
                        seed_final_grid, 1, 1, SEED_FINAL_TPB, 1, 1,
                        0, nullptr, args, nullptr));
                    KP_CHECK(oroDeviceSynchronize());
                }

                {
                    size_t smem = kawpow_shared_mem_split(PROGPOW_TPB);
                    void* args[] = { &d_dag, &batch_size, &d_l1_cache, &d_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(progpow4_fn,
                        progpow_grid, 1, 1, PROGPOW_TPB, 1, 1,
                        smem, nullptr, args, nullptr));
                    KP_CHECK(oroDeviceSynchronize());
                }

                {
                    // Reject every hash to avoid filling the test's bounded
                    // solution buffer; final hashes are still written to d_results.
                    uint64_t reject_target[4] = {0, 0, 0, 0};
                    KP_CHECK(oroMemcpy(d_target, reject_target, sizeof(reject_target),
                                       oroMemcpyHostToDevice));
                    uint32_t* d_solution_flag = nullptr;
                    void* args[] = { &nonce_start, &batch_size, &d_target, &d_solutions,
                                     &d_solution_flag, &d_results, &d_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(legacy_final_fn,
                        seed_final_grid, 1, 1, SEED_FINAL_TPB, 1, 1,
                        0, nullptr, args, nullptr));
                    KP_CHECK(oroDeviceSynchronize());
                }

                validate_batch("Split4Way", t + 1, *ctx, header, nonce_start,
                               tv.block_number, batch_size, samples_split4,
                               total_pass, total_fail);
                KP_CHECK(oroMemcpy(d_target, max_target, sizeof(max_target),
                                   oroMemcpyHostToDevice));
            } else {
                printf("[Split4Way %d] SKIPPED (kernel extraction failed)\n", t + 1);
                total_fail++;
            }

            // One representative, study-only throughput comparison per epoch.
            // Both paths process the same nonce count through seed, ProgPoW,
            // and final kernels. A zero target rejects all candidates so the
            // solution atomics do not become the measured workload.
            if (run_study_bench && (tv.epoch == 0 || tv.epoch == 618) &&
                tv.block_number == test_vecs[vi].block_number &&
                seed_fn && progpow_fn && final_fn &&
                legacy_seed_fn && progpow4_fn && legacy_final_fn) {
                constexpr uint32_t BENCH_HASHES = 1u << 22; // 4,194,304
                constexpr int BENCH_TRIALS = 5;
                constexpr int BENCH_WARMUPS = 1;
                constexpr uint32_t BENCH_SEED_GRID =
                    (BENCH_HASHES + SEED_FINAL_TPB - 1) / SEED_FINAL_TPB;
                constexpr uint32_t BENCH_2WAY_GRID =
                    (BENCH_HASHES + HASHES_PER_BLOCK_2WAY - 1) / HASHES_PER_BLOCK_2WAY;
                constexpr uint32_t BENCH_4WAY_GRID =
                    (BENCH_HASHES + HASHES_PER_BLOCK_4WAY - 1) / HASHES_PER_BLOCK_4WAY;
                constexpr uint32_t BENCH_MONO_GRID =
                    (BENCH_HASHES + HASHES_PER_BLOCK_MONO - 1) / HASHES_PER_BLOCK_MONO;
                uint32_t bench_batch_size = BENCH_HASHES;
                uint64_t bench_nonce_start = nonce_start;

                AlignedDevAlloc bench_intermediate_alloc{};
                KP_CHECK(oroMallocAligned(bench_intermediate_alloc,
                    (size_t)BENCH_HASHES * 16 * sizeof(uint32_t), 64));
                uint32_t* bench_intermediate =
                    reinterpret_cast<uint32_t*>(bench_intermediate_alloc.aligned);

                KP_CHECK(oroMemcpy(d_header, header.word32s, 32, oroMemcpyHostToDevice));
                uint64_t reject_target[4] = {0, 0, 0, 0};
                KP_CHECK(oroMemcpy(d_target, reject_target, sizeof(reject_target),
                                   oroMemcpyHostToDevice));

                auto run_2way_batch = [&]() {
                    void* seed_args[] = { &d_header, &bench_nonce_start,
                                          &bench_batch_size,
                                          &bench_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(seed_fn,
                        BENCH_SEED_GRID, 1, 1, SEED_FINAL_TPB, 1, 1,
                        0, nullptr, seed_args, nullptr));

                    size_t smem = kawpow_shared_mem_split(PROGPOW_TPB);
                    void* pp_args[] = { &d_dag, &bench_batch_size,
                                        &d_dag, &bench_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(progpow_fn,
                        BENCH_2WAY_GRID, 1, 1, PROGPOW_TPB, 1, 1,
                        smem, nullptr, pp_args, nullptr));

                    uint32_t* no_solution_flag = nullptr;
                    uint32_t* no_result_hashes = nullptr;
                    void* final_args[] = { &d_header, &bench_nonce_start,
                        &bench_batch_size, &d_target, &d_solutions,
                        &no_solution_flag, &no_result_hashes, &bench_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(final_fn,
                        BENCH_SEED_GRID, 1, 1, SEED_FINAL_TPB, 1, 1,
                        0, nullptr, final_args, nullptr));
                    KP_CHECK(oroDeviceSynchronize());
                    return 0;
                };

                auto run_4way_batch = [&]() {
                    void* seed_args[] = { &d_header, &bench_nonce_start,
                                          &bench_batch_size,
                                          &bench_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(legacy_seed_fn,
                        BENCH_SEED_GRID, 1, 1, SEED_FINAL_TPB, 1, 1,
                        0, nullptr, seed_args, nullptr));

                    size_t smem = kawpow_shared_mem_split(PROGPOW_TPB);
                    void* pp_args[] = { &d_dag, &bench_batch_size,
                                        &d_l1_cache, &bench_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(progpow4_fn,
                        BENCH_4WAY_GRID, 1, 1, PROGPOW_TPB, 1, 1,
                        smem, nullptr, pp_args, nullptr));

                    uint32_t* no_solution_flag = nullptr;
                    uint32_t* no_result_hashes = nullptr;
                    void* final_args[] = { &bench_nonce_start,
                        &bench_batch_size, &d_target, &d_solutions,
                        &no_solution_flag, &no_result_hashes, &bench_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(legacy_final_fn,
                        BENCH_SEED_GRID, 1, 1, SEED_FINAL_TPB, 1, 1,
                        0, nullptr, final_args, nullptr));
                    KP_CHECK(oroDeviceSynchronize());
                    return 0;
                };

                // Monolithic seed + ProgPoW + final path, kept as a study
                // comparator for the fused single-launch kernel structure.
                auto run_mono_batch = [&]() {
                    uint32_t* no_solution_flag = nullptr;
                    uint32_t* no_result_hashes = nullptr;
                    void* args[] = { &d_header, &d_dag, &bench_nonce_start,
                        &bench_batch_size, &d_target, &d_solutions,
                        &no_solution_flag, &block_num, &no_result_hashes, &d_l1_cache };
                    size_t smem = kawpow_shared_mem_mono(MONO_TPB);
                    KP_CHECK(oroModuleLaunchKernel(mono_func,
                        BENCH_MONO_GRID, 1, 1, MONO_TPB, 1, 1,
                        smem, nullptr, args, nullptr));
                    KP_CHECK(oroDeviceSynchronize());
                    return 0;
                };

                auto timed_rate = [&](auto&& run_batch) {
                    auto begin = std::chrono::steady_clock::now();
                    if (run_batch() != 0) return 0.0;
                    double elapsed = std::chrono::duration<double>(
                        std::chrono::steady_clock::now() - begin).count();
                    return (double)BENCH_HASHES / (elapsed * 1e6);
                };

                // Kernel-only stage timing helps distinguish ProgPoW cost
                // from seed/final launches. Preparation kernels run before
                // the start event for the ProgPoW and final measurements.
                oroEvent_t stage_start = nullptr;
                oroEvent_t stage_stop = nullptr;
                KP_CHECK(oroEventCreate(&stage_start));
                KP_CHECK(oroEventCreate(&stage_stop));

                auto launch_2way_seed = [&]() {
                    void* args[] = { &d_header, &bench_nonce_start,
                                     &bench_batch_size, &bench_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(seed_fn,
                        BENCH_SEED_GRID, 1, 1, SEED_FINAL_TPB, 1, 1,
                        0, nullptr, args, nullptr));
                    return 0;
                };
                auto launch_2way_progpow = [&]() {
                    size_t smem = kawpow_shared_mem_split(PROGPOW_TPB);
                    void* args[] = { &d_dag, &bench_batch_size,
                                     &d_dag, &bench_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(progpow_fn,
                        BENCH_2WAY_GRID, 1, 1, PROGPOW_TPB, 1, 1,
                        smem, nullptr, args, nullptr));
                    return 0;
                };
                auto launch_2way_final = [&]() {
                    uint32_t* no_solution_flag = nullptr;
                    uint32_t* no_result_hashes = nullptr;
                    void* args[] = { &d_header, &bench_nonce_start,
                        &bench_batch_size, &d_target, &d_solutions,
                        &no_solution_flag, &no_result_hashes, &bench_intermediate };
                    KP_CHECK(oroModuleLaunchKernel(final_fn,
                        BENCH_SEED_GRID, 1, 1, SEED_FINAL_TPB, 1, 1,
                        0, nullptr, args, nullptr));
                    return 0;
                };

                auto time_stage_ms = [&](auto&& prepare, auto&& launch) -> float {
                    if (prepare() != 0) return -1.0f;
                    KP_CHECK(oroDeviceSynchronize());
                    KP_CHECK(oroEventRecord(stage_start, nullptr));
                    if (launch() != 0) return -1.0f;
                    KP_CHECK(oroEventRecord(stage_stop, nullptr));
                    KP_CHECK(oroEventSynchronize(stage_stop));
                    float elapsed_ms = 0.0f;
                    KP_CHECK(oroEventElapsedTime(&elapsed_ms, stage_start, stage_stop));
                    return elapsed_ms;
                };

                float seed_ms[BENCH_TRIALS] = {};
                float progpow_ms[BENCH_TRIALS] = {};
                float final_ms[BENCH_TRIALS] = {};
                auto no_prepare = []() { return 0; };
                auto prepare_for_progpow = [&]() { return launch_2way_seed(); };
                auto prepare_for_final = [&]() {
                    if (launch_2way_seed() != 0) return -1;
                    return launch_2way_progpow();
                };

                bool study_bench_failed = false;
                printf("\n[KawPow Study] Full-pipeline comparison: %u hashes/batch; 1 warmup + %d timed trials\n",
                       BENCH_HASHES, BENCH_TRIALS);
                for (int warm = 0; warm < BENCH_WARMUPS; ++warm) {
                    if (run_2way_batch() != 0 || run_4way_batch() != 0 ||
                        run_mono_batch() != 0) {
                        study_bench_failed = true;
                        break;
                    }
                }
                for (int stage_trial = 0;
                     stage_trial < BENCH_TRIALS && !study_bench_failed;
                     ++stage_trial) {
                    bench_nonce_start = nonce_start +
                        (uint64_t)(stage_trial + BENCH_TRIALS + 1) * BENCH_HASHES;
                    seed_ms[stage_trial] = time_stage_ms(no_prepare, launch_2way_seed);
                    progpow_ms[stage_trial] = time_stage_ms(
                        prepare_for_progpow, launch_2way_progpow);
                    final_ms[stage_trial] = time_stage_ms(
                        prepare_for_final, launch_2way_final);
                    if (seed_ms[stage_trial] < 0.0f ||
                        progpow_ms[stage_trial] < 0.0f ||
                        final_ms[stage_trial] < 0.0f) {
                        study_bench_failed = true;
                    }
                }
                if (!study_bench_failed) {
                    std::sort(seed_ms, seed_ms + BENCH_TRIALS);
                    std::sort(progpow_ms, progpow_ms + BENCH_TRIALS);
                    std::sort(final_ms, final_ms + BENCH_TRIALS);
                    printf("[KawPow Study] Split2Way stage medians for %u hashes (GPU event time): seed %.3f ms, ProgPoW %.3f ms, final %.3f ms\n",
                           BENCH_HASHES, seed_ms[BENCH_TRIALS / 2],
                           progpow_ms[BENCH_TRIALS / 2],
                           final_ms[BENCH_TRIALS / 2]);
                    fflush(stdout);
                }
                double rates_2way[BENCH_TRIALS] = {};
                double rates_4way[BENCH_TRIALS] = {};
                double rates_mono[BENCH_TRIALS] = {};
                for (int trial = 0; trial < BENCH_TRIALS && !study_bench_failed; ++trial) {
                    // Change the nonce window each paired trial so the
                    // comparison does not keep replaying identical DAG reads.
                    bench_nonce_start = nonce_start +
                        (uint64_t)(trial + 1) * BENCH_HASHES;
                    switch (trial % 3) {
                    case 0:
                        rates_2way[trial] = timed_rate(run_2way_batch);
                        rates_4way[trial] = timed_rate(run_4way_batch);
                        rates_mono[trial] = timed_rate(run_mono_batch);
                        break;
                    case 1:
                        rates_4way[trial] = timed_rate(run_4way_batch);
                        rates_mono[trial] = timed_rate(run_mono_batch);
                        rates_2way[trial] = timed_rate(run_2way_batch);
                        break;
                    default:
                        rates_mono[trial] = timed_rate(run_mono_batch);
                        rates_2way[trial] = timed_rate(run_2way_batch);
                        rates_4way[trial] = timed_rate(run_4way_batch);
                        break;
                    }
                    if (rates_2way[trial] <= 0.0 || rates_4way[trial] <= 0.0 ||
                        rates_mono[trial] <= 0.0) {
                        study_bench_failed = true;
                        break;
                    }
                    printf("  trial %d: Split2Way %.2f MH/s | legacy Split4Way %.2f MH/s | fused Mono %.2f MH/s\n",
                           trial + 1, rates_2way[trial], rates_4way[trial],
                           rates_mono[trial]);
                    fflush(stdout);
                }
                if (study_bench_failed) {
                    printf("[KawPow Study] GPU launch failed; comparison is invalid\n\n");
                    total_fail++;
                } else {
                    std::sort(rates_2way, rates_2way + BENCH_TRIALS);
                    std::sort(rates_4way, rates_4way + BENCH_TRIALS);
                    std::sort(rates_mono, rates_mono + BENCH_TRIALS);
                    printf("  median: Split2Way %.2f MH/s | legacy Split4Way %.2f MH/s | fused Mono %.2f MH/s | 4-way delta %+.2f%% | Mono delta %+.2f%%\n\n",
                           rates_2way[BENCH_TRIALS / 2], rates_4way[BENCH_TRIALS / 2],
                           rates_mono[BENCH_TRIALS / 2],
                           100.0 * (rates_4way[BENCH_TRIALS / 2] /
                                    rates_2way[BENCH_TRIALS / 2] - 1.0),
                           100.0 * (rates_mono[BENCH_TRIALS / 2] /
                                    rates_2way[BENCH_TRIALS / 2] - 1.0));
                }

                // Explicit schedule/layout study. The variants are compiled
                // only under the opt-in study environment variable and are
                // guarded by TNN_KAWPOW_STUDY_EXT in the RTC source.
                if (!study_bench_failed && is_amd) {
                    struct StudyModule {
                        oroModule_t module = nullptr;
                        oroFunction_t entry = nullptr;
                        oroFunction_t pairs = nullptr;
                        oroFunction_t serial16 = nullptr;
                        oroFunction_t compact_seed = nullptr;
                        oroFunction_t fused_2way = nullptr;
                        oroFunction_t fused_serial_grouped = nullptr;
                    };
                    auto compile_study_module = [&](int unroll, const char* tag,
                                                    StudyModule& out,
                                                    bool direct_body = false) -> bool {
                        std::vector<std::string> opts = {
                            "-DTNN_KAWPOW_STUDY_EXT=1",
                            std::string("-DTNN_KAWPOW_STUDY_UNROLL=") + std::to_string(unroll)
                        };
                        if (direct_body)
                            opts.push_back("-DTNN_KAWPOW_STUDY_DIRECT_BODY=1");
                        try {
                            if (compile_kawpow_kernel(tv.block_number,
                                    *currentKawpowPadding, is_amd, props,
                                    out.entry, &out.module, dag_div, barrett_m,
                                    barrett_s,
                                    reinterpret_cast<const uint32_t*>(ctx->light_cache),
                                    opts, tag) != 0 || !out.module) {
                                printf("[KawPow Study] compile failed: %s\n", tag);
                                return false;
                            }
                        } catch (const std::exception& e) {
                            printf("[KawPow Study] compile failed: %s: %s\n", tag, e.what());
                            return false;
                        }
                        return oroModuleGetFunction(&out.pairs, out.module,
                                   "kawpow_progpow_kernel_study_2way_pairs") == oroSuccess &&
                               oroModuleGetFunction(&out.serial16, out.module,
                                   "kawpow_progpow_kernel_study_serial16") == oroSuccess &&
                               oroModuleGetFunction(&out.compact_seed, out.module,
                                   "kawpow_seed_kernel_study_compact_zw") == oroSuccess &&
                        oroModuleGetFunction(&out.fused_2way, out.module,
                                   "kawpow_hash_kernel_fused_2way") == oroSuccess &&
                               oroModuleGetFunction(&out.fused_serial_grouped, out.module,
                                   "kawpow_hash_kernel_study_serial_grouped") == oroSuccess &&
                               out.pairs && out.serial16 && out.compact_seed &&
                               out.fused_2way && out.fused_serial_grouped;
                    };

                    AlignedDevAlloc compact_seed_alloc{};
                    uint32_t* compact_seed_words = nullptr;
                    if (oroMallocAligned(compact_seed_alloc,
                            (size_t)BENCH_HASHES * 2u * sizeof(uint32_t), 64) == oroSuccess)
                        compact_seed_words = reinterpret_cast<uint32_t*>(compact_seed_alloc.aligned);
                    else
                        study_bench_failed = true;

                    auto run_schedule_case = [&](const char* label,
                            const StudyModule& sm, uint32_t pairs_per_group,
                            bool serial16, bool compact_seed) -> bool {
                        const uint32_t small_batch = BATCH_SIZE_SPLIT;
                        uint32_t batch = small_batch;
                        uint64_t case_nonce = nonce_start;
                        uint32_t seed_words = compact_seed ? 2u : 8u;
                        uint32_t* seed_ptr = compact_seed ? compact_seed_words : bench_intermediate;
                        uint32_t* digest_ptr = bench_intermediate;
                        oroFunction_t seed_kernel = compact_seed ? sm.compact_seed : seed_fn;
                        oroFunction_t pp_kernel = serial16 ? sm.serial16 : sm.pairs;
                        uint32_t pp_grid = serial16
                            ? (batch + 255u) / 256u
                            : (batch + pairs_per_group * 32u - 1u) /
                                  (pairs_per_group * 32u);

                        auto launch_seed_case = [&]() {
                            void* args[] = { &d_header, &case_nonce, &batch, &seed_ptr };
                            return oroModuleLaunchKernel(seed_kernel,
                                BENCH_SEED_GRID, 1, 1, SEED_FINAL_TPB, 1, 1,
                                0, nullptr, args, nullptr);
                        };
                        auto launch_pp_case = [&]() {
                            if (serial16) {
                                void* args[] = { &d_dag, &batch, &d_l1_cache,
                                                 &seed_ptr, &seed_words, &digest_ptr };
                                return oroModuleLaunchKernel(pp_kernel,
                                    pp_grid, 1, 1, PROGPOW_TPB, 1, 1,
                                    kawpow_shared_mem_split(PROGPOW_TPB),
                                    nullptr, args, nullptr);
                            }
                            void* args[] = { &d_dag, &batch, &d_l1_cache,
                                &seed_ptr, &seed_words, &digest_ptr,
                                &pairs_per_group };
                            return oroModuleLaunchKernel(pp_kernel,
                                pp_grid, 1, 1, PROGPOW_TPB, 1, 1,
                                kawpow_shared_mem_split(PROGPOW_TPB),
                                nullptr, args, nullptr);
                        };
                        auto launch_final_case = [&](uint32_t* results) {
                            uint32_t* no_solution_flag = nullptr;
                            void* args[] = { &d_header, &case_nonce, &batch,
                                &d_target, &d_solutions, &no_solution_flag,
                                &results, &digest_ptr };
                            const uint32_t grid = (batch + SEED_FINAL_TPB - 1u) /
                                                  SEED_FINAL_TPB;
                            return oroModuleLaunchKernel(final_fn,
                                grid, 1, 1, SEED_FINAL_TPB, 1, 1,
                                0, nullptr, args, nullptr);
                        };

                        if (launch_seed_case() != oroSuccess ||
                            launch_pp_case() != oroSuccess ||
                            launch_final_case(d_results) != oroSuccess ||
                            oroDeviceSynchronize() != oroSuccess) {
                            printf("[KawPow Study] launch failed: %s\n", label);
                            return false;
                        }
                        const auto candidate_samples = build_samples(small_batch,
                            serial16 ? 256u : 32u * pairs_per_group);
                        const int failures_before = total_fail;
                        validate_batch(label, 0, *ctx, header, case_nonce,
                            tv.block_number, small_batch, candidate_samples,
                            total_pass, total_fail);
                        if (total_fail != failures_before) {
                            printf("[KawPow Study] rejecting incorrect candidate: %s\n", label);
                            return false;
                        }

                        batch = BENCH_HASHES;
                        bench_batch_size = BENCH_HASHES;
                        pp_grid = serial16
                            ? (batch + 255u) / 256u
                            : (batch + pairs_per_group * 32u - 1u) /
                                  (pairs_per_group * 32u);

                        float candidate_pp_ms[BENCH_TRIALS] = {};
                        float control_pp_ms[BENCH_TRIALS] = {};
                        double candidate_rate[BENCH_TRIALS] = {};
                        double control_rate[BENCH_TRIALS] = {};
                        double rate_delta_pct[BENCH_TRIALS] = {};
                        auto prepare_candidate = [&]() {
                            return launch_seed_case() == oroSuccess ? 0 : -1;
                        };
                        auto launch_candidate_pp = [&]() {
                            return launch_pp_case() == oroSuccess ? 0 : -1;
                        };
                        auto run_candidate_batch = [&]() {
                            if (launch_seed_case() != oroSuccess ||
                                launch_pp_case() != oroSuccess ||
                                launch_final_case(nullptr) != oroSuccess ||
                                oroDeviceSynchronize() != oroSuccess)
                                return -1;
                            return 0;
                        };

                        for (int i = 0; i < BENCH_TRIALS; ++i) {
                            case_nonce = nonce_start +
                                (uint64_t)(i + BENCH_TRIALS + 8) * BENCH_HASHES;
                            bench_nonce_start = case_nonce;
                            if ((i & 1) == 0) {
                                candidate_pp_ms[i] = time_stage_ms(
                                    prepare_candidate, launch_candidate_pp);
                                control_pp_ms[i] = time_stage_ms(
                                    prepare_for_progpow, launch_2way_progpow);
                            } else {
                                control_pp_ms[i] = time_stage_ms(
                                    prepare_for_progpow, launch_2way_progpow);
                                candidate_pp_ms[i] = time_stage_ms(
                                    prepare_candidate, launch_candidate_pp);
                            }
                            if (candidate_pp_ms[i] < 0.0f || control_pp_ms[i] < 0.0f) {
                                printf("[KawPow Study] paired stage timing failed: %s\n", label);
                                return false;
                            }

                            if ((i & 1) == 0) {
                                candidate_rate[i] = timed_rate(run_candidate_batch);
                                control_rate[i] = timed_rate(run_2way_batch);
                            } else {
                                control_rate[i] = timed_rate(run_2way_batch);
                                candidate_rate[i] = timed_rate(run_candidate_batch);
                            }
                            if (candidate_rate[i] <= 0.0 || control_rate[i] <= 0.0) {
                                printf("[KawPow Study] paired pipeline timing failed: %s\n", label);
                                return false;
                            }
                            rate_delta_pct[i] = 100.0 *
                                (candidate_rate[i] / control_rate[i] - 1.0);
                        }
                        std::sort(candidate_pp_ms, candidate_pp_ms + BENCH_TRIALS);
                        std::sort(control_pp_ms, control_pp_ms + BENCH_TRIALS);
                        std::sort(candidate_rate, candidate_rate + BENCH_TRIALS);
                        std::sort(control_rate, control_rate + BENCH_TRIALS);
                        std::sort(rate_delta_pct, rate_delta_pct + BENCH_TRIALS);
                        printf("[KawPow Study] %-20s PP %.3f vs %.3f ms | pipeline %.2f vs %.2f MH/s | paired delta %+.2f%% (median of %d)\n",
                            label, candidate_pp_ms[BENCH_TRIALS / 2],
                            control_pp_ms[BENCH_TRIALS / 2],
                            candidate_rate[BENCH_TRIALS / 2],
                            control_rate[BENCH_TRIALS / 2],
                            rate_delta_pct[BENCH_TRIALS / 2], BENCH_TRIALS);
                        fflush(stdout);
                        return true;
                    };

                    StudyModule unroll1{};
                    const bool have_unroll1 = !study_bench_failed &&
                        compile_study_module(1, "unroll1", unroll1);
                    if (!have_unroll1) study_bench_failed = true;
                    if (have_unroll1) {
                        // Test the missing fusion × one-live-mix × unroll
                        // interaction before changing the serial group shape.
                        auto launch_fused1 = [&](oroFunction_t fn,
                                uint32_t batch, uint64_t case_nonce,
                                uint32_t* result_hashes) {
                            uint32_t* no_solution_flag = nullptr;
                            const uint32_t grid = (batch + HASHES_PER_BLOCK_MONO - 1u) /
                                                  HASHES_PER_BLOCK_MONO;
                            void* args[] = { &d_header, &d_dag, &case_nonce,
                                &batch, &d_target, &d_solutions,
                                &no_solution_flag, &block_num, &result_hashes,
                                &d_l1_cache };
                            return oroModuleLaunchKernel(fn,
                                grid, 1, 1, MONO_TPB, 1, 1,
                                kawpow_shared_mem_mono(MONO_TPB),
                                nullptr, args, nullptr);
                        };

                        auto run_fused1_variant = [&](oroFunction_t fn) {
                            if (launch_fused1(fn, BENCH_HASHES,
                                    bench_nonce_start, nullptr) != oroSuccess ||
                                oroDeviceSynchronize() != oroSuccess)
                                return -1;
                            return 0;
                        };

                        for (int warm = 0; warm < BENCH_WARMUPS; ++warm) {
                            if (run_fused1_variant(mono_func) != 0 ||
                                run_2way_batch() != 0) {
                                study_bench_failed = true;
                                break;
                            }
                        }
                        const int fused_unroll_factors[] = {1, 2, 4, 8, 16, 64};
                        for (int factor : fused_unroll_factors) {
                            if (study_bench_failed) break;
                            char tag[32], label[48];
                            std::snprintf(tag, sizeof(tag), "fused1-unroll%d", factor);
                            std::snprintf(label, sizeof(label), "fused1-unroll-%d", factor);

                            StudyModule sm{};
                            if (factor == 1) sm = unroll1;
                            else if (!compile_study_module(factor, tag, sm)) {
                                printf("[KawPow Study] skipping %s (RTC compile failed)\n", label);
                                continue;
                            }

                            const uint32_t check_batch = BATCH_SIZE_MONO;
                            const uint64_t check_nonce = nonce_start;
                            if (launch_fused1(sm.entry, check_batch,
                                              check_nonce, d_results) != oroSuccess ||
                                oroDeviceSynchronize() != oroSuccess) {
                                printf("[KawPow Study] skipping %s (correctness launch failed)\n", label);
                                continue;
                            }
                            const auto samples = build_samples(check_batch,
                                                              HASHES_PER_BLOCK_MONO);
                            const int failures_before = total_fail;
                            validate_batch(label, 0, *ctx, header, check_nonce,
                                tv.block_number, check_batch, samples,
                                total_pass, total_fail);
                            if (total_fail != failures_before) {
                                printf("[KawPow Study] skipping %s (CPU/GPU mismatch)\n", label);
                                continue;
                            }

                            double candidate[BENCH_TRIALS] = {};
                            double unroll1_control[BENCH_TRIALS] = {};
                            double split_control[BENCH_TRIALS] = {};
                            double fused_delta[BENCH_TRIALS] = {};
                            double split_delta[BENCH_TRIALS] = {};
                            for (int trial = 0; trial < BENCH_TRIALS; ++trial) {
                                bench_nonce_start = nonce_start +
                                    (uint64_t)(trial + 3 * BENCH_TRIALS + 8) * BENCH_HASHES;
                                if ((trial & 1) == 0) {
                                    candidate[trial] = timed_rate([&]() {
                                        return run_fused1_variant(sm.entry);
                                    });
                                    unroll1_control[trial] = timed_rate([&]() {
                                        return run_fused1_variant(mono_func);
                                    });
                                    split_control[trial] = timed_rate(run_2way_batch);
                                } else {
                                    split_control[trial] = timed_rate(run_2way_batch);
                                    unroll1_control[trial] = timed_rate([&]() {
                                        return run_fused1_variant(mono_func);
                                    });
                                    candidate[trial] = timed_rate([&]() {
                                        return run_fused1_variant(sm.entry);
                                    });
                                }
                                if (candidate[trial] <= 0.0 ||
                                    unroll1_control[trial] <= 0.0 ||
                                    split_control[trial] <= 0.0) {
                                    study_bench_failed = true;
                                    break;
                                }
                                fused_delta[trial] = 100.0 *
                                    (candidate[trial] / unroll1_control[trial] - 1.0);
                                split_delta[trial] = 100.0 *
                                    (candidate[trial] / split_control[trial] - 1.0);
                            }
                            if (study_bench_failed) break;
                            std::sort(candidate, candidate + BENCH_TRIALS);
                            std::sort(unroll1_control, unroll1_control + BENCH_TRIALS);
                            std::sort(split_control, split_control + BENCH_TRIALS);
                            std::sort(fused_delta, fused_delta + BENCH_TRIALS);
                            std::sort(split_delta, split_delta + BENCH_TRIALS);
                            printf("[KawPow Study] %-20s %.2f MH/s | fused1-u1 %+.2f%% | Split2Way %+.2f%% (median of %d)\n",
                                label, candidate[BENCH_TRIALS / 2],
                                fused_delta[BENCH_TRIALS / 2],
                                split_delta[BENCH_TRIALS / 2], BENCH_TRIALS);
                            fflush(stdout);
                        }

                        // Faithful work grouping control: fuse phases and
                        // serially process 16 hashes per 16-lane group.
                        StudyModule serial_grouped{};
                        if (!study_bench_failed &&
                            compile_study_module(64, "serial-grouped-u64",
                                                serial_grouped)) {
                            auto launch_serial_grouped = [&](uint32_t batch,
                                    uint64_t case_nonce, uint32_t* result_hashes) {
                                uint32_t* no_solution_flag = nullptr;
                                const uint32_t grid = (batch + 255u) / 256u;
                                const size_t smem =
                                    (4096u + 256u * 8u) * sizeof(uint32_t);
                                void* args[] = { &d_header, &d_dag, &case_nonce,
                                    &batch, &d_target, &d_solutions,
                                    &no_solution_flag, &block_num, &result_hashes,
                                    &d_l1_cache };
                                return oroModuleLaunchKernel(
                                    serial_grouped.fused_serial_grouped,
                                    grid, 1, 1, PROGPOW_TPB, 1, 1,
                                    smem, nullptr, args, nullptr);
                            };

                            const uint32_t check_batch = BATCH_SIZE_SPLIT;
                            if (launch_serial_grouped(check_batch, nonce_start,
                                                       d_results) != oroSuccess ||
                                oroDeviceSynchronize() != oroSuccess) {
                                printf("[KawPow Study] serial-grouped correctness launch failed\n");
                                study_bench_failed = true;
                            } else {
                                const auto samples = build_samples(check_batch, 256u);
                                const int failures_before = total_fail;
                                validate_batch("serial-grouped-fused", 0, *ctx,
                                    header, nonce_start, tv.block_number,
                                    check_batch, samples, total_pass, total_fail);
                                if (total_fail != failures_before) {
                                    printf("[KawPow Study] serial-grouped candidate failed oracle\n");
                                    study_bench_failed = true;
                                }
                            }

                            auto run_grouped = [&]() {
                                if (launch_serial_grouped(BENCH_HASHES,
                                        bench_nonce_start, nullptr) != oroSuccess ||
                                    oroDeviceSynchronize() != oroSuccess)
                                    return -1;
                                return 0;
                            };
                            if (!study_bench_failed) {
                                for (int warm = 0; warm < BENCH_WARMUPS; ++warm) {
                                    if (run_grouped() != 0 || run_2way_batch() != 0 ||
                                        run_mono_batch() != 0) {
                                        study_bench_failed = true;
                                        break;
                                    }
                                }
                            }
                            double grouped_rate[BENCH_TRIALS] = {};
                            double grouped_split_delta[BENCH_TRIALS] = {};
                            double grouped_mono_delta[BENCH_TRIALS] = {};
                            for (int trial = 0; trial < BENCH_TRIALS &&
                                 !study_bench_failed; ++trial) {
                                bench_nonce_start = nonce_start +
                                    (uint64_t)(trial + 4 * BENCH_TRIALS + 8) * BENCH_HASHES;
                                double split_rate = 0.0;
                                double mono_rate = 0.0;
                                if ((trial & 1) == 0) {
                                    grouped_rate[trial] = timed_rate(run_grouped);
                                    split_rate = timed_rate(run_2way_batch);
                                    mono_rate = timed_rate(run_mono_batch);
                                } else {
                                    split_rate = timed_rate(run_2way_batch);
                                    mono_rate = timed_rate(run_mono_batch);
                                    grouped_rate[trial] = timed_rate(run_grouped);
                                }
                                if (grouped_rate[trial] <= 0.0 ||
                                    split_rate <= 0.0 || mono_rate <= 0.0) {
                                    study_bench_failed = true;
                                    break;
                                }
                                grouped_split_delta[trial] = 100.0 *
                                    (grouped_rate[trial] / split_rate - 1.0);
                                grouped_mono_delta[trial] = 100.0 *
                                    (grouped_rate[trial] / mono_rate - 1.0);
                                printf("  serial-grouped trial %d: %.2f | Split2Way %.2f | fused1-u1 %.2f MH/s\n",
                                    trial + 1, grouped_rate[trial], split_rate,
                                    mono_rate);
                            }
                            if (!study_bench_failed) {
                                std::sort(grouped_rate, grouped_rate + BENCH_TRIALS);
                                std::sort(grouped_split_delta,
                                    grouped_split_delta + BENCH_TRIALS);
                                std::sort(grouped_mono_delta,
                                    grouped_mono_delta + BENCH_TRIALS);
                                printf("[KawPow Study] serial-grouped-u64 %.2f MH/s | Split2Way %+.2f%% | fused1-u1 %+.2f%% (median of %d)\n",
                                    grouped_rate[BENCH_TRIALS / 2],
                                    grouped_split_delta[BENCH_TRIALS / 2],
                                    grouped_mono_delta[BENCH_TRIALS / 2], BENCH_TRIALS);
                                fflush(stdout);
                            }
                        } else if (!study_bench_failed) {
                            printf("[KawPow Study] serial-grouped-u64 skipped (RTC compile failed)\n");
                        }

                        // Full fused seed + two-way ProgPoW + final Keccak.
                        // This isolates launch/scratch boundaries while
                        // retaining the current two-hash latency-hiding loop.
                        auto launch_fused_2way = [&](uint32_t batch,
                                                     uint64_t case_nonce,
                                                     uint32_t* result_hashes) {
                            uint32_t* no_solution_flag = nullptr;
                            const uint32_t grid = (batch + 31u) / 32u;
                            // 16 KiB cooperative L1 cache + 32 seed states.
                            const size_t smem = (4096u + 32u * 8u) *
                                                sizeof(uint32_t);
                            void* args[] = { &d_header, &d_dag, &case_nonce,
                                &batch, &d_target, &d_solutions,
                                &no_solution_flag, &block_num, &result_hashes,
                                &d_l1_cache };
                            return oroModuleLaunchKernel(unroll1.fused_2way,
                                grid, 1, 1, PROGPOW_TPB, 1, 1,
                                smem, nullptr, args, nullptr);
                        };

                        constexpr uint32_t FUSED_CHECK_HASHES = BATCH_SIZE_SPLIT;
                        const auto fused_samples = build_samples(
                            FUSED_CHECK_HASHES, HASHES_PER_BLOCK_2WAY);
                        if (launch_fused_2way(FUSED_CHECK_HASHES, nonce_start,
                                               d_results) != oroSuccess ||
                            oroDeviceSynchronize() != oroSuccess) {
                            printf("[KawPow Study] fused 2-way correctness launch failed\n");
                            study_bench_failed = true;
                        } else {
                            const int failures_before = total_fail;
                            validate_batch("fused-2way-study", 0, *ctx, header,
                                nonce_start, tv.block_number, FUSED_CHECK_HASHES,
                                fused_samples, total_pass, total_fail);
                            if (total_fail != failures_before) {
                                printf("[KawPow Study] rejecting incorrect fused 2-way candidate\n");
                                study_bench_failed = true;
                            }
                        }

                        auto run_fused_2way_batch = [&]() {
                            if (launch_fused_2way(BENCH_HASHES,
                                    bench_nonce_start, nullptr) != oroSuccess ||
                                oroDeviceSynchronize() != oroSuccess)
                                return -1;
                            return 0;
                        };
                        if (!study_bench_failed) {
                            for (int warm = 0; warm < BENCH_WARMUPS; ++warm) {
                                if (run_fused_2way_batch() != 0 ||
                                    run_2way_batch() != 0) {
                                    study_bench_failed = true;
                                    break;
                                }
                            }
                        }
                        double fused_rate[BENCH_TRIALS] = {};
                        double split_rate[BENCH_TRIALS] = {};
                        for (int trial = 0; trial < BENCH_TRIALS &&
                             !study_bench_failed; ++trial) {
                            bench_nonce_start = nonce_start +
                                (uint64_t)(trial + 2 * BENCH_TRIALS + 8) * BENCH_HASHES;
                            if ((trial & 1) == 0) {
                                fused_rate[trial] = timed_rate(run_fused_2way_batch);
                                split_rate[trial] = timed_rate(run_2way_batch);
                            } else {
                                split_rate[trial] = timed_rate(run_2way_batch);
                                fused_rate[trial] = timed_rate(run_fused_2way_batch);
                            }
                            if (fused_rate[trial] <= 0.0 || split_rate[trial] <= 0.0)
                                study_bench_failed = true;
                        }
                        if (!study_bench_failed) {
                            double fused_delta[BENCH_TRIALS];
                            for (int i = 0; i < BENCH_TRIALS; ++i)
                                fused_delta[i] = 100.0 *
                                    (fused_rate[i] / split_rate[i] - 1.0);
                            std::sort(fused_rate, fused_rate + BENCH_TRIALS);
                            std::sort(split_rate, split_rate + BENCH_TRIALS);
                            std::sort(fused_delta, fused_delta + BENCH_TRIALS);
                            printf("[KawPow Study] %-20s pipeline %.2f vs %.2f MH/s | paired delta %+.2f%% (median of %d)\n",
                                "fused-2way", fused_rate[BENCH_TRIALS / 2],
                                split_rate[BENCH_TRIALS / 2],
                                fused_delta[BENCH_TRIALS / 2], BENCH_TRIALS);
                            fflush(stdout);
                        }

                        for (uint32_t pairs : {1u, 2u, 4u, 8u}) {
                            if (study_bench_failed) break;
                            char label[48];
                            std::snprintf(label, sizeof(label), "2way-pairs-%u", pairs);
                            if (!run_schedule_case(label, unroll1, pairs, false, false))
                                study_bench_failed = true;
                        }
                        if (!study_bench_failed &&
                            !run_schedule_case("serial16-unroll1", unroll1,
                                               1u, true, false))
                            study_bench_failed = true;
                        if (compact_seed_words &&
                            !run_schedule_case("compact-seed-zw", unroll1,
                                               1u, false, true))
                            study_bench_failed = true;
                    }

                    const int unroll_factors[] = {2, 4, 8, 16, 64};
                    for (int factor : unroll_factors) {
                        if (study_bench_failed) break;
                        char tag[32], label[48];
                        std::snprintf(tag, sizeof(tag), "unroll%d", factor);
                        std::snprintf(label, sizeof(label), "2way-unroll-%d", factor);
                        StudyModule sm{};
                        if (!compile_study_module(factor, tag, sm) ||
                            !run_schedule_case(label, sm, 1u, false, false))
                            study_bench_failed = true;
                    }

                    if (!study_bench_failed) {
                        StudyModule serial_group{};
                        if (!compile_study_module(64, "serial16-pipeline-unroll64", serial_group) ||
                            !run_schedule_case("serial16-pipeline-u64", serial_group,
                                               1u, true, false))
                            study_bench_failed = true;
                    }
                    for (int factor : {1, 64}) {
                        if (study_bench_failed) break;
                        char tag[40], label[48];
                        std::snprintf(tag, sizeof(tag), "serial16-direct-u%d", factor);
                        std::snprintf(label, sizeof(label), "serial16-direct-u%d", factor);
                        StudyModule sm{};
                        if (!compile_study_module(factor, tag, sm, true) ||
                            !run_schedule_case(label, sm, 1u, true, false))
                            study_bench_failed = true;
                    }
                    if (compact_seed_alloc.raw) oroFreeAligned(compact_seed_alloc);
                    if (study_bench_failed) {
                        printf("[KawPow Study] schedule/layout sweep incomplete; discard partial comparison\n");
                        total_fail++;
                    }
                }
                oroFreeAligned(bench_intermediate_alloc);
                KP_CHECK(oroEventDestroy(stage_start));
                KP_CHECK(oroEventDestroy(stage_stop));
            }

            fflush(stdout);
        }

        for (int wi = 0; wi < KAWPOW_FUSED_WIDTH_COUNT; ++wi)
            if (fused_modules[wi]) (void)oroModuleUnload(fused_modules[wi]);
        while (vi < NUM_VECS && test_vecs[vi].epoch == epoch) vi++;
        prev_epoch = epoch;
    }

    // ---- Cleanup ----
    oroFreeAligned(dag_alloc);
    oroFreeAligned(header_alloc);
    oroFreeAligned(target_alloc);
    oroFreeAligned(solutions_alloc);
    oroFreeAligned(results_alloc);
    oroFreeAligned(intermediate_alloc);
    oroCtxDestroy(gpu_ctx);

    printf("\n========================================\n");
    printf("[KawPow] DAG: %d passed", dag_total_pass);
    printf(", Kernel: %d/%d", total_pass, total_pass + total_fail);
    if (total_fail > 0) printf(", \033[31m%d FAILED\033[0m", total_fail);
    else                printf(", \033[32mall passed\033[0m");
    printf("\n========================================\n\n");
    fflush(stdout);

    return (total_fail == 0) ? 0 : 1;
}

// ============================================================================
// GPU Benchmark — uses generic autotune (compile + DAG setup + block size sweep)
// ============================================================================

void kawpow_bench(int block_height)
{
    if (block_height > 0) {
        kawpow_bench_block_override() = block_height;
        int epoch = ethash::get_epoch_number(block_height);
        printf("\n========================================\n");
        printf("[KawPow] GPU Benchmark (block %d, epoch %d)\n", block_height, epoch);
        printf("========================================\n\n");
    } else {
        printf("\n========================================\n");
        printf("[KawPow] GPU Benchmark (autotune)\n");
        printf("========================================\n\n");
    }
    fflush(stdout);

    // Use cached tune if available; --gpu-retune forces a fresh sweep

    auto algo = AlgoRegistry::instance().create("kawpow");
    if (!algo) {
        fprintf(stderr, "[KawPow] Failed to create algorithm instance\n");
        return;
    }

    if (!algo->initialize(0)) {
        fprintf(stderr, "[KawPow] Initialization / autotune failed\n");
        return;
    }

    auto result = algo->get_tuning_result();
    printf("\n========================================\n");
    printf("[KawPow] Autotune complete:\n");
    printf("  %s\n", result.describe().c_str());
    printf("========================================\n\n");
    fflush(stdout);

    algo->cleanup();
}

// ============================================================================
// Dump generated program body for a given block number
// ============================================================================

void kawpow_dump_program(int block_number)
{
    uint64_t period = (uint64_t)block_number / 3;
    int epoch = ethash::get_epoch_number(block_number);

    printf("\n========================================\n");
    printf("[KawPow] Program dump: block %d, period %llu, epoch %d\n",
           block_number, (unsigned long long)period, epoch);
    printf("========================================\n\n");

    // Expanded body (for reading)
    std::string prog = kawpow_proggen::generate_program(block_number);
    // Macro body (what RTC compiles)
    std::string prog_macro = kawpow_proggen::generate_program_macro(block_number);
    // Write expanded body
    {
        char path[128];
        snprintf(path, sizeof(path), "kawpow_program_b%d.hip", block_number);
        FILE* f = fopen(path, "w");
        if (f) {
            fprintf(f, "// ProgPoW program for block %d (period %llu, epoch %d)\n",
                    block_number, (unsigned long long)period, epoch);
            fprintf(f, "// Expanded body (for reading)\n\n");
            fwrite(prog.data(), 1, prog.size(), f);
            fclose(f);
            printf("  Expanded body   → %s\n", path);
        }
    }

    // Write macro definition
    {
        char path[128];
        snprintf(path, sizeof(path), "kawpow_macro_b%d.hip", block_number);
        FILE* f = fopen(path, "w");
        if (f) {
            fprintf(f, "// ProgPoW macro for block %d (period %llu, epoch %d)\n",
                    block_number, (unsigned long long)period, epoch);
            fprintf(f, "// This is the actual #define injected into the RTC kernel\n\n");
            fwrite(prog_macro.data(), 1, prog_macro.size(), f);

            // Also show example 1-way, 2-way, 4-way loop usage with ping-pong
            fprintf(f, "\n// ============================================================\n");
            fprintf(f, "// Example: 1-way main loop (ping-pong BODY_PIPE)\n");
            fprintf(f, "// ============================================================\n");
            fprintf(f, "//\n");
            fprintf(f, "// dag128_u64 _dg0, _dg1;\n");
            fprintf(f, "// PROGPOW_ISSUE_DAG(mix, _dg0, 0u);\n");
            fprintf(f, "// for (uint32_t loop = 0; loop < 62; loop += 2) {\n");
            fprintf(f, "//     PROGPOW_BODY_PIPE(mix, _dg0, _dg1, loop + 1);\n");
            fprintf(f, "//     PROGPOW_BODY_PIPE(mix, _dg1, _dg0, loop + 2);\n");
            fprintf(f, "// }\n");
            fprintf(f, "// PROGPOW_BODY_PIPE(mix, _dg0, _dg1, 63);\n");
            fprintf(f, "// PROGPOW_BODY(mix, _dg1);\n");
            fprintf(f, "\n// ============================================================\n");
            fprintf(f, "// Example: 2-way interleaved loop (ping-pong)\n");
            fprintf(f, "// ============================================================\n");
            fprintf(f, "//\n");
            fprintf(f, "// dag128_u64 _da0, _da1, _db0, _db1;\n");
            fprintf(f, "// PROGPOW_ISSUE_DAG(m0, _da0, 0u);\n");
            fprintf(f, "// PROGPOW_ISSUE_DAG(m1, _db0, 0u);\n");
            fprintf(f, "// for (uint32_t loop = 0; loop < 62; loop += 2) {\n");
            fprintf(f, "//     PROGPOW_BODY_PIPE(m0, _da0, _da1, loop + 1);\n");
            fprintf(f, "//     PROGPOW_BODY_PIPE(m1, _db0, _db1, loop + 1);\n");
            fprintf(f, "//     PROGPOW_BODY_PIPE(m0, _da1, _da0, loop + 2);\n");
            fprintf(f, "//     PROGPOW_BODY_PIPE(m1, _db1, _db0, loop + 2);\n");
            fprintf(f, "// }\n");
            fprintf(f, "// PROGPOW_BODY_PIPE(m0, _da0, _da1, 63);\n");
            fprintf(f, "// PROGPOW_BODY_PIPE(m1, _db0, _db1, 63);\n");
            fprintf(f, "// PROGPOW_BODY(m0, _da1); PROGPOW_BODY(m1, _db1);\n");
            fprintf(f, "\n// ============================================================\n");
            fprintf(f, "// Example: 4-way interleaved loop (ping-pong)\n");
            fprintf(f, "// ============================================================\n");
            fprintf(f, "//\n");
            fprintf(f, "// dag128_u64 _da0,_da1, _db0,_db1, _dc0,_dc1, _dd0,_dd1;\n");
            fprintf(f, "// PROGPOW_ISSUE_DAG(m0, _da0, 0u); ...\n");
            fprintf(f, "// for (uint32_t loop = 0; loop < 62; loop += 2) {\n");
            fprintf(f, "//     PROGPOW_BODY_PIPE(m0, _da0, _da1, loop+1); ...\n");
            fprintf(f, "//     PROGPOW_BODY_PIPE(m0, _da1, _da0, loop+2); ...\n");
            fprintf(f, "// }\n");
            fprintf(f, "// PROGPOW_BODY_PIPE(m0, _da0, _da1, 63); ...\n");
            fprintf(f, "// PROGPOW_BODY(m0, _da1); ...\n");

            fclose(f);
            printf("  Macro def       → %s\n", path);
        }
    }

    // Dump full injected kernel source (with placeholder DAG constants)
    {
        std::string src(hip_kawpow_source::SRC_TNN_HIP_CRYPTO_KAWPOW_KAWPOW_HIP_SOURCE);
        src = kawpow_proggen::inject_coin_padding(src, *currentKawpowPadding);
        src = kawpow_proggen::inject_dag_constants(src, 1, 1, 0); // placeholder
        src = kawpow_proggen::inject_program(src, block_number);

        char path[128];
        snprintf(path, sizeof(path), "kawpow_full_b%d.hip", block_number);
        FILE* f = fopen(path, "w");
        if (f) {
            fwrite(src.data(), 1, src.size(), f);
            fclose(f);
            printf("  Full kernel     → %s  (includes 1-way, 2-way, 4-way kernels)\n", path);
        }
    }

    printf("\n");
    fflush(stdout);
}

// ============================================================================
// Helper: parse 64-char hex target string into 32-byte LE array
// ============================================================================
static void parse_hex_target(const std::string& hex, uint8_t out[32])
{
    memset(out, 0, 32);
    auto nib = [](char c) -> uint8_t {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return 0;
    };
    // hex is big-endian (MSB first), GPU target is LE
    size_t len = std::min(hex.size(), (size_t)64);
    for (size_t i = 0; i + 1 < len; i += 2) {
        uint8_t byte = (nib(hex[i]) << 4) | nib(hex[i + 1]);
        // hex[0..1] = MSB = out[31], hex[62..63] = LSB = out[0]
        out[31 - i / 2] = byte;
    }
}

// ============================================================================
// KawPow solution builder
// ============================================================================
static std::optional<GPUSubmitEntry> kawpow_build_solution(
    const uint8_t* hash, uint64_t nonce, int gpu_id,
    const JobSnapshot& job_snapshot, bool devMine)
{
    // hash = 32 bytes of mix_hash from GPU
    // job_snapshot.work_template = 32 bytes of header_hash

    // Format nonce as 16-char hex integer text (big-endian text form).
    // Stratum server parses nonce with _toBufferLE(), so this is correct.
    char nonce_buf[19];
    snprintf(nonce_buf, sizeof(nonce_buf), "0x%016llx",
             (unsigned long long)nonce);
    std::string nonce_hex(nonce_buf);

    // header_hash from job snapshot
    // Sent as raw hex bytes; server parses with _toBuffer() (no byte swap)
    std::string header_hex = "0x" + hexStr(job_snapshot.work_template.data(), 32);

    // mix_hash from GPU result
    // Sent as raw hex bytes; server parses with _toBuffer() (no byte swap)
    std::string mix_hex = "0x" + hexStr(hash, 32);

    auto& profile = devMine ? devMiningProfile : miningProfile;
    (void)profile;

    // Optional local debug: show nonce in both interpretations
    uint8_t nonce_le[8];
    for (int i = 0; i < 8; i++) {
        nonce_le[i] = (uint8_t)((nonce >> (i * 8)) & 0xFF);
    }

    // Optional local target check if JobSnapshot carries the raw target
    // Assumes raw_target is stored as LE bytes for GPU compare
    bool have_target = !job_snapshot.raw_target.empty();

    TNN_LOG_TRACE("[TRACE] [KP BUILD] GPU %d, Nonce: 0x%016llx\n",
                  gpu_id, (unsigned long long)nonce);
    TNN_LOG_TRACE("[TRACE] [KP BUILD]   job_id: %s\n", job_snapshot.job_id_str.c_str());
    TNN_LOG_TRACE("[TRACE] [KP BUILD]   nonce(be text): %s\n", nonce_hex.c_str());
    TNN_LOG_TRACE("[TRACE] [KP BUILD]   nonce(le bytes): %s\n", hexStr(nonce_le, 8).c_str());
    TNN_LOG_TRACE("[TRACE] [KP BUILD]   header_hash: %s\n", header_hex.c_str());
    TNN_LOG_TRACE("[TRACE] [KP BUILD]   mix_hash:    %s\n", mix_hex.c_str());
    if (have_target) {
        TNN_LOG_TRACE("[TRACE] [KP BUILD]   target(le):   %s\n", hexStr(job_snapshot.raw_target.data(), 32).c_str());
    }

    // KawPow stratum submit: [worker, jobId, nonce, header_hash, mix_hash]
    boost::json::object payload = {
        {"id", submitTracker.nextId(gpu_id)},
        {"method", KawPowStratum::submit.method},
        {"params", boost::json::array{
            devMine ? devWorkerName : workerName,
            job_snapshot.job_id_str,
            nonce_hex,
            header_hex,
            mix_hex
        }}
    };

    TNN_LOG_TRACE("[TRACE] [KP SUBMIT]   worker: %s\n", (devMine ? devWorkerName : workerName).c_str());
    TNN_LOG_TRACE("[TRACE] [KP SUBMIT]   jobId:  %s\n", job_snapshot.job_id_str.c_str());
    TNN_LOG_TRACE("[TRACE] [KP SUBMIT]   nonce:  %s\n", nonce_hex.c_str());
    TNN_LOG_TRACE("[TRACE] [KP SUBMIT]   header: %s\n", header_hex.c_str());
    TNN_LOG_TRACE("[TRACE] [KP SUBMIT]   mix:    %s\n", mix_hex.c_str());

    return GPUSubmitEntry{std::move(payload), devMine, job_snapshot.job_id};
}

// ============================================================================
// Mining entry point
// ============================================================================

void mineKawPow_hip(int tid)
{
    (void)tid;

    std::vector<std::unique_ptr<GPUMiner>> miners;
    int gpuCount;
    (void)oroGetDeviceCount(&gpuCount);

    int64_t localOurHeight = 0;
    int64_t localDevHeight = 0;

    std::atomic<int64_t> current_job_height{0};
    std::atomic<int64_t> current_dev_job_height{0};

    bool miners_started = false;
    bool gpu_init_attempted = false;

    auto initialize_miners_for_block = [&](int block_height) -> bool {
        gpu_init_attempted = true;
        kawpow_bench_block_override() = block_height;
        TNN_LOG_INFO("[KawPow] Initializing GPUs from pool block %d (epoch %d)\n",
                     block_height, ethash::get_epoch_number(block_height));

        std::vector<std::unique_ptr<GPUMiner>> per_gpu(gpuCount);
        std::vector<bool> gpu_ok(gpuCount, false);
        std::vector<std::thread> init_threads;

        for (int d = 0; d < gpuCount; d++) {
            if (!shouldUseDevice(d)) continue;
            init_threads.emplace_back([&, d]() {
                try {
                    auto miner = std::make_unique<GPUMiner>("kawpow", d);
                    if (miner->initialize()) {
                        per_gpu[d] = std::move(miner);
                        gpu_ok[d] = true;
                    } else {
                        setcolor(RED);
                        fprintf(stderr, "Failed to initialize GPU %d for KawPow mining\n", d);
                        setcolor(BRIGHT_WHITE);
                    }
                } catch (const std::exception& e) {
                    setcolor(RED);
                    fprintf(stderr, "GPU %d init error: %s\n", d, e.what());
                    setcolor(BRIGHT_WHITE);
                }
            });
        }
        for (auto& thread : init_threads) thread.join();
        for (int d = 0; d < gpuCount; d++) {
            if (gpu_ok[d]) miners.push_back(std::move(per_gpu[d]));
        }

        if (miners.empty()) {
            setcolor(RED);
            fprintf(stderr, "No GPUs available for KawPow mining\n");
            setcolor(BRIGHT_WHITE);
            return false;
        }

        TNN_LOG_INFO_COLOR(BRIGHT_YELLOW,
                           "[KawPow] All GPUs initialized for the current pool epoch\n");
        return true;
    };

waitForJob:
    GPUSubmitQueue::instance().start(
        &share, &devShare,
        &submitting, &submittingDev,
        &data_ready, &cv,
        [&](int64_t job_id, bool is_dev) -> bool {
            int64_t current = is_dev ? current_dev_job_height.load() : current_job_height.load();
            // Allow 2 jobs of staleness for stratum
            return job_id >= (current - 2) && job_id <= current;
        }
    );

    while (!isConnected) {
        CHECK_CLOSE;
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }

    while (!ABORT_MINER) {
        std::this_thread::yield();

        // Service any pending main-thread GPU work (e.g. DAG rebuild)
        if (miners_started) {
            for (auto& miner : miners) {
                if (miner->needs_main_thread_service()) {
                    miner->service_main_thread();
                }
            }
        }

        try {
            boost::json::value myJob;
            boost::json::value myJobDev;
            TNN_SNAPSHOT_JOBS(myJob, myJobDev);

            if (!myJob.is_object() || !myJob.as_object().contains("header_hash"))
                continue;
            if (ourHeight == 0 && devHeight == 0)
                continue;

            // Update main work
            if (ourHeight == 0 || localOurHeight != ourHeight) {
                current_job_height.store(ourHeight);

                // Parse header hash (32 bytes) as work template
                std::string hdr_hex = std::string(myJob.at("header_hash").as_string());
                uint8_t header[32] = {};
                hexstrToBytes(hdr_hex, header);

                // Parse 256-bit target from stratum
                std::string target_hex = std::string(myJob.at("target").as_string());
                uint8_t target_bytes[32] = {};
                parse_hex_target(target_hex, target_bytes);

                // Use height as difficulty proxy (for display only)
                uint64_t diff_display = (uint64_t)difficulty;

                std::string job_id_str;
                if (myJob.as_object().contains("jobId"))
                    job_id_str = std::string(myJob.at("jobId").as_string());

                // Extract block height for period tracking
                int64_t block_height = 0;
                if (myJob.as_object().contains("height")) {
                    block_height = myJob.at("height").to_number<int64_t>();
                } else if (!gpu_init_attempted) {
                    TNN_LOG_ERROR("[KawPow] First pool job has no block height; cannot tune against its epoch\n");
                    continue;
                }

                if (!gpu_init_attempted &&
                    !initialize_miners_for_block((int)block_height)) {
                    break;
                }

                setcolor(CYAN);
                TNN_LOG_DEBUG("[KP WORK] job=%s height=%lld\n",
                      job_id_str.c_str(), (long long)block_height);

                TNN_LOG_DEBUG("[KP WORK] header_hash = %s\n", hdr_hex.c_str());
                TNN_LOG_DEBUG("[KP WORK] target_hex  = %s\n", target_hex.c_str());
                TNN_LOG_DEBUG("[KP WORK] target_le   = %s\n", hexStr(target_bytes, 32).c_str());

                fflush(stdout);
                setcolor(BRIGHT_WHITE);

                if (!miners_started) {
                    for (auto& miner : miners) {
                        miner->set_dep("period", block_height / 3);
                    }

                    // Build live DAG on init thread BEFORE starting worker threads.
                    // Worker threads poison the GPU context on AMD HIP Windows —
                    // heavy GPU work (DAG gen) must happen before they exist.
                    TNN_LOG_INFO("[KawPow] Building live DAG on init thread...\n");
                    for (auto& miner : miners) {
                        if (!miner->flush_deps()) {
                            TNN_LOG_ERROR("[KawPow] GPU %d: flush_deps failed, skipping\n", miner->get_device_id());
                        }
                    }

                    TNN_LOG_INFO("[KawPow] Starting all GPU miners\n");
                    for (auto& miner : miners) {
                        miner->set_dev_fee(devFee);
                        miner->start([&](const uint8_t* hash, uint64_t nonce, int gpu_id,
                                        const JobSnapshot& job_snapshot)
                            -> std::optional<GPUSubmitEntry>
                        {
                            printf("\n");

                            if (job_snapshot.is_dev) {
                                setcolor(CYAN);
                                printf("DEV | ");
                            } else {
                                setcolor(BRIGHT_YELLOW);
                            }

                            printf("GPU #%d found a share (nonce %016llx)\n",
                                  gpu_id, (unsigned long long)nonce);

                            TNN_LOG_DEBUG("[KP SHARE] job_id      = %lld\n",
                                  (long long)job_snapshot.job_id);

                            TNN_LOG_DEBUG("[KP SHARE] nonce(be)   = %016llx\n",
                                  (unsigned long long)nonce);

                            uint8_t nbytes[8];
                            for (int i = 0; i < 8; i++)
                                nbytes[i] = (nonce >> (i * 8)) & 0xFF;

                            TNN_LOG_DEBUG("[KP SHARE] nonce(le)   = %s\n", hexStr(nbytes, 8).c_str());

                            TNN_LOG_DEBUG("[KP SHARE] header_hash = %s\n",
                                  hexStr(job_snapshot.work_template.data(), 32).c_str());

                            TNN_LOG_DEBUG("[KP SHARE] mix_hash    = %s\n",
                                  hexStr(hash, 32).c_str());

                            fflush(stdout);
                            setcolor(BRIGHT_WHITE);

                            return kawpow_build_solution(hash, nonce, gpu_id, job_snapshot, job_snapshot.is_dev);
                        });
                    }
                    miners_started = true;
                    TNN_LOG_INFO_COLOR(BRIGHT_YELLOW, "[KawPow] All GPU miners started\n");
                }

                JobSnapshot job_snapshot(header, sizeof(header), ourHeight, diff_display,
                                         ALGO_KAWPOW, job_id_str, false);
                memcpy(job_snapshot.raw_target.data(), target_bytes,
                       job_snapshot.raw_target.size());
                job_snapshot.block_height = static_cast<uint64_t>(block_height);
                for (auto& miner : miners) {
                    miner->publish_job(job_snapshot);
                }

                localOurHeight = ourHeight;
            }

            // Update dev work
            if (devConnected && myJobDev.is_object() && myJobDev.as_object().contains("header_hash")) {
                if (devHeight == 0 || localDevHeight != devHeight) {
                    current_dev_job_height.store(devHeight);

                    std::string hdr_hex = std::string(myJobDev.at("header_hash").as_string());
                    uint8_t header[32] = {};
                    hexstrToBytes(hdr_hex, header);

                    // Parse dev target
                    uint8_t dev_target_bytes[32] = {};
                    if (myJobDev.as_object().contains("target")) {
                        std::string dev_target_hex = std::string(myJobDev.at("target").as_string());
                        parse_hex_target(dev_target_hex, dev_target_bytes);
                    }

                    std::string dev_job_id_str;
                    if (myJobDev.as_object().contains("jobId"))
                        dev_job_id_str = std::string(myJobDev.at("jobId").as_string());

                    // Extract dev block height for period tracking
                    int64_t dev_block_height = 0;
                    if (myJobDev.as_object().contains("height"))
                        dev_block_height = myJobDev.at("height").to_number<int64_t>();

                    JobSnapshot dev_job_snapshot(
                        header, sizeof(header), devHeight, (uint64_t)difficulty,
                        ALGO_KAWPOW, dev_job_id_str, true);
                    memcpy(dev_job_snapshot.raw_target.data(), dev_target_bytes,
                           dev_job_snapshot.raw_target.size());
                    dev_job_snapshot.block_height =
                        static_cast<uint64_t>(dev_block_height);
                    for (auto& miner : miners) {
                        miner->publish_job(dev_job_snapshot);
                    }

                    localDevHeight = devHeight;
                }
            }

            if (!isConnected) break;
        } catch (std::exception& e) {
            setcolor(RED);
            fprintf(stderr, "KawPow mining error: %s\n", e.what());
            setcolor(BRIGHT_WHITE);
            localOurHeight = -1;
            localDevHeight = -1;
        }

        if (!isConnected) {
            data_ready = true;
            cv.notify_all();
            break;
        }
    }

    for (auto& miner : miners) miner->stop();
    GPUSubmitQueue::instance().stop();

    if (!isConnected) {
        miners_started = false;
        localOurHeight = 0;
        localDevHeight = 0;
        goto waitForJob;
    }
}

#endif // TNN_KAWPOW
