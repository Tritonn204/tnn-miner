#include "test_pearl_hip.h"
#include "pearl_mining.hpp"
#include "pearl_tuning.hpp"
#include "pearl_arch.hpp"
#include <tnn_hip/common/gpu_algo_impl.hpp>
#include <tnn_log.hpp>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace tnn::pearl {
namespace {

JobSnapshot offline_job(native::Shape shape, bool easy) {
    native::Header header{};
    header[0] = 1;
    header[68] = 17;
    JobSnapshot job(header.data(), header.size(), 1, 1, ALGO_PEARL_POUW, "offline-pearl", false);
    job.connection_generation = 1;
    job.pearl_cert_version = 3;
    job.block_height = 1;
    job.raw_target[0] = 1;
    if (easy) {
        // Largest wire target whose configuration-adjusted bound fits U256.
        const auto factor = native::jackpot_work(shape.k);
        uint64_t remainder = 0;
        for (int i = 31; i >= 0; --i) {
            const uint64_t digit = remainder * 256 + 255;
            job.raw_target[i] = uint8_t(digit / factor);
            remainder = digit % factor;
        }
    }
    return job;
}

void require(bool condition, const char *message) {
    if (!condition)
        throw std::runtime_error(message);
}

struct RectangularCase {
    std::string_view id;
    unsigned depth;
    unsigned certificate;
};

constexpr RectangularCase rectangular_cases[] = {
    {"rect-k4096-v2", 4096, 2},
    {"rect-k4096-v3", 4096, 3},
    {"rect-k8192-v2", 8192, 2},
    {"rect-k8192-v3", 8192, 3},
};

std::optional<RectangularCase> selected_rectangular_case() {
    const char *selected = std::getenv("TNN_PEARL_HIP_TEST_CASE");
    if (!selected || !*selected)
        return std::nullopt;
    for (const auto &test_case : rectangular_cases)
        if (test_case.id == selected)
            return test_case;
    throw std::invalid_argument("Unknown TNN_PEARL_HIP_TEST_CASE");
}

void phase(std::string_view test_case, const char *name) {
    TNN_LOG_INFO("[PEARL-HIP-TEST][%.*s] %s\n", int(test_case.size()), test_case.data(), name);
    fflush(stdout);
}

void test_tune_cache_contract(int device) {
    auto rejected_configuration = [](ExecutionOptions options) {
        bool rejected = false;
        try { (void)pearl_gpu_config(options); }
        catch (const std::invalid_argument&) { rejected = true; }
        require(rejected, "Unqualified experimental configuration accepted");
    };
    ExecutionOptions experimental;
    experimental.backend = Backend::Rdna4;
    experimental.recipe = 8;
    experimental.mode = ExecutionMode::Benchmark;
    rejected_configuration(experimental);

    oroDeviceProp_t properties{};
    require(oroGetDeviceProperties(&properties, tnn_get_device(device)) == oroSuccess,
            "Cannot query tune validation device");
    const auto config = pearl_gpu_config();
    TuningResult valid{};
    valid.valid = true;
    valid.block_size = 128;
    valid.batch_size = ExecutionOptions{}.batch_size;
    valid.num_blocks = 4096;
    valid.hashrate = 52e12;
    valid.batch_time_ms = 84;
    valid.tune_keys = {{"m", 8192}, {"n", 8192}, {"k", 4096},
                       {"pearl_version", tuning::version}, {"pearl_backend", 1100}};
    require(config.custom_tune_validate_fn(valid, properties, device), "Valid tune rejected");

    // Exercise the production validator without editing the user's tune cache
    // or launching any sweep. Each corruption must independently fail closed.
    auto rejected = [&](auto corrupt) {
        auto result = valid;
        corrupt(result);
        require(!config.custom_tune_validate_fn(result, properties, device),
                "Invalid cached tune accepted");
    };
    rejected([](auto& result) { result.batch_size = 32; });
    rejected([](auto& result) { result.tune_keys["pearl_version"] = tuning::version - 1; });
    rejected([](auto& result) { result.tune_keys["pearl_backend"] = 1200; });
    rejected([](auto& result) { result.tune_keys["k"] = 16384; });
    rejected([](auto& result) { result.tune_keys.erase("m"); });
    rejected([](auto& result) { result.num_blocks = 1; });
    rejected([](auto& result) { result.hashrate = -1; });

    // Selecting a recipe must specialize the worker source, not only change
    // buffer dimensions. Keep the cache name stable across that handoff.
    ExecutionOptions simt;
    simt.backend = Backend::PortableSimt;
    simt.batch_size = 2;
    simt.recipe = 2;
    auto worker = pearl_gpu_config(simt);
    const auto cache_name = worker.name;
    auto narrow = valid;
    narrow.batch_size = 2;
    narrow.num_blocks *= 2;
    narrow.tune_keys["pearl_version"] = tuning::portable_version;
    narrow.tune_keys["pearl_engine"] = tuning::engine_code(simt);
    narrow.tune_keys["pearl_recipe"] = 118;
    require(worker.custom_tune_validate_fn(narrow, properties, device), "Narrow SIMT tune rejected");
    require(worker.custom_tune_source_fn(narrow, worker), "Selected recipe did not request reload");
    require(worker.source_transform_fn("", device).find("#define PEARL_GFX12_RECIPE 118\n") != std::string::npos,
            "Selected recipe missing from worker source");
    require(worker.name == cache_name, "Recipe selection changed the tuning cache namespace");
    require(!worker.custom_tune_source_fn(narrow, worker), "Unchanged recipe requested reload");
    narrow.tune_keys["pearl_recipe"] = 2;
    require(worker.custom_tune_source_fn(narrow, worker), "Baseline recipe was not restored");
    require(worker.source_transform_fn("", device).find("#define PEARL_GFX12_RECIPE 2\n") != std::string::npos,
            "Baseline source was not restored");
    TNN_LOG_INFO("[PEARL-HIP-TEST] Cached tune validation passed\n");
}

} // namespace

int test_pearl_hip() {
    try {
        const char *selected = std::getenv("TNN_PEARL_HIP_TEST_CASE");
        if (selected && std::string_view(selected) == "health") {
            const int device = pearl_selected_device();
            oroDeviceProp_t properties{};
            require(oroGetDeviceProperties(&properties, tnn_get_device(device)) == oroSuccess,
                    "Pearl isolation health: device query failed");
            oroCtx context = nullptr;
            require(oroCtxCreate(&context, 0, tnn_get_device(device)) == oroSuccess,
                    "Pearl isolation health: context create failed");
            const auto sync = oroDeviceSynchronize();
            (void)oroCtxDestroy(context);
            require(sync == oroSuccess, "Pearl isolation health: device synchronize failed");
            TNN_LOG_INFO("[PEARL-HIP-TEST] HEALTH PASS: GPU context and synchronization available\n");
            return 0;
        }
        return test_pearl_device(pearl_selected_device());
    }
    catch (const std::exception& error) {
        TNN_LOG_ERROR("\n[PEARL-HIP-TEST] %s\n", error.what());
        return 1;
    }
}

int test_pearl_device(int device) {
    return test_pearl_device(device, pearl_device_options(device));
}

int test_pearl_device(int device, const ExecutionOptions& selected) {
    try {
        require(!g_autotune_stop.load(std::memory_order_relaxed), "Pearl qualification cancelled");
        const auto isolated_case = selected_rectangular_case();
        const auto backend = selected.backend;
        const auto recipe = selected.recipe;
        TNN_LOG_INFO("\n[PEARL-HIP-TEST] Production preparation, jackpots and proofs (offline)\n");
        const auto candidates = tuning::coarse();
        require(candidates.size() == 24, "Incorrect coarse tuning coverage");
        for (const auto shape : candidates)
            require(tuning::supported(shape) && shape.m % 1024 == 0 && shape.n % 1024 == 0,
                    "Invalid tuning grid");
        const auto refinement = tuning::refine({tuning::default_shape});
        require(std::any_of(refinement.begin(), refinement.end(),
                            [](auto shape) { return shape.m == 6144 || shape.n == 6144; }),
                "Refinement lost intermediate shapes");
        require(!tuning::supported({8192, 8192, 16384, native::CandidateLayout::native_4x32}),
                "Unqualified K accepted by tuner");
        ExecutionOptions options{ExecutionMode::Validation, {256, 256, 2048}, 512, 2};
        options.backend = backend;
        options.recipe = recipe;
        options.architecture = selected.architecture;
        if (!isolated_case) {
            // Two independent A operands exercise batch isolation without turning
            // the exhaustive CPU proof check into a full mining-size workload.
            GPUAlgorithm algorithm(pearl_gpu_config(options));
            require(algorithm.initialize(device), "Pearl validation initialization failed");
            if (selected.architecture == "gfx1100" && backend == Backend::Rdna3)
                test_tune_cache_contract(device);
            auto job = offline_job(options.shape, true);
            for (unsigned attempt = 0; attempt < 4; ++attempt) {
                require(!g_autotune_stop.load(std::memory_order_relaxed), "Pearl qualification cancelled");
                // Exercise independent attempts, a target update and the dev cache.
                if (attempt == 2) {
                    job.raw_target[29] /= 2;
                    job.job_id_str = "offline-retarget";
                }
                if (attempt == 3) {
                    job.is_dev = true;
                    job.connection_generation = 2;
                    job.work_template[0] ^= 1;
                    job.job_id_str = "offline-dev";
                }
                algorithm.set_job_snapshot(job);
                const auto batch = algorithm.mine_batch(attempt, options.batch_size);
                require(batch.count == options.batch_size &&
                            batch.work_multiplier == options.shape.macs(),
                        "Incorrect work accounting");
                const auto winners = pearl_validate_batch(batch, true);
                require(winners > 0, "Validation fixture found no winners");
                TNN_LOG_INFO("[PEARL-HIP-TEST] batch=%u candidates=1024 winners=%zu CPU/GPU/proof "
                             "checks passed\n",
                             attempt, winners);
            }
            algorithm.cleanup();
        }

        // Cover the production K and a non-power-of-two Merkle tree. Both
        // certificate versions must agree with the independent CPU reference.
        for (unsigned depth : {4096u, 8192u}) {
          for (unsigned version : {2u, 3u}) {
            const RectangularCase *test_case = nullptr;
            for (const auto &candidate : rectangular_cases)
                if (candidate.depth == depth && candidate.certificate == version)
                    test_case = &candidate;
            if (isolated_case && isolated_case->id != test_case->id)
                continue;
            require(!g_autotune_stop.load(std::memory_order_relaxed), "Pearl qualification cancelled");
            const unsigned rows = backend == Backend::NvidiaSm89 ? 768 : 384;
            const unsigned expected = rows * 2;
            ExecutionOptions rectangular{ExecutionMode::Validation, {rows, 256, depth}, expected, 1};
            rectangular.backend = options.backend;
            rectangular.recipe = recipe;
            rectangular.architecture = selected.architecture;
            const std::string case_id(test_case->id);
            phase(case_id, "initialize.begin");
            {
                GPUAlgorithm check(pearl_gpu_config(rectangular));
                require(check.initialize(device), "Pearl rectangular initialization failed");
                phase(case_id, "initialize.end");

                auto rectangular_job = offline_job(rectangular.shape, true);
                rectangular_job.pearl_cert_version = version;
                phase(case_id, "set_job.begin");
                check.set_job_snapshot(rectangular_job);
                phase(case_id, "set_job.end");

                phase(case_id, "mine_batch.begin");
                const auto batch = check.mine_batch(0, rectangular.batch_size);
                phase(case_id, "mine_batch.end");
                phase(case_id, "proof_validation.begin");
                require(pearl_validate_batch(batch, true) == expected,
                        "Incomplete rectangular candidate coverage");
                phase(case_id, "proof_validation.end");
                phase(case_id, "cleanup.begin");
            }
            phase(case_id, "cleanup.end");
            TNN_LOG_INFO("[PEARL-HIP-TEST] %ux256x%u cert=%u candidates=%u passed\n",
                         rows, depth, version, expected);
          }
        }

        if (isolated_case) {
            TNN_LOG_INFO("[PEARL-HIP-TEST] PASS: isolated case %.*s\n",
                         int(isolated_case->id.size()), isolated_case->id.data());
            return 0;
        }

        // Six tile columns exercise the native grouped traversal's final strip.
        {
            auto strip = options;
            strip.shape = {256, 768, 2048};
            strip.batch_size = 1;
            strip.winner_capacity = 1536;
            GPUAlgorithm check(pearl_gpu_config(strip));
            require(check.initialize(device), "Pearl strip initialization failed");
            check.set_job_snapshot(offline_job(strip.shape, true));
            require(pearl_validate_batch(check.mine_batch(0, 1), true) == 1536,
                    "Incomplete grouped-strip candidate coverage");
            TNN_LOG_INFO("[PEARL-HIP-TEST] 256x768x2048 grouped-strip coverage passed\n");
        }

        // Same production collector must fail explicitly when capacity is exceeded.
        auto overflow_options = options;
        overflow_options.winner_capacity = 7;
        GPUAlgorithm overflow(pearl_gpu_config(overflow_options));
        require(overflow.initialize(device), "Pearl overflow initialization failed");
        overflow.set_job_snapshot(offline_job(options.shape, true));
        bool rejected = false;
        try {
            (void)overflow.mine_batch(0, options.batch_size);
        } catch (const std::exception &error) {
            rejected =
                std::string(error.what()).find("winner capacity exceeded") != std::string::npos;
        }
        require(rejected, "Winner overflow was not rejected");
        TNN_LOG_INFO("[PEARL-HIP-TEST] PASS: preparation, full candidate coverage, proof "
                     "snapshots, guards and overflow\n");
        return 0;
    } catch (const std::exception &error) {
        fflush(stdout);
        TNN_LOG_ERROR("\n[PEARL-HIP-TEST] %s\n", error.what());
        return 1;
    }
}

int tune_pearl_hip() {
    try {
        const int device = pearl_selected_device();
        const auto options = pearl_device_options(device);
        (void)tuning::architecture_code(options);
        pearl_qualify_mining_device(device);
        GPUAlgorithm algorithm(pearl_mining_config(device));
        require(algorithm.initialize(device), "Pearl tuning initialization failed");
        const auto tune = algorithm.get_tuning_result();
        native::Shape shape{uint32_t(tune.tune_keys.at("m")), uint32_t(tune.tune_keys.at("n")),
                            uint32_t(tune.tune_keys.at("k")), native::CandidateLayout::native_4x32};
        algorithm.set_job_snapshot(offline_job(shape, false));
        const auto batch = algorithm.mine_batch(0, tune.batch_size);
        require(batch.count == tune.batch_size && batch.work_multiplier == shape.macs(),
                "Selected tuning result was not applied to the mining adapter");
        TNN_LOG_INFO("[PEARL-TUNE] PASS: selected configuration applied; no network connection\n");
        return 0;
    } catch (const std::exception& error) {
        TNN_LOG_ERROR("[PEARL-TUNE] %s\n", error.what());
        return 1;
    }
}

int bench_pearl_hip(uint32_t m, uint32_t n, uint32_t k, uint32_t seconds_requested) {
    try {
        const int device = pearl_selected_device();
        auto options = pearl_device_options(device);
        require(seconds_requested >= 1 && seconds_requested <= 600,
                "Pearl benchmark duration must be between 1 and 600 seconds");
        pearl_qualify_mining_device(device);
        options.mode = ExecutionMode::Benchmark;
        options.shape = {m, n, k};
        options.winner_capacity = 256;
        options.shape.validate();
        TNN_LOG_INFO("\n[PEARL-HIP-BENCH] %s %ux%ux%u batch=%u fresh preparation + fused jackpots + readback\n",
                     options.architecture.c_str(), m, n, k, options.batch_size);
        GPUAlgorithm algorithm(pearl_gpu_config(options));
        require(algorithm.initialize(device), "Pearl benchmark initialization failed");

        // Validate actual captured proofs at this requested shape before timing.
        // Keep expected hits small even at 16K: no all-winner host traffic.
        auto qualification = offline_job(options.shape, false);
        const uint64_t candidates = uint64_t(m) * n / 128 * options.batch_size;
        const uint64_t divisor = native::jackpot_work(k) * std::max<uint64_t>(1, candidates / 8);
        uint64_t remainder = 0;
        for (int i = 31; i >= 0; --i) {
            const uint64_t digit = remainder * 256 + 255;
            qualification.raw_target[i] = uint8_t(digit / divisor);
            remainder = digit % divisor;
        }
        algorithm.set_job_snapshot(qualification);
        size_t verified = 0;
        for (unsigned i = 0; i < 4 && !verified; ++i)
            verified = pearl_validate_batch(algorithm.mine_batch(i, options.batch_size), false);
        require(verified != 0, "Pearl benchmark found no checkable qualification winners");

        algorithm.set_job_snapshot(offline_job(options.shape, false));
        for (unsigned i = 0; i < 3; ++i)
            (void)algorithm.mine_batch(i, options.batch_size);

        using Clock = std::chrono::steady_clock;
        uint64_t completed = 0;
        const auto started = Clock::now();
        do {
            const auto batch = algorithm.mine_batch(completed + 3, options.batch_size);
            require(batch.count == options.batch_size, "Incomplete Pearl benchmark batch");
            completed += batch.count;
        } while (Clock::now() - started < std::chrono::seconds(seconds_requested));
        const double seconds = std::chrono::duration<double>(Clock::now() - started).count();
        const double macs = double(completed) * options.shape.macs();
        TNN_LOG_INFO("[PEARL-HIP-BENCH] completed=%llu wall_s=%.6f TMAC/s=%.3f (network/proof "
                     "submission excluded)\n",
                     static_cast<unsigned long long>(completed), seconds, macs / (seconds * 1e12));
        return 0;
    } catch (const std::exception &error) {
        fflush(stdout);
        TNN_LOG_ERROR("\n[PEARL-HIP-BENCH] %s\n", error.what());
        return 1;
    }
}

} // namespace tnn::pearl
