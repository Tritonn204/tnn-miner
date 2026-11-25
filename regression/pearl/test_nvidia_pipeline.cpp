// Connect real fresh-A preparation, retained CUTLASS transcripts and finishing
// to the CPU proof oracle. This test does not connect to a pool.
#define main finish_regression_main
#include "test_nvidia_finish.cpp"
#undef main

#include <tnn_hip/crypto/pearl/pearl_native.hpp>
#include <dlfcn.h>
#include <memory>
#include <tnn_hip/crypto/iris/gemm/nvidia/packed_layout.hpp>

template<class... Args>
static void launch(CUmodule module, const char* name, unsigned x, unsigned y, Args... values) {
    CUfunction function;
    check(cuModuleGetFunction(&function, module, name));
    void* args[]{&values...};
    check(cuLaunchKernel(function, x, y, 1, 128, 1, 1, 0, nullptr, args, nullptr));
}

int main(int argc, char** argv) try {
    require(argc == 5, "Usage: test_nvidia_pipeline prepare.cubin finish.cubin checkpoint.cubin version");
    namespace native = tnn::pearl::native;
    const unsigned version = unsigned(std::stoul(argv[4]));
    require(version == 2 || version == 3, "Unsupported certificate version");
    native::Shape shape{256, 256, 2048, native::CandidateLayout::native_4x32};
    const unsigned batch = std::getenv("PEARL_TEST_BATCH") ? unsigned(std::stoul(std::getenv("PEARL_TEST_BATCH"))) : 2;
    require(batch >= 1 && batch <= 32, "Invalid test batch");
    if (std::getenv("PEARL_TEST_K")) shape.k = unsigned(std::stoul(std::getenv("PEARL_TEST_K")));
    require(shape.k == 2048 || shape.k == 4096 || shape.k == 8192, "Invalid proof-test K");
    const uint64_t nonce_high = 0x1943abc9876fed01ull;
    using Packing = tnn::hip::iris::gemm::nvidia::Interleaved32;
    const size_t bytes = size_t(shape.m) * shape.k;
    const uint64_t tickets = uint64_t(shape.m) * shape.n / 128;

    check(cuInit(0));
    CUdevice device;
    check(cuDeviceGet(&device, 0));
    CUcontext context;
    check(cuDevicePrimaryCtxRetain(&context, device));
    check(cuCtxSetCurrent(context));
    CUmodule preparation, finishing;
    check(cuModuleLoad(&preparation, argv[1]));
    check(cuModuleLoad(&finishing, argv[2]));
    const bool aot = std::string(argv[3]).ends_with(".cubin");
    require(aot, "Packed pipeline regression requires the matching AOT checkpoint module");
    CUmodule checkpoint{};
    void* library = nullptr;
    if (aot) check(cuModuleLoad(&checkpoint, argv[3]));
    else {
        library = dlopen(argv[3], RTLD_NOW | RTLD_LOCAL);
        require(library != nullptr, "Cannot load retained checkpoint library");
    }
    using Create = int (*)(void**, const void*, const void*, void*, unsigned, unsigned, unsigned);
    auto create = library ? reinterpret_cast<Create>(dlsym(library, "trial_create")) : nullptr;
    auto run = library ? reinterpret_cast<int (*)(void*)>(dlsym(library, "trial_launch")) : nullptr;
    auto destroy = library ? reinterpret_cast<void (*)(void*)>(dlsym(library, "trial_destroy")) : nullptr;
    require(aot || (create && run && destroy), "Missing retained checkpoint ABI");

    {
        native::Identity identity;
        identity.job_id = "nvidia-prepared-regression";
        identity.connection_generation = 1;
        identity.cert_version = version;
        // Largest wire bound whose checked work adjustment does not overflow.
        const uint64_t work = native::jackpot_work(shape.k, shape.layout);
        uint64_t remainder = 0;
        for (int i = 31; i >= 0; --i) {
            const uint64_t dividend = remainder * 256 + 255;
            identity.wire_target_le[i] = uint8_t(dividend / work);
            remainder = dividend % work;
        }
        identity.target_le = native::jackpot_target(identity.wire_target_le, shape.k, shape.layout);
        for (unsigned i = 0; i < identity.header.size(); ++i) identity.header[i] = uint8_t(i * 7 + 3);
        std::vector<uint8_t> constant(bytes, native::mining_base_value);
        std::vector<std::unique_ptr<native::Attempt>> references;
        for (unsigned attempt = 0; attempt < batch; ++attempt) {
            auto base = constant;
            const uint64_t nonce = attempt + 1;
            for (unsigned i = 0; i < 19; ++i) {
                unsigned value = 0;
                for (unsigned j = 0; j < 7; ++j) {
                    const unsigned bit = i * 7 + j;
                    if (bit < 128) value |= unsigned(((bit < 64 ? nonce : nonce_high) >> (bit % 64)) & 1) << j;
                }
                base[i] = uint8_t(int(value) - 64);
            }
            identity.attempt_id = attempt + 1;
            references.push_back(std::make_unique<native::Attempt>(identity, shape, base, constant));
        }
        for (unsigned attempt = 1; attempt < batch; ++attempt)
            require(references[attempt - 1]->a_seed != references[attempt]->a_seed,
                    "Fresh attempts reused a seed");
        const auto key = references[0]->job_key;
        native::MatrixTree tree(constant, shape.m, shape.k, key);
        std::vector<uint8_t> packed_tree;
        for (const auto& level : tree.layers())
            for (const auto& digest : level)
                packed_tree.insert(packed_tree.end(), digest.begin(), digest.end());
        const unsigned levels = unsigned(tree.layers().size());
        Buffer job_key(32), tree_gpu(packed_tree.size()), b_seed(32);
        Buffer patches(batch * 32), paths(batch * levels * 32), seeds(batch * 32);
        Buffer pairs(batch * shape.k * 8), a(batch * bytes), b(bytes);
        Buffer base_b(bytes), dense_b(shape.n * 128), pairs_b(shape.k * 8);
        Buffer transcripts(tickets * 64), target(32), winners(tickets * sizeof(Winner));
        Buffer state(8), digests(tickets * 32);
        check(cuMemcpyHtoD(job_key.pointer, key.data(), 32));
        check(cuMemcpyHtoD(tree_gpu.pointer, packed_tree.data(), packed_tree.size()));
        check(cuMemcpyHtoD(b_seed.pointer, references[0]->b_seed.data(), 32));
        check(cuMemcpyHtoD(base_b.pointer, constant.data(), bytes));
        check(cuMemcpyHtoD(target.pointer, identity.target_le.data(), 32));

        launch(preparation, "pearl_batch_paths", 1, 1, job_key.pointer, tree_gpu.pointer,
            b_seed.pointer, patches.pointer, paths.pointer, seeds.pointer,
            unsigned(bytes / 1024), levels, batch, uint64_t(1), nonce_high, version, shape.m);
        launch(preparation, "pearl_batch_sparse", (batch * (shape.k / 8) + 127) / 128, 1,
            seeds.pointer, pairs.pointer, shape.k, batch);
        launch(preparation, "pearl_nvidia_batch_materialize", shape.m / 32, batch,
            patches.pointer, seeds.pointer, pairs.pointer, a.pointer, shape.m, shape.k, 0u);
        launch(preparation, "pearl_prepare_dense", shape.n * 4 / 128, 1,
            b_seed.pointer, dense_b.pointer, shape.n, 0u);
        launch(preparation, "pearl_prepare_sparse", (shape.k / 8 + 127) / 128, 1,
            b_seed.pointer, pairs_b.pointer, shape.k, 0u);
        launch(preparation, "pearl_nvidia_materialize_b", unsigned(bytes / 128), 1,
            base_b.pointer, dense_b.pointer, pairs_b.pointer, b.pointer, shape.n, shape.k, 0u);
        check(cuCtxSynchronize());

        std::vector<int8_t> actual_b(bytes);
        check(cuMemcpyDtoH(actual_b.data(), b.pointer, bytes));
        for (unsigned row = 0; row < shape.n; ++row)
            for (unsigned col = 0; col < shape.k; ++col)
                require(actual_b[Packing::offset(row, col, shape.n)] == references[0]->bt[size_t(row) * shape.k + col],
                        "Prepared packed B differs from CPU");
        for (unsigned attempt = 0; attempt < batch; ++attempt) {
            const auto& reference = *references[attempt];
            native::Digest actual_seed;
            check(cuMemcpyDtoH(actual_seed.data(), seeds.pointer + attempt * 32, 32));
            require(actual_seed == reference.a_seed, "GPU path/seed differs from CPU");
            std::vector<int8_t> actual_a(bytes);
            const CUdeviceptr operand = a.pointer + attempt * bytes;
            check(cuMemcpyDtoH(actual_a.data(), operand, bytes));
            for (unsigned row = 0; row < shape.m; ++row)
                for (unsigned col = 0; col < shape.k; ++col)
                    require(actual_a[Packing::offset(row, col, shape.m)] == reference.a[size_t(col) * shape.m + row],
                            "Prepared A differs from CPU");

            void* operation = nullptr;
            if (!aot)
                require(create(&operation, reinterpret_cast<void*>(operand), reinterpret_cast<void*>(b.pointer),
                    reinterpret_cast<void*>(transcripts.pointer), shape.m, shape.n, shape.k) == 0,
                    "Checkpoint creation failed");
            check(cuMemsetD8(state.pointer, 0, 8));
            if (aot) {
                CUdeviceptr address;
                size_t size;
                unsigned config[6];
                check(cuModuleGetGlobal(&address, &size, checkpoint, "pearl_nvidia_launch_config"));
                require(size == sizeof(config), "AOT launch ABI mismatch");
                check(cuMemcpyDtoH(config, address, size));
                require(config[5] == Packing::id && config[4] == 32, "AOT layout/group mismatch");
                int log = 0;
                const unsigned tiles_n = shape.n / config[1];
                while ((2u << log) <= config[4] && (2u << log) <= tiles_n && tiles_n % (2u << log) == 0)
                    ++log;
                struct Binding { unsigned n; int log; CUdeviceptr sink; } binding{shape.n, log, transcripts.pointer};
                check(cuModuleGetGlobal(&address, &size, checkpoint, "pearl_checkpoint_binding"));
                require(size == sizeof(binding), "AOT binding ABI mismatch");
                check(cuMemcpyHtoD(address, &binding, size));
                CUfunction function;
                check(cuModuleGetFunction(&function, checkpoint, "pearl_nvidia_checkpoint"));
                check(cuFuncSetAttribute(function, CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES, config[3]));
                auto a_pointer = operand;
                void* args[]{&a_pointer, &b.pointer, &shape.m, &shape.n, &shape.k};
                check(cuLaunchKernel(function, (shape.m / config[0]) << log, tiles_n >> log, 1,
                    config[2], 1, 1, config[3], nullptr, args, nullptr));
            } else require(run(operation) == 0, "Checkpoint launch failed");
            launch(finishing, "pearl_nvidia_finish_diagnostic", unsigned(tickets / 128), 1,
                transcripts.pointer, tickets, shape.n, seeds.pointer + attempt * 32, target.pointer,
                winners.pointer, state.pointer, unsigned(tickets), digests.pointer);
            check(cuCtxSynchronize());
            if (operation) destroy(operation);
            uint32_t counters[2];
            check(cuMemcpyDtoH(counters, state.pointer, 8));
            require(counters[0] == tickets && counters[1] == 0, "Lost candidates");
            std::vector<Winner> results(tickets);
            check(cuMemcpyDtoH(results.data(), winners.pointer, results.size() * sizeof(Winner)));
            std::set<std::pair<unsigned, unsigned>> coordinates;
            for (const auto& result : results) {
                require(coordinates.emplace(result.row, result.col).second, "Duplicate candidate");
                const auto expected = reference.winner_digest(result.row, result.col);
                require(std::memcmp(expected.data(), result.digest.data(), 32) == 0,
                        "Prepared GEMM jackpot differs from CPU");
            }
            native::Winner winner{results[0].row, results[0].col, {}};
            std::memcpy(winner.digest.data(), results[0].digest.data(), 32);
            require(!reference.proof(winner).empty(), "Empty certificate");
        }
        std::cout << "NVIDIA_PREPARED_PIPELINE_PASS version=" << version
                  << " attempts=" << batch << " checked_tickets=" << tickets * batch
                  << " certificate=CPU_verified\n";
    }
    if (library) dlclose(library);
    if (checkpoint) check(cuModuleUnload(checkpoint));
    check(cuModuleUnload(finishing));
    check(cuModuleUnload(preparation));
    check(cuDevicePrimaryCtxRelease(device));
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
