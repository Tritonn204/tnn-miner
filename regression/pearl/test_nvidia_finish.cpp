// Standalone CUDA-driver regression. Links the independent reference BLAKE3 C
// library, not the GPU implementation. No pool or mining worker is started.
#include <cuda.h>
#include <blake3.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <set>
#include <stdexcept>
#include <vector>

static void check(CUresult status) {
    if (status != CUDA_SUCCESS) {
        const char* message = nullptr;
        cuGetErrorString(status, &message);
        throw std::runtime_error(message ? message : "CUDA error");
    }
}

static void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

struct Buffer {
    CUdeviceptr pointer{};
    explicit Buffer(size_t bytes) { check(cuMemAlloc(&pointer, bytes)); }
    ~Buffer() { if (pointer) cuMemFree(pointer); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};

using Digest = std::array<uint32_t, 8>;
struct Winner { uint32_t row, col; Digest digest; };
static_assert(sizeof(Winner) == 40);

static bool meets(const Digest& digest, const Digest& target) {
    for (int i = 7; i >= 0; --i) {
        if (digest[i] != target[i]) return digest[i] < target[i];
    }
    return true;
}

int main(int argc, char** argv) try {
    require(argc == 2, "Usage: test_nvidia_finish finish.cubin");
    check(cuInit(0));
    CUdevice device;
    check(cuDeviceGet(&device, 0));
    CUcontext context;
    check(cuDevicePrimaryCtxRetain(&context, device));
    check(cuCtxSetCurrent(context));
    CUmodule module;
    check(cuModuleLoad(&module, argv[1]));
    CUfunction production, diagnostic;
    check(cuModuleGetFunction(&production, module, "pearl_nvidia_finish"));
    check(cuModuleGetFunction(&diagnostic, module, "pearl_nvidia_finish_diagnostic"));

    {
        constexpr uint32_t n = 256;
        constexpr uint64_t tickets = 512;
        std::vector<uint32_t> words(tickets * 16);
        uint32_t random = 0x93284617u;
        for (auto& word : words) {
            random ^= random << 13;
            random ^= random >> 17;
            random ^= random << 5;
            word = random;
        }
        Digest seed{1, 17, 0xffffffffu, 42, 0x12345678u, 9, 11, 13};
        std::vector<Digest> reference(tickets);
        for (size_t i = 0; i < tickets; ++i) {
            blake3_hasher hash;
            blake3_hasher_init_keyed(&hash, reinterpret_cast<const uint8_t*>(seed.data()));
            blake3_hasher_update(&hash, words.data() + i * 16, 64);
            blake3_hasher_finalize(&hash, reinterpret_cast<uint8_t*>(reference[i].data()), 32);
        }

        Buffer input(words.size() * 4), key(32), bound(32);
        Buffer output(tickets * sizeof(Winner)), state(8), digests(tickets * 32);
        check(cuMemcpyHtoD(input.pointer, words.data(), words.size() * 4));
        check(cuMemcpyHtoD(key.pointer, seed.data(), 32));

        Digest maximum;
        maximum.fill(UINT32_MAX);
        Digest below = reference[17], above = reference[17];
        for (auto& word : below) if (word-- != 0) break;
        for (auto& word : above) if (++word != 0) break;
        const std::array<Digest, 5> targets{Digest{}, maximum, reference[17], below, above};

        unsigned cases = 0;
        for (const auto& target : targets) {
            for (uint32_t capacity : {0u, 7u, uint32_t(tickets)}) {
                for (bool diagnostics : {false, true}) {
                    check(cuMemcpyHtoD(bound.pointer, target.data(), 32));
                    check(cuMemsetD8(state.pointer, 0, 8));
                    uint64_t count = tickets;
                    uint32_t columns = n;
                    void* args[]{&input.pointer, &count, &columns, &key.pointer,
                                 &bound.pointer, &output.pointer, &state.pointer,
                                 &capacity, &digests.pointer};
                    check(cuLaunchKernel(diagnostics ? diagnostic : production,
                        4, 1, 1, 128, 1, 1, 0, nullptr, args, nullptr));
                    check(cuCtxSynchronize());

                    uint32_t counters[2];
                    check(cuMemcpyDtoH(counters, state.pointer, 8));
                    unsigned expected = 0;
                    for (const auto& digest : reference) expected += meets(digest, target);
                    require(counters[0] == expected, "Hit count mismatch");
                    require(counters[1] == unsigned(expected > capacity), "Overflow mismatch");

                    std::vector<Winner> winners(std::min(expected, capacity));
                    if (!winners.empty())
                        check(cuMemcpyDtoH(winners.data(), output.pointer, winners.size() * sizeof(Winner)));
                    std::set<size_t> seen;
                    for (const auto& winner : winners) {
                        require(winner.row < 256 && winner.row % 128 < 32,
                                "Invalid row coordinate");
                        require(winner.col < n && (winner.col % 64 == 0 || winner.col % 64 == 4),
                                "Invalid column coordinate");
                        const size_t tile = winner.row / 128 * (n / 128) + winner.col / 128;
                        const unsigned warp = winner.row % 128 / 16 + winner.col % 128 / 64 * 2;
                        const unsigned lane = winner.row % 16 + winner.col % 64 / 4 * 16;
                        const size_t position = tile * 128 + warp * 32 + lane;
                        require(seen.insert(position).second, "Duplicate ticket");
                        require(winner.digest == reference[position], "Winner digest mismatch");
                        require(meets(winner.digest, target), "Winner above target");
                    }
                    if (diagnostics) {
                        std::vector<Digest> actual(tickets);
                        check(cuMemcpyDtoH(actual.data(), digests.pointer, tickets * 32));
                        require(actual == reference, "Diagnostic digest mismatch");
                    }
                    ++cases;
                }
            }
        }
        std::cout << "NVIDIA_FINISH_PASS cases=" << cases
                  << " tickets=" << tickets << " reference=CPU_BLAKE3\n";
    }
    check(cuModuleUnload(module));
    check(cuDevicePrimaryCtxRelease(device));
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
