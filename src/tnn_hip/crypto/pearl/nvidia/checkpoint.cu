#include <cuda_runtime.h>
#include <cstdint>
#include "src/tnn_hip/crypto/iris/gemm/nvidia/cutlass_pipeline.cuh"

namespace tnn::pearl::gpu::nvidia {
namespace iris = tnn::hip::iris::gemm::nvidia;
using Recipe = iris::CutlassRecipe<>;

// One module instance belongs to one worker and one fixed shape. The sink is
// reused sequentially on that worker's stream, never rebound during a batch.
struct CheckpointBinding {
    unsigned n;
    int swizzle_log;
    unsigned* sink;
};
extern "C" __device__ __constant__ CheckpointBinding pearl_checkpoint_binding;
__device__ __constant__ CheckpointBinding pearl_checkpoint_binding;

struct DeferredTranscript {
    static constexpr unsigned checkpoint_k = 128;
    static constexpr unsigned scratch_words = Recipe::rows * Recipe::columns / 64 * 16;
    unsigned words[2][16]{};
    unsigned* exchange;

    CUTLASS_DEVICE explicit DeferredTranscript(unsigned* scratch) : exchange(scratch) {}

    template<class Fragment>
    CUTLASS_DEVICE void operator()(Fragment const& accum, int end) {
        const unsigned lane = threadIdx.x % 32;
        const unsigned source = (lane % 8) * 4 + (lane / 16) * 2;
        const unsigned slot = (end / 128 - 1) % 16;

        // Each warp owns 64 partial tickets: two per lane after permutation.
        // Its partner M-warp contributes the other two rows of each ticket.
        #pragma unroll
        for (unsigned parity = 0; parity < 2; ++parity) {
            unsigned half[2]{};
            #pragma unroll
            for (unsigned h = 0; h < 2; ++h) {
                #pragma unroll
                for (unsigned i = parity; i < 4; i += 2)
                    #pragma unroll
                    for (unsigned j = 0; j < 8; ++j) {
                        half[h] ^= unsigned(accum[Recipe::Packing::accumulator(i, j, h * 2)]);
                        half[h] ^= unsigned(accum[Recipe::Packing::accumulator(i, j, h * 2 + 1)]);
                    }
                half[h] ^= __shfl_xor_sync(0xffffffffu, half[h], 1);
                half[h] = __shfl_sync(0xffffffffu, half[h], source);
            }
            // Constant indices keep this two-word temporary in registers;
            // runtime array indexing otherwise materializes an 8-byte stack.
            // The retained permutation selects the row half with lane bit 3.
            const unsigned value = (lane & 8u) ? half[1] : half[0];
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i) {
                if (i == slot)
                    words[parity][i] = ((words[parity][i] << 13) |
                                       (words[parity][i] >> 19)) ^ value;
            }
        }
    }

    CUTLASS_DEVICE void finish() {
        constexpr unsigned warp_rows = Recipe::rows / 64;
        const unsigned warp = threadIdx.x / 32, lane = threadIdx.x % 32;
        const unsigned warp_m = warp % warp_rows, warp_n = warp / warp_rows;

        // Called only AFTER cp.async.wait_all and a CTA barrier. Pipeline
        // storage is now dead, so the exchange aliases it rather than adding
        // 32 KiB to mainloop shared memory. No checkpoint-time shared traffic.
        #pragma unroll
        for (unsigned parity = 0; parity < 2; ++parity) {
            const unsigned partial = warp * 64 + (parity * 16 + lane % 16) * 2 + lane / 16;
            #pragma unroll
            for (unsigned i = 0; i < 16; ++i)
                exchange[partial * 16 + i] = words[parity][i];
        }
        __syncthreads();

        const unsigned first = warp - warp_m % 2;
        const unsigned offset = (warp_m % 2 * 16 + lane % 16) * 2 + lane / 16;
        const auto tile = Recipe::Swizzle().get_tile_offset(pearl_checkpoint_binding.swizzle_log);
        const unsigned row = tile.m() * Recipe::rows + warp_m / 2 * 128;
        const unsigned col = tile.n() * (Recipe::columns) + warp_n / 2 * 128;
        const size_t logical_tile = size_t(row / 128) * (pearl_checkpoint_binding.n / 128) + col / 128;
        const unsigned tid = warp_m % 2 * 32 + warp_n % 2 * 64 + lane;
        const size_t position = logical_tile * 128 + tid;
        #pragma unroll
        for (unsigned i = 0; i < 16; ++i) {
            const unsigned value = exchange[(first * 64 + offset) * 16 + i]
                                 ^ exchange[((first + 1) * 64 + offset) * 16 + i];
            pearl_checkpoint_binding.sink[position * 16 + i] = value;
        }
    }
};


using Kernel = cutlass::gemm::kernel::Gemm<
    iris::CutlassConsumerMma<Recipe, DeferredTranscript>,
    iris::CutlassNoStore<Recipe>, Recipe::Swizzle, false>;

} // namespace tnn::pearl::gpu::nvidia

using namespace tnn::pearl::gpu::nvidia;
extern "C" __device__ __constant__ unsigned pearl_nvidia_launch_config[6] = {
    Recipe::rows, Recipe::columns, Kernel::kThreadCount, sizeof(Kernel::SharedStorage),
    Recipe::group, Recipe::Packing::id
};

// Driver-API ABI: no CUDA runtime or CUTLASS types in the miner executable.
// The parameters are constructed per CTA outside the retained MMA mainloop.
extern "C" __global__ __launch_bounds__(Kernel::kThreadCount)
void pearl_nvidia_checkpoint(const int8_t* a, const int8_t* b,
                             unsigned m, unsigned n, unsigned k) {
    extern __shared__ __align__(16) unsigned char storage[];
    const cutlass::gemm::GemmCoord problem{int(m), int(n), int(k)};
    const cutlass::gemm::GemmCoord tiled{int(m / Recipe::rows), int(n / Recipe::columns), 1};
    Kernel::Params params(problem, tiled,
        {const_cast<int8_t*>(a), Recipe::LayoutA::packed({int(m), int(k)})},
        {const_cast<int8_t*>(b), Recipe::LayoutB::packed({int(k), int(n)})},
        {reinterpret_cast<int32_t*>(pearl_checkpoint_binding.sink), Recipe::LayoutC::packed({int(m), int(n)})},
        {reinterpret_cast<int32_t*>(pearl_checkpoint_binding.sink), Recipe::LayoutC::packed({int(m), int(n)})}, {1, 0});
    Kernel operation;
    operation(params, *reinterpret_cast<Kernel::SharedStorage*>(storage));
}
