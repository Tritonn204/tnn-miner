#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#endif
#include "src/tnn_hip/crypto/iris/gemm/nvidia/kernel.cuh"
#include "src/tnn_hip/crypto/pearl/nvidia/ownership.hpp"
#include "src/tnn_hip/crypto/blake3-inline.hip.inc"

#ifndef IRIS_NVIDIA_RECIPE
#define IRIS_NVIDIA_RECIPE 0
#endif
#ifndef IRIS_NVIDIA_PACKED_A
#define IRIS_NVIDIA_PACKED_A 0
#endif
#ifndef IRIS_NVIDIA_MATRIX_LOADS
#define IRIS_NVIDIA_MATRIX_LOADS 0
#endif
#ifndef IRIS_NVIDIA_STAGES
#define IRIS_NVIDIA_STAGES ((IRIS_NVIDIA_RECIPE & 1) ? 2 : 1)
#endif
#ifndef IRIS_NVIDIA_TILE_ROWS
#define IRIS_NVIDIA_TILE_ROWS 128
#endif
static_assert(IRIS_NVIDIA_TILE_ROWS == 128 || IRIS_NVIDIA_TILE_ROWS == 256);
#ifndef IRIS_NVIDIA_TILE_COLS
#define IRIS_NVIDIA_TILE_COLS 128
#endif
static_assert(IRIS_NVIDIA_TILE_COLS == 128 || IRIS_NVIDIA_TILE_COLS == 256);
static_assert(IRIS_NVIDIA_TILE_ROWS * IRIS_NVIDIA_TILE_COLS <= 32768);
#ifndef IRIS_NVIDIA_ROW_GROUP
#define IRIS_NVIDIA_ROW_GROUP 1
#endif
static_assert(IRIS_NVIDIA_RECIPE >= 0 && IRIS_NVIDIA_RECIPE < 4);

namespace tnn::pearl::gpu::nvidia {
namespace gemm = tnn::hip::iris::gemm::nvidia;
#if IRIS_NVIDIA_TILE_ROWS == 256
using Geometry = gemm::Tile256x128;
#elif IRIS_NVIDIA_TILE_COLS == 256
using Geometry = gemm::Tile128x256;
#else
using Geometry = gemm::Tile128;
#endif
using R = gemm::Recipe<(IRIS_NVIDIA_RECIPE & 2) ? 64 : 32,
                       IRIS_NVIDIA_STAGES,
                       IRIS_NVIDIA_PACKED_A != 0, IRIS_NVIDIA_MATRIX_LOADS != 0, Geometry,
                       gemm::GroupedRows<IRIS_NVIDIA_ROW_GROUP>>;

// Canonical logical tile order is independent of the physical CTA geometry.
__device__ __forceinline__ unsigned logical_position(unsigned bm, unsigned bn, unsigned n) {
    const unsigned row = bm + Geometry::row(threadIdx.x / 32, 0, 0, 0) / 128 * 128;
    const unsigned col = bn + Geometry::col(threadIdx.x / 32, 0, 0, 0) / 128 * 128;
    return (row / 128 * (n / 128) + col / 128) * 128 + threadIdx.x % 128;
}

struct Winner { unsigned row, col, digest[8]; };

template<bool Diagnostic>
struct Pearl {
    unsigned words[16]{};
    const unsigned *key, *target;
    Winner* winners;
    unsigned *state, capacity, *diagnostic;
    unsigned n;

    __device__ __forceinline__ void checkpoint(gemm::Accumulator& acc, unsigned end,
                                              unsigned lane, unsigned) {
        if (end % 128) return;
        unsigned reduction = 0;
#pragma unroll
        for (unsigned half = 0; half < 2; ++half) {
            unsigned value = 0;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    value ^= unsigned(acc[i][j].word[half * 2]) ^ unsigned(acc[i][j].word[half * 2 + 1]);
            // Two adjacent lane pairs cover each four-column ticket stripe.
            value ^= __shfl_xor_sync(0xffffffffu, value, 1);
            value = __shfl_sync(0xffffffffu, value, Ticket::source_lane(lane));
            if (half == Ticket::row_half(lane)) reduction = value;
        }
        const unsigned slot = (end / 128 - 1) % 16;
        // Static indexing keeps the transcript register-resident where possible.
#pragma unroll
        for (unsigned i = 0; i < 16; ++i)
            if (i == slot) words[i] = ((words[i] << 13) | (words[i] >> 19)) ^ reduction;
    }

    __device__ __forceinline__ void finish(gemm::Accumulator&, unsigned bm, unsigned bn,
                                          unsigned lane, unsigned warp) {
        unsigned digest[8];
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) digest[i] = key[i];
        blake3_compress_in_place(digest, reinterpret_cast<const uint8_t*>(words), 64, 0,
                                 CHUNK_START | CHUNK_END | ROOT | (1 << 4));
        if constexpr (Diagnostic) {
            const unsigned position = logical_position(bm, bn, n);
#pragma unroll
            for (unsigned i = 0; i < 16; ++i) diagnostic[position * 24 + i] = words[i];
#pragma unroll
            for (unsigned i = 0; i < 8; ++i) diagnostic[position * 24 + 16 + i] = digest[i];
        }
        bool equal = true, lower = false;
#pragma unroll
        for (int i = 7; i >= 0; --i) {
            lower |= equal && digest[i] < target[i];
            equal &= digest[i] == target[i];
        }
        if (lower || equal) {
            const unsigned slot = atomicAdd(state, 1u);
            if (slot < capacity) {
                winners[slot].row = bm + Geometry::row(warp, 0, 0, 0) / 128 * 128 + Ticket::row(warp % 4, lane);
                winners[slot].col = bn + Geometry::col(warp, 0, 0, 0) / 128 * 128 + Ticket::col(warp % 4, lane);
#pragma unroll
                for (unsigned i = 0; i < 8; ++i) winners[slot].digest[i] = digest[i];
            } else atomicExch(state + 1, 1u);
        }
    }
};

template<bool Store>
struct Raw {
    int* d;
    unsigned m, n;
    __device__ void checkpoint(gemm::Accumulator&, unsigned, unsigned, unsigned) {}
    __device__ void finish(gemm::Accumulator& acc, unsigned bm, unsigned bn, unsigned lane, unsigned warp) {
        if constexpr (Store) {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
#pragma unroll
                    for (unsigned e = 0; e < 4; ++e)
                        d[bm + Geometry::row(warp, i, lane, e) +
                          size_t(bn + Geometry::col(warp, j, lane, e)) * m] = acc[i][j].word[e];
        } else {
            // ptxas removes otherwise unobserved MMA even from volatile PTX.
            // Keep one checksum/thread, not a full D matrix. Report this sink
            // explicitly in measurements; never benchmark eliminated work.
            unsigned checksum = 0;
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
#pragma unroll
                    for (unsigned e = 0; e < 4; ++e)
                        checksum ^= unsigned(acc[i][j].word[e]);
            reinterpret_cast<unsigned*>(d)[logical_position(bm, bn, n)] = checksum;
        }
    }
};

template<bool Store>
__device__ void raw(const signed char* a, const signed char* b, int* d, unsigned m, unsigned n, unsigned k) {
    if (!m || !n || m % Geometry::rows || n % Geometry::cols || !k || k % R::step) return;
#if IRIS_NVIDIA_TILE_ROWS == 256 || IRIS_NVIDIA_TILE_COLS == 256
    extern __shared__ __align__(16) unsigned char shared[];
#else
    __shared__ __align__(16) unsigned char shared[R::shared_bytes];
#endif
    Raw<Store> consumer{d, m, n};
    gemm::run<R>(a, b, m, n, k, shared, consumer);
}

template<bool Diagnostic>
__device__ void fused(const signed char* a, const signed char* b, unsigned m, unsigned n, unsigned k,
                      const unsigned* key, const unsigned* target, Winner* winners,
                      unsigned* state, unsigned capacity, unsigned* diagnostic) {
    if (!m || !n || m % Geometry::rows || n % Geometry::cols || !k || k % 128) return;
#if IRIS_NVIDIA_TILE_ROWS == 256 || IRIS_NVIDIA_TILE_COLS == 256
    extern __shared__ __align__(16) unsigned char shared[];
#else
    __shared__ __align__(16) unsigned char shared[R::shared_bytes];
#endif
    Pearl<Diagnostic> consumer{};
    consumer.key = key; consumer.target = target; consumer.winners = winners;
    consumer.state = state; consumer.capacity = capacity; consumer.diagnostic = diagnostic;
    consumer.n = n;
    gemm::run<R>(a, b, m, n, k, shared, consumer);
}
} // namespace tnn::pearl::gpu::nvidia

using namespace tnn::pearl::gpu::nvidia;

// Study host reads this symbol before launching; no environment-dependent ABI.
extern "C" __device__ __constant__ unsigned iris_launch_config[4] = {
    Geometry::rows, Geometry::cols, R::threads,
    Geometry::threads == 256 ? R::shared_bytes : 0
};

// Same packed argument contract as the existing production Pearl adapters.
#define PEARL_NV_FUSED(NAME, DIAGNOSTIC) \
extern "C" __global__ __launch_bounds__(R::threads) void NAME( \
    const signed char* a, const signed char* b, int*, unsigned m, unsigned n, unsigned k, \
    unsigned, unsigned, unsigned, const unsigned* key, const unsigned* target, \
    Winner* winners, unsigned* state, unsigned capacity, unsigned* diagnostic) { \
    fused<DIAGNOSTIC>(a, b, m, n, k, key, target, winners, state, capacity, diagnostic); \
}
PEARL_NV_FUSED(pearl_iris_fused, false)
PEARL_NV_FUSED(pearl_iris_diagnostic, true)
#undef PEARL_NV_FUSED

#define PEARL_NV_RAW(NAME, STORE) \
extern "C" __global__ __launch_bounds__(R::threads) void NAME( \
    const signed char* a, const signed char* b, int* d, unsigned m, unsigned n, unsigned k, \
    unsigned, unsigned, unsigned) { raw<STORE>(a, b, d, m, n, k); }
PEARL_NV_RAW(pearl_iris_raw, true)
PEARL_NV_RAW(pearl_iris_raw_checksum, false)
#undef PEARL_NV_RAW
