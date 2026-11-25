#pragma once
#include "contract.hpp"

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ != 890
#error "This initial NVIDIA Iris kernel is compile-targeted only for SM89"
#endif

namespace tnn::hip::iris::gemm::nvidia {

struct AFragment { unsigned word[4]; };
struct BFragment { unsigned word[2]; };
struct CFragment { int word[4]; };
using Accumulator = CFragment[4][8];

__device__ __forceinline__ void mma(const AFragment& a, const BFragment& b, CFragment& c) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
        : "+r"(c.word[0]), "+r"(c.word[1]), "+r"(c.word[2]), "+r"(c.word[3])
        : "r"(a.word[0]), "r"(a.word[1]), "r"(a.word[2]), "r"(a.word[3]),
          "r"(b.word[0]), "r"(b.word[1]));
}

__device__ __forceinline__ void copy16(unsigned char* destination, const signed char* source) {
    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(destination));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(source) : "memory");
}

template<class R>
__device__ __forceinline__ void stage(const signed char* a, const signed char* b,
                                     unsigned m, unsigned k, unsigned bm, unsigned bn,
                                     unsigned base, unsigned char* shared) {
    // Stage A and B independently: rectangular tiles reuse B across more rows.
#pragma unroll
    for (unsigned index = threadIdx.x * 16; index < R::Tile::rows * R::step; index += R::threads * 16) {
        const auto* pa = R::packed_a
            ? a + size_t(bm + index / R::step) * k + base + index % R::step
            : a + bm + index % 128 + size_t(base + index / 128) * m;
        const unsigned destination = R::offset(index);
        if constexpr (R::stages > 1) {
            copy16(shared + destination, pa);
        } else {
            *reinterpret_cast<uint4*>(shared + destination) = *reinterpret_cast<const uint4*>(pa);
        }
    }

#pragma unroll
    for (unsigned index = threadIdx.x * 16; index < R::Tile::cols * R::step; index += R::threads * 16) {
        const auto* pb = b + size_t(bn + index / R::step) * k + base + index % R::step;
        auto* destination = shared + R::Tile::rows * R::step + R::offset(index);
        if constexpr (R::stages > 1)
            copy16(destination, pb);
        else
            *reinterpret_cast<uint4*>(destination) = *reinterpret_cast<const uint4*>(pb);
    }
    if constexpr (R::stages > 1)
        asm volatile("cp.async.commit_group;" ::: "memory");
}

template<class R, class Consumer>
__device__ __forceinline__ void run(const signed char* a, const signed char* b,
                                   unsigned m, unsigned n, unsigned k,
                                   unsigned char* shared, Consumer& consumer) {
    const unsigned lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const unsigned tile_rows = m / R::Tile::rows, tile_cols = n / R::Tile::cols;
    const unsigned bm = R::Traversal::row(blockIdx.x, tile_rows, tile_cols) * R::Tile::rows;
    const unsigned bn = R::Traversal::col(blockIdx.x, tile_rows, tile_cols) * R::Tile::cols;
    Accumulator accum{};

    if constexpr (R::stages == 1) {
        stage<R>(a, b, m, k, bm, bn, 0, shared);
    } else {
#pragma unroll
        for (unsigned s = 0; s < R::stages - 1; ++s) {
            if (s * R::step < k)
                stage<R>(a, b, m, k, bm, bn, s * R::step, shared + s * R::stage_bytes);
            else
                asm volatile("cp.async.commit_group;" ::: "memory");
        }
    }
    for (unsigned base = 0; base < k; base += R::step) {
        if constexpr (R::stages > 1)
            asm volatile("cp.async.wait_group %0;" :: "n"(R::stages - 2) : "memory");
        __syncthreads();
        const unsigned bank = (base / R::step % R::stages) * R::stage_bytes;
        const auto* sa = shared + bank;
        const auto* sb = sa + R::Tile::rows * R::step;
        if constexpr (R::stages > 1) {
            const unsigned next = base + (R::stages - 1) * R::step;
            if (next < k)
                stage<R>(a, b, m, k, bm, bn, next,
                         shared + ((next / R::step) % R::stages) * R::stage_bytes);
            else
                // Empty groups preserve the wait distance while draining the pipeline.
                asm volatile("cp.async.commit_group;" ::: "memory");
        }

#pragma unroll
        for (unsigned half = 0; half < R::step; half += 32) {
            AFragment af[4]{};
            BFragment bf[8]{};
            if constexpr (R::packed_a) {
#pragma unroll
                for (unsigned i = 0; i < 4; ++i) {
                    const unsigned row = R::Tile::row(warp, i, 0, 0);
                    if constexpr (R::matrix_loads) {
                        // Four 8x8 b16 matrices form the documented 16x32 INT8 A atom.
                        const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                            sa + R::offset((row + lane % 16) * R::step + half + lane / 16 * 16)));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                            : "=r"(af[i].word[0]), "=r"(af[i].word[1]), "=r"(af[i].word[2]), "=r"(af[i].word[3])
                            : "r"(address));
                    } else {
#pragma unroll
                        for (unsigned word = 0; word < 4; ++word)
                            af[i].word[word] = *reinterpret_cast<const unsigned*>(sa +
                                (row + I8M16N8K32::a_row(lane, word * 4)) * R::step +
                                half + I8M16N8K32::a_k(lane, word * 4));
                    }
                }
#pragma unroll
                for (unsigned j = 0; j < 8; ++j) {
                    const unsigned col = R::Tile::col(warp, j, 0, 0);
                    if constexpr (R::matrix_loads) {
                        const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(
                            sb + R::offset((col + lane % 8) * R::step + half + (lane / 8 % 2) * 16)));
                        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                            : "=r"(bf[j].word[0]), "=r"(bf[j].word[1]) : "r"(address));
                    } else {
#pragma unroll
                        for (unsigned word = 0; word < 2; ++word)
                            bf[j].word[word] = *reinterpret_cast<const unsigned*>(sb +
                                (col + I8M16N8K32::b_col(lane)) * R::step +
                                half + I8M16N8K32::b_k(lane, word * 4));
                    }
                }
            } else {
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
#pragma unroll
                for (unsigned byte = 0; byte < 16; ++byte) {
                    const unsigned row = warp % 2 * 16 + i * 32 + I8M16N8K32::a_row(lane, byte);
                    af[i].word[byte / 4] |= unsigned(sa[(half + I8M16N8K32::a_k(lane, byte)) * 128 + row]) << (byte % 4 * 8);
                }
#pragma unroll
            for (unsigned j = 0; j < 8; ++j)
#pragma unroll
                for (unsigned byte = 0; byte < 8; ++byte) {
                    const unsigned col = warp / 2 * 64 + j * 8 + I8M16N8K32::b_col(lane);
                    bf[j].word[byte / 4] |= unsigned(sb[col * R::step + half + I8M16N8K32::b_k(lane, byte)]) << (byte % 4 * 8);
                }
            }
#pragma unroll
            for (unsigned i = 0; i < 4; ++i)
#pragma unroll
                for (unsigned j = 0; j < 8; ++j)
                    mma(af[i], bf[j], accum[i][j]);
        }
        consumer.checkpoint(accum, base + R::step, lane, warp);
        // Retire all readers before either bank can be overwritten.
        __syncthreads();
        if constexpr (R::stages == 1) {
            if (base + R::step < k)
                stage<R>(a, b, m, k, bm, bn, base + R::step, shared);
        }
    }
    consumer.finish(accum, bm, bn, lane, warp);
}

} // namespace tnn::hip::iris::gemm::nvidia
