#pragma once

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define TNN_NV_MAP_HD __host__ __device__
#else
#define TNN_NV_MAP_HD
#endif

namespace tnn::hip::iris::gemm::nvidia {

// PTX dense mma.m16n8k32, signed bytes, nonsaturating int32 accumulation.
// Coordinates are element coordinates, not byte offsets into opaque fragments.
struct I8M16N8K32 {
    static TNN_NV_MAP_HD constexpr unsigned a_row(unsigned lane, unsigned byte) {
        return lane / 4 + (byte / 4 % 2) * 8;
    }
    static TNN_NV_MAP_HD constexpr unsigned a_k(unsigned lane, unsigned byte) {
        return lane % 4 * 4 + byte % 4 + byte / 8 * 16;
    }
    static TNN_NV_MAP_HD constexpr unsigned b_k(unsigned lane, unsigned byte) {
        return lane % 4 * 4 + byte % 4 + byte / 4 * 16;
    }
    static TNN_NV_MAP_HD constexpr unsigned b_col(unsigned lane) { return lane / 4; }
    static TNN_NV_MAP_HD constexpr unsigned row(unsigned lane, unsigned element) {
        return lane / 4 + element / 2 * 8;
    }
    static TNN_NV_MAP_HD constexpr unsigned col(unsigned lane, unsigned element) {
        return lane % 4 * 2 + element % 2;
    }
};

struct Tile128 {
    static constexpr unsigned rows = 128;
    static constexpr unsigned cols = 128;
    static constexpr unsigned threads = 128;

    static TNN_NV_MAP_HD constexpr unsigned row(unsigned warp, unsigned atom, unsigned lane, unsigned element) {
        return warp % 2 * 16 + atom * 32 + I8M16N8K32::row(lane, element);
    }
    static TNN_NV_MAP_HD constexpr unsigned col(unsigned warp, unsigned atom, unsigned lane, unsigned element) {
        return warp / 2 * 64 + atom * 8 + I8M16N8K32::col(lane, element);
    }
};

// Two logical 128-row regions share one staged B operand. Each warp retains
// its accumulator layout, so consumers need not change their reduction order.
struct Tile256x128 {
    static constexpr unsigned rows = 256;
    static constexpr unsigned cols = 128;
    static constexpr unsigned threads = 256;

    static TNN_NV_MAP_HD constexpr unsigned row(unsigned warp, unsigned atom, unsigned lane, unsigned element) {
        return warp / 4 * 128 + Tile128::row(warp % 4, atom, lane, element);
    }

    static TNN_NV_MAP_HD constexpr unsigned col(unsigned warp, unsigned atom, unsigned lane, unsigned element) {
        return Tile128::col(warp % 4, atom, lane, element);
    }
};

// Orthogonal reuse experiment: share A across two logical column regions.
struct Tile128x256 {
    static constexpr unsigned rows = 128;
    static constexpr unsigned cols = 256;
    static constexpr unsigned threads = 256;

    static TNN_NV_MAP_HD constexpr unsigned row(unsigned warp, unsigned atom, unsigned lane, unsigned element) {
        return Tile128::row(warp % 4, atom, lane, element);
    }

    static TNN_NV_MAP_HD constexpr unsigned col(unsigned warp, unsigned atom, unsigned lane, unsigned element) {
        return warp / 4 * 128 + Tile128::col(warp % 4, atom, lane, element);
    }
};

// Group consecutive CTAs along M to reuse each B region before advancing N.
// Clamp to a divisor of the M tile count: no padded or duplicate CTAs.
template<unsigned MaxRows = 1>
struct GroupedRows {
    static_assert(MaxRows && !(MaxRows & (MaxRows - 1)));

    static TNN_NV_MAP_HD constexpr unsigned group(unsigned rows) {
        unsigned result = MaxRows;
        while (result > rows || rows % result) result /= 2;
        return result;
    }

    static TNN_NV_MAP_HD constexpr unsigned row(unsigned block, unsigned rows, unsigned cols) {
        const unsigned span = group(rows);
        return block / (span * cols) * span + block % span;
    }

    static TNN_NV_MAP_HD constexpr unsigned col(unsigned block, unsigned rows, unsigned cols) {
        return block / group(rows) % cols;
    }
};

// Correctness controls, not a claim that this geometry is the performance winner.
template<unsigned KStep = 32, unsigned Stages = 1,
         bool PackedA = false, bool MatrixLoads = false, class Geometry = Tile128,
         class TraversalPolicy = GroupedRows<>>
struct Recipe {
    using Tile = Geometry;
    using Traversal = TraversalPolicy;
    static_assert(KStep == 32 || KStep == 64);
    static_assert(Stages >= 1 && Stages <= 3);
    static constexpr unsigned step = KStep;
    static constexpr unsigned stages = Stages;
    static constexpr unsigned threads = Tile::threads;
    static constexpr unsigned stage_bytes = (Tile::rows + Tile::cols) * step;
    static constexpr unsigned shared_bytes = stages * stage_bytes;
    static constexpr bool packed_a = PackedA;
    static constexpr bool matrix_loads = MatrixLoads;
    static_assert(!MatrixLoads || PackedA);
    static_assert(Tile::threads == 128 || PackedA, "Larger tiles require K-contiguous A");

    // Public CuTe-style XOR swizzle: preserve each aligned 16-byte vector.
    static TNN_NV_MAP_HD constexpr unsigned offset(unsigned linear) {
        if constexpr (MatrixLoads)
            return linear ^ (((linear >> 7) & 3) << 4);
        return linear;
    }
};

} // namespace tnn::hip::iris::gemm::nvidia

#undef TNN_NV_MAP_HD
