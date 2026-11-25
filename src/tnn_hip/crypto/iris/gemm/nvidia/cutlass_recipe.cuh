#pragma once

#include <cutlass/gemm/device/gemm.h>
#include <cutlass/epilogue/thread/linear_combination.h>
#include "packed_layout.hpp"

namespace tnn::hip::iris::gemm::nvidia {

// Shape and scheduling traits are independent of the consumer (Pearl or raw).
// This first AOT specialization deliberately retains the qualified SM89 recipe.
template<int Group>
struct CutlassGroupedSwizzle : cutlass::gemm::threadblock::GemmIdentityThreadblockSwizzle<1> {
    CUTLASS_HOST_DEVICE
    static int get_log_tile(cutlass::gemm::GemmCoord shape) {
        int log = 0;
        while ((1 << (log + 1)) <= Group && (1 << (log + 1)) <= shape.n()
               && shape.n() % (1 << (log + 1)) == 0)
            ++log;
        return log;
    }

    // The inherited identity-swizzle helper calls its own static get_log_tile,
    // not this specialization. Keep grid construction and tile decoding paired.
    CUTLASS_HOST_DEVICE
    static dim3 get_grid_shape(cutlass::gemm::GemmCoord shape) {
        const int log = get_log_tile(shape);
        return dim3(shape.m() << log, shape.n() >> log, shape.k());
    }
};

template<int Rows = 256, int Columns = 128, int Stages = 3, int Group = 32>
struct CutlassRecipe {
    static_assert(Rows % 128 == 0 && Columns % 128 == 0);
    static_assert(Stages >= 3, "Only qualified async pipeline depths are exposed");
    static constexpr int rows = Rows;
    static constexpr int columns = Columns;
    static constexpr int group = Group;
    using Packing = Interleaved32;
    using LayoutA = cutlass::layout::ColumnMajorInterleaved<32>;
    using LayoutB = cutlass::layout::RowMajorInterleaved<32>;
    using LayoutC = cutlass::layout::ColumnMajorInterleaved<32>;
    using Swizzle = CutlassGroupedSwizzle<Group>;
    using ParentKernel = typename cutlass::gemm::kernel::DefaultGemm<
        int8_t, LayoutA, 16,
        int8_t, LayoutB, 16,
        int32_t, LayoutC,
        int32_t, cutlass::arch::OpClassTensorOp, cutlass::arch::Sm80,
        cutlass::gemm::GemmShape<Rows, Columns, 64>,
        cutlass::gemm::GemmShape<64, 64, 64>,
        cutlass::gemm::GemmShape<16, 8, 32>,
        cutlass::epilogue::thread::LinearCombination<int32_t, 2, int32_t, int32_t>,
        Swizzle, Stages, false, cutlass::arch::OpMultiplyAddSaturate,
        cutlass::gemm::SharedMemoryClearOption::kNone>::GemmKernel;
    struct Gemm { using GemmKernel = ParentKernel; };
    using Mma = typename ParentKernel::Mma;
};

} // namespace tnn::hip::iris::gemm::nvidia
