#pragma once

#include <cstdint>

#if defined(__CUDACC__)
#define IRIS_PACKED_HD __host__ __device__
#else
#define IRIS_PACKED_HD
#endif

namespace tnn::hip::iris::gemm::nvidia {

// Physical storage for logical row vectors with K elements. Both A[M,K]
// and transposed B[N,K] use this address function. Logical proof data does not.
struct Interleaved32 {
    static constexpr unsigned id = 32;
    static constexpr unsigned interleave = 32;

    IRIS_PACKED_HD static constexpr uint64_t offset(unsigned row, unsigned k,
                                                   unsigned rows) {
        return uint64_t(k / interleave) * rows * interleave
             + uint64_t(row) * interleave + k % interleave;
    }

    // CUTLASS's interleaved DefaultMma stores instruction fragments in
    // row-major order. Each m16n8 atom contributes four values per lane.
    IRIS_PACKED_HD static constexpr unsigned accumulator(unsigned m, unsigned n,
                                                        unsigned element) {
        return (n + m * 8) * 4 + element;
    }
};

} // namespace tnn::hip::iris::gemm::nvidia

#undef IRIS_PACKED_HD
