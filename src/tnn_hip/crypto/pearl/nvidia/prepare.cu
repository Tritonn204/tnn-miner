#include <cuda_runtime.h>
#include <cstdint>
#include "src/tnn_hip/crypto/iris/gemm/nvidia/packed_layout.hpp"

using Packing = tnn::hip::iris::gemm::nvidia::Interleaved32;
extern "C" __device__ __constant__ unsigned pearl_nvidia_prepare_layout = Packing::id;

// Use the exact shared seed/Merkle/noise implementation. The CPU-test guard
// also suppresses HIP type shims and AMD-only experimental preparation kernels.
#define PEARL_PREP_CPU
#include "src/tnn_hip/crypto/pearl/pearl_prepare.hip"
#include "src/tnn_hip/crypto/pearl/pearl_batch_prepare.hip"

// CUTLASS consumes interleaved K32 vectors (unlike the AMD recipe).
// Generate each row's rank-128 factors once, then emit packed K groups directly;
// do not materialize a column-major operand and transpose it afterward.
extern "C" __global__ void pearl_nvidia_batch_materialize(
    const int8_t* patches, const uint8_t* seeds, const uint32_t* pairs,
    uint32_t* operand, uint32_t rows, uint32_t k, uint32_t first) {

    const unsigned attempt = first + blockIdx.y;
    patches += size_t(attempt) * 32;
    seeds += size_t(attempt) * 32;
    pairs += size_t(attempt) * k * 2;
    operand += size_t(blockIdx.y) * rows * k / 4;

    __shared__ int8_t factors[128][32];
    const unsigned tid = threadIdx.x;
    const unsigned row_base = blockIdx.x * 32;
    const unsigned row = tid % 32;
    const unsigned chunk = tid / 32;
    uint32_t hash[16];
    pearl_prepare::random((row_base + row) * 4 + chunk, seeds, true, false, hash);

    #pragma unroll
    for (unsigned i = 0; i < 32; ++i)
        factors[chunk * 32 + i][row] =
            int8_t(int((hash[i / 4] >> (8 * (i % 4))) & 63) - 32);
    __syncthreads();

    // Consecutive lanes write consecutive words. Integer addressing is widened
    // before multiplication so the output layout itself is safe above 4 GiB.
    for (size_t word = tid; word < size_t(32) * k / 4; word += 128) {
        const unsigned local_row = unsigned(word % 256) / 8;
        const unsigned col = unsigned(word / 256) * 32 + unsigned(word % 8) * 4;
        uint32_t packed = 0;

        #pragma unroll
        for (unsigned lane = 0; lane < 4; ++lane) {
            const unsigned column = col + lane;
            const int base = row_base + local_row == 0 && column < 19
                ? int(patches[column]) : PEARL_BASE_VALUE;
            const int value = base + int(factors[pairs[column * 2]][local_row])
                                  - int(factors[pairs[column * 2 + 1]][local_row]);
            packed |= uint32_t(uint8_t(value)) << (lane * 8);
        }
        operand[Packing::offset(row_base + local_row, col, rows) / 4] = packed;
    }
}

// B is generated once per immutable job. Walk physical storage consecutively;
// keep the committed base matrix in its original row-vector representation.
extern "C" __global__ void pearl_nvidia_materialize_b(
    const int8_t* base, const int8_t* dense, const uint32_t* pairs,
    int8_t* operand, uint32_t rows, uint32_t k, uint32_t) {
    for (size_t index = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
         index < size_t(rows) * k; index += size_t(gridDim.x) * blockDim.x) {
        const size_t slab = index / (size_t(rows) * 32);
        const size_t within = index % (size_t(rows) * 32);
        const unsigned row = unsigned(within / 32);
        const unsigned col = unsigned(slab * 32 + within % 32);
        operand[index] = int8_t(int(base[size_t(row) * k + col])
            + int(dense[size_t(row) * 128 + pairs[col * 2]])
            - int(dense[size_t(row) * 128 + pairs[col * 2 + 1]]));
    }
}
