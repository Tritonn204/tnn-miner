// Pearl-only finishing pass for canonical CUTLASS checkpoint transcripts.
// No GEMM scheduling or protocol policy belongs in this translation unit.
#include <cuda_runtime.h>
#include <cstdint>

#include "src/tnn_hip/crypto/blake3-inline.hip.inc"

namespace tnn::pearl::gpu::nvidia {

struct CompactWinner {
    uint32_t row;
    uint32_t col;
    uint32_t digest[8];
};

static_assert(sizeof(CompactWinner) == 40);

// Inputs contain one 64-byte transcript per canonical ticket, not full D.
// A distinct seed/result region belongs to every fresh A attempt. The caller
// orders this pass after GEMM on the same stream, without a host-side wait.
template<bool Diagnostic>
__device__ void finish_transcripts(
    const uint32_t* transcripts, uint64_t tickets, uint32_t n,
    const uint32_t* seed, const uint32_t* target,
    CompactWinner* winners, uint32_t* state, uint32_t capacity,
    uint32_t* digests) {

    const uint64_t position = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (position >= tickets)
        return;

    uint32_t digest[8];
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        digest[i] = seed[i];

    blake3_compress_in_place(
        digest, reinterpret_cast<const uint8_t*>(transcripts + position * 16),
        64, 0, CHUNK_START | CHUNK_END | ROOT | (1 << 4));

    if constexpr (Diagnostic) {
        #pragma unroll
        for (unsigned i = 0; i < 8; ++i)
            digests[position * 8 + i] = digest[i];
    }

    // Pool-adjusted bounds and digests are little-endian 256-bit integers.
    // Equality is a winner; compare the most significant word first.
    bool equal = true;
    bool lower = false;
    #pragma unroll
    for (int i = 7; i >= 0; --i) {
        lower |= equal && digest[i] < target[i];
        equal &= digest[i] == target[i];
    }
    if (!lower && !equal)
        return;

    const unsigned slot = atomicAdd(state, 1u);
    if (slot >= capacity) {
        atomicExch(state + 1, 1u);
        return;
    }

    const uint64_t tile = position / 128;
    const unsigned tid = unsigned(position % 128);
    const unsigned warp = tid / 32;
    const unsigned lane = tid % 32;

    winners[slot].row = unsigned(tile / (n / 128)) * 128 +
                        (warp % 2) * 16 + lane % 16;
    winners[slot].col = unsigned(tile % (n / 128)) * 128 +
                        (warp / 2) * 64 + (lane / 16) * 4;
    #pragma unroll
    for (unsigned i = 0; i < 8; ++i)
        winners[slot].digest[i] = digest[i];
}

} // namespace tnn::pearl::gpu::nvidia

extern "C" __global__ void pearl_nvidia_finish(
    const uint32_t* transcripts, uint64_t tickets, uint32_t n,
    const uint32_t* seed, const uint32_t* target, void* winners,
    uint32_t* state, uint32_t capacity) {

    using namespace tnn::pearl::gpu::nvidia;
    finish_transcripts<false>(transcripts, tickets, n, seed, target,
        static_cast<CompactWinner*>(winners), state, capacity, nullptr);
}

// A separate entry point keeps digest stores out of production measurements.
extern "C" __global__ void pearl_nvidia_finish_diagnostic(
    const uint32_t* transcripts, uint64_t tickets, uint32_t n,
    const uint32_t* seed, const uint32_t* target, void* winners,
    uint32_t* state, uint32_t capacity, uint32_t* digests) {

    using namespace tnn::pearl::gpu::nvidia;
    finish_transcripts<true>(transcripts, tickets, n, seed, target,
        static_cast<CompactWinner*>(winners), state, capacity, digests);
}
