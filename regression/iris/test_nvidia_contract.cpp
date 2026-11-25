#include <tnn_hip/crypto/iris/gemm/nvidia/contract.hpp>
#include <tnn_hip/crypto/iris/gemm/nvidia/packed_layout.hpp>
#include <tnn_hip/crypto/pearl/nvidia/ownership.hpp>
#include <array>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace gemm = tnn::hip::iris::gemm::nvidia;
using Atom = gemm::I8M16N8K32;
using Ticket = tnn::pearl::gpu::nvidia::Ticket;

void require(bool pass) {
    if (!pass) throw std::runtime_error("NVIDIA fragment/ticket contract mismatch");
}

int main() {
    // Enumerate physical K32 slabs independently of the address expression.
    using Packing = gemm::Interleaved32;
    uint64_t address = 0;
    for (unsigned slab = 0; slab < 4; ++slab)
        for (unsigned row = 0; row < 256; ++row)
            for (unsigned column = 0; column < 32; ++column)
                require(Packing::offset(row, slab * 32 + column, 256) == address++);
    require(Packing::offset(525311, 8191, 525312) == uint64_t(525312) * 8192 - 1);
    require(Packing::offset(525311, 8191, 525312) > UINT32_MAX);
    std::array<unsigned, 128> packed_fragments{};
    for (unsigned m = 0; m < 4; ++m)
        for (unsigned n = 0; n < 8; ++n)
            for (unsigned e = 0; e < 4; ++e)
                ++packed_fragments[Packing::accumulator(m, n, e)];
    for (unsigned count : packed_fragments) require(count == 1);

    std::array<unsigned, 512> a{};
    std::array<unsigned, 256> b{};
    std::array<unsigned, 128> d{};
    for (unsigned lane = 0; lane < 32; ++lane) {
        for (unsigned byte = 0; byte < 16; ++byte) {
            // Independent flattened CuTe/PTX coordinate expression.
            const unsigned flat = (lane % 4) * 64 + lane / 4 +
                                  (byte % 4) * 16 + (byte / 4 % 2) * 8 + byte / 8 * 256;
            const unsigned row = Atom::a_row(lane, byte), k = Atom::a_k(lane, byte);
            require(row < 16 && k < 32 && row + k * 16 == flat);
            ++a[row + k * 16];
        }
        for (unsigned byte = 0; byte < 8; ++byte) {
            const unsigned flat = lane % 4 * 32 + lane / 4 + byte % 4 * 8 + byte / 4 * 128;
            const unsigned k = Atom::b_k(lane, byte), col = Atom::b_col(lane);
            require(k < 32 && col < 8 && col + k * 8 == flat);
            ++b[col + k * 8];
        }
        for (unsigned e = 0; e < 4; ++e) {
            const auto row = Atom::row(lane, e), col = Atom::col(lane, e);
            require(row < 16 && col < 8);
            ++d[row * 8 + col];
        }
    }
    for (auto value : a) require(value == 1);
    for (auto value : b) require(value == 1);
    for (auto value : d) require(value == 1);

    std::array<unsigned, 128 * 128> coverage{};
    for (unsigned warp = 0; warp < 4; ++warp)
        for (unsigned lane = 0; lane < 32; ++lane)
            for (unsigned i = 0; i < 4; ++i)
                for (unsigned j = 0; j < 8; ++j)
                    for (unsigned e = 0; e < 4; ++e) {
                        const auto row = gemm::Tile128::row(warp, i, lane, e);
                        const auto col = gemm::Tile128::col(warp, j, lane, e);
                        require(row < 128 && col < 128);
                        ++coverage[row * 128 + col];
                    }
    for (auto value : coverage) require(value == 1);

    // Larger physical CTA: every output and logical ticket must remain unique.
    std::array<unsigned, 256 * 128> large_coverage{};
    std::array<unsigned, 256> ticket_coverage{};
    for (unsigned warp = 0; warp < 8; ++warp) {
        for (unsigned lane = 0; lane < 32; ++lane) {
            const unsigned row = warp / 4 * 128 + Ticket::row(warp % 4, lane);
            const unsigned col = Ticket::col(warp % 4, lane);
            const unsigned canonical = row / 128 * 128 + col / 64 * 64 +
                                       row % 128 / 16 * 32 + col % 64 / 4 * 16 + row % 16;
            require(canonical < ticket_coverage.size());
            ++ticket_coverage[canonical];
            for (unsigned i = 0; i < 4; ++i)
                for (unsigned j = 0; j < 8; ++j)
                    for (unsigned e = 0; e < 4; ++e) {
                        const auto r = gemm::Tile256x128::row(warp, i, lane, e);
                        const auto c = gemm::Tile256x128::col(warp, j, lane, e);
                        require(r < 256 && c < 128);
                        require(r == warp / 4 * 128 + gemm::Tile128::row(warp % 4, i, lane, e));
                        require(c == gemm::Tile128::col(warp % 4, j, lane, e));
                        ++large_coverage[r * 128 + c];
                    }
        }
    }
    for (auto value : large_coverage) require(value == 1);
    for (auto value : ticket_coverage) require(value == 1);

    // The orthogonal geometry is a transpose of which logical region expands,
    // not a transpose of the matrix values or the Pearl proof coordinates.
    std::array<unsigned, 128 * 256> wide_coverage{};
    for (unsigned warp=0; warp<8; ++warp)
        for (unsigned lane=0; lane<32; ++lane)
            for (unsigned i=0; i<4; ++i)
                for (unsigned j=0; j<8; ++j)
                    for (unsigned e=0; e<4; ++e) {
                        const auto row=gemm::Tile128x256::row(warp,i,lane,e);
                        const auto col=gemm::Tile128x256::col(warp,j,lane,e);
                        require(row<128 && col<256);
                        ++wide_coverage[row*256+col];
                    }
    for (auto value : wide_coverage) require(value==1);

    for (unsigned rows : {1u,2u,3u,4u,16u,24u,32u})
        for (unsigned cols : {1u,3u,16u,96u}) {
            std::array<unsigned,32*96> visited{};
            for (unsigned block=0; block<rows*cols; ++block) {
                const auto row=gemm::GroupedRows<16>::row(block,rows,cols);
                const auto col=gemm::GroupedRows<16>::col(block,rows,cols);
                require(row<rows && col<cols);
                ++visited[row*cols+col];
            }
            for (unsigned index=0; index<rows*cols; ++index) require(visited[index]==1);
        }

    bool mutation_detected = false;
    for (unsigned pattern = 0; pattern < 3; ++pattern) {
        std::array<uint32_t, 128 * 128> matrix{};
        for (unsigned index = 0; index < matrix.size(); ++index) {
            uint32_t x = index + 0x9e3779b9u;
            x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15;
            matrix[index] = pattern == 0 ? x : pattern == 1 ? uint32_t(index == 17 * 128 + 31) : 0;
        }
        for (unsigned warp = 0; warp < 4; ++warp) {
            uint32_t values[2][32]{};
            for (unsigned half = 0; half < 2; ++half)
                for (unsigned lane = 0; lane < 32; ++lane)
                    for (unsigned i = 0; i < 4; ++i)
                        for (unsigned j = 0; j < 8; ++j)
                            for (unsigned e = 0; e < 2; ++e)
                                values[half][lane] ^= matrix[
                                    gemm::Tile128::row(warp, i, lane, half * 2 + e) * 128 +
                                    gemm::Tile128::col(warp, j, lane, half * 2 + e)];
            for (unsigned lane = 0; lane < 32; ++lane) {
                uint32_t expected = 0;
                const unsigned row = Ticket::row(warp, lane), col = Ticket::col(warp, lane);
                for (unsigned r = 0; r < 4; ++r)
                    for (unsigned c = 0; c < 32; ++c)
                        expected ^= matrix[(row + r * 32) * 128 + col + c / 4 * 8 + c % 4];
                const auto half = Ticket::row_half(lane), source = Ticket::source_lane(lane);
                require((values[half][source] ^ values[half][source ^ 1]) == expected);
                mutation_detected |= (values[half][source] ^ values[half][source ^ 2]) != expected;
            }
        }
    }
    require(mutation_detected);
    // The swizzle must be a bijection and keep each 16-byte async copy intact.
    using Swizzled = gemm::Recipe<64, 2, true, true>;
    std::array<unsigned, 128 * 64> shared_coverage{};
    for (unsigned byte = 0; byte < shared_coverage.size(); ++byte) {
        const unsigned mapped = Swizzled::offset(byte);
        require(mapped < shared_coverage.size());
        require(mapped % 16 == byte % 16);
        require(Swizzled::offset(mapped) == byte);
        ++shared_coverage[mapped];
    }
    for (unsigned count : shared_coverage) require(count == 1);
    require(int(int8_t(-128)) * 127 == -16256);
    static_assert(gemm::Recipe<64, 2>::shared_bytes == 32768);
    static_assert(gemm::Recipe<64, 3, true, true, gemm::Tile256x128>::shared_bytes == 73728);
    static_assert(gemm::Recipe<64, 3, true, true, gemm::Tile128x256>::shared_bytes == 73728);
    std::cout << "PASS: SM89 host mapping, full tile coverage, ticket reduction and mutation checks (not GPU execution)\n";
}
