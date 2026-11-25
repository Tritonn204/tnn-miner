#pragma once

#if defined(__CUDACC__) || defined(__CUDACC_RTC__)
#define TNN_NV_MAP_HD __host__ __device__
#else
#define TNN_NV_MAP_HD
#endif

namespace tnn::pearl::gpu::nvidia {

struct Ticket {
    static TNN_NV_MAP_HD constexpr unsigned row(unsigned warp, unsigned lane) {
        return warp % 2 * 16 + lane % 16;
    }
    static TNN_NV_MAP_HD constexpr unsigned col(unsigned warp, unsigned lane) {
        return warp / 2 * 64 + lane / 16 * 4;
    }
    static TNN_NV_MAP_HD constexpr unsigned source_lane(unsigned lane) {
        return lane % 8 * 4 + lane / 16 * 2;
    }
    static TNN_NV_MAP_HD constexpr unsigned row_half(unsigned lane) { return lane % 16 / 8; }
};

} // namespace tnn::pearl::gpu::nvidia

#undef TNN_NV_MAP_HD
