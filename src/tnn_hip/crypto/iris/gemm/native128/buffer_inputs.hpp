#pragma once

#include "../../../../iris/rt/bounded_buffer_load.hpp"

namespace tnn::hip::iris::gemm::native128 {

// Packed A[M,K], B[K,N], 128x128x32 tile, four wave32s. This input mapping
// belongs to the recipe, not the architecture-neutral buffer primitive.
struct LinearBLayout128 {
    IRIS_HOST_DEVICE_INLINE static constexpr size_t base(unsigned bn, unsigned k) {
        return size_t(bn) * k;
    }
    IRIS_HOST_DEVICE_INLINE static constexpr unsigned lane_offset(unsigned row, unsigned k_offset,
                                                                   unsigned k) {
        return row * k + k_offset;
    }
    IRIS_HOST_DEVICE_INLINE static constexpr unsigned k_stride(unsigned) { return 32; }
};

struct K32PanelBLayout128 {
    IRIS_HOST_DEVICE_INLINE static constexpr size_t base(unsigned bn, unsigned k) {
        return size_t(bn / 128) * k * 128;
    }
    IRIS_HOST_DEVICE_INLINE static constexpr unsigned lane_offset(unsigned row, unsigned k_offset,
                                                                   unsigned) {
        return row * 32 + k_offset;
    }
    IRIS_HOST_DEVICE_INLINE static constexpr unsigned k_stride(unsigned) { return 4096; }
};

template <class Load = ::iris::hip::BoundedBufferLoad128<::iris::hip::Gfx1100ByteBuffer>,
          class BLayout = LinearBLayout128>
struct Gfx1100BufferInputs128 {
    using I4 = ::iris::hip::BufferDword4;
    I4 resource_a, resource_b;
    unsigned offset_a[2], offset_b[2];
    unsigned stride_a;
    unsigned stride_b;

    IRIS_DEVICE_INLINE static I4 resource(const int8_t* pointer, unsigned bytes)
    {
        return ::iris::hip::Gfx1100ByteBuffer::resource(pointer, bytes);
    }

    IRIS_DEVICE_INLINE Gfx1100BufferInputs128(
        const int8_t* a, const int8_t* b, unsigned bm, unsigned bn,
        unsigned m, unsigned n, unsigned k, unsigned lane, unsigned wave)
        : resource_a(resource(a + bm, m * k - bm)),
          resource_b(resource(b + BLayout::base(bn, k),
                              unsigned(size_t(n) * k - BLayout::base(bn, k)))),
          stride_a(m), stride_b(BLayout::k_stride(k))
    {
#pragma unroll
        for (unsigned i = 0; i < 2; ++i) {
            offset_a[i] = (lane % 8) * 16 + (wave * 8 + lane / 8 + i * 4) * m;
            offset_b[i] = BLayout::lane_offset(wave * 32 + lane / 2 + i * 16,
                                                (lane % 2) * 16, k);
        }
    }

    IRIS_DEVICE_INLINE I4 a(unsigned tile, unsigned vector) const
    {
        return Load::load(resource_a, offset_a[vector] + tile * 32 * stride_a);
    }

    IRIS_DEVICE_INLINE I4 b(unsigned tile, unsigned vector) const
    {
        return Load::load(resource_b, offset_b[vector] + tile * stride_b);
    }
};

} // namespace tnn::hip::iris::gemm::experimental
