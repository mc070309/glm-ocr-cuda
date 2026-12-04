#pragma once

#include "glmocr/common.hpp"
#include <cstddef>
#include <cstdint>

namespace glmocr {

constexpr size_t mxfp8_sf_bytes(int32_t rows, int32_t cols) noexcept {
    const size_t m_tiles = (static_cast<size_t>(rows) + 127) / 128;
    const size_t k_tiles = (static_cast<size_t>(cols) / 32 + 3) / 4;
    return m_tiles * k_tiles * 512ULL;
}

__device__ __host__ __forceinline__ size_t mxfp8_sf_offset(
    int32_t row, int32_t kb, int32_t k_tiles) noexcept {
    const size_t tm = static_cast<size_t>(row >> 7);
    const size_t tk = static_cast<size_t>(kb >> 2);
    const size_t lm = static_cast<size_t>(row & 127);
    const size_t lk = static_cast<size_t>(kb & 3);
    const size_t b0 = lm & 31;
    const size_t b1 = lm >> 5;
    return ((tm * static_cast<size_t>(k_tiles) + tk) * 512ULL) + (b0 * 16ULL) + (b1 * 4ULL) + lk;
}

__device__ __forceinline__ uint8_t mxfp8_amax_to_ue8m0(float amax) {
    if (amax <= 0.0f) return 127u;
    const float raw = amax * (1.0f / 448.0f);
    const uint32_t bits = __float_as_uint(raw);
    const uint32_t exp = (bits >> 23) & 0xFFu;
    const uint32_t mant = bits & 0x7FFFFFu;
    const uint32_t e = exp + (mant != 0u ? 1u : 0u);
    return static_cast<uint8_t>(e < 254u ? e : 254u);
}

__device__ __forceinline__ float mxfp8_ue8m0_to_scale(uint8_t e) {
    return __uint_as_float(static_cast<uint32_t>(e) << 23);
}

__device__ __forceinline__ float mxfp8_ue8m0_to_inv_scale(uint8_t e) {
    const uint32_t inv_e = (e <= 254u) ? (254u - static_cast<uint32_t>(e)) : 0u;
    return __uint_as_float(inv_e << 23);
}

void launch_quantize_bf16_to_mxfp8(
    const bf16*  x,
    fp8_e4m3*    out_q,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      cols,
    cudaStream_t stream);

void quantize_weight_bf16_to_mxfp8(
    const bf16*  w_bf16,
    fp8_e4m3*    w_fp8,
    uint8_t*     w_sf,
    int32_t      rows,
    int32_t      cols,
    cudaStream_t stream);

void launch_mxfp8_zero_pad_rows(
    fp8_e4m3*    out_q,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      cols,
    cudaStream_t stream);

} // namespace glmocr
