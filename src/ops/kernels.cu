#include "glmocr/ops/kernels.hpp"
#include "glmocr/ops/fp8.hpp"

#include <cmath>
#include <stdexcept>

namespace glmocr {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float group8_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    return v;
}

template <int kThreads>
__device__ __forceinline__ float block_reduce_sum(float v) {
    constexpr int kWarps = kThreads / 32;
    __shared__ float smem[kWarps];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    v = warp_sum(v);
    if (lane == 0) smem[wid] = v;
    __syncthreads();
    v = (threadIdx.x < kWarps) ? smem[threadIdx.x] : 0.0f;
    if (wid == 0) v = warp_sum(v);
    if (threadIdx.x == 0) smem[0] = v;
    __syncthreads();
    return smem[0];
}

__device__ __forceinline__ uint2 pack_f4_bf16_u2(float a, float b, float c, float d) {
    __nv_bfloat162 p0 = __floats2bfloat162_rn(a, b);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(c, d);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&p0);
    u.y = *reinterpret_cast<const uint32_t*>(&p1);
    return u;
}

__device__ __forceinline__ uint32_t pack_f4_e4m3_u32(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 p0(make_float2(a, b));
    __nv_fp8x2_e4m3 p1(make_float2(c, d));
    return static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
}

__device__ __forceinline__ float silu_f(float x) {
    return x / (1.0f + __expf(-x));
}

// -----------------------------------------------------------------------------
// Vision Patch Extract (2x2 merge-block order + exact Glm46V mean/std)
// -----------------------------------------------------------------------------
__global__ void vision_patch_extract_kernel(
    const uint8_t* __restrict__ dev_rgb,
    bf16*          __restrict__ patches_out,
    int32_t*       __restrict__ pos_y_out,
    int32_t*       __restrict__ pos_x_out,
    int32_t                     width,
    int32_t                     n_grid_w,   // width / patch_size
    int32_t                     patch_size,
    int32_t                     merge_size) {

    const int p_id = blockIdx.x;
    const int mw   = n_grid_w / merge_size;
    const int blk_area = merge_size * merge_size;
    const int blk_id   = p_id / blk_area;
    const int sub_id   = p_id - blk_id * blk_area;
    const int by       = blk_id / mw;
    const int bx       = blk_id - by * mw;
    const int my       = sub_id / merge_size;
    const int mx       = sub_id - my * merge_size;
    const int py       = by * merge_size + my;
    const int px       = bx * merge_size + mx;

    if (threadIdx.x == 0) {
        pos_y_out[p_id] = py;
        pos_x_out[p_id] = px;
    }

    constexpr float kMean[3] = {0.48145466f, 0.45782750f, 0.40821073f};
    constexpr float kInvStd[3] = {1.0f / 0.26862954f, 1.0f / 0.26130258f, 1.0f / 0.27577711f};
    constexpr float kInv255 = 1.0f / 255.0f;

    const int patch_dim = patch_size * patch_size * 3;
    const int base_y    = py * patch_size;
    const int base_x    = px * patch_size;
    bf16* dst_row = patches_out + static_cast<int64_t>(p_id) * patch_dim;

    for (int idx = threadIdx.x; idx < patch_dim; idx += blockDim.x) {
        const int pix = idx / 3;
        const int c   = idx - pix * 3;
        const int ky  = pix / patch_size;
        const int kx  = pix - ky * patch_size;
        const int64_t src_off = (static_cast<int64_t>(base_y + ky) * width + (base_x + kx)) * 3 + c;
        const float val = (static_cast<float>(dev_rgb[src_off]) * kInv255 - kMean[c]) * kInvStd[c];
        dst_row[idx] = __float2bfloat16_rn(val);
    }
}

// -----------------------------------------------------------------------------
// RMSNorm (BF16 & MXFP8)
// -----------------------------------------------------------------------------
template <int kThreads>
__global__ void rms_norm_bf16_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    bf16*       __restrict__ out,
    int32_t                  dim,
    float                    eps) {
    const int row = blockIdx.x;
    const bf16* xr = x + static_cast<int64_t>(row) * dim;
    bf16*       or_ = out + static_cast<int64_t>(row) * dim;

    float sq = 0.0f;
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float v = __bfloat162float(xr[d]);
        sq += v * v;
    }
    const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float v = __bfloat162float(xr[d]) * rsqrt;
        if (w != nullptr) v *= __bfloat162float(w[d]);
        or_[d] = __float2bfloat16_rn(v);
    }
}

template <int kThreads>
__global__ void rms_norm_mxfp8_vec4_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    fp8_e4m3*   __restrict__ out_fp8,
    uint8_t*    __restrict__ out_sf,
    int32_t                  rows,
    int32_t                  dim,
    int32_t                  k_tiles,
    float                    eps) {

    const int row = blockIdx.x;
    const int col = threadIdx.x * 4;
    const int kb  = threadIdx.x >> 3;
    const int t8  = threadIdx.x & 7;
    const int64_t off = static_cast<int64_t>(row) * dim + col;

    if (row >= rows) {
        *reinterpret_cast<uint32_t*>(out_fp8 + off) = 0u;
        if (t8 == 0) out_sf[mxfp8_sf_offset(row, kb, k_tiles)] = 127u;
        return;
    }

    const uint2 raw = *reinterpret_cast<const uint2*>(x + off);
    const __nv_bfloat162* p = reinterpret_cast<const __nv_bfloat162*>(&raw);
    float2 v01 = __bfloat1622float2(p[0]), v23 = __bfloat1622float2(p[1]);

    const float sq = (v01.x * v01.x + v01.y * v01.y) + (v23.x * v23.x + v23.y * v23.y);
    const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);

    float u0 = v01.x * rsqrt, u1 = v01.y * rsqrt, u2 = v23.x * rsqrt, u3 = v23.y * rsqrt;
    if (w != nullptr) {
        const uint2 rw = *reinterpret_cast<const uint2*>(w + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        u0 *= w01.x; u1 *= w01.y; u2 *= w23.x; u3 *= w23.y;
    }

    const float amax = group8_max(fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
    const uint8_t e  = mxfp8_amax_to_ue8m0(amax);
    const float inv  = mxfp8_ue8m0_to_inv_scale(e);
    *reinterpret_cast<uint32_t*>(out_fp8 + off) = pack_f4_e4m3_u32(u0 * inv, u1 * inv, u2 * inv, u3 * inv);
    if (t8 == 0) out_sf[mxfp8_sf_offset(row, kb, k_tiles)] = e;
}

// -----------------------------------------------------------------------------
// Fused PostNorm + Residual + Next PreNorm (BF16 & Zero-Quant MXFP8)
// -----------------------------------------------------------------------------
template <int kThreads>
__global__ void postnorm_res_prenorm_bf16_kernel(
    const bf16* __restrict__ sub_out,
    const bf16* __restrict__ w_post,
    bf16*       __restrict__ residual,
    const bf16* __restrict__ w_next_pre,
    bf16*       __restrict__ next_out,
    int32_t                  dim,
    float                    eps) {

    const int row = blockIdx.x;
    const int col = threadIdx.x * 4;
    const int64_t off = static_cast<int64_t>(row) * dim + col;

    const uint2 raw_s = *reinterpret_cast<const uint2*>(sub_out + off);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&raw_s);
    float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);

    if (w_post != nullptr) {
        const float sq = (s01.x * s01.x + s01.y * s01.y) + (s23.x * s23.x + s23.y * s23.y);
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        const uint2 rw = *reinterpret_cast<const uint2*>(w_post + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        s01.x *= rsqrt * w01.x; s01.y *= rsqrt * w01.y;
        s23.x *= rsqrt * w23.x; s23.y *= rsqrt * w23.y;
    }

    const uint2 raw_r = *reinterpret_cast<const uint2*>(residual + off);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&raw_r);
    float2 r01 = __bfloat1622float2(rp[0]), r23 = __bfloat1622float2(rp[1]);

    float u0 = r01.x + s01.x, u1 = r01.y + s01.y, u2 = r23.x + s23.x, u3 = r23.y + s23.y;
    *reinterpret_cast<uint2*>(residual + off) = pack_f4_bf16_u2(u0, u1, u2, u3);

    if (next_out == nullptr) return;

    if (w_next_pre != nullptr) {
        const float sq = (u0 * u0 + u1 * u1) + (u2 * u2 + u3 * u3);
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        const uint2 rw = *reinterpret_cast<const uint2*>(w_next_pre + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        u0 *= rsqrt * w01.x; u1 *= rsqrt * w01.y;
        u2 *= rsqrt * w23.x; u3 *= rsqrt * w23.y;
    }
    *reinterpret_cast<uint2*>(next_out + off) = pack_f4_bf16_u2(u0, u1, u2, u3);
}

template <int kThreads>
__global__ void postnorm_res_prenorm_mxfp8_kernel(
    const bf16* __restrict__ sub_out,
    const bf16* __restrict__ w_post,
    bf16*       __restrict__ residual,
    const bf16* __restrict__ w_next_pre,
    fp8_e4m3*   __restrict__ next_fp8,
    uint8_t*    __restrict__ next_sf,
    int32_t                  rows,
    int32_t                  dim,
    int32_t                  k_tiles,
    float                    eps) {

    const int row = blockIdx.x;
    const int col = threadIdx.x * 4;
    const int kb  = threadIdx.x >> 3;
    const int t8  = threadIdx.x & 7;
    const int64_t off = static_cast<int64_t>(row) * dim + col;

    if (row >= rows) {
        if (next_fp8 != nullptr) {
            *reinterpret_cast<uint32_t*>(next_fp8 + off) = 0u;
            if (t8 == 0) next_sf[mxfp8_sf_offset(row, kb, k_tiles)] = 127u;
        }
        return;
    }

    const uint2 raw_s = *reinterpret_cast<const uint2*>(sub_out + off);
    const __nv_bfloat162* sp = reinterpret_cast<const __nv_bfloat162*>(&raw_s);
    float2 s01 = __bfloat1622float2(sp[0]), s23 = __bfloat1622float2(sp[1]);

    if (w_post != nullptr) {
        const float sq = (s01.x * s01.x + s01.y * s01.y) + (s23.x * s23.x + s23.y * s23.y);
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        const uint2 rw = *reinterpret_cast<const uint2*>(w_post + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        s01.x *= rsqrt * w01.x; s01.y *= rsqrt * w01.y;
        s23.x *= rsqrt * w23.x; s23.y *= rsqrt * w23.y;
    }

    const uint2 raw_r = *reinterpret_cast<const uint2*>(residual + off);
    const __nv_bfloat162* rp = reinterpret_cast<const __nv_bfloat162*>(&raw_r);
    float2 r01 = __bfloat1622float2(rp[0]), r23 = __bfloat1622float2(rp[1]);

    float u0 = r01.x + s01.x, u1 = r01.y + s01.y, u2 = r23.x + s23.x, u3 = r23.y + s23.y;
    *reinterpret_cast<uint2*>(residual + off) = pack_f4_bf16_u2(u0, u1, u2, u3);

    if (next_fp8 == nullptr) return;

    if (w_next_pre != nullptr) {
        const float sq = (u0 * u0 + u1 * u1) + (u2 * u2 + u3 * u3);
        const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        const uint2 rw = *reinterpret_cast<const uint2*>(w_next_pre + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        u0 *= rsqrt * w01.x; u1 *= rsqrt * w01.y;
        u2 *= rsqrt * w23.x; u3 *= rsqrt * w23.y;
    }

    const float amax = group8_max(fmaxf(fmaxf(fabsf(u0), fabsf(u1)), fmaxf(fabsf(u2), fabsf(u3))));
    const uint8_t e  = mxfp8_amax_to_ue8m0(amax);
    const float inv  = mxfp8_ue8m0_to_inv_scale(e);
    *reinterpret_cast<uint32_t*>(next_fp8 + off) = pack_f4_e4m3_u32(u0 * inv, u1 * inv, u2 * inv, u3 * inv);
    if (t8 == 0) next_sf[mxfp8_sf_offset(row, kb, k_tiles)] = e;
}

// -----------------------------------------------------------------------------
// LayerNorm + exact GELU_erf (for GLM-OCR Vision PatchMerger)
// -----------------------------------------------------------------------------
template <int kThreads>
__global__ void layernorm_gelu_erf_kernel(
    const bf16* __restrict__ x,
    const bf16* __restrict__ w,
    const bf16* __restrict__ b,
    bf16*       __restrict__ out,
    int32_t                  dim,
    float                    eps) {

    const int row = blockIdx.x;
    const bf16* xr  = x + static_cast<int64_t>(row) * dim;
    bf16*       or_ = out + static_cast<int64_t>(row) * dim;

    float sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += kThreads) sum += __bfloat162float(xr[d]);
    const float mean = block_reduce_sum<kThreads>(sum) / static_cast<float>(dim);

    float var_sum = 0.0f;
    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float diff = __bfloat162float(xr[d]) - mean;
        var_sum += diff * diff;
    }
    const float rsqrt = rsqrtf(block_reduce_sum<kThreads>(var_sum) / static_cast<float>(dim) + eps);
    constexpr float kInvSqrt2 = 0.7071067811865475f;

    for (int d = threadIdx.x; d < dim; d += kThreads) {
        float v = (__bfloat162float(xr[d]) - mean) * rsqrt;
        if (w != nullptr) v *= __bfloat162float(w[d]);
        if (b != nullptr) v += __bfloat162float(b[d]);
        const float g = 0.5f * v * (1.0f + erff(v * kInvSqrt2));
        or_[d] = __float2bfloat16_rn(g);
    }
}

// -----------------------------------------------------------------------------
// Fused SwiGLU (BF16 & Zero-Quant MXFP8)
// -----------------------------------------------------------------------------
__global__ void fused_swiglu_bf16_kernel(
    const bf16* __restrict__ gate_up,
    bf16*       __restrict__ out,
    int32_t                  rows,
    int32_t                  d_ff) {
    const int64_t idx = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t tot = static_cast<int64_t>(rows) * (d_ff / 4);
    if (idx >= tot) return;

    const int32_t r   = static_cast<int32_t>(idx / (d_ff / 4));
    const int32_t col = static_cast<int32_t>((idx % (d_ff / 4)) * 4);
    const bf16* row_p = gate_up + static_cast<int64_t>(r) * (2LL * d_ff);

    const uint2 rg = *reinterpret_cast<const uint2*>(row_p + col);
    const uint2 ru = *reinterpret_cast<const uint2*>(row_p + d_ff + col);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&ru);
    float2 g01 = __bfloat1622float2(gp[0]), g23 = __bfloat1622float2(gp[1]);
    float2 u01 = __bfloat1622float2(up[0]), u23 = __bfloat1622float2(up[1]);

    *reinterpret_cast<uint2*>(out + static_cast<int64_t>(r) * d_ff + col) = pack_f4_bf16_u2(
        silu_f(g01.x) * u01.x, silu_f(g01.y) * u01.y,
        silu_f(g23.x) * u23.x, silu_f(g23.y) * u23.y);
}

__global__ void fused_swiglu_mxfp8_kernel(
    const bf16* __restrict__ gate_up,
    fp8_e4m3*   __restrict__ out_fp8,
    uint8_t*    __restrict__ out_sf,
    int32_t                  rows,
    int32_t                  padded_rows,
    int32_t                  d_ff,
    int32_t                  k_blks,
    int32_t                  k_tiles) {

    const int32_t g8 = (blockIdx.x * blockDim.x + threadIdx.x) >> 3;
    const int32_t t8 = threadIdx.x & 7;
    if (g8 >= padded_rows * k_blks) return;

    const int32_t r   = g8 / k_blks;
    const int32_t kb  = g8 - r * k_blks;
    const int32_t col = kb * 32 + t8 * 4;
    const int64_t out_off = static_cast<int64_t>(r) * d_ff + col;

    if (r >= rows) {
        *reinterpret_cast<uint32_t*>(out_fp8 + out_off) = 0u;
        if (t8 == 0) out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = 127u;
        return;
    }

    const bf16* row_p = gate_up + static_cast<int64_t>(r) * (2LL * d_ff);
    const uint2 rg = *reinterpret_cast<const uint2*>(row_p + col);
    const uint2 ru = *reinterpret_cast<const uint2*>(row_p + d_ff + col);
    const __nv_bfloat162* gp = reinterpret_cast<const __nv_bfloat162*>(&rg);
    const __nv_bfloat162* up = reinterpret_cast<const __nv_bfloat162*>(&ru);
    float2 g01 = __bfloat1622float2(gp[0]), g23 = __bfloat1622float2(gp[1]);
    float2 u01 = __bfloat1622float2(up[0]), u23 = __bfloat1622float2(up[1]);

    const float y0 = silu_f(g01.x) * u01.x;
    const float y1 = silu_f(g01.y) * u01.y;
    const float y2 = silu_f(g23.x) * u23.x;
    const float y3 = silu_f(g23.y) * u23.y;

    const float amax = group8_max(fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3))));
    const uint8_t e  = mxfp8_amax_to_ue8m0(amax);
    const float inv  = mxfp8_ue8m0_to_inv_scale(e);
    *reinterpret_cast<uint32_t*>(out_fp8 + out_off) = pack_f4_e4m3_u32(y0 * inv, y1 * inv, y2 * inv, y3 * inv);
    if (t8 == 0) out_sf[mxfp8_sf_offset(r, kb, k_tiles)] = e;
}

// -----------------------------------------------------------------------------
// Embed Lookup, Scatter, MTP Concat+Norm, GPU Argmax
// -----------------------------------------------------------------------------
__global__ void embed_lookup_kernel(
    const bf16*    __restrict__ table,
    const int32_t* __restrict__ ids,
    bf16*          __restrict__ out,
    int32_t                     dim) {
    const int tok = blockIdx.x;
    const int32_t id = ids[tok];
    const bf16* src = table + static_cast<int64_t>(id) * dim;
    bf16*       dst = out   + static_cast<int64_t>(tok) * dim;
    for (int d = threadIdx.x; d < dim / 4; d += blockDim.x) {
        reinterpret_cast<uint2*>(dst)[d] = reinterpret_cast<const uint2*>(src)[d];
    }
}

template <int kThreads>
__global__ void mtp_concat_norm_kernel(
    const bf16* __restrict__ e_emb,
    const bf16* __restrict__ h_hidden,
    const bf16* __restrict__ enorm_w,
    const bf16* __restrict__ hnorm_w,
    bf16*       __restrict__ out_2d,
    int32_t                  dim,
    float                    eps) {

    const int row = blockIdx.x;
    const int col = threadIdx.x * 4;
    const int64_t in_off  = static_cast<int64_t>(row) * dim + col;
    const int64_t out_off = static_cast<int64_t>(row) * (2LL * dim) + col;

    // Normalize e_emb
    {
        const uint2 re = *reinterpret_cast<const uint2*>(e_emb + in_off);
        const __nv_bfloat162* ep = reinterpret_cast<const __nv_bfloat162*>(&re);
        float2 e01 = __bfloat1622float2(ep[0]), e23 = __bfloat1622float2(ep[1]);
        const float sq = (e01.x * e01.x + e01.y * e01.y) + (e23.x * e23.x + e23.y * e23.y);
        const float rs = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        const uint2 rw = *reinterpret_cast<const uint2*>(enorm_w + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        *reinterpret_cast<uint2*>(out_2d + out_off) = pack_f4_bf16_u2(
            e01.x * rs * w01.x, e01.y * rs * w01.y, e23.x * rs * w23.x, e23.y * rs * w23.y);
    }
    // Normalize h_hidden
    {
        const uint2 rh = *reinterpret_cast<const uint2*>(h_hidden + in_off);
        const __nv_bfloat162* hp = reinterpret_cast<const __nv_bfloat162*>(&rh);
        float2 h01 = __bfloat1622float2(hp[0]), h23 = __bfloat1622float2(hp[1]);
        const float sq = (h01.x * h01.x + h01.y * h01.y) + (h23.x * h23.x + h23.y * h23.y);
        const float rs = rsqrtf(block_reduce_sum<kThreads>(sq) / static_cast<float>(dim) + eps);
        const uint2 rw = *reinterpret_cast<const uint2*>(hnorm_w + col);
        const __nv_bfloat162* wp = reinterpret_cast<const __nv_bfloat162*>(&rw);
        float2 w01 = __bfloat1622float2(wp[0]), w23 = __bfloat1622float2(wp[1]);
        *reinterpret_cast<uint2*>(out_2d + out_off + dim) = pack_f4_bf16_u2(
            h01.x * rs * w01.x, h01.y * rs * w01.y, h23.x * rs * w23.x, h23.y * rs * w23.y);
    }
}

constexpr int kArgmaxMaxFastRows = 8;
constexpr int kArgmaxSplits      = 32;
__device__ float   g_argmax_vals[kArgmaxMaxFastRows * kArgmaxSplits];
__device__ int32_t g_argmax_idxs[kArgmaxMaxFastRows * kArgmaxSplits];

// Stage 1: Multi-SM float4-vectorized argmax (saturates all 26 SMs even for M=1!)
__global__ void argmax_f32_stage1_kernel(
    const float* __restrict__ logits,
    int32_t                   vocab_size) {
    const int sp  = blockIdx.x; // 0..31
    const int row = blockIdx.y;
    const float* lr = logits + static_cast<int64_t>(row) * vocab_size;

    const int n_vec4 = vocab_size >> 2;
    const int chunk  = (n_vec4 + kArgmaxSplits - 1) / kArgmaxSplits;
    const int v0     = sp * chunk;
    const int v1     = min(n_vec4, v0 + chunk);

    float   best_v = -1e38f;
    int32_t best_i = 0;

    const float4* lr4 = reinterpret_cast<const float4*>(lr);
    for (int v = v0 + threadIdx.x; v < v1; v += blockDim.x) {
        const float4 f = __ldg(lr4 + v);
        const int base = v << 2;
        if (f.x > best_v) { best_v = f.x; best_i = base; }
        if (f.y > best_v) { best_v = f.y; best_i = base + 1; }
        if (f.z > best_v) { best_v = f.z; best_i = base + 2; }
        if (f.w > best_v) { best_v = f.w; best_i = base + 3; }
    }
    if (sp == kArgmaxSplits - 1) {
        for (int i = (n_vec4 << 2) + threadIdx.x; i < vocab_size; i += blockDim.x) {
            const float val = __ldg(lr + i);
            if (val > best_v) { best_v = val; best_i = i; }
        }
    }

    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();

    if (wid == 0) {
        float   fv = (lane < 8) ? s_v[lane] : -1e38f;
        int32_t fi = (lane < 8) ? s_i[lane] : 0;
        #pragma unroll
        for (int off = 4; off > 0; off >>= 1) {
            float   ov = __shfl_xor_sync(0xffffffffu, fv, off);
            int32_t oi = __shfl_xor_sync(0xffffffffu, fi, off);
            if (ov > fv || (ov == fv && oi < fi)) { fv = ov; fi = oi; }
        }
        if (lane == 0) {
            g_argmax_vals[row * kArgmaxSplits + sp] = fv;
            g_argmax_idxs[row * kArgmaxSplits + sp] = fi;
        }
    }
}

// Stage 2: 1 warp reduces 32 partial winners per row
__global__ void argmax_f32_stage2_kernel(int32_t* __restrict__ out_ids) {
    const int row  = blockIdx.x;
    const int lane = threadIdx.x;
    float   bv = g_argmax_vals[row * kArgmaxSplits + lane];
    int32_t bi = g_argmax_idxs[row * kArgmaxSplits + lane];
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_ids[row] = bi;
}

__global__ void argmax_f32_kernel(
    const float* __restrict__ logits,
    int32_t*     __restrict__ out_ids,
    int32_t                   vocab_size) {

    const int row = blockIdx.x;
    const float* lr = logits + static_cast<int64_t>(row) * vocab_size;

    float   best_v = -1e38f;
    int32_t best_i = 0;
    for (int i = threadIdx.x; i < vocab_size; i += blockDim.x) {
        float v = lr[i];
        if (v > best_v) { best_v = v; best_i = i; }
    }

    // Warp reduce
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        float   ov = __shfl_xor_sync(0xffffffffu, best_v, off);
        int32_t oi = __shfl_xor_sync(0xffffffffu, best_i, off);
        if (ov > best_v || (ov == best_v && oi < best_i)) { best_v = ov; best_i = oi; }
    }

    __shared__ float   s_v[8];
    __shared__ int32_t s_i[8];
    const int lane = threadIdx.x & 31;
    const int wid  = threadIdx.x >> 5;
    if (lane == 0) { s_v[wid] = best_v; s_i[wid] = best_i; }
    __syncthreads();

    if (threadIdx.x == 0) {
        float   fv = s_v[0];
        int32_t fi = s_i[0];
        for (int w = 1; w < 8; ++w) {
            if (s_v[w] > fv || (s_v[w] == fv && s_i[w] < fi)) { fv = s_v[w]; fi = s_i[w]; }
        }
        out_ids[row] = fi;
    }
}

} // namespace

void launch_vision_patch_extract(
    const uint8_t* dev_rgb, bf16* patches_out, int32_t* pos_y_out, int32_t* pos_x_out,
    int32_t height, int32_t width, int32_t patch_size, int32_t merge_size, cudaStream_t stream) {
    const int32_t gh = height / patch_size;
    const int32_t gw = width  / patch_size;
    const int32_t n_patches = gh * gw;
    vision_patch_extract_kernel<<<n_patches, 256, 0, stream>>>(
        dev_rgb, patches_out, pos_y_out, pos_x_out, width, gw, patch_size, merge_size);
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_rms_norm(
    const bf16* x, const bf16* w, bf16* out, int32_t rows, int32_t dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    rms_norm_bf16_kernel<256><<<rows, 256, 0, stream>>>(x, w, out, dim, eps);
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_rms_norm_mxfp8(
    const bf16* x, const bf16* w, fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    const int32_t k_tiles = ((dim / 32) + 3) / 4;
    if (dim == 1024) {
        rms_norm_mxfp8_vec4_kernel<256><<<padded_rows, 256, 0, stream>>>(
            x, w, out_fp8, out_sf, rows, dim, k_tiles, eps);
    } else if (dim == 1536) {
        rms_norm_mxfp8_vec4_kernel<384><<<padded_rows, 384, 0, stream>>>(
            x, w, out_fp8, out_sf, rows, dim, k_tiles, eps);
    } else {
        throw std::invalid_argument("launch_rms_norm_mxfp8 supports dim in {1024, 1536}");
    }
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_postnorm_res_prenorm(
    const bf16* sub_out, const bf16* w_post, bf16* residual, const bf16* w_next_pre, bf16* next_out,
    int32_t rows, int32_t dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    if (dim == 1024) {
        postnorm_res_prenorm_bf16_kernel<256><<<rows, 256, 0, stream>>>(
            sub_out, w_post, residual, w_next_pre, next_out, dim, eps);
    } else if (dim == 1536) {
        postnorm_res_prenorm_bf16_kernel<384><<<rows, 384, 0, stream>>>(
            sub_out, w_post, residual, w_next_pre, next_out, dim, eps);
    } else {
        throw std::invalid_argument("launch_postnorm_res_prenorm supports dim in {1024, 1536}");
    }
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_postnorm_res_prenorm_mxfp8(
    const bf16* sub_out, const bf16* w_post, bf16* residual, const bf16* w_next_pre,
    fp8_e4m3* next_fp8, uint8_t* next_sf, int32_t rows, int32_t padded_rows, int32_t dim,
    float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    const int32_t k_tiles = ((dim / 32) + 3) / 4;
    const int32_t grid = (next_fp8 != nullptr) ? padded_rows : rows;
    if (dim == 1024) {
        postnorm_res_prenorm_mxfp8_kernel<256><<<grid, 256, 0, stream>>>(
            sub_out, w_post, residual, w_next_pre, next_fp8, next_sf, rows, dim, k_tiles, eps);
    } else if (dim == 1536) {
        postnorm_res_prenorm_mxfp8_kernel<384><<<grid, 384, 0, stream>>>(
            sub_out, w_post, residual, w_next_pre, next_fp8, next_sf, rows, dim, k_tiles, eps);
    } else {
        throw std::invalid_argument("launch_postnorm_res_prenorm_mxfp8 supports dim in {1024, 1536}");
    }
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_layernorm_gelu_erf(
    const bf16* x, const bf16* w, const bf16* b, bf16* out, int32_t rows, int32_t dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    layernorm_gelu_erf_kernel<256><<<rows, 256, 0, stream>>>(x, w, b, out, dim, eps);
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_swiglu(const bf16* gate_up, bf16* out, int32_t rows, int32_t d_ff, cudaStream_t stream) {
    if (rows <= 0) return;
    const int64_t tot = static_cast<int64_t>(rows) * (d_ff / 4);
    fused_swiglu_bf16_kernel<<<static_cast<int>((tot + 255) / 256), 256, 0, stream>>>(gate_up, out, rows, d_ff);
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_fused_swiglu_mxfp8(
    const bf16* gate_up, fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t rows, int32_t padded_rows, int32_t d_ff, cudaStream_t stream) {
    if (rows <= 0) return;
    const int32_t k_blks  = d_ff / 32;
    const int32_t k_tiles = (k_blks + 3) / 4;
    const int64_t threads = static_cast<int64_t>(padded_rows) * k_blks * 8;
    fused_swiglu_mxfp8_kernel<<<static_cast<int>((threads + 255) / 256), 256, 0, stream>>>(
        gate_up, out_fp8, out_sf, rows, padded_rows, d_ff, k_blks, k_tiles);
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_embed_lookup(
    const bf16* emb_table, const int32_t* token_ids, bf16* out, int32_t num_tokens, int32_t dim, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    embed_lookup_kernel<<<num_tokens, 256, 0, stream>>>(emb_table, token_ids, out, dim);
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_scatter_vision(
    const bf16* vis_tokens, bf16* dec_inp, int32_t img_offset, int32_t n_vis, int32_t dim, cudaStream_t stream) {
    if (n_vis <= 0) return;
    GLMOCR_CUDA_CHECK(cudaMemcpyAsync(
        dec_inp + static_cast<int64_t>(img_offset) * dim,
        vis_tokens,
        static_cast<size_t>(n_vis) * dim * sizeof(bf16),
        cudaMemcpyDeviceToDevice, stream));
}

void launch_mtp_concat_norm(
    const bf16* e_emb, const bf16* h_hidden, const bf16* enorm_w, const bf16* hnorm_w,
    bf16* out_2d, int32_t rows, int32_t dim, float eps, cudaStream_t stream) {
    if (rows <= 0) return;
    if (dim == 1536) {
        mtp_concat_norm_kernel<384><<<rows, 384, 0, stream>>>(e_emb, h_hidden, enorm_w, hnorm_w, out_2d, dim, eps);
    } else {
        throw std::invalid_argument("launch_mtp_concat_norm supports dim == 1536");
    }
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_argmax_f32(
    const float* logits, int32_t* out_ids, int32_t rows, int32_t vocab_size, cudaStream_t stream) {
    if (rows <= 0) return;
    if (rows <= kArgmaxMaxFastRows && vocab_size >= 4096) {
        argmax_f32_stage1_kernel<<<dim3(kArgmaxSplits, rows), 256, 0, stream>>>(logits, vocab_size);
        argmax_f32_stage2_kernel<<<rows, 32, 0, stream>>>(out_ids);
    } else {
        argmax_f32_kernel<<<rows, 256, 0, stream>>>(logits, out_ids, vocab_size);
    }
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

} // namespace glmocr
