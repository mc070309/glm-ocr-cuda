#include "glmocr/ops/attention.hpp"
#include "glmocr/ops/fp8.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace glmocr {

namespace {

__device__ __forceinline__ float warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v += __shfl_xor_sync(0xffffffffu, v, off);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    return v;
}

__device__ __forceinline__ float group4_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    return v;
}

__device__ __forceinline__ float group4_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    return v;
}

__device__ __forceinline__ uint32_t pack_f4_e4m3_u32(float a, float b, float c, float d) {
    __nv_fp8x2_e4m3 p0(make_float2(a, b));
    __nv_fp8x2_e4m3 p1(make_float2(c, d));
    return static_cast<uint32_t>(p0.__x) | (static_cast<uint32_t>(p1.__x) << 16);
}

__device__ __forceinline__ uint32_t pack_fp8x4_u32(fp8_e4m3 a, fp8_e4m3 b, fp8_e4m3 c, fp8_e4m3 d) {
    return static_cast<uint32_t>(a.__x) |
           (static_cast<uint32_t>(b.__x) << 8) |
           (static_cast<uint32_t>(c.__x) << 16) |
           (static_cast<uint32_t>(d.__x) << 24);
}

__device__ __forceinline__ void mma_m16n8k16_bf16(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

__device__ __forceinline__ uint32_t pack_bf16x2_u32(bf16 a, bf16 b) {
    __nv_bfloat162 p{a, b};
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ uint32_t pack_f2_bf16_u32(float a, float b) {
    __nv_bfloat162 p = __floats2bfloat162_rn(a, b);
    return *reinterpret_cast<const uint32_t*>(&p);
}

__device__ __forceinline__ void mma_m16n8k32_e4m3(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    float c0, float c1, float c2, float c3) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d0), "=f"(d1), "=f"(d2), "=f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3),
          "r"(b0), "r"(b1),
          "f"(c0), "f"(c1), "f"(c2), "f"(c3));
}

// =============================================================================
// 1. Vision QKV Norm + 2D Axial Split-Half RoPE (BF16 & FP8)
//    Exact GLM-OCR math:
//      rotary = [py * inv_freq[0..15], px * inv_freq[0..15]] (32 dims)
//      emb    = cat(rotary, rotary) -> split-half pair (i, i + 32)
// =============================================================================
// Zero-SMEM register-only fast path for Vision QKV Norm + 2D Axial Split-Half RoPE (d=64, 4 warps/block)
template <bool kFp8Out>
__global__ void vision_qkv_rope_d64_kernel(
    const bf16*    __restrict__ qkv,
    const bf16*    __restrict__ q_norm,
    const bf16*    __restrict__ k_norm,
    const int32_t* __restrict__ pos_y,
    const int32_t* __restrict__ pos_x,
    bf16*          __restrict__ q_bf16,
    bf16*          __restrict__ k_bf16,
    bf16*          __restrict__ v_bf16,
    fp8_e4m3*      __restrict__ q_fp8,
    fp8_e4m3*      __restrict__ k_fp8,
    fp8_e4m3*      __restrict__ v_fp8,
    float*         __restrict__ q_scale,
    float*         __restrict__ k_scale,
    float*         __restrict__ v_scale,
    int32_t                     num_tokens,
    int32_t                     num_heads,
    float                       freq_step,
    float                       eps) {

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31; // owns pair (lane, lane + 32)!
    const int tok  = blockIdx.x * 4 + wid;
    const int gh   = blockIdx.y;
    if (tok >= num_tokens) return;

    const int kind = gh / num_heads; // 0=Q, 1=K, 2=V
    const int h    = gh - kind * num_heads;
    const bf16* src = qkv + (static_cast<int64_t>(tok) * (3 * num_heads) + gh) * 64;
    const int64_t head_idx = static_cast<int64_t>(tok) * num_heads + h;

    float x0 = __bfloat162float(__ldg(src + lane));
    float x1 = __bfloat162float(__ldg(src + lane + 32));

    if (kind == 2) {
        if constexpr (!kFp8Out) {
            bf16* dst = v_bf16 + head_idx * 64;
            dst[lane]      = __float2bfloat16_rn(x0);
            dst[lane + 32] = __float2bfloat16_rn(x1);
        } else {
            const float lmax  = fmaxf(fabsf(x0), fabsf(x1));
            const float scale = fmaxf(warp_max(lmax) / 448.0f, 1e-12f);
            const float inv_s = 1.0f / scale;
            if (lane == 0) v_scale[head_idx] = scale;
            fp8_e4m3* dst = v_fp8 + head_idx * 64;
            dst[lane]      = fp8_e4m3(fminf(fmaxf(x0 * inv_s, -448.0f), 448.0f));
            dst[lane + 32] = fp8_e4m3(fminf(fmaxf(x1 * inv_s, -448.0f), 448.0f));
        }
        return;
    }

    // Q or K: RMSNorm in registers (ZERO SMEM!)
    const float sq = warp_sum(x0 * x0 + x1 * x1);
    const float rs = rsqrtf(sq * (1.0f / 64.0f) + eps);
    const bf16* wn = (kind == 0) ? q_norm : k_norm;
    x0 *= rs;
    x1 *= rs;
    if (wn != nullptr) {
        x0 *= __bfloat162float(__ldg(wn + lane));
        x1 *= __bfloat162float(__ldg(wn + lane + 32));
    }

    // 2D Axial Split-Half RoPE in registers!
    const bool is_y = (lane < 16);
    const int  k    = is_y ? lane : (lane - 16);
    const float pos = static_cast<float>(is_y ? pos_y[tok] : pos_x[tok]);
    const float inv_freq = __expf(static_cast<float>(k) * freq_step);
    float s, c;
    __sincosf(pos * inv_freq, &s, &c);
    const float r0 = x0 * c - x1 * s;
    const float r1 = x1 * c + x0 * s;

    if constexpr (!kFp8Out) {
        bf16* dst = ((kind == 0) ? q_bf16 : k_bf16) + head_idx * 64;
        dst[lane]      = __float2bfloat16_rn(r0);
        dst[lane + 32] = __float2bfloat16_rn(r1);
    } else {
        const float scale = fmaxf(warp_max(fmaxf(fabsf(r0), fabsf(r1))) / 448.0f, 1e-12f);
        const float inv_s = 1.0f / scale;
        if (lane == 0) {
            if (kind == 0) q_scale[head_idx] = scale;
            else           k_scale[head_idx] = scale;
        }
        fp8_e4m3* dst = ((kind == 0) ? q_fp8 : k_fp8) + head_idx * 64;
        dst[lane]      = fp8_e4m3(fminf(fmaxf(r0 * inv_s, -448.0f), 448.0f));
        dst[lane + 32] = fp8_e4m3(fminf(fmaxf(r1 * inv_s, -448.0f), 448.0f));
    }
}

template <bool kFp8Out>
__global__ void vision_qkv_rope_kernel(
    const bf16*    __restrict__ qkv,
    const bf16*    __restrict__ q_norm,
    const bf16*    __restrict__ k_norm,
    const int32_t* __restrict__ pos_y,
    const int32_t* __restrict__ pos_x,
    bf16*          __restrict__ q_bf16,
    bf16*          __restrict__ k_bf16,
    bf16*          __restrict__ v_bf16,
    fp8_e4m3*      __restrict__ q_fp8,
    fp8_e4m3*      __restrict__ k_fp8,
    fp8_e4m3*      __restrict__ v_fp8,
    float*         __restrict__ q_scale,
    float*         __restrict__ k_scale,
    float*         __restrict__ v_scale,
    int32_t                     num_heads,
    int32_t                     head_dim,
    float                       freq_step, // -2.0f * log(theta) / (head_dim / 2)
    float                       eps) {

    extern __shared__ float s_vec[]; // [head_dim]
    const int tok  = blockIdx.x;
    const int gh   = blockIdx.y; // 0..3*H-1
    const int lane = threadIdx.x;
    const int kind = gh / num_heads; // 0=Q, 1=K, 2=V
    const int h    = gh - kind * num_heads;

    const bf16* src = qkv + (static_cast<int64_t>(tok) * (3 * num_heads) + gh) * head_dim;
    const int64_t head_idx = static_cast<int64_t>(tok) * num_heads + h;

    if (kind == 2) {
        // V: NO norm, NO RoPE!
        if constexpr (!kFp8Out) {
            bf16* dst = v_bf16 + head_idx * head_dim;
            for (int i = lane; i < head_dim; i += 32) dst[i] = src[i];
        } else {
            float lmax = 0.0f;
            for (int i = lane; i < head_dim; i += 32) {
                float v = __bfloat162float(src[i]);
                s_vec[i] = v;
                lmax = fmaxf(lmax, fabsf(v));
            }
            const float scale = fmaxf(warp_max(lmax) / 448.0f, 1e-12f);
            const float inv_s = 1.0f / scale;
            if (lane == 0) v_scale[head_idx] = scale;
            fp8_e4m3* dst = v_fp8 + head_idx * head_dim;
            for (int i = lane; i < head_dim; i += 32) {
                dst[i] = fp8_e4m3(fminf(fmaxf(s_vec[i] * inv_s, -448.0f), 448.0f));
            }
        }
        return;
    }

    // Q or K: RMSNorm -> 2D Axial Split-Half RoPE
    float sq = 0.0f;
    for (int i = lane; i < head_dim; i += 32) {
        float v = __bfloat162float(src[i]);
        s_vec[i] = v;
        sq += v * v;
    }
    const float rsqrt = rsqrtf(warp_sum(sq) / static_cast<float>(head_dim) + eps);
    const bf16* wn = (kind == 0) ? q_norm : k_norm;
    for (int i = lane; i < head_dim; i += 32) {
        float v = s_vec[i] * rsqrt;
        if (wn != nullptr) v *= __bfloat162float(wn[i]);
        s_vec[i] = v;
    }
    __syncwarp();

    const int half_d  = head_dim >> 1; // 32
    const int quart_d = head_dim >> 2; // 16
    const float py = static_cast<float>(pos_y[tok]);
    const float px = static_cast<float>(pos_x[tok]);

    float lmax = 0.0f;
    for (int i = lane; i < half_d; i += 32) {
        const bool is_y = (i < quart_d);
        const int  k    = is_y ? i : (i - quart_d);
        const float pos = is_y ? py : px;
        const float inv_freq = __expf(static_cast<float>(k) * freq_step);
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        const float x0 = s_vec[i];
        const float x1 = s_vec[i + half_d];
        const float r0 = x0 * c - x1 * s;
        const float r1 = x1 * c + x0 * s;
        s_vec[i]          = r0;
        s_vec[i + half_d] = r1;
        lmax = fmaxf(lmax, fmaxf(fabsf(r0), fabsf(r1)));
    }
    __syncwarp();

    if constexpr (!kFp8Out) {
        bf16* dst = ((kind == 0) ? q_bf16 : k_bf16) + head_idx * head_dim;
        for (int i = lane; i < head_dim; i += 32) dst[i] = __float2bfloat16_rn(s_vec[i]);
    } else {
        const float scale = fmaxf(warp_max(lmax) / 448.0f, 1e-12f);
        const float inv_s = 1.0f / scale;
        if (lane == 0) {
            if (kind == 0) q_scale[head_idx] = scale;
            else           k_scale[head_idx] = scale;
        }
        fp8_e4m3* dst = ((kind == 0) ? q_fp8 : k_fp8) + head_idx * head_dim;
        for (int i = lane; i < head_dim; i += 32) {
            dst[i] = fp8_e4m3(fminf(fmaxf(s_vec[i] * inv_s, -448.0f), 448.0f));
        }
    }
}

// =============================================================================
// 2. BF16 Exact Online-Softmax FlashAttention (supports Vision Bidir d=64 & Decoder Causal d=128)
//    1 Warp = 1 Query Row, 4 Warps/Block. Fast & 100% reference-exact!
// =============================================================================
template <int kHeadDim, bool kCausal>
__global__ void bf16_flash_attn_kernel(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16*       __restrict__ out,
    int32_t                  M,
    int32_t                  kv_offset,
    int32_t                  num_heads,
    int32_t                  num_kv_heads,
    float                    attn_scale) {

    const int wid   = threadIdx.x >> 5;
    const int lane  = threadIdx.x & 31;
    const int q_idx = blockIdx.x * 4 + wid;
    const int hq    = blockIdx.y;
    if (q_idx >= M) return;

    const int hkv = hq / (num_heads / num_kv_heads);
    const int kv_len = kCausal ? (kv_offset + q_idx + 1) : M;

    constexpr int kElems = kHeadDim / 32; // 2 for d=64, 4 for d=128
    float q_reg[kElems];
    float o_reg[kElems];
    const bf16* q_ptr = q + (static_cast<int64_t>(q_idx) * num_heads + hq) * kHeadDim;
    #pragma unroll
    for (int e = 0; e < kElems; ++e) {
        q_reg[e] = __bfloat162float(q_ptr[lane * kElems + e]) * attn_scale;
        o_reg[e] = 0.0f;
    }

    float m_run = -1e30f;
    float l_run = 0.0f;

    for (int t = 0; t < kv_len; ++t) {
        const bf16* k_ptr = k + (static_cast<int64_t>(t) * num_kv_heads + hkv) * kHeadDim;
        const bf16* v_ptr = v + (static_cast<int64_t>(t) * num_kv_heads + hkv) * kHeadDim;
        float dot = 0.0f;
        #pragma unroll
        for (int e = 0; e < kElems; ++e) {
            dot = fmaf(q_reg[e], __bfloat162float(k_ptr[lane * kElems + e]), dot);
        }
        const float score = warp_sum(dot);
        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float p     = __expf(score - m_new);
        l_run = l_run * alpha + p;
        #pragma unroll
        for (int e = 0; e < kElems; ++e) {
            o_reg[e] = o_reg[e] * alpha + p * __bfloat162float(v_ptr[lane * kElems + e]);
        }
        m_run = m_new;
    }

    const float inv_l = (l_run > 0.0f) ? (1.0f / l_run) : 0.0f;
    bf16* o_ptr = out + (static_cast<int64_t>(q_idx) * num_heads + hq) * kHeadDim;
    #pragma unroll
    for (int e = 0; e < kElems; ++e) {
        o_ptr[lane * kElems + e] = __float2bfloat16_rn(o_reg[e] * inv_l);
    }
}

// =============================================================================
// 2b. Blackwell/Ampere+ Tensor Core BF16 FlashAttention (m16n8k16.bf16, d=64 Bidir)
//     4 Warps/Block (Br=64, Bc=64) -> ~5x faster than scalar BF16 warp loop!
// =============================================================================
template <int kHeadDim, int kBc = 64>
__global__ void bf16_mma_flash_attn_kernel(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k,
    const bf16* __restrict__ v,
    bf16*       __restrict__ out,
    int32_t                  M,
    int32_t                  num_heads,
    float                    attn_scale) {

    constexpr int kThreads    = 128;
    constexpr int kBr         = 64;
    constexpr int kDK16       = kHeadDim / 16; // 4
    constexpr int kDN8        = kHeadDim / 8;  // 8
    constexpr int kKN8        = kBc / 8;       // 8
    constexpr int kKK16       = kBc / 16;      // 4
    constexpr int kSmemStride = kHeadDim + 8;  // bank-conflict-free (72 bf16 = 144B)

    __shared__ bf16 s_k[kBc * kSmemStride];
    __shared__ bf16 s_v[kBc * kSmemStride];

    const int q_block_start = blockIdx.x * kBr;
    const int head_q        = blockIdx.y;
    if (q_block_start >= M) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2; // 0..7
    const int tid  = lane & 3;  // 0..3

    const int r0 = q_block_start + wid * 16 + gid;
    const int r1 = r0 + 8;
    const bool r0_valid = (r0 < M);
    const bool r1_valid = (r1 < M);

    uint32_t q_frag[kDK16][4];
    const int64_t q_r0_base = (static_cast<int64_t>(r0) * num_heads + head_q) * kHeadDim;
    const int64_t q_r1_base = (static_cast<int64_t>(r1) * num_heads + head_q) * kHeadDim;
    #pragma unroll
    for (int dk = 0; dk < kDK16; ++dk) {
        const int c0 = dk * 16 + tid * 2;
        const int c1 = c0 + 8;
        q_frag[dk][0] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c0) : 0u;
        q_frag[dk][1] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c0) : 0u;
        q_frag[dk][2] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c1) : 0u;
        q_frag[dk][3] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c1) : 0u;
    }

    float o_frag[kDN8][4];
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        o_frag[dn][0] = o_frag[dn][1] = o_frag[dn][2] = o_frag[dn][3] = 0.0f;
    }

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;

    constexpr int kVecPerRow = kHeadDim / 8; // 8 bf16 per uint4
    constexpr int kTotalVecs = kBc * kVecPerRow;

    for (int k_base = 0; k_base < M; k_base += kBc) {
        const int tile_len = min(kBc, M - k_base);
        for (int idx = threadIdx.x; idx < kTotalVecs; idx += kThreads) {
            const int r     = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 8;
            uint4* sk_dst = reinterpret_cast<uint4*>(s_k + r * kSmemStride + v_col);
            uint4* sv_dst = reinterpret_cast<uint4*>(s_v + r * kSmemStride + v_col);
            if (r < tile_len) {
                const int64_t kv_off = (static_cast<int64_t>(k_base + r) * num_heads + head_q) * kHeadDim + v_col;
                *sk_dst = *reinterpret_cast<const uint4*>(k + kv_off);
                *sv_dst = *reinterpret_cast<const uint4*>(v + kv_off);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *sk_dst = z; *sv_dst = z;
            }
        }
        __syncthreads();

        float s_frag[kKN8][4];
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            s_frag[kn][0] = s_frag[kn][1] = s_frag[kn][2] = s_frag[kn][3] = 0.0f;
        }

        #pragma unroll
        for (int dk = 0; dk < kDK16; ++dk) {
            const int d0 = dk * 16 + tid * 2;
            const int d1 = d0 + 8;
            #pragma unroll
            for (int kn = 0; kn < kKN8; ++kn) {
                const bf16* kr = s_k + (kn * 8 + gid) * kSmemStride;
                mma_m16n8k16_bf16(
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3],
                    q_frag[dk][0], q_frag[dk][1], q_frag[dk][2], q_frag[dk][3],
                    *reinterpret_cast<const uint32_t*>(kr + d0),
                    *reinterpret_cast<const uint32_t*>(kr + d1),
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3]);
            }
        }

        float m0_tile = -1e30f, m1_tile = -1e30f;
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int col0 = k_base + kn * 8 + tid * 2;
            const int col1 = col0 + 1;
            s_frag[kn][0] = (col0 < M) ? (s_frag[kn][0] * attn_scale) : -1e30f;
            s_frag[kn][1] = (col1 < M) ? (s_frag[kn][1] * attn_scale) : -1e30f;
            s_frag[kn][2] = (col0 < M) ? (s_frag[kn][2] * attn_scale) : -1e30f;
            s_frag[kn][3] = (col1 < M) ? (s_frag[kn][3] * attn_scale) : -1e30f;
            m0_tile = fmaxf(m0_tile, fmaxf(s_frag[kn][0], s_frag[kn][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s_frag[kn][2], s_frag[kn][3]));
        }
        m0_tile = group4_max(m0_tile);
        m1_tile = group4_max(m1_tile);

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0 > -1e29f) ? __expf(m0 - m0_new) : 1.0f;
        const float alpha1 = (m1 > -1e29f) ? __expf(m1 - m1_new) : 1.0f;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            o_frag[dn][0] *= alpha0; o_frag[dn][1] *= alpha0;
            o_frag[dn][2] *= alpha1; o_frag[dn][3] *= alpha1;
        }

        uint32_t p_frag[kKK16][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kKK16; ++kk) {
            const int kn0 = kk * 2;
            const int kn1 = kn0 + 1;
            const float p00 = (s_frag[kn0][0] > -1e29f) ? __expf(s_frag[kn0][0] - m0_new) : 0.0f;
            const float p01 = (s_frag[kn0][1] > -1e29f) ? __expf(s_frag[kn0][1] - m0_new) : 0.0f;
            const float p02 = (s_frag[kn1][0] > -1e29f) ? __expf(s_frag[kn1][0] - m0_new) : 0.0f;
            const float p03 = (s_frag[kn1][1] > -1e29f) ? __expf(s_frag[kn1][1] - m0_new) : 0.0f;
            const float p10 = (s_frag[kn0][2] > -1e29f) ? __expf(s_frag[kn0][2] - m1_new) : 0.0f;
            const float p11 = (s_frag[kn0][3] > -1e29f) ? __expf(s_frag[kn0][3] - m1_new) : 0.0f;
            const float p12 = (s_frag[kn1][2] > -1e29f) ? __expf(s_frag[kn1][2] - m1_new) : 0.0f;
            const float p13 = (s_frag[kn1][3] > -1e29f) ? __expf(s_frag[kn1][3] - m1_new) : 0.0f;
            l0_tile += (p00 + p01) + (p02 + p03);
            l1_tile += (p10 + p11) + (p12 + p13);
            p_frag[kk][0] = pack_f2_bf16_u32(p00, p01);
            p_frag[kk][1] = pack_f2_bf16_u32(p10, p11);
            p_frag[kk][2] = pack_f2_bf16_u32(p02, p03);
            p_frag[kk][3] = pack_f2_bf16_u32(p12, p13);
        }
        l0 += group4_sum(l0_tile);
        l1 += group4_sum(l1_tile);
        m0 = m0_new;
        m1 = m1_new;

        #pragma unroll
        for (int kk = 0; kk < kKK16; ++kk) {
            const int k0 = kk * 16 + tid * 2;
            #pragma unroll
            for (int dn = 0; dn < kDN8; ++dn) {
                const int d_col = dn * 8 + gid;
                const uint32_t vb0 = pack_bf16x2_u32(
                    s_v[(k0 + 0) * kSmemStride + d_col], s_v[(k0 + 1) * kSmemStride + d_col]);
                const uint32_t vb1 = pack_bf16x2_u32(
                    s_v[(k0 + 8) * kSmemStride + d_col], s_v[(k0 + 9) * kSmemStride + d_col]);
                mma_m16n8k16_bf16(
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3],
                    p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                    vb0, vb1,
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3]);
            }
        }
        __syncthreads();
    }

    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const int64_t o_r0_base = (static_cast<int64_t>(r0) * num_heads + head_q) * kHeadDim;
    const int64_t o_r1_base = (static_cast<int64_t>(r1) * num_heads + head_q) * kHeadDim;
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) {
        const int col = dn * 8 + tid * 2;
        if (r0_valid) {
            *reinterpret_cast<uint32_t*>(out + o_r0_base + col) =
                pack_f2_bf16_u32(o_frag[dn][0] * inv_l0, o_frag[dn][1] * inv_l0);
        }
        if (r1_valid) {
            *reinterpret_cast<uint32_t*>(out + o_r1_base + col) =
                pack_f2_bf16_u32(o_frag[dn][2] * inv_l1, o_frag[dn][3] * inv_l1);
        }
    }
}

// =============================================================================
// 3. Blackwell Native m16n8k32.e4m3 FP8 FlashAttention (d=64 Vision Bidir & d=128 Decoder Causal)
//    Directly emits Blackwell MXFP8 (VEC32_UE8M0) for O-proj — ZERO quantize kernel!
// =============================================================================
template <int kHeadDim, bool kCausal, int kBc = 64>
__global__ void fp8_flash_attn_mxfp8_out_kernel(
    const fp8_e4m3* __restrict__ q,
    const fp8_e4m3* __restrict__ k,
    const fp8_e4m3* __restrict__ v,
    const float*    __restrict__ q_scale,
    const float*    __restrict__ k_scale,
    const float*    __restrict__ v_scale,
    fp8_e4m3*       __restrict__ out_fp8,
    uint8_t*        __restrict__ out_sf,
    int32_t                      M,
    int32_t                      kv_offset,
    int32_t                      num_heads,
    int32_t                      num_kv_heads,
    float                        attn_scale) {

    constexpr int kThreads    = 128;
    constexpr int kBr         = 64;
    constexpr int kDK32       = kHeadDim / 32;
    constexpr int kDN8        = kHeadDim / 8;
    constexpr int kKN8        = kBc / 8;
    constexpr int kKK32       = kBc / 32;
    constexpr int kSmemStride = kHeadDim + 16;

    __shared__ fp8_e4m3 s_k[kBc * kSmemStride];
    __shared__ fp8_e4m3 s_v[kBc * kSmemStride];
    __shared__ float    s_ks[kBc];
    __shared__ float    s_vs[kBc];

    const int q_block_start = blockIdx.x * kBr;
    const int head_q        = blockIdx.y;
    if (q_block_start >= M) return;

    const int wid  = threadIdx.x >> 5;
    const int lane = threadIdx.x & 31;
    const int gid  = lane >> 2;
    const int tid  = lane & 3;

    const int r0 = q_block_start + wid * 16 + gid;
    const int r1 = r0 + 8;
    const bool r0_valid = (r0 < M);
    const bool r1_valid = (r1 < M);

    const int head_kv = head_q / (num_heads / num_kv_heads);
    const float sq0 = (r0_valid ? q_scale[static_cast<int64_t>(r0) * num_heads + head_q] : 0.0f) * attn_scale;
    const float sq1 = (r1_valid ? q_scale[static_cast<int64_t>(r1) * num_heads + head_q] : 0.0f) * attn_scale;

    uint32_t q_frag[kDK32][4];
    const int64_t q_r0_base = (static_cast<int64_t>(r0) * num_heads + head_q) * kHeadDim;
    const int64_t q_r1_base = (static_cast<int64_t>(r1) * num_heads + head_q) * kHeadDim;
    #pragma unroll
    for (int dk = 0; dk < kDK32; ++dk) {
        const int c0 = dk * 32 + tid * 4;
        const int c1 = c0 + 16;
        q_frag[dk][0] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c0) : 0u;
        q_frag[dk][1] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c0) : 0u;
        q_frag[dk][2] = r0_valid ? *reinterpret_cast<const uint32_t*>(q + q_r0_base + c1) : 0u;
        q_frag[dk][3] = r1_valid ? *reinterpret_cast<const uint32_t*>(q + q_r1_base + c1) : 0u;
    }

    float o_frag[kDN8][4];
    #pragma unroll
    for (int dn = 0; dn < kDN8; ++dn) o_frag[dn][0] = o_frag[dn][1] = o_frag[dn][2] = o_frag[dn][3] = 0.0f;

    float m0 = -1e30f, l0 = 0.0f;
    float m1 = -1e30f, l1 = 0.0f;
    float v_scale_run = 0.0f;

    const int kv_end = kCausal ? min(kv_offset + M, kv_offset + q_block_start + kBr) : M;
    constexpr int kVecPerRow = kHeadDim / 16;
    constexpr int kTotalVecs = kBc * kVecPerRow;

    for (int k_base = 0; k_base < kv_end; k_base += kBc) {
        const int tile_len = min(kBc, kv_end - k_base);
        for (int idx = threadIdx.x; idx < kTotalVecs; idx += kThreads) {
            const int r     = idx / kVecPerRow;
            const int v_col = (idx - r * kVecPerRow) * 16;
            uint4* sk_dst = reinterpret_cast<uint4*>(s_k + r * kSmemStride + v_col);
            uint4* sv_dst = reinterpret_cast<uint4*>(s_v + r * kSmemStride + v_col);
            if (r < tile_len) {
                const int64_t kv_off = (static_cast<int64_t>(k_base + r) * num_kv_heads + head_kv) * kHeadDim + v_col;
                *sk_dst = *reinterpret_cast<const uint4*>(k + kv_off);
                *sv_dst = *reinterpret_cast<const uint4*>(v + kv_off);
            } else {
                const uint4 z = make_uint4(0u, 0u, 0u, 0u);
                *sk_dst = z; *sv_dst = z;
            }
        }
        if (threadIdx.x < kBc) {
            const int r = threadIdx.x;
            if (r < tile_len) {
                const int64_t h_idx = static_cast<int64_t>(k_base + r) * num_kv_heads + head_kv;
                s_ks[r] = k_scale[h_idx];
                s_vs[r] = v_scale[h_idx];
            } else {
                s_ks[r] = 0.0f; s_vs[r] = 0.0f;
            }
        }
        __syncthreads();

        float s_frag[kKN8][4];
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) s_frag[kn][0] = s_frag[kn][1] = s_frag[kn][2] = s_frag[kn][3] = 0.0f;

        #pragma unroll
        for (int dk = 0; dk < kDK32; ++dk) {
            const int d0 = dk * 32 + tid * 4;
            const int d1 = d0 + 16;
            #pragma unroll
            for (int kn = 0; kn < kKN8; ++kn) {
                const fp8_e4m3* kr = s_k + (kn * 8 + gid) * kSmemStride;
                mma_m16n8k32_e4m3(
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3],
                    q_frag[dk][0], q_frag[dk][1], q_frag[dk][2], q_frag[dk][3],
                    *reinterpret_cast<const uint32_t*>(kr + d0),
                    *reinterpret_cast<const uint32_t*>(kr + d1),
                    s_frag[kn][0], s_frag[kn][1], s_frag[kn][2], s_frag[kn][3]);
            }
        }

        const int lim0 = kCausal ? (kv_offset + r0) : (kv_end - 1);
        const int lim1 = kCausal ? (kv_offset + r1) : (kv_end - 1);
        float m0_tile = -1e30f, m1_tile = -1e30f;
        #pragma unroll
        for (int kn = 0; kn < kKN8; ++kn) {
            const int c0 = kn * 8 + tid * 2;
            const int col0 = k_base + c0;
            const int col1 = col0 + 1;
            s_frag[kn][0] = (col0 < kv_end && col0 <= lim0) ? (s_frag[kn][0] * sq0 * s_ks[c0])     : -1e30f;
            s_frag[kn][1] = (col1 < kv_end && col1 <= lim0) ? (s_frag[kn][1] * sq0 * s_ks[c0 + 1]) : -1e30f;
            s_frag[kn][2] = (col0 < kv_end && col0 <= lim1) ? (s_frag[kn][2] * sq1 * s_ks[c0])     : -1e30f;
            s_frag[kn][3] = (col1 < kv_end && col1 <= lim1) ? (s_frag[kn][3] * sq1 * s_ks[c0 + 1]) : -1e30f;
            m0_tile = fmaxf(m0_tile, fmaxf(s_frag[kn][0], s_frag[kn][1]));
            m1_tile = fmaxf(m1_tile, fmaxf(s_frag[kn][2], s_frag[kn][3]));
        }
        m0_tile = group4_max(m0_tile);
        m1_tile = group4_max(m1_tile);

        float vs_local = 0.0f;
        #pragma unroll
        for (int r = lane; r < kBc; r += 32) vs_local = fmaxf(vs_local, s_vs[r]);
        const float v_scale_tile = fmaxf(warp_max(vs_local), 1e-12f);
        const float v_scale_new  = fmaxf(v_scale_run, v_scale_tile);
        const float v_ratio      = (v_scale_run > 0.0f) ? (v_scale_run / v_scale_new) : 0.0f;
        const float inv_vs_new   = 448.0f / v_scale_new;

        const float m0_new = fmaxf(m0, m0_tile);
        const float m1_new = fmaxf(m1, m1_tile);
        const float alpha0 = (m0 > -1e29f && m0_new > -1e29f) ? __expf(m0 - m0_new) : 1.0f;
        const float alpha1 = (m1 > -1e29f && m1_new > -1e29f) ? __expf(m1 - m1_new) : 1.0f;
        const float os0 = alpha0 * v_ratio, os1 = alpha1 * v_ratio;

        l0 *= alpha0; l1 *= alpha1;
        #pragma unroll
        for (int dn = 0; dn < kDN8; ++dn) {
            o_frag[dn][0] *= os0; o_frag[dn][1] *= os0;
            o_frag[dn][2] *= os1; o_frag[dn][3] *= os1;
        }

        uint32_t p_frag[kKK32][4];
        float l0_tile = 0.0f, l1_tile = 0.0f;
        #pragma unroll
        for (int kk = 0; kk < kKK32; ++kk) {
            const int kn0 = kk * 4, kn1 = kn0 + 1, kn2 = kn0 + 2, kn3 = kn0 + 3;
            const int c0  = kk * 32 + tid * 2;
            const float vs0 = s_vs[c0] * inv_vs_new,      vs1 = s_vs[c0 + 1] * inv_vs_new;
            const float vs2 = s_vs[c0 + 8] * inv_vs_new,  vs3 = s_vs[c0 + 9] * inv_vs_new;
            const float vs4 = s_vs[c0 + 16] * inv_vs_new, vs5 = s_vs[c0 + 17] * inv_vs_new;
            const float vs6 = s_vs[c0 + 24] * inv_vs_new, vs7 = s_vs[c0 + 25] * inv_vs_new;

            const float p00 = (s_frag[kn0][0] > -1e29f) ? __expf(s_frag[kn0][0] - m0_new) : 0.0f;
            const float p01 = (s_frag[kn0][1] > -1e29f) ? __expf(s_frag[kn0][1] - m0_new) : 0.0f;
            const float p02 = (s_frag[kn1][0] > -1e29f) ? __expf(s_frag[kn1][0] - m0_new) : 0.0f;
            const float p03 = (s_frag[kn1][1] > -1e29f) ? __expf(s_frag[kn1][1] - m0_new) : 0.0f;
            const float p04 = (s_frag[kn2][0] > -1e29f) ? __expf(s_frag[kn2][0] - m0_new) : 0.0f;
            const float p05 = (s_frag[kn2][1] > -1e29f) ? __expf(s_frag[kn2][1] - m0_new) : 0.0f;
            const float p06 = (s_frag[kn3][0] > -1e29f) ? __expf(s_frag[kn3][0] - m0_new) : 0.0f;
            const float p07 = (s_frag[kn3][1] > -1e29f) ? __expf(s_frag[kn3][1] - m0_new) : 0.0f;

            const float p10 = (s_frag[kn0][2] > -1e29f) ? __expf(s_frag[kn0][2] - m1_new) : 0.0f;
            const float p11 = (s_frag[kn0][3] > -1e29f) ? __expf(s_frag[kn0][3] - m1_new) : 0.0f;
            const float p12 = (s_frag[kn1][2] > -1e29f) ? __expf(s_frag[kn1][2] - m1_new) : 0.0f;
            const float p13 = (s_frag[kn1][3] > -1e29f) ? __expf(s_frag[kn1][3] - m1_new) : 0.0f;
            const float p14 = (s_frag[kn2][2] > -1e29f) ? __expf(s_frag[kn2][2] - m1_new) : 0.0f;
            const float p15 = (s_frag[kn2][3] > -1e29f) ? __expf(s_frag[kn2][3] - m1_new) : 0.0f;
            const float p16 = (s_frag[kn3][2] > -1e29f) ? __expf(s_frag[kn3][2] - m1_new) : 0.0f;
            const float p17 = (s_frag[kn3][3] > -1e29f) ? __expf(s_frag[kn3][3] - m1_new) : 0.0f;

            l0_tile += ((p00 + p01) + (p02 + p03)) + ((p04 + p05) + (p06 + p07));
            l1_tile += ((p10 + p11) + (p12 + p13)) + ((p14 + p15) + (p16 + p17));

            p_frag[kk][0] = pack_f4_e4m3_u32(p00 * vs0, p01 * vs1, p02 * vs2, p03 * vs3);
            p_frag[kk][1] = pack_f4_e4m3_u32(p10 * vs0, p11 * vs1, p12 * vs2, p13 * vs3);
            p_frag[kk][2] = pack_f4_e4m3_u32(p04 * vs4, p05 * vs5, p06 * vs6, p07 * vs7);
            p_frag[kk][3] = pack_f4_e4m3_u32(p14 * vs4, p15 * vs5, p16 * vs6, p17 * vs7);
        }
        l0 += group4_sum(l0_tile); l1 += group4_sum(l1_tile);
        m0 = m0_new; m1 = m1_new;
        v_scale_run = v_scale_new;

        #pragma unroll
        for (int kk = 0; kk < kKK32; ++kk) {
            const int k0 = kk * 32 + tid * 2;
            #pragma unroll
            for (int dn = 0; dn < kDN8; ++dn) {
                const int d_col = dn * 8 + gid;
                const uint32_t vb0 = pack_fp8x4_u32(
                    s_v[(k0 + 0)  * kSmemStride + d_col], s_v[(k0 + 1)  * kSmemStride + d_col],
                    s_v[(k0 + 8)  * kSmemStride + d_col], s_v[(k0 + 9)  * kSmemStride + d_col]);
                const uint32_t vb1 = pack_fp8x4_u32(
                    s_v[(k0 + 16) * kSmemStride + d_col], s_v[(k0 + 17) * kSmemStride + d_col],
                    s_v[(k0 + 24) * kSmemStride + d_col], s_v[(k0 + 25) * kSmemStride + d_col]);
                mma_m16n8k32_e4m3(
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3],
                    p_frag[kk][0], p_frag[kk][1], p_frag[kk][2], p_frag[kk][3],
                    vb0, vb1,
                    o_frag[dn][0], o_frag[dn][1], o_frag[dn][2], o_frag[dn][3]);
            }
        }
        __syncthreads();
    }

    const float out_s0 = (l0 > 0.0f) ? (v_scale_run / (448.0f * l0)) : 0.0f;
    const float out_s1 = (l1 > 0.0f) ? (v_scale_run / (448.0f * l1)) : 0.0f;
    const int64_t o_r0_base = (static_cast<int64_t>(r0) * num_heads + head_q) * kHeadDim;
    const int64_t o_r1_base = (static_cast<int64_t>(r1) * num_heads + head_q) * kHeadDim;

    const int32_t k_tiles = ((num_heads * kHeadDim) / 32 + 3) / 4;
    const int32_t kb_head = (head_q * kHeadDim) / 32;
    #pragma unroll
    for (int kb_l = 0; kb_l < kDN8 / 4; ++kb_l) {
        const int dn0 = kb_l * 4;
        float v0[8], v1[8];
        float amax0 = 0.0f, amax1 = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            v0[2 * j]     = o_frag[dn0 + j][0] * out_s0;
            v0[2 * j + 1] = o_frag[dn0 + j][1] * out_s0;
            v1[2 * j]     = o_frag[dn0 + j][2] * out_s1;
            v1[2 * j + 1] = o_frag[dn0 + j][3] * out_s1;
            amax0 = fmaxf(amax0, fmaxf(fabsf(v0[2 * j]), fabsf(v0[2 * j + 1])));
            amax1 = fmaxf(amax1, fmaxf(fabsf(v1[2 * j]), fabsf(v1[2 * j + 1])));
        }
        const uint8_t e0 = mxfp8_amax_to_ue8m0(group4_max(amax0));
        const uint8_t e1 = mxfp8_amax_to_ue8m0(group4_max(amax1));
        const float inv0 = mxfp8_ue8m0_to_inv_scale(e0);
        const float inv1 = mxfp8_ue8m0_to_inv_scale(e1);
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int col = (dn0 + j) * 8 + tid * 2;
            if (r0_valid) {
                *reinterpret_cast<uint16_t*>(out_fp8 + o_r0_base + col) =
                    __nv_fp8x2_e4m3(make_float2(v0[2 * j] * inv0, v0[2 * j + 1] * inv0)).__x;
            }
            if (r1_valid) {
                *reinterpret_cast<uint16_t*>(out_fp8 + o_r1_base + col) =
                    __nv_fp8x2_e4m3(make_float2(v1[2 * j] * inv1, v1[2 * j + 1] * inv1)).__x;
            }
        }
        if (tid == 0) {
            if (r0_valid) out_sf[mxfp8_sf_offset(r0, kb_head + kb_l, k_tiles)] = e0;
            if (r1_valid) out_sf[mxfp8_sf_offset(r1, kb_head + kb_l, k_tiles)] = e1;
        }
    }
}

// Per-(token, head) BF16 -> FP8 quantizer (used before Causal FP8 Prefill FlashAttention)
__global__ void quantize_heads_bf16_to_fp8_kernel(
    const bf16* __restrict__ src,
    fp8_e4m3*   __restrict__ dst,
    float*      __restrict__ scale_out,
    int32_t                  num_heads,
    int32_t                  head_dim) {
    const int tok  = blockIdx.x;
    const int h    = blockIdx.y;
    const int lane = threadIdx.x;
    const int64_t h_idx = static_cast<int64_t>(tok) * num_heads + h;
    const bf16* sp = src + h_idx * head_dim;
    fp8_e4m3*   dp = dst + h_idx * head_dim;

    float lmax = 0.0f;
    for (int i = lane; i < head_dim; i += 32) lmax = fmaxf(lmax, fabsf(__bfloat162float(sp[i])));
    const float scale = fmaxf(warp_max(lmax) / 448.0f, 1e-12f);
    const float inv_s = 1.0f / scale;
    if (lane == 0) scale_out[h_idx] = scale;
    for (int i = lane; i < head_dim; i += 32) {
        dp[i] = fp8_e4m3(fminf(fmaxf(__bfloat162float(sp[i]) * inv_s, -448.0f), 448.0f));
    }
}

// =============================================================================
// 4. Decoder Interleaved M-RoPE [sec0, sec1, sec2] + KV Cache Write
//    Exact GLM-OCR math: rotates ADJACENT pairs (2k, 2k+1) with pos_t/pos_h/pos_w!
// =============================================================================
__global__ void decoder_qkv_mrope_kvwrite_kernel(
    const bf16*    __restrict__ qkv,
    const int32_t* __restrict__ pos_t,
    const int32_t* __restrict__ pos_h,
    const int32_t* __restrict__ pos_w,
    bf16*          __restrict__ q_out,
    bf16*          __restrict__ k_cache,
    bf16*          __restrict__ v_cache,
    int32_t                     kv_offset_imm,
    const int32_t* __restrict__ dev_kv_offset,
    int32_t                     num_heads,
    int32_t                     num_kv_heads,
    int32_t                     head_dim,
    int32_t                     sec0,
    int32_t                     sec01,
    float                       freq_step) {

    const int32_t kv_offset = (dev_kv_offset != nullptr) ? *dev_kv_offset : kv_offset_imm;
    const int tok  = blockIdx.x;
    const int gh   = blockIdx.y; // 0 .. Hq + 2*Hkv - 1
    const int lane = threadIdx.x;
    const int total_h = num_heads + 2 * num_kv_heads;
    const bf16* src = qkv + (static_cast<int64_t>(tok) * total_h + gh) * head_dim;

    if (gh >= num_heads + num_kv_heads) {
        // V: direct vectorized copy to v_cache[kv_offset + tok, vh]
        const int vh = gh - num_heads - num_kv_heads;
        bf16* dst = v_cache + (static_cast<int64_t>(kv_offset + tok) * num_kv_heads + vh) * head_dim;
        if (head_dim == 128) {
            *reinterpret_cast<uint2*>(dst + lane * 4) = *reinterpret_cast<const uint2*>(src + lane * 4);
        } else {
            for (int i = lane; i < head_dim; i += 32) dst[i] = src[i];
        }
        return;
    }

    const bool is_q = (gh < num_heads);
    bf16* dst = is_q
        ? (q_out + (static_cast<int64_t>(tok) * num_heads + gh) * head_dim)
        : (k_cache + (static_cast<int64_t>(kv_offset + tok) * num_kv_heads + (gh - num_heads)) * head_dim);

    const float pt = static_cast<float>(pos_t[tok]);
    const float ph = static_cast<float>(pos_h[tok]);
    const float pw = static_cast<float>(pos_w[tok]);
    const int half_d = head_dim >> 1; // 64 pairs

    for (int k = lane; k < half_d; k += 32) {
        const float pos = (k < sec0) ? pt : ((k < sec01) ? ph : pw);
        const float inv_freq = __expf(static_cast<float>(k) * freq_step);
        float s, c;
        __sincosf(pos * inv_freq, &s, &c);
        const float x0 = __bfloat162float(src[2 * k]);
        const float x1 = __bfloat162float(src[2 * k + 1]);
        dst[2 * k]     = __float2bfloat16_rn(x0 * c - x1 * s);
        dst[2 * k + 1] = __float2bfloat16_rn(x1 * c + x0 * s);
    }
}

// =============================================================================
// 5. Register-Only Zero-SMEM Shared-KV GQA Split-KV FlashDecoding (d=128, GQA 2:1, M=1..8)
//    - kMaxSplits = 32 -> 8 * 32 = 256 blocks (~10 blocks/SM on RTX 5060) for full GDDR7 saturation!
//    - ZERO shared memory, ZERO __syncthreads()!
//    - For M=1..4 (kWarps=1): 1 warp holds ALL 2*M queries in compact uint2 registers,
//      reading each K/V token ONCE from GDDR7 and reusing it across all 2*M queries (8x reuse at M=4!).
//    - Split into branchless bulk loop (t < kv_offset, 99.7% of tokens) + tiny causal tail.
//    - 100% static CUDA Graph compatible via device-side `dev_kv_offset`!
// =============================================================================
constexpr int kMaxSplits = 32;

template <int kM, int kWarps>
__global__ void flash_decoding_shared_kv_gqa2_kernel(
    const bf16*    __restrict__ q,             // [kM, 2*Hkv, 128]
    const bf16*    __restrict__ k_cache,       // [max_seq, Hkv, 128]
    const bf16*    __restrict__ v_cache,       // [max_seq, Hkv, 128]
    float*         __restrict__ scratch,       // [kM, 2*Hkv, num_splits, 130]
    int32_t                     kv_offset_imm,
    const int32_t* __restrict__ dev_kv_offset,
    int32_t                     num_kv_heads,
    int32_t                     num_splits,
    float                       attn_scale) {

    static_assert(kWarps == 1 || kWarps == 2, "kWarps must be 1 or 2");
    constexpr int kQPerWarp = (kWarps == 1) ? (2 * kM) : kM;

    const int hkv  = blockIdx.x;
    const int sp   = blockIdx.y;
    const int wid  = (kWarps == 1) ? 0 : (threadIdx.x >> 5);
    const int lane = threadIdx.x & 31;
    const int num_heads = num_kv_heads * 2;

    const int32_t kv_offset = (dev_kv_offset != nullptr) ? *dev_kv_offset : kv_offset_imm;
    const int32_t max_kv    = kv_offset + kM;
    const int32_t chunk     = (max_kv + num_splits - 1) / num_splits;
    const int32_t t0        = sp * chunk;
    const int32_t t1        = min(max_kv, t0 + chunk);

    if (t0 >= t1) {
        if (lane == 0) {
            #pragma unroll
            for (int u = 0; u < kQPerWarp; ++u) {
                const int m_idx = (kWarps == 1) ? (u >> 1) : u;
                const int hq    = (kWarps == 1) ? (hkv * 2 + (u & 1)) : (hkv * 2 + wid);
                float* slot = scratch + ((static_cast<int64_t>(m_idx) * num_heads + hq) * num_splits + sp) * 130;
                slot[0] = -1e30f;
                slot[1] = 0.0f;
            }
        }
        return;
    }

    // Load this warp's queries into compact uint2 registers (exact BF16, zero SMEM!)
    uint2 q_raw[kQPerWarp];
    float o0[kQPerWarp], o1[kQPerWarp], o2[kQPerWarp], o3[kQPerWarp];
    float m_run[kQPerWarp], l_run[kQPerWarp];

    #pragma unroll
    for (int u = 0; u < kQPerWarp; ++u) {
        const int m_idx = (kWarps == 1) ? (u >> 1) : u;
        const int hq    = (kWarps == 1) ? (hkv * 2 + (u & 1)) : (hkv * 2 + wid);
        const bf16* q_ptr = q + (static_cast<int64_t>(m_idx) * num_heads + hq) * 128 + lane * 4;
        q_raw[u] = __ldg(reinterpret_cast<const uint2*>(q_ptr));
        o0[u] = o1[u] = o2[u] = o3[u] = 0.0f;
        m_run[u] = -1e30f;
        l_run[u] = 0.0f;
    }

    const int64_t kv_stride = static_cast<int64_t>(num_kv_heads) * 128;
    const int64_t head_off  = static_cast<int64_t>(hkv) * 128 + lane * 4;

    // 1. Fast branchless bulk loop: t in [t0, min(t1, kv_offset)) — ALL queries are causally valid!
    const int32_t t_bulk_end = min(t1, kv_offset);
    for (int32_t t = t0; t < t_bulk_end; ++t) {
        const int64_t kv_off = static_cast<int64_t>(t) * kv_stride + head_off;
        const uint2 rk = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_off));
        const uint2 rv = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_off));
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&rk);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const float2 k01 = __bfloat1622float2(kp[0]), k23 = __bfloat1622float2(kp[1]);
        const float2 v01 = __bfloat1622float2(vp[0]), v23 = __bfloat1622float2(vp[1]);

        #pragma unroll
        for (int u = 0; u < kQPerWarp; ++u) {
            const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q_raw[u]);
            const float2 q01 = __bfloat1622float2(qp[0]);
            const float2 q23 = __bfloat1622float2(qp[1]);
            const float dot = fmaf(q01.x, k01.x, fmaf(q01.y, k01.y, fmaf(q23.x, k23.x, q23.y * k23.y)));
            const float score = warp_sum(dot) * attn_scale;
            const float m_new = fmaxf(m_run[u], score);
            const float alpha = __expf(m_run[u] - m_new);
            const float p     = __expf(score - m_new);
            l_run[u] = l_run[u] * alpha + p;
            o0[u] = fmaf(o0[u], alpha, p * v01.x);
            o1[u] = fmaf(o1[u], alpha, p * v01.y);
            o2[u] = fmaf(o2[u], alpha, p * v23.x);
            o3[u] = fmaf(o3[u], alpha, p * v23.y);
            m_run[u] = m_new;
        }
    }

    // 2. Tiny causal tail loop: t in [max(t0, kv_offset), t1) (at most kM tokens!)
    for (int32_t t = max(t0, kv_offset); t < t1; ++t) {
        const int64_t kv_off = static_cast<int64_t>(t) * kv_stride + head_off;
        const uint2 rk = __ldg(reinterpret_cast<const uint2*>(k_cache + kv_off));
        const uint2 rv = __ldg(reinterpret_cast<const uint2*>(v_cache + kv_off));
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&rk);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const float2 k01 = __bfloat1622float2(kp[0]), k23 = __bfloat1622float2(kp[1]);
        const float2 v01 = __bfloat1622float2(vp[0]), v23 = __bfloat1622float2(vp[1]);

        #pragma unroll
        for (int u = 0; u < kQPerWarp; ++u) {
            const int m_idx = (kWarps == 1) ? (u >> 1) : u;
            if (t <= kv_offset + m_idx) {
                const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&q_raw[u]);
                const float2 q01 = __bfloat1622float2(qp[0]);
                const float2 q23 = __bfloat1622float2(qp[1]);
                const float dot = fmaf(q01.x, k01.x, fmaf(q01.y, k01.y, fmaf(q23.x, k23.x, q23.y * k23.y)));
                const float score = warp_sum(dot) * attn_scale;
                const float m_new = fmaxf(m_run[u], score);
                const float alpha = __expf(m_run[u] - m_new);
                const float p     = __expf(score - m_new);
                l_run[u] = l_run[u] * alpha + p;
                o0[u] = fmaf(o0[u], alpha, p * v01.x);
                o1[u] = fmaf(o1[u], alpha, p * v01.y);
                o2[u] = fmaf(o2[u], alpha, p * v23.x);
                o3[u] = fmaf(o3[u], alpha, p * v23.y);
                m_run[u] = m_new;
            }
        }
    }

    // Store per-split partial softmax state for merge kernel
    #pragma unroll
    for (int u = 0; u < kQPerWarp; ++u) {
        const int m_idx = (kWarps == 1) ? (u >> 1) : u;
        const int hq    = (kWarps == 1) ? (hkv * 2 + (u & 1)) : (hkv * 2 + wid);
        float* slot = scratch + ((static_cast<int64_t>(m_idx) * num_heads + hq) * num_splits + sp) * 130;
        if (lane == 0) { slot[0] = m_run[u]; slot[1] = l_run[u]; }
        slot[2 + lane * 4 + 0] = o0[u];
        slot[2 + lane * 4 + 1] = o1[u];
        slot[2 + lane * 4 + 2] = o2[u];
        slot[2 + lane * 4 + 3] = o3[u];
    }
}

__global__ void flash_decoding_split_kernel(
    const bf16* __restrict__ q,
    const bf16* __restrict__ k_cache,
    const bf16* __restrict__ v_cache,
    float*      __restrict__ scratch, // [M, Hq, num_splits, 130] -> (m, l, o[128])
    int32_t                  M,
    int32_t                  kv_offset,
    int32_t                  num_heads,
    int32_t                  num_kv_heads,
    int32_t                  num_splits,
    float                    attn_scale) {

    const int q_idx = blockIdx.x;
    const int hq    = blockIdx.y;
    const int sp    = blockIdx.z;
    const int lane  = threadIdx.x; // 32 threads = 1 warp, 4 elems/thread = 128!

    const int hkv    = hq / (num_heads / num_kv_heads);
    const int kv_len = kv_offset + q_idx + 1;
    const int chunk  = (kv_len + num_splits - 1) / num_splits;
    const int t0     = sp * chunk;
    const int t1     = min(kv_len, t0 + chunk);

    float* out_slot = scratch + ((static_cast<int64_t>(q_idx) * num_heads + hq) * num_splits + sp) * 130;
    if (t0 >= t1) {
        if (lane == 0) { out_slot[0] = -1e30f; out_slot[1] = 0.0f; }
        return;
    }

    const bf16* q_ptr = q + (static_cast<int64_t>(q_idx) * num_heads + hq) * 128;
    const uint2 rq = *reinterpret_cast<const uint2*>(q_ptr + lane * 4);
    const __nv_bfloat162* qp = reinterpret_cast<const __nv_bfloat162*>(&rq);
    float2 q01 = __bfloat1622float2(qp[0]), q23 = __bfloat1622float2(qp[1]);
    q01.x *= attn_scale; q01.y *= attn_scale; q23.x *= attn_scale; q23.y *= attn_scale;

    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    float m_run = -1e30f, l_run = 0.0f;

    for (int t = t0; t < t1; ++t) {
        const int64_t kv_off = (static_cast<int64_t>(t) * num_kv_heads + hkv) * 128 + lane * 4;
        const uint2 rk = *reinterpret_cast<const uint2*>(k_cache + kv_off);
        const __nv_bfloat162* kp = reinterpret_cast<const __nv_bfloat162*>(&rk);
        const float2 k01 = __bfloat1622float2(kp[0]), k23 = __bfloat1622float2(kp[1]);
        float dot = (q01.x * k01.x + q01.y * k01.y) + (q23.x * k23.x + q23.y * k23.y);
        const float score = warp_sum(dot);

        const float m_new = fmaxf(m_run, score);
        const float alpha = __expf(m_run - m_new);
        const float p     = __expf(score - m_new);
        l_run = l_run * alpha + p;

        const uint2 rv = *reinterpret_cast<const uint2*>(v_cache + kv_off);
        const __nv_bfloat162* vp = reinterpret_cast<const __nv_bfloat162*>(&rv);
        const float2 v01 = __bfloat1622float2(vp[0]), v23 = __bfloat1622float2(vp[1]);
        o0 = o0 * alpha + p * v01.x;
        o1 = o1 * alpha + p * v01.y;
        o2 = o2 * alpha + p * v23.x;
        o3 = o3 * alpha + p * v23.y;
        m_run = m_new;
    }

    if (lane == 0) { out_slot[0] = m_run; out_slot[1] = l_run; }
    out_slot[2 + lane * 4 + 0] = o0;
    out_slot[2 + lane * 4 + 1] = o1;
    out_slot[2 + lane * 4 + 2] = o2;
    out_slot[2 + lane * 4 + 3] = o3;
}

__global__ void flash_decoding_merge_kernel(
    const float* __restrict__ scratch,
    bf16*        __restrict__ out,
    int32_t                   num_heads,
    int32_t                   num_splits) {

    const int q_idx = blockIdx.x;
    const int hq    = blockIdx.y;
    const int lane  = threadIdx.x; // 32 threads, 4 elems/thread = 128

    const float* base = scratch + (static_cast<int64_t>(q_idx) * num_heads + hq) * num_splits * 130;
    float m_max = -1e30f;
    for (int s = 0; s < num_splits; ++s) {
        m_max = fmaxf(m_max, base[s * 130]);
    }

    float l_tot = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
    for (int s = 0; s < num_splits; ++s) {
        const float* slot = base + s * 130;
        const float ls = slot[1];
        if (ls <= 0.0f) continue;
        const float w = __expf(slot[0] - m_max);
        l_tot += ls * w;
        o0 += slot[2 + lane * 4 + 0] * w;
        o1 += slot[2 + lane * 4 + 1] * w;
        o2 += slot[2 + lane * 4 + 2] * w;
        o3 += slot[2 + lane * 4 + 3] * w;
    }

    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    bf16* dst = out + (static_cast<int64_t>(q_idx) * num_heads + hq) * 128 + lane * 4;
    __nv_bfloat162 p0 = __floats2bfloat162_rn(o0 * inv_l, o1 * inv_l);
    __nv_bfloat162 p1 = __floats2bfloat162_rn(o2 * inv_l, o3 * inv_l);
    uint2 u;
    u.x = *reinterpret_cast<const uint32_t*>(&p0);
    u.y = *reinterpret_cast<const uint32_t*>(&p1);
    *reinterpret_cast<uint2*>(dst) = u;
}

} // namespace

void launch_vision_qkv_rope_bf16(
    const bf16* qkv, const bf16* q_norm, const bf16* k_norm,
    const int32_t* pos_y, const int32_t* pos_x,
    bf16* q_out, bf16* k_out, bf16* v_out,
    int32_t num_tokens, int32_t num_heads, int32_t head_dim, float rope_theta, float eps, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    const float freq_step = -2.0f * std::log(rope_theta) / static_cast<float>(head_dim / 2);
    if (head_dim == 64) {
        dim3 grid((num_tokens + 3) / 4, 3 * num_heads);
        vision_qkv_rope_d64_kernel<false><<<grid, 128, 0, stream>>>(
            qkv, q_norm, k_norm, pos_y, pos_x, q_out, k_out, v_out,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            num_tokens, num_heads, freq_step, eps);
    } else {
        dim3 grid(num_tokens, 3 * num_heads);
        vision_qkv_rope_kernel<false><<<grid, 32, static_cast<size_t>(head_dim) * sizeof(float), stream>>>(
            qkv, q_norm, k_norm, pos_y, pos_x, q_out, k_out, v_out,
            nullptr, nullptr, nullptr, nullptr, nullptr, nullptr,
            num_heads, head_dim, freq_step, eps);
    }
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_vision_qkv_rope_fp8(
    const bf16* qkv, const bf16* q_norm, const bf16* k_norm,
    const int32_t* pos_y, const int32_t* pos_x,
    fp8_e4m3* q_out, fp8_e4m3* k_out, fp8_e4m3* v_out,
    float* q_scale, float* k_scale, float* v_scale,
    int32_t num_tokens, int32_t num_heads, int32_t head_dim, float rope_theta, float eps, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    const float freq_step = -2.0f * std::log(rope_theta) / static_cast<float>(head_dim / 2);
    if (head_dim == 64) {
        dim3 grid((num_tokens + 3) / 4, 3 * num_heads);
        vision_qkv_rope_d64_kernel<true><<<grid, 128, 0, stream>>>(
            qkv, q_norm, k_norm, pos_y, pos_x, nullptr, nullptr, nullptr,
            q_out, k_out, v_out, q_scale, k_scale, v_scale,
            num_tokens, num_heads, freq_step, eps);
    } else {
        dim3 grid(num_tokens, 3 * num_heads);
        vision_qkv_rope_kernel<true><<<grid, 32, static_cast<size_t>(head_dim) * sizeof(float), stream>>>(
            qkv, q_norm, k_norm, pos_y, pos_x, nullptr, nullptr, nullptr,
            q_out, k_out, v_out, q_scale, k_scale, v_scale,
            num_heads, head_dim, freq_step, eps);
    }
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_vision_attn_bf16(
    const bf16* q, const bf16* k, const bf16* v, bf16* out,
    int32_t num_tokens, int32_t num_heads, int32_t head_dim, float attn_scale, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (head_dim != 64) throw std::invalid_argument("launch_vision_attn_bf16 expects head_dim == 64");
    dim3 grid((num_tokens + 63) / 64, num_heads);
    bf16_mma_flash_attn_kernel<64, 64><<<grid, 128, 0, stream>>>(
        q, k, v, out, num_tokens, num_heads, attn_scale);
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_vision_attn_fp8_mxfp8_out(
    const fp8_e4m3* q, const fp8_e4m3* k, const fp8_e4m3* v,
    const float* q_scale, const float* k_scale, const float* v_scale,
    fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t num_tokens, int32_t padded_tokens, int32_t num_heads, int32_t head_dim,
    float attn_scale, cudaStream_t stream) {
    if (num_tokens <= 0) return;
    if (head_dim != 64) throw std::invalid_argument("launch_vision_attn_fp8_mxfp8_out expects head_dim == 64");
    dim3 grid((num_tokens + 63) / 64, num_heads);
    fp8_flash_attn_mxfp8_out_kernel<64, false, 64><<<grid, 128, 0, stream>>>(
        q, k, v, q_scale, k_scale, v_scale, out_fp8, out_sf,
        num_tokens, 0, num_heads, num_heads, attn_scale);
    GLMOCR_CUDA_CHECK(cudaGetLastError());
    if (padded_tokens > num_tokens) {
        launch_mxfp8_zero_pad_rows(out_fp8, out_sf, num_tokens, padded_tokens, num_heads * head_dim, stream);
    }
}

void launch_decoder_qkv_mrope_kvwrite(
    const bf16* qkv, const int32_t* pos_t, const int32_t* pos_h, const int32_t* pos_w,
    bf16* q_out, bf16* k_cache, bf16* v_cache,
    int32_t num_tokens, int32_t kv_offset, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    int32_t sec0, int32_t sec1, float rope_theta, cudaStream_t stream, const int32_t* dev_kv_offset) {
    if (num_tokens <= 0) return;
    const float freq_step = -2.0f * std::log(rope_theta) / static_cast<float>(head_dim);
    dim3 grid(num_tokens, num_heads + 2 * num_kv_heads);
    decoder_qkv_mrope_kvwrite_kernel<<<grid, 32, 0, stream>>>(
        qkv, pos_t, pos_h, pos_w, q_out, k_cache, v_cache,
        kv_offset, dev_kv_offset, num_heads, num_kv_heads, head_dim, sec0, sec0 + sec1, freq_step);
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_decoder_causal_gqa_bf16(
    const bf16* q, const bf16* k_cache, const bf16* v_cache, bf16* out, float* split_scratch,
    int32_t M, int32_t kv_offset, int32_t num_heads, int32_t num_kv_heads, int32_t head_dim,
    float attn_scale, cudaStream_t stream, const int32_t* dev_kv_offset) {
    if (M <= 0) return;
    if (head_dim != 128) throw std::invalid_argument("launch_decoder_causal_gqa_bf16 expects head_dim == 128");

    const bool use_split = (M <= 8) && (split_scratch != nullptr) &&
                           (dev_kv_offset != nullptr || (kv_offset + M) >= 64);
    if (use_split) {
        const int32_t num_splits = (dev_kv_offset != nullptr)
            ? kMaxSplits
            : std::min(kMaxSplits, std::max(1, (kv_offset + M) / 64));

        if (num_heads == 2 * num_kv_heads) {
            // Fast Register-Only Zero-SMEM GQA 2:1 FlashDecoding (reads GDDR7 KV ONCE across all 2*M queries!)
            dim3 g1(num_kv_heads, num_splits);
            if      (M == 1) flash_decoding_shared_kv_gqa2_kernel<1, 1><<<g1, 32, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 2) flash_decoding_shared_kv_gqa2_kernel<2, 1><<<g1, 32, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 3) flash_decoding_shared_kv_gqa2_kernel<3, 1><<<g1, 32, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 4) flash_decoding_shared_kv_gqa2_kernel<4, 1><<<g1, 32, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 5) flash_decoding_shared_kv_gqa2_kernel<5, 2><<<g1, 64, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 6) flash_decoding_shared_kv_gqa2_kernel<6, 2><<<g1, 64, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else if (M == 7) flash_decoding_shared_kv_gqa2_kernel<7, 2><<<g1, 64, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
            else             flash_decoding_shared_kv_gqa2_kernel<8, 2><<<g1, 64, 0, stream>>>(q, k_cache, v_cache, split_scratch, kv_offset, dev_kv_offset, num_kv_heads, num_splits, attn_scale);
        } else {
            dim3 g1(M, num_heads, num_splits);
            flash_decoding_split_kernel<<<g1, 32, 0, stream>>>(
                q, k_cache, v_cache, split_scratch, M, kv_offset, num_heads, num_kv_heads, num_splits, attn_scale);
        }
        dim3 g2(M, num_heads);
        flash_decoding_merge_kernel<<<g2, 32, 0, stream>>>(split_scratch, out, num_heads, num_splits);
    } else {
        dim3 grid((M + 3) / 4, num_heads);
        bf16_flash_attn_kernel<128, true><<<grid, 128, 0, stream>>>(
            q, k_cache, v_cache, out, M, kv_offset, num_heads, num_kv_heads, attn_scale);
    }
    GLMOCR_CUDA_CHECK(cudaGetLastError());
}

void launch_decoder_causal_gqa_prefill_fp8_mxfp8_out(
    const bf16* q_bf16, const bf16* k_cache, const bf16* v_cache,
    fp8_e4m3* q_fp8_tmp, fp8_e4m3* k_fp8_tmp, fp8_e4m3* v_fp8_tmp,
    float* q_s_tmp, float* k_s_tmp, float* v_s_tmp,
    fp8_e4m3* out_fp8, uint8_t* out_sf,
    int32_t M, int32_t padded_M, int32_t kv_offset, int32_t num_heads, int32_t num_kv_heads,
    int32_t head_dim, float attn_scale, cudaStream_t stream) {
    if (M <= 0) return;
    const int32_t kv_total = kv_offset + M;
    quantize_heads_bf16_to_fp8_kernel<<<dim3(M, num_heads), 32, 0, stream>>>(
        q_bf16, q_fp8_tmp, q_s_tmp, num_heads, head_dim);
    quantize_heads_bf16_to_fp8_kernel<<<dim3(kv_total, num_kv_heads), 32, 0, stream>>>(
        k_cache, k_fp8_tmp, k_s_tmp, num_kv_heads, head_dim);
    quantize_heads_bf16_to_fp8_kernel<<<dim3(kv_total, num_kv_heads), 32, 0, stream>>>(
        v_cache, v_fp8_tmp, v_s_tmp, num_kv_heads, head_dim);

    dim3 grid((M + 63) / 64, num_heads);
    fp8_flash_attn_mxfp8_out_kernel<128, true, 64><<<grid, 128, 0, stream>>>(
        q_fp8_tmp, k_fp8_tmp, v_fp8_tmp, q_s_tmp, k_s_tmp, v_s_tmp,
        out_fp8, out_sf, M, kv_offset, num_heads, num_kv_heads, attn_scale);
    GLMOCR_CUDA_CHECK(cudaGetLastError());
    if (padded_M > M) {
        launch_mxfp8_zero_pad_rows(out_fp8, out_sf, M, padded_M, num_heads * head_dim, stream);
    }
}

} // namespace glmocr
