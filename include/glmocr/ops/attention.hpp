#pragma once

#include "glmocr/common.hpp"
#include <cstdint>

namespace glmocr {

// Vision: split QKV [T, 3*H*64], apply q_norm/k_norm (RMSNorm) + 2D Axial Split-Half RoPE -> BF16 Q, K, V
void launch_vision_qkv_rope_bf16(
    const bf16*    qkv,
    const bf16*    q_norm,
    const bf16*    k_norm,
    const int32_t* pos_y,
    const int32_t* pos_x,
    bf16*          q_out,
    bf16*          k_out,
    bf16*          v_out,
    int32_t        num_tokens,
    int32_t        num_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    cudaStream_t   stream);

// Vision: fused QKV norm + 2D Axial RoPE + Per-(Token,Head) FP8 E4M3 quantization!
void launch_vision_qkv_rope_fp8(
    const bf16*    qkv,
    const bf16*    q_norm,
    const bf16*    k_norm,
    const int32_t* pos_y,
    const int32_t* pos_x,
    fp8_e4m3*      q_out,
    fp8_e4m3*      k_out,
    fp8_e4m3*      v_out,
    float*         q_scale,
    float*         k_scale,
    float*         v_scale,
    int32_t        num_tokens,
    int32_t        num_heads,
    int32_t        head_dim,
    float          rope_theta,
    float          eps,
    cudaStream_t   stream);

// Vision Bidirectional Full Attention (d=64): BF16 online-softmax
void launch_vision_attn_bf16(
    const bf16*  q,
    const bf16*  k,
    const bf16*  v,
    bf16*        out,
    int32_t      num_tokens,
    int32_t      num_heads,
    int32_t      head_dim,
    float        attn_scale,
    cudaStream_t stream);

// Vision Bidirectional Full Attention (d=64): Blackwell m16n8k32.e4m3 FP8 FlashAttention -> DIRECT MXFP8 output!
void launch_vision_attn_fp8_mxfp8_out(
    const fp8_e4m3* q,
    const fp8_e4m3* k,
    const fp8_e4m3* v,
    const float*    q_scale,
    const float*    k_scale,
    const float*    v_scale,
    fp8_e4m3*       out_fp8,
    uint8_t*        out_sf,
    int32_t         num_tokens,
    int32_t         padded_tokens,
    int32_t         num_heads,
    int32_t         head_dim,
    float           attn_scale,
    cudaStream_t    stream);

// Decoder: split fused QKV [M, (Hq + 2*Hkv)*128], apply Interleaved M-RoPE [16,24,24] to Q & K,
// and scatter K/V directly into KV Cache [max_seq, Hkv, 128] at [kv_offset .. kv_offset + M).
// If dev_kv_offset != nullptr, reads kv_offset dynamically on GPU (100% static CUDA Graph safe!).
void launch_decoder_qkv_mrope_kvwrite(
    const bf16*    qkv,
    const int32_t* pos_t,      // [M]
    const int32_t* pos_h,      // [M]
    const int32_t* pos_w,      // [M]
    bf16*          q_out,      // [M, Hq, 128]
    bf16*          k_cache,    // [max_seq, Hkv, 128]
    bf16*          v_cache,    // [max_seq, Hkv, 128]
    int32_t        num_tokens, // M
    int32_t        kv_offset,  // past_len (ignored if dev_kv_offset != nullptr)
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    int32_t        sec0,
    int32_t        sec1,
    float          rope_theta,
    cudaStream_t   stream,
    const int32_t* dev_kv_offset = nullptr);

// Decoder Causal GQA Attention (d=128, supports Prefill M>=1, Decode M=1, and MTP Verify M=2..8!):
// Q: [M, Hq, 128], K/V cache: [kv_len, Hkv, 128], causal rule: key_pos <= kv_offset + q_idx.
// Uses Shared-KV GQA Split-KV FlashDecoding for small M (1..8) and tiled FlashAttention for Prefill!
// If dev_kv_offset != nullptr, reads kv_offset dynamically on GPU (100% static CUDA Graph safe!).
void launch_decoder_causal_gqa_bf16(
    const bf16*    q,
    const bf16*    k_cache,
    const bf16*    v_cache,
    bf16*          out,          // [M, Hq, 128]
    float*         split_scratch,// scratch for Split-KV FlashDecoding (at least M * Hq * 16 * (128 + 2) floats)
    int32_t        M,
    int32_t        kv_offset,    // past_len (ignored if dev_kv_offset != nullptr)
    int32_t        num_heads,
    int32_t        num_kv_heads,
    int32_t        head_dim,
    float          attn_scale,
    cudaStream_t   stream,
    const int32_t* dev_kv_offset = nullptr);

// Decoder Prefill Causal GQA Attention (d=128): Blackwell m16n8k32.e4m3 FP8 -> DIRECT MXFP8 output!
// Quantizes Q/K/V on the fly (only used for Prefill M >= 32 where Tensor Core compute dominates).
void launch_decoder_causal_gqa_prefill_fp8_mxfp8_out(
    const bf16*  q_bf16,
    const bf16*  k_cache,
    const bf16*  v_cache,
    fp8_e4m3*    q_fp8_tmp,
    fp8_e4m3*    k_fp8_tmp,
    fp8_e4m3*    v_fp8_tmp,
    float*       q_s_tmp,
    float*       k_s_tmp,
    float*       v_s_tmp,
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      M,
    int32_t      padded_M,
    int32_t      kv_offset,
    int32_t      num_heads,
    int32_t      num_kv_heads,
    int32_t      head_dim,
    float        attn_scale,
    cudaStream_t stream);

} // namespace glmocr
