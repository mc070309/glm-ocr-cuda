#pragma once

#include "glmocr/common.hpp"
#include <cstdint>

namespace glmocr {

// Extract uint8 RGB [H, W, 3] -> BF16 normalized patches [n_patches, 14*14*3] in 2x2 merge-block order
// and emit 2D patch coordinates (pos_y[p], pos_x[p]) for Vision 2D Axial RoPE.
void launch_vision_patch_extract(
    const uint8_t* dev_rgb,
    bf16*          patches_out,
    int32_t*       pos_y_out,
    int32_t*       pos_x_out,
    int32_t        height,
    int32_t        width,
    int32_t        patch_size,
    int32_t        merge_size,
    cudaStream_t   stream);

// RMSNorm: out = RMSNorm(x, w, eps)
void launch_rms_norm(
    const bf16*  x,
    const bf16*  w,
    bf16*        out,
    int32_t      rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// RMSNorm writing Blackwell MXFP8 (VEC32_UE8M0) directly (with zero-padding to padded_rows)
void launch_rms_norm_mxfp8(
    const bf16*  x,
    const bf16*  w,
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// Fused Post-RMSNorm (optional if w_post == nullptr) + Residual Add + Next Pre-RMSNorm (optional if next_out == nullptr)
void launch_postnorm_res_prenorm(
    const bf16*  sub_out,
    const bf16*  w_post,     // nullable (Vision has no post-norm; Decoder has post-norm!)
    bf16*        residual,   // in-place updated
    const bf16*  w_next_pre, // nullable
    bf16*        next_out,   // nullable
    int32_t      rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// Zero-Quantization MXFP8 version (supports dim = 1024 and 1536, zero SMEM, uint2 vectorized!)
void launch_postnorm_res_prenorm_mxfp8(
    const bf16*  sub_out,
    const bf16*  w_post,
    bf16*        residual,
    const bf16*  w_next_pre,
    fp8_e4m3*    next_fp8,
    uint8_t*     next_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// LayerNorm (mean + var + weight + bias) + exact GELU_erf (for GLM-OCR Vision PatchMerger)
void launch_layernorm_gelu_erf(
    const bf16*  x,
    const bf16*  w,
    const bf16*  b,
    bf16*        out,
    int32_t      rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// Fused SwiGLU: out = SiLU(gate) * up where gate_up has shape [rows, 2 * d_ff] (gate = first half, up = second half)
void launch_fused_swiglu(
    const bf16*  gate_up,
    bf16*        out,
    int32_t      rows,
    int32_t      d_ff,
    cudaStream_t stream);

// Fused SwiGLU writing Blackwell MXFP8 (VEC32_UE8M0) directly!
void launch_fused_swiglu_mxfp8(
    const bf16*  gate_up,
    fp8_e4m3*    out_fp8,
    uint8_t*     out_sf,
    int32_t      rows,
    int32_t      padded_rows,
    int32_t      d_ff,
    cudaStream_t stream);

// Token embedding lookup: out[i] = emb_table[token_ids[i]]
void launch_embed_lookup(
    const bf16*    emb_table,
    const int32_t* token_ids,
    bf16*          out,
    int32_t        num_tokens,
    int32_t        dim,
    cudaStream_t   stream);

// Scatter visual tokens [n_vis, dim] into decoder input [seq_len, dim] starting at img_offset
void launch_scatter_vision(
    const bf16*  vis_tokens,
    bf16*        dec_inp,
    int32_t      img_offset,
    int32_t      n_vis,
    int32_t      dim,
    cudaStream_t stream);

// MTP fusion: out[r, 0:dim] = RMSNorm(e[r], enorm), out[r, dim:2*dim] = RMSNorm(h[r], hnorm)
void launch_mtp_concat_norm(
    const bf16*  e_emb,     // [rows, dim]
    const bf16*  h_hidden,  // [rows, dim]
    const bf16*  enorm_w,   // [dim]
    const bf16*  hnorm_w,   // [dim]
    bf16*        out_2d,    // [rows, 2 * dim]
    int32_t      rows,
    int32_t      dim,
    float        eps,
    cudaStream_t stream);

// Fast GPU argmax over FP32 logits [rows, vocab_size] -> int32_t out_ids[rows]
void launch_argmax_f32(
    const float* logits,
    int32_t*     out_ids,
    int32_t      rows,
    int32_t      vocab_size,
    cudaStream_t stream);

} // namespace glmocr
