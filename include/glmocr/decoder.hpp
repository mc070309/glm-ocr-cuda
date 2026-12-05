#pragma once

#include "glmocr/arena.hpp"
#include "glmocr/common.hpp"
#include "glmocr/model_loader.hpp"
#include "glmocr/ops/gemm.hpp"

#include <cstdint>

namespace glmocr {

// Pre-allocated GPU KV Cache for 16 Main Decoder layers + 1 Native Layer-16 MTP layer.
class KvCache {
public:
    KvCache(const GlmOcrConfig& cfg, int32_t max_seq_len, bool alloc_mtp = true);
    ~KvCache();

    KvCache(const KvCache&)            = delete;
    KvCache& operator=(const KvCache&) = delete;

    bf16* k_layer(int32_t layer) noexcept { return main_k_ + static_cast<size_t>(layer) * layer_stride_; }
    bf16* v_layer(int32_t layer) noexcept { return main_v_ + static_cast<size_t>(layer) * layer_stride_; }
    bf16* mtp_k() noexcept { return mtp_k_; }
    bf16* mtp_v() noexcept { return mtp_v_; }

    int32_t max_seq_len() const noexcept { return max_seq_len_; }
    bool    has_mtp() const noexcept { return mtp_k_ != nullptr; }
    size_t  vram_bytes() const noexcept { return vram_bytes_; }

private:
    int32_t max_seq_len_  = 0;
    size_t  layer_stride_ = 0; // elements per layer: max_seq_len * num_kv_heads * head_dim
    bf16*   main_k_       = nullptr;
    bf16*   main_v_       = nullptr;
    bf16*   mtp_k_        = nullptr;
    bf16*   mtp_v_        = nullptr;
    size_t  vram_bytes_   = 0;
};

// 16-layer GLM Text Decoder + Native Layer-16 MTP (NextN)
// Supports:
//  - Pure BF16 (Prefill cuBLASLt + Decode warp GEMV + Split-KV FlashDecoding)
//  - Blackwell MXFP8 (Prefill MXFP8 GEMM + FP8 Causal FlashAttn; Decode/Verify W8A16 MXFP8 GEMV M=1..8!)
class TextDecoder {
public:
    TextDecoder(const GlmOcrWeights& weights, const GemmEngine& gemm);

    // Run 16L Main Decoder on hidden_in [M, 1536] (updated in-place to Layer-15 output BEFORE final_norm!).
    // If out_pred_ids != nullptr, runs final_norm + lm_head + GPU argmax on the last `logits_rows` tokens
    // (e.g. logits_rows = 1 for Prefill/Decode, logits_rows = M for MTP Verify) and writes `out_pred_ids[0..logits_rows-1]`.
    void forward_main(
        bf16*          hidden_inout,   // [M, 1536], in: embeddings, out: Layer-15 hidden BEFORE final_norm
        const int32_t* dev_pos_t,      // [M]
        const int32_t* dev_pos_h,      // [M]
        const int32_t* dev_pos_w,      // [M]
        int32_t        M,
        int32_t        kv_offset,
        KvCache&       kv,
        GpuArena&      arena,
        cudaStream_t   stream,
        bool           use_mxfp8,
        int32_t        logits_rows,    // 0 = skip lm_head, 1 = last token only, M = all M tokens
        int32_t*       dev_pred_ids,
        const int32_t* dev_kv_offset = nullptr) const;

    // Run Layer-16 MTP on (e_emb [M, 1536], h_prev [M, 1536]) -> writes Layer-16 hidden out_h [M, 1536]
    // and updates MTP KV cache at [mtp_kv_offset .. mtp_kv_offset + M).
    // If dev_pred_ids != nullptr (and logits_rows > 0), runs shared_head.norm + lm_head + argmax!
    void forward_mtp(
        const bf16*    e_emb,          // [M, 1536]
        const bf16*    h_prev,         // [M, 1536]
        const int32_t* dev_pos_t,      // [M]
        const int32_t* dev_pos_h,      // [M]
        const int32_t* dev_pos_w,      // [M]
        int32_t        M,
        int32_t        mtp_kv_offset,
        KvCache&       kv,
        GpuArena&      arena,
        cudaStream_t   stream,
        bool           use_mxfp8,
        bf16*          out_h,          // [M, 1536]
        int32_t        logits_rows,    // 0 = KV populate only, 1 = last token draft
        int32_t*       dev_pred_ids,
        const int32_t* dev_kv_offset = nullptr) const;

    // Convenience helper: embed lookup on device token IDs [M] -> [M, 1536]
    void embed_tokens(
        const int32_t* dev_token_ids,
        bf16*          out_embeds,
        int32_t        M,
        cudaStream_t   stream) const;

private:
    void run_layer_bf16(
        const DecoderLayerWeights& layer,
        bf16*          h,
        bf16*          norm_in,
        const bf16*    next_pre_ln_w,
        bf16*          next_norm_out,
        const int32_t* dev_pos_t,
        const int32_t* dev_pos_h,
        const int32_t* dev_pos_w,
        int32_t        M,
        int32_t        kv_offset,
        bf16*          k_cache,
        bf16*          v_cache,
        float*         split_scratch,
        GpuArena&      arena,
        cudaStream_t   stream,
        const int32_t* dev_kv_offset = nullptr) const;

    void run_layer_mxfp8_decode(
        const DecoderLayerWeights& layer,
        bf16*          h,
        bf16*          norm_in,
        const bf16*    next_pre_ln_w,
        bf16*          next_norm_out,
        const int32_t* dev_pos_t,
        const int32_t* dev_pos_h,
        const int32_t* dev_pos_w,
        int32_t        M,
        int32_t        kv_offset,
        bf16*          k_cache,
        bf16*          v_cache,
        float*         split_scratch,
        GpuArena&      arena,
        cudaStream_t   stream,
        const int32_t* dev_kv_offset = nullptr) const;

    void run_layer_mxfp8_prefill(
        const DecoderLayerWeights& layer,
        bf16*          h,
        fp8_e4m3*      act_fp8,
        uint8_t*       act_sf,
        const bf16*    next_pre_ln_w,
        bool           next_is_mxfp8,
        bf16*          next_bf16_out,
        const int32_t* dev_pos_t,
        const int32_t* dev_pos_h,
        const int32_t* dev_pos_w,
        int32_t        M,
        int32_t        pad_M,
        int32_t        kv_offset,
        bf16*          k_cache,
        bf16*          v_cache,
        GpuArena&      arena,
        cudaStream_t   stream) const;

    void run_lm_head_argmax(
        const bf16*  h_rows,        // [rows, 1536]
        const bf16*  norm_w,        // [1536]
        int32_t      rows,
        int32_t*     dev_pred_ids,  // [rows]
        bool         use_mxfp8_lm,
        GpuArena&    arena,
        cudaStream_t stream) const;

    const GlmOcrWeights& weights_;
    const GemmEngine&    gemm_;
};

} // namespace glmocr
