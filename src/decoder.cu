#include "glmocr/decoder.hpp"
#include "glmocr/ops/attention.hpp"
#include "glmocr/ops/fp8.hpp"
#include "glmocr/ops/kernels.hpp"

#include <cmath>
#include <stdexcept>

namespace glmocr {

// =============================================================================
// KvCache
// =============================================================================
KvCache::KvCache(const GlmOcrConfig& cfg, int32_t max_seq_len, bool alloc_mtp)
    : max_seq_len_(max_seq_len) {
    if (max_seq_len <= 0) throw std::invalid_argument("KvCache: max_seq_len must be > 0");
    layer_stride_ = static_cast<size_t>(max_seq_len) * cfg.text_num_kv_heads * cfg.text_head_dim;
    const size_t main_bytes = align_up(static_cast<size_t>(cfg.text_layers) * layer_stride_ * sizeof(bf16), 256);

    GLMOCR_CUDA_CHECK(cudaMalloc(&main_k_, main_bytes));
    GLMOCR_CUDA_CHECK(cudaMalloc(&main_v_, main_bytes));
    vram_bytes_ = 2 * main_bytes;

    if (alloc_mtp) {
        const size_t mtp_bytes = align_up(layer_stride_ * sizeof(bf16), 256);
        GLMOCR_CUDA_CHECK(cudaMalloc(&mtp_k_, mtp_bytes));
        GLMOCR_CUDA_CHECK(cudaMalloc(&mtp_v_, mtp_bytes));
        vram_bytes_ += 2 * mtp_bytes;
    }
}

KvCache::~KvCache() {
    if (main_k_) cudaFree(main_k_);
    if (main_v_) cudaFree(main_v_);
    if (mtp_k_)  cudaFree(mtp_k_);
    if (mtp_v_)  cudaFree(mtp_v_);
}

// =============================================================================
// TextDecoder
// =============================================================================
TextDecoder::TextDecoder(const GlmOcrWeights& weights, const GemmEngine& gemm)
    : weights_(weights), gemm_(gemm) {
    if (!weights_.has_decoder) {
        throw std::invalid_argument("TextDecoder: GlmOcrWeights does not have decoder weights loaded");
    }
}

void TextDecoder::embed_tokens(
    const int32_t* dev_token_ids, bf16* out_embeds, int32_t M, cudaStream_t stream) const {
    launch_embed_lookup(weights_.embed_tokens, dev_token_ids, out_embeds, M, weights_.cfg.text_hidden, stream);
}

void TextDecoder::run_lm_head_argmax(
    const bf16* h_rows, const bf16* norm_w, int32_t rows,
    int32_t* dev_pred_ids, bool use_mxfp8_lm, GpuArena& arena, cudaStream_t stream) const {
    if (rows <= 0 || dev_pred_ids == nullptr) return;
    GpuArena::Scope s(arena);
    const auto& cfg = weights_.cfg;
    bf16*  normed = arena.alloc<bf16>(static_cast<size_t>(rows) * cfg.text_hidden);
    float* logits = arena.alloc<float>(static_cast<size_t>(rows) * cfg.vocab_size);

    launch_rms_norm(h_rows, norm_w, normed, rows, cfg.text_hidden, cfg.text_rms_eps, stream);
    if (use_mxfp8_lm && rows <= 8 && weights_.lm_head_mxfp8.data != nullptr) {
        gemm_.gemv_mxfp8_w8a16_f32out(normed, weights_.lm_head_mxfp8, logits, rows, cfg.vocab_size, cfg.text_hidden, stream);
    } else {
        gemm_.gemm_bf16_nt_f32out(normed, weights_.lm_head_w, logits, rows, cfg.vocab_size, cfg.text_hidden, stream);
    }
    launch_argmax_f32(logits, dev_pred_ids, rows, cfg.vocab_size, stream);
}

// -----------------------------------------------------------------------------
// Single Decoder Layer — BF16 (Prefill & Decode)
// -----------------------------------------------------------------------------
void TextDecoder::run_layer_bf16(
    const DecoderLayerWeights& layer,
    bf16* h, bf16* norm_in,
    const bf16* next_pre_ln_w, bf16* next_norm_out,
    const int32_t* dev_pos_t, const int32_t* dev_pos_h, const int32_t* dev_pos_w,
    int32_t M, int32_t kv_offset, bf16* k_cache, bf16* v_cache,
    float* split_scratch, GpuArena& arena, cudaStream_t stream,
    const int32_t* dev_kv_offset) const {

    const auto& cfg   = weights_.cfg;
    const int32_t D   = cfg.text_hidden;        // 1536
    const int32_t Dff = cfg.text_intermediate;  // 4608
    const int32_t Hq  = cfg.text_num_heads;     // 16
    const int32_t Hkv = cfg.text_num_kv_heads;  // 8
    const int32_t hd  = cfg.text_head_dim;      // 128
    const int32_t Qd  = Hq * hd;                // 2048
    const int32_t QKV = (Hq + 2 * Hkv) * hd;    // 4096
    const float   eps = cfg.text_rms_eps;
    const float   scl = 1.0f / std::sqrt(static_cast<float>(hd));

    bf16* sub_out = arena.alloc<bf16>(static_cast<size_t>(M) * D);

    // 1. Self-Attention
    {
        GpuArena::Scope sa(arena);
        bf16* qkv      = arena.alloc<bf16>(static_cast<size_t>(M) * QKV);
        bf16* q        = arena.alloc<bf16>(static_cast<size_t>(M) * Qd);
        bf16* attn_out = arena.alloc<bf16>(static_cast<size_t>(M) * Qd);

        gemm_.gemm_bf16_nt(norm_in, layer.qkv_w, qkv, M, QKV, D, stream);
        launch_decoder_qkv_mrope_kvwrite(
            qkv, dev_pos_t, dev_pos_h, dev_pos_w, q, k_cache, v_cache,
            M, kv_offset, Hq, Hkv, hd, cfg.mrope_sec[0], cfg.mrope_sec[1], cfg.text_rope_theta, stream, dev_kv_offset);
        launch_decoder_causal_gqa_bf16(
            q, k_cache, v_cache, attn_out, split_scratch, M, kv_offset, Hq, Hkv, hd, scl, stream, dev_kv_offset);
        gemm_.gemm_bf16_nt(attn_out, layer.o_w, sub_out, M, D, Qd, stream);
    }

    // 2. Post-Attn RMSNorm + Residual Add + Pre-MLP RMSNorm
    launch_postnorm_res_prenorm(
        sub_out, layer.post_self_attn_ln_w, h, layer.post_attn_ln_w, norm_in, M, D, eps, stream);

    // 3. SwiGLU MLP
    {
        GpuArena::Scope sm(arena);
        bf16* gate_up = arena.alloc<bf16>(static_cast<size_t>(M) * 2 * Dff);
        bf16* swiglu  = arena.alloc<bf16>(static_cast<size_t>(M) * Dff);

        gemm_.gemm_bf16_nt(norm_in, layer.gate_up_w, gate_up, M, 2 * Dff, D, stream);
        launch_fused_swiglu(gate_up, swiglu, M, Dff, stream);
        gemm_.gemm_bf16_nt(swiglu, layer.down_w, sub_out, M, D, Dff, stream);
    }

    // 4. Post-MLP RMSNorm + Residual Add (+ fused next layer Pre-Attn RMSNorm if requested!)
    launch_postnorm_res_prenorm(
        sub_out, layer.post_mlp_ln_w, h, next_pre_ln_w, next_norm_out, M, D, eps, stream);
}

// -----------------------------------------------------------------------------
// Single Decoder Layer — Blackwell W8A16 MXFP8 Decode GEMV (M = 1..8)
// Reads MXFP8 weights ONCE from GDDR7 (1.03 B/param) and reuses across all M tokens!
// -----------------------------------------------------------------------------
void TextDecoder::run_layer_mxfp8_decode(
    const DecoderLayerWeights& layer,
    bf16* h, bf16* norm_in,
    const bf16* next_pre_ln_w, bf16* next_norm_out,
    const int32_t* dev_pos_t, const int32_t* dev_pos_h, const int32_t* dev_pos_w,
    int32_t M, int32_t kv_offset, bf16* k_cache, bf16* v_cache,
    float* split_scratch, GpuArena& arena, cudaStream_t stream,
    const int32_t* dev_kv_offset) const {

    const auto& cfg   = weights_.cfg;
    const int32_t D   = cfg.text_hidden;
    const int32_t Dff = cfg.text_intermediate;
    const int32_t Hq  = cfg.text_num_heads;
    const int32_t Hkv = cfg.text_num_kv_heads;
    const int32_t hd  = cfg.text_head_dim;
    const int32_t Qd  = Hq * hd;
    const int32_t QKV = (Hq + 2 * Hkv) * hd;
    const float   eps = cfg.text_rms_eps;
    const float   scl = 1.0f / std::sqrt(static_cast<float>(hd));

    bf16* sub_out = arena.alloc<bf16>(static_cast<size_t>(M) * D);

    // 1. Self-Attention (W8A16 MXFP8 GEMV + Split-KV FlashDecoding)
    {
        GpuArena::Scope sa(arena);
        bf16* qkv      = arena.alloc<bf16>(static_cast<size_t>(M) * QKV);
        bf16* q        = arena.alloc<bf16>(static_cast<size_t>(M) * Qd);
        bf16* attn_out = arena.alloc<bf16>(static_cast<size_t>(M) * Qd);

        gemm_.gemv_mxfp8_w8a16(norm_in, layer.qkv_mxfp8, qkv, M, QKV, D, stream);
        launch_decoder_qkv_mrope_kvwrite(
            qkv, dev_pos_t, dev_pos_h, dev_pos_w, q, k_cache, v_cache,
            M, kv_offset, Hq, Hkv, hd, cfg.mrope_sec[0], cfg.mrope_sec[1], cfg.text_rope_theta, stream, dev_kv_offset);
        launch_decoder_causal_gqa_bf16(
            q, k_cache, v_cache, attn_out, split_scratch, M, kv_offset, Hq, Hkv, hd, scl, stream, dev_kv_offset);
        gemm_.gemv_mxfp8_w8a16(attn_out, layer.o_mxfp8, sub_out, M, D, Qd, stream);
    }

    // 2. Post-Attn RMSNorm + Residual Add + Pre-MLP RMSNorm
    launch_postnorm_res_prenorm(
        sub_out, layer.post_self_attn_ln_w, h, layer.post_attn_ln_w, norm_in, M, D, eps, stream);

    // 3. SwiGLU MLP (W8A16 MXFP8 GEMV)
    {
        GpuArena::Scope sm(arena);
        bf16* gate_up = arena.alloc<bf16>(static_cast<size_t>(M) * 2 * Dff);
        bf16* swiglu  = arena.alloc<bf16>(static_cast<size_t>(M) * Dff);

        gemm_.gemv_mxfp8_w8a16(norm_in, layer.gate_up_mxfp8, gate_up, M, 2 * Dff, D, stream);
        launch_fused_swiglu(gate_up, swiglu, M, Dff, stream);
        gemm_.gemv_mxfp8_w8a16(swiglu, layer.down_mxfp8, sub_out, M, D, Dff, stream);
    }

    // 4. Post-MLP RMSNorm + Residual Add (+ fused next layer Pre-Attn RMSNorm)
    launch_postnorm_res_prenorm(
        sub_out, layer.post_mlp_ln_w, h, next_pre_ln_w, next_norm_out, M, D, eps, stream);
}

// -----------------------------------------------------------------------------
// Single Decoder Layer — Zero-Quantization Blackwell MXFP8 Prefill (M > 8)
// -----------------------------------------------------------------------------
void TextDecoder::run_layer_mxfp8_prefill(
    const DecoderLayerWeights& layer,
    bf16* h, fp8_e4m3* act_fp8, uint8_t* act_sf,
    const bf16* next_pre_ln_w, bool next_is_mxfp8, bf16* next_bf16_out,
    const int32_t* dev_pos_t, const int32_t* dev_pos_h, const int32_t* dev_pos_w,
    int32_t M, int32_t pad_M, int32_t kv_offset, bf16* k_cache, bf16* v_cache,
    GpuArena& arena, cudaStream_t stream) const {

    const auto& cfg   = weights_.cfg;
    const int32_t D   = cfg.text_hidden;
    const int32_t Dff = cfg.text_intermediate;
    const int32_t Hq  = cfg.text_num_heads;
    const int32_t Hkv = cfg.text_num_kv_heads;
    const int32_t hd  = cfg.text_head_dim;
    const int32_t Qd  = Hq * hd;
    const int32_t QKV = (Hq + 2 * Hkv) * hd;
    const float   eps = cfg.text_rms_eps;
    const float   scl = 1.0f / std::sqrt(static_cast<float>(hd));

    bf16* sub_out = arena.alloc<bf16>(static_cast<size_t>(pad_M) * D);

    // 1. Self-Attention
    {
        GpuArena::Scope sa(arena);
        bf16*     qkv      = arena.alloc<bf16>(static_cast<size_t>(pad_M) * QKV);
        bf16*     q        = arena.alloc<bf16>(static_cast<size_t>(M) * Qd);
        fp8_e4m3* o_in_fp8 = arena.alloc<fp8_e4m3>(static_cast<size_t>(pad_M) * Qd);
        uint8_t*  o_in_sf  = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_M, Qd));

        gemm_.gemm_mxfp8_nt(
            act_fp8, act_sf, layer.qkv_mxfp8.data, layer.qkv_mxfp8.sf,
            qkv, pad_M, QKV, D, stream);
        launch_decoder_qkv_mrope_kvwrite(
            qkv, dev_pos_t, dev_pos_h, dev_pos_w, q, k_cache, v_cache,
            M, kv_offset, Hq, Hkv, hd, cfg.mrope_sec[0], cfg.mrope_sec[1], cfg.text_rope_theta, stream);

        if (M >= 32) {
            const int32_t kv_tot = kv_offset + M;
            fp8_e4m3* qf = arena.alloc<fp8_e4m3>(static_cast<size_t>(M) * Qd);
            fp8_e4m3* kf = arena.alloc<fp8_e4m3>(static_cast<size_t>(kv_tot) * Hkv * hd);
            fp8_e4m3* vf = arena.alloc<fp8_e4m3>(static_cast<size_t>(kv_tot) * Hkv * hd);
            float*    qs = arena.alloc<float>(static_cast<size_t>(M) * Hq);
            float*    ks = arena.alloc<float>(static_cast<size_t>(kv_tot) * Hkv);
            float*    vs = arena.alloc<float>(static_cast<size_t>(kv_tot) * Hkv);

            launch_decoder_causal_gqa_prefill_fp8_mxfp8_out(
                q, k_cache, v_cache, qf, kf, vf, qs, ks, vs,
                o_in_fp8, o_in_sf, M, pad_M, kv_offset, Hq, Hkv, hd, scl, stream);
        } else {
            bf16* attn_out = arena.alloc<bf16>(static_cast<size_t>(M) * Qd);
            launch_decoder_causal_gqa_bf16(
                q, k_cache, v_cache, attn_out, nullptr, M, kv_offset, Hq, Hkv, hd, scl, stream);
            launch_quantize_bf16_to_mxfp8(attn_out, o_in_fp8, o_in_sf, M, pad_M, Qd, stream);
        }

        gemm_.gemm_mxfp8_nt(
            o_in_fp8, o_in_sf, layer.o_mxfp8.data, layer.o_mxfp8.sf,
            sub_out, pad_M, D, Qd, stream);
    }

    // 2. Post-Attn RMSNorm + Residual Add + Pre-MLP RMSNorm -> direct MXFP8
    launch_postnorm_res_prenorm_mxfp8(
        sub_out, layer.post_self_attn_ln_w, h, layer.post_attn_ln_w, act_fp8, act_sf, M, pad_M, D, eps, stream);

    // 3. SwiGLU MLP
    {
        GpuArena::Scope sm(arena);
        bf16*     gate_up = arena.alloc<bf16>(static_cast<size_t>(pad_M) * 2 * Dff);
        fp8_e4m3* sw_fp8  = arena.alloc<fp8_e4m3>(static_cast<size_t>(pad_M) * Dff);
        uint8_t*  sw_sf   = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_M, Dff));

        gemm_.gemm_mxfp8_nt(
            act_fp8, act_sf, layer.gate_up_mxfp8.data, layer.gate_up_mxfp8.sf,
            gate_up, pad_M, 2 * Dff, D, stream);
        launch_fused_swiglu_mxfp8(gate_up, sw_fp8, sw_sf, M, pad_M, Dff, stream);
        gemm_.gemm_mxfp8_nt(
            sw_fp8, sw_sf, layer.down_mxfp8.data, layer.down_mxfp8.sf,
            sub_out, pad_M, D, Dff, stream);
    }

    // 4. Post-MLP RMSNorm + Residual Add (+ fused next layer Pre-Attn RMSNorm)
    if (next_is_mxfp8) {
        launch_postnorm_res_prenorm_mxfp8(
            sub_out, layer.post_mlp_ln_w, h, next_pre_ln_w, act_fp8, act_sf, M, pad_M, D, eps, stream);
    } else {
        launch_postnorm_res_prenorm(
            sub_out, layer.post_mlp_ln_w, h, next_pre_ln_w, next_bf16_out, M, D, eps, stream);
    }
}

// -----------------------------------------------------------------------------
// 16-Layer Main Decoder Forward
// -----------------------------------------------------------------------------
void TextDecoder::forward_main(
    bf16* hidden_inout,
    const int32_t* dev_pos_t, const int32_t* dev_pos_h, const int32_t* dev_pos_w,
    int32_t M, int32_t kv_offset, KvCache& kv, GpuArena& arena, cudaStream_t stream,
    bool use_mxfp8, int32_t logits_rows, int32_t* dev_pred_ids,
    const int32_t* dev_kv_offset) const {

    if (M <= 0) return;
    if (dev_kv_offset == nullptr && kv_offset + M > kv.max_seq_len()) {
        throw std::runtime_error("TextDecoder::forward_main: KV cache capacity exceeded");
    }

    GpuArena::Scope scope(arena);
    const auto& cfg = weights_.cfg;
    const int32_t D = cfg.text_hidden;

    if (!use_mxfp8) {
        if (!weights_.has_bf16) throw std::runtime_error("TextDecoder: BF16 weights not loaded");
        bf16*  norm_in = arena.alloc<bf16>(static_cast<size_t>(M) * D);
        float* split_scratch = (M <= 8)
            ? arena.alloc<float>(static_cast<size_t>(M) * cfg.text_num_heads * 32 * (cfg.text_head_dim + 2))
            : nullptr;

        launch_rms_norm(hidden_inout, weights_.decoder_layers[0].input_ln_w, norm_in, M, D, cfg.text_rms_eps, stream);
        for (int32_t l = 0; l < cfg.text_layers; ++l) {
            const bool has_next = (l + 1 < cfg.text_layers);
            run_layer_bf16(
                weights_.decoder_layers[l], hidden_inout, norm_in,
                has_next ? weights_.decoder_layers[l + 1].input_ln_w : nullptr,
                has_next ? norm_in : nullptr,
                dev_pos_t, dev_pos_h, dev_pos_w, M, kv_offset,
                kv.k_layer(l), kv.v_layer(l), split_scratch, arena, stream, dev_kv_offset);
        }
    } else if (M <= 8) {
        if (!weights_.has_mxfp8) throw std::runtime_error("TextDecoder: MXFP8 weights not loaded");
        bf16*  norm_in = arena.alloc<bf16>(static_cast<size_t>(M) * D);
        float* split_scratch = arena.alloc<float>(
            static_cast<size_t>(M) * cfg.text_num_heads * 32 * (cfg.text_head_dim + 2));

        launch_rms_norm(hidden_inout, weights_.decoder_layers[0].input_ln_w, norm_in, M, D, cfg.text_rms_eps, stream);
        for (int32_t l = 0; l < cfg.text_layers; ++l) {
            const bool has_next = (l + 1 < cfg.text_layers);
            run_layer_mxfp8_decode(
                weights_.decoder_layers[l], hidden_inout, norm_in,
                has_next ? weights_.decoder_layers[l + 1].input_ln_w : nullptr,
                has_next ? norm_in : nullptr,
                dev_pos_t, dev_pos_h, dev_pos_w, M, kv_offset,
                kv.k_layer(l), kv.v_layer(l), split_scratch, arena, stream, dev_kv_offset);
        }
    } else {
        if (!weights_.has_mxfp8) throw std::runtime_error("TextDecoder: MXFP8 weights not loaded");
        const int32_t pad_M = static_cast<int32_t>(align_up(static_cast<size_t>(M), 128));
        fp8_e4m3* act_fp8 = arena.alloc<fp8_e4m3>(static_cast<size_t>(pad_M) * D);
        uint8_t*  act_sf  = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_M, D));

        launch_rms_norm_mxfp8(
            hidden_inout, weights_.decoder_layers[0].input_ln_w,
            act_fp8, act_sf, M, pad_M, D, cfg.text_rms_eps, stream);
        for (int32_t l = 0; l < cfg.text_layers; ++l) {
            const bool has_next = (l + 1 < cfg.text_layers);
            run_layer_mxfp8_prefill(
                weights_.decoder_layers[l], hidden_inout, act_fp8, act_sf,
                has_next ? weights_.decoder_layers[l + 1].input_ln_w : nullptr,
                has_next, nullptr,
                dev_pos_t, dev_pos_h, dev_pos_w, M, pad_M, kv_offset,
                kv.k_layer(l), kv.v_layer(l), arena, stream);
        }
    }

    // LM Head + GPU Argmax on the trailing `logits_rows` tokens
    if (logits_rows > 0 && dev_pred_ids != nullptr) {
        const int32_t start_row = M - logits_rows;
        run_lm_head_argmax(
            hidden_inout + static_cast<size_t>(start_row) * D,
            weights_.final_norm_w, logits_rows, dev_pred_ids, use_mxfp8, arena, stream);
    }
}

// -----------------------------------------------------------------------------
// Native Layer-16 MTP (NextN) Forward
// -----------------------------------------------------------------------------
void TextDecoder::forward_mtp(
    const bf16* e_emb, const bf16* h_prev,
    const int32_t* dev_pos_t, const int32_t* dev_pos_h, const int32_t* dev_pos_w,
    int32_t M, int32_t mtp_kv_offset, KvCache& kv, GpuArena& arena, cudaStream_t stream,
    bool use_mxfp8, bf16* out_h, int32_t logits_rows, int32_t* dev_pred_ids,
    const int32_t* dev_kv_offset) const {

    if (M <= 0) return;
    if (!weights_.has_mtp || !kv.has_mtp()) {
        throw std::runtime_error("TextDecoder::forward_mtp: MTP weights or MTP KV cache not available");
    }
    if (dev_kv_offset == nullptr && mtp_kv_offset + M > kv.max_seq_len()) {
        throw std::runtime_error("TextDecoder::forward_mtp: MTP KV cache capacity exceeded");
    }

    GpuArena::Scope scope(arena);
    const auto& cfg = weights_.cfg;
    const auto& mtp = weights_.mtp;
    const int32_t D = cfg.text_hidden; // 1536

    // 1. Fuse concat(RMSNorm(e_emb, enorm), RMSNorm(h_prev, hnorm)) -> eh_proj -> out_h [M, 1536]
    {
        GpuArena::Scope sf(arena);
        bf16* cat_2d = arena.alloc<bf16>(static_cast<size_t>(M) * 2 * D);
        launch_mtp_concat_norm(e_emb, h_prev, mtp.enorm_w, mtp.hnorm_w, cat_2d, M, D, cfg.text_rms_eps, stream);

        if (!use_mxfp8) {
            gemm_.gemm_bf16_nt(cat_2d, mtp.eh_proj_w, out_h, M, D, 2 * D, stream);
        } else if (M <= 8) {
            gemm_.gemv_mxfp8_w8a16(cat_2d, mtp.eh_proj_mxfp8, out_h, M, D, 2 * D, stream);
        } else {
            const int32_t pad_M = static_cast<int32_t>(align_up(static_cast<size_t>(M), 128));
            fp8_e4m3* c_fp8 = arena.alloc<fp8_e4m3>(static_cast<size_t>(pad_M) * 2 * D);
            uint8_t*  c_sf  = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_M, 2 * D));
            launch_quantize_bf16_to_mxfp8(cat_2d, c_fp8, c_sf, M, pad_M, 2 * D, stream);
            if (pad_M == M) {
                gemm_.gemm_mxfp8_nt(c_fp8, c_sf, mtp.eh_proj_mxfp8.data, mtp.eh_proj_mxfp8.sf, out_h, pad_M, D, 2 * D, stream);
            } else {
                bf16* tmp_h = arena.alloc<bf16>(static_cast<size_t>(pad_M) * D);
                gemm_.gemm_mxfp8_nt(c_fp8, c_sf, mtp.eh_proj_mxfp8.data, mtp.eh_proj_mxfp8.sf, tmp_h, pad_M, D, 2 * D, stream);
                GLMOCR_CUDA_CHECK(cudaMemcpyAsync(out_h, tmp_h, static_cast<size_t>(M) * D * sizeof(bf16),
                                                  cudaMemcpyDeviceToDevice, stream));
            }
        }
    }

    // 2. Run single Layer-16 GLM Transformer block with independent MTP KV Cache
    if (!use_mxfp8) {
        bf16*  norm_in = arena.alloc<bf16>(static_cast<size_t>(M) * D);
        float* split_scratch = (M <= 8)
            ? arena.alloc<float>(static_cast<size_t>(M) * cfg.text_num_heads * 32 * (cfg.text_head_dim + 2))
            : nullptr;
        launch_rms_norm(out_h, mtp.layer.input_ln_w, norm_in, M, D, cfg.text_rms_eps, stream);
        run_layer_bf16(
            mtp.layer, out_h, norm_in, nullptr, nullptr,
            dev_pos_t, dev_pos_h, dev_pos_w, M, mtp_kv_offset,
            kv.mtp_k(), kv.mtp_v(), split_scratch, arena, stream, dev_kv_offset);
    } else if (M <= 8) {
        bf16*  norm_in = arena.alloc<bf16>(static_cast<size_t>(M) * D);
        float* split_scratch = arena.alloc<float>(
            static_cast<size_t>(M) * cfg.text_num_heads * 32 * (cfg.text_head_dim + 2));
        launch_rms_norm(out_h, mtp.layer.input_ln_w, norm_in, M, D, cfg.text_rms_eps, stream);
        run_layer_mxfp8_decode(
            mtp.layer, out_h, norm_in, nullptr, nullptr,
            dev_pos_t, dev_pos_h, dev_pos_w, M, mtp_kv_offset,
            kv.mtp_k(), kv.mtp_v(), split_scratch, arena, stream, dev_kv_offset);
    } else {
        const int32_t pad_M = static_cast<int32_t>(align_up(static_cast<size_t>(M), 128));
        fp8_e4m3* act_fp8 = arena.alloc<fp8_e4m3>(static_cast<size_t>(pad_M) * D);
        uint8_t*  act_sf  = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_M, D));
        launch_rms_norm_mxfp8(out_h, mtp.layer.input_ln_w, act_fp8, act_sf, M, pad_M, D, cfg.text_rms_eps, stream);
        run_layer_mxfp8_prefill(
            mtp.layer, out_h, act_fp8, act_sf, nullptr, false, nullptr,
            dev_pos_t, dev_pos_h, dev_pos_w, M, pad_M, mtp_kv_offset,
            kv.mtp_k(), kv.mtp_v(), arena, stream);
    }

    // 3. Shared LM Head + GPU Argmax (using MTP's own shared_head.norm!)
    // Always uses W8A16 MXFP8 lm_head for MTP draft when available (100% lossless since main verify checks exact!)
    if (logits_rows > 0 && dev_pred_ids != nullptr) {
        const int32_t start_row = M - logits_rows;
        run_lm_head_argmax(
            out_h + static_cast<size_t>(start_row) * D,
            mtp.shared_head_ln, logits_rows, dev_pred_ids,
            use_mxfp8 || (weights_.lm_head_mxfp8.data != nullptr), arena, stream);
    }
}

} // namespace glmocr
