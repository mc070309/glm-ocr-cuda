#include "glmocr/engine.hpp"
#include "glmocr/ops/kernels.hpp"

#include <algorithm>
#include <chrono>
#include <stdexcept>
#include <vector>

namespace glmocr {

namespace {

float elapsed_ms(cudaEvent_t ev0, cudaEvent_t ev1) {
    float ms = 0.0f;
    GLMOCR_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
    return ms;
}

} // namespace

GlmOcrEngine::GlmOcrEngine(
    const GlmOcrWeights& weights, int32_t max_seq_len, size_t arena_bytes)
    : weights_(weights),
      gemm_(),
      vision_(weights, gemm_),
      decoder_(weights, gemm_),
      kv_(weights.cfg, max_seq_len, weights.has_mtp),
      arena_(arena_bytes),
      decode_scratch_(16ULL * 1024 * 1024) {
    GLMOCR_CUDA_CHECK(cudaStreamCreate(&stream_));
    GLMOCR_CUDA_CHECK(cudaMalloc(&dev_dec_i32_, 32 * sizeof(int32_t)));
    GLMOCR_CUDA_CHECK(cudaMallocHost(&h_dec_i32_, 32 * sizeof(int32_t)));
    const size_t bf16_elems = 27ULL * static_cast<size_t>(weights.cfg.text_hidden);
    GLMOCR_CUDA_CHECK(cudaMalloc(&dev_dec_bf16_, bf16_elems * sizeof(bf16)));
}

GlmOcrEngine::~GlmOcrEngine() {
    for (int i = 0; i < 2; ++i) {
        if (graph_decode_m1_[i]) cudaGraphExecDestroy(graph_decode_m1_[i]);
        for (int k = 0; k < 8; ++k) {
            if (graph_mtp_step_[i][k]) cudaGraphExecDestroy(graph_mtp_step_[i][k]);
            if (graph_mtp_sync_[i][k]) cudaGraphExecDestroy(graph_mtp_sync_[i][k]);
        }
    }
    if (dev_dec_bf16_) cudaFree(dev_dec_bf16_);
    if (dev_dec_i32_)  cudaFree(dev_dec_i32_);
    if (h_dec_i32_)    cudaFreeHost(h_dec_i32_);
    if (stream_)       cudaStreamDestroy(stream_);
}

cudaGraphExec_t GlmOcrEngine::get_or_capture_decode_m1(bool use_mxfp8) {
    const int idx = use_mxfp8 ? 1 : 0;
    if (graph_decode_m1_[idx] != nullptr) return graph_decode_m1_[idx];

    const int32_t D = weights_.cfg.text_hidden;
    int32_t* dev_pos_v  = dev_dec_i32_ + 0;
    int32_t* dev_kv_off = dev_dec_i32_ + 8;
    int32_t* dev_toks_v = dev_dec_i32_ + 16;
    int32_t* dev_pred   = dev_dec_i32_ + 24;
    bf16*    dev_h_ver  = dev_dec_bf16_ + 1 * D;

    GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream_));
    decode_scratch_.reset();

    cudaGraph_t graph = nullptr;
    GLMOCR_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    decoder_.embed_tokens(dev_toks_v, dev_h_ver, 1, stream_);
    decoder_.forward_main(
        dev_h_ver, dev_pos_v, dev_pos_v, dev_pos_v, 1, 0,
        kv_, decode_scratch_, stream_, use_mxfp8, 1, dev_pred, dev_kv_off);
    GLMOCR_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));

    cudaGraphExec_t exec = nullptr;
    GLMOCR_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    GLMOCR_CUDA_CHECK(cudaGraphDestroy(graph));
    graph_decode_m1_[idx] = exec;
    return exec;
}

cudaGraphExec_t GlmOcrEngine::get_or_capture_mtp_step(bool use_mxfp8, int32_t K) {
    const int idx = use_mxfp8 ? 1 : 0;
    if (graph_mtp_step_[idx][K] != nullptr) return graph_mtp_step_[idx][K];

    const int32_t D = weights_.cfg.text_hidden;
    int32_t* dev_pos_v   = dev_dec_i32_ + 0;
    int32_t* dev_kv_off  = dev_dec_i32_ + 8;
    int32_t* dev_toks_v  = dev_dec_i32_ + 16;
    int32_t* dev_pred    = dev_dec_i32_ + 24;
    bf16*    dev_h_prev  = dev_dec_bf16_ + 0 * D;
    bf16*    dev_h_ver   = dev_dec_bf16_ + 1 * D;
    bf16*    dev_e_tmp   = dev_dec_bf16_ + 9 * D;
    bf16*    dev_h_mtp_a = dev_dec_bf16_ + 17 * D;
    bf16*    dev_h_mtp_b = dev_dec_bf16_ + 18 * D;

    GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream_));
    decode_scratch_.reset();

    // Fused Mega-Graph: K sequential Layer-16 MTP drafts + 1 parallel (K+1) Main Verify pass
    // ZERO intermediate CPU-GPU syncs; ~190 kernels launched in ONE cudaGraphLaunch!
    cudaGraph_t graph = nullptr;
    GLMOCR_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));

    const bf16* h_in = dev_h_prev;
    for (int32_t k = 0; k < K; ++k) {
        bf16* h_out = (k % 2 == 0) ? dev_h_mtp_a : dev_h_mtp_b;
        decoder_.embed_tokens(dev_toks_v + k, dev_e_tmp, 1, stream_);
        decoder_.forward_mtp(
            dev_e_tmp, h_in, dev_pos_v + k, dev_pos_v + k, dev_pos_v + k,
            1, 0, kv_, decode_scratch_, stream_, use_mxfp8,
            h_out, 1, dev_toks_v + k + 1, dev_kv_off + k);
        h_in = h_out;
    }

    const int32_t M_ver = K + 1;
    decoder_.embed_tokens(dev_toks_v, dev_h_ver, M_ver, stream_);
    decoder_.forward_main(
        dev_h_ver, dev_pos_v, dev_pos_v, dev_pos_v, M_ver, 0,
        kv_, decode_scratch_, stream_, use_mxfp8, M_ver, dev_pred, dev_kv_off + 1);

    GLMOCR_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));

    cudaGraphExec_t exec = nullptr;
    GLMOCR_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    GLMOCR_CUDA_CHECK(cudaGraphDestroy(graph));
    graph_mtp_step_[idx][K] = exec;
    return exec;
}

cudaGraphExec_t GlmOcrEngine::get_or_capture_mtp_sync(bool use_mxfp8, int32_t n_acc) {
    const int idx = use_mxfp8 ? 1 : 0;
    if (graph_mtp_sync_[idx][n_acc] != nullptr) return graph_mtp_sync_[idx][n_acc];

    const int32_t D = weights_.cfg.text_hidden;
    int32_t* dev_pos_v  = dev_dec_i32_ + 0;
    int32_t* dev_kv_off = dev_dec_i32_ + 8;
    int32_t* dev_toks_v = dev_dec_i32_ + 16;
    bf16*    dev_h_ver  = dev_dec_bf16_ + 1 * D;
    bf16*    dev_e_tmp  = dev_dec_bf16_ + 9 * D;
    bf16*    dev_h_sync = dev_dec_bf16_ + 19 * D;

    GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream_));
    decode_scratch_.reset();

    cudaGraph_t graph = nullptr;
    GLMOCR_CUDA_CHECK(cudaStreamBeginCapture(stream_, cudaStreamCaptureModeThreadLocal));
    decoder_.embed_tokens(dev_toks_v + 1, dev_e_tmp, n_acc, stream_);
    decoder_.forward_mtp(
        dev_e_tmp, dev_h_ver,
        dev_pos_v + 1, dev_pos_v + 1, dev_pos_v + 1,
        n_acc, 0, kv_, decode_scratch_, stream_, use_mxfp8,
        dev_h_sync, 0, nullptr, dev_kv_off + 1);
    GLMOCR_CUDA_CHECK(cudaStreamEndCapture(stream_, &graph));

    cudaGraphExec_t exec = nullptr;
    GLMOCR_CUDA_CHECK(cudaGraphInstantiate(&exec, graph, 0));
    GLMOCR_CUDA_CHECK(cudaGraphDestroy(graph));
    graph_mtp_sync_[idx][n_acc] = exec;
    return exec;
}

GenerateResult GlmOcrEngine::generate_ocr(
    const uint8_t*              rgb_u8,
    int32_t                     height,
    int32_t                     width,
    const std::vector<int32_t>& prefix_ids,
    const std::vector<int32_t>& suffix_ids,
    const GenerateOptions&      opts) {

    const auto& cfg = weights_.cfg;
    const int32_t unit = cfg.vis_patch_size * cfg.vis_merge_size; // 28
    if (height <= 0 || width <= 0 || (height % unit) != 0 || (width % unit) != 0) {
        throw std::invalid_argument("GlmOcrEngine::generate_ocr: height and width must be positive multiples of 28");
    }

    const int32_t gh_m  = height / unit;
    const int32_t gw_m  = width  / unit;
    const int32_t n_vis = gh_m * gw_m;
    const int32_t pre_l = static_cast<int32_t>(prefix_ids.size());
    const int32_t suf_l = static_cast<int32_t>(suffix_ids.size());
    const int32_t L     = pre_l + n_vis + suf_l;

    if (L + opts.max_new_tokens + 8 > kv_.max_seq_len()) {
        throw std::runtime_error("GlmOcrEngine::generate_ocr: prompt + max_new_tokens exceeds KvCache max_seq_len");
    }

    const bool use_mtp = (opts.mtp_draft_k > 0);
    if (use_mtp && (!weights_.has_mtp || !kv_.has_mtp())) {
        throw std::runtime_error("GlmOcrEngine::generate_ocr: MTP requested but Layer-16 MTP weights not loaded");
    }
    if (opts.mtp_draft_k > 7) {
        throw std::invalid_argument("GlmOcrEngine::generate_ocr: mtp_draft_k must be in 0..7");
    }

    GenerateResult res{};
    res.n_vis_tokens = n_vis;
    res.prompt_len   = L;
    res.generated_ids.reserve(opts.max_new_tokens);

    cudaEvent_t ev_start{}, ev_vis{}, ev_pre{}, ev_dec{};
    GLMOCR_CUDA_CHECK(cudaEventCreate(&ev_start));
    GLMOCR_CUDA_CHECK(cudaEventCreate(&ev_vis));
    GLMOCR_CUDA_CHECK(cudaEventCreate(&ev_pre));
    GLMOCR_CUDA_CHECK(cudaEventCreate(&ev_dec));

    arena_.reset();
    GpuArena::Scope top_scope(arena_);

    const int32_t D = cfg.text_hidden; // 1536

    // Fixed persistent decode buffer views
    int32_t* dev_pos_v   = dev_dec_i32_ + 0;
    int32_t* dev_toks_v  = dev_dec_i32_ + 16;
    int32_t* dev_pred    = dev_dec_i32_ + 24;
    bf16*    dev_h_prev  = dev_dec_bf16_ + 0 * D;
    bf16*    dev_h_ver   = dev_dec_bf16_ + 1 * D;
    bf16*    dev_e_tmp   = dev_dec_bf16_ + 9 * D;
    bf16*    dev_h_mtp_a = dev_dec_bf16_ + 17 * D;
    bf16*    dev_h_mtp_b = dev_dec_bf16_ + 18 * D;
    bf16*    dev_h_sync  = dev_dec_bf16_ + 19 * D;

    // =========================================================================
    // 1. Vision Encoder
    // =========================================================================
    bf16* dev_vis_tokens = arena_.alloc<bf16>(static_cast<size_t>(n_vis) * D);
    {
        GpuArena::Scope s_rgb(arena_);
        const size_t rgb_bytes = static_cast<size_t>(height) * width * 3;
        uint8_t* dev_rgb = arena_.alloc<uint8_t>(rgb_bytes);
        GLMOCR_CUDA_CHECK(cudaEventRecord(ev_start, stream_));
        GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_rgb, rgb_u8, rgb_bytes, cudaMemcpyHostToDevice, stream_));
        vision_.forward(dev_rgb, height, width, dev_vis_tokens, arena_, stream_, opts.use_mxfp8_vision);
        GLMOCR_CUDA_CHECK(cudaEventRecord(ev_vis, stream_));
    }

    // =========================================================================
    // 2. Build Prompt Token IDs & Exact 3D M-RoPE Position IDs (t, h, w)
    // =========================================================================
    std::vector<int32_t> h_prompt_ids(L, cfg.image_token_id);
    for (int32_t i = 0; i < pre_l; ++i) h_prompt_ids[i] = prefix_ids[i];
    for (int32_t i = 0; i < suf_l; ++i) h_prompt_ids[pre_l + n_vis + i] = suffix_ids[i];

    std::vector<int32_t> h_pos_t(L), h_pos_h(L), h_pos_w(L);
    int32_t cur_pos = 0;
    for (int32_t i = 0; i < pre_l; ++i) {
        h_pos_t[i] = h_pos_h[i] = h_pos_w[i] = cur_pos++;
    }
    for (int32_t r = 0; r < gh_m; ++r) {
        for (int32_t c = 0; c < gw_m; ++c) {
            const int32_t idx = pre_l + r * gw_m + c;
            h_pos_t[idx] = cur_pos;
            h_pos_h[idx] = cur_pos + r;
            h_pos_w[idx] = cur_pos + c;
        }
    }
    cur_pos += std::max(gh_m, gw_m);
    for (int32_t j = 0; j < suf_l; ++j) {
        const int32_t idx = pre_l + n_vis + j;
        h_pos_t[idx] = h_pos_h[idx] = h_pos_w[idx] = cur_pos++;
    }

    int32_t first_tok = 0;

    // =========================================================================
    // 3. Main Decoder Prefill (+ 1-Layer MTP KV Prefill if MTP enabled)
    // =========================================================================
    {
        GpuArena::Scope s_pre(arena_);
        int32_t* dev_ids   = arena_.alloc<int32_t>(L);
        int32_t* dev_pos_t = arena_.alloc<int32_t>(L);
        int32_t* dev_pos_h = arena_.alloc<int32_t>(L);
        int32_t* dev_pos_w = arena_.alloc<int32_t>(L);
        bf16*    dev_h     = arena_.alloc<bf16>(static_cast<size_t>(L) * D);

        GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_ids,   h_prompt_ids.data(), L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_pos_t, h_pos_t.data(),      L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_pos_h, h_pos_h.data(),      L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
        GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_pos_w, h_pos_w.data(),      L * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));

        decoder_.embed_tokens(dev_ids, dev_h, L, stream_);
        launch_scatter_vision(dev_vis_tokens, dev_h, pre_l, n_vis, D, stream_);

        // If MTP is enabled, save inputs_embeds[1..L-1] before forward_main updates dev_h in-place!
        bf16* saved_emb_shift = nullptr;
        if (use_mtp && L > 1) {
            saved_emb_shift = arena_.alloc<bf16>(static_cast<size_t>(L - 1) * D);
            GLMOCR_CUDA_CHECK(cudaMemcpyAsync(
                saved_emb_shift, dev_h + D,
                static_cast<size_t>(L - 1) * D * sizeof(bf16),
                cudaMemcpyDeviceToDevice, stream_));
        }

        decoder_.forward_main(
            dev_h, dev_pos_t, dev_pos_h, dev_pos_w, L, 0,
            kv_, arena_, stream_, opts.use_mxfp8_decoder, 1, dev_pred);

        if (use_mtp) {
            // Save main Layer-15 hidden state of the last prompt token (index L-1) into persistent dev_h_prev
            GLMOCR_CUDA_CHECK(cudaMemcpyAsync(
                dev_h_prev, dev_h + static_cast<size_t>(L - 1) * D,
                static_cast<size_t>(D) * sizeof(bf16),
                cudaMemcpyDeviceToDevice, stream_));

            // Populate Layer-16 MTP KV cache on slots [0 .. L-2] using (embeds[1..L-1], H_main[0..L-2], pos[1..L-1])
            if (L > 1) {
                bf16* tmp_mtp_h = arena_.alloc<bf16>(static_cast<size_t>(L - 1) * D);
                decoder_.forward_mtp(
                    saved_emb_shift, dev_h,
                    dev_pos_t + 1, dev_pos_h + 1, dev_pos_w + 1,
                    L - 1, 0, kv_, arena_, stream_, opts.use_mxfp8_decoder,
                    tmp_mtp_h, 0, nullptr);
            }
        }

        GLMOCR_CUDA_CHECK(cudaEventRecord(ev_pre, stream_));
        GLMOCR_CUDA_CHECK(cudaMemcpyAsync(h_dec_i32_ + 24, dev_pred, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
        GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream_));
        first_tok = h_dec_i32_[24];
    }

    res.generated_ids.push_back(first_tok);
    int32_t kv_len  = L;
    int32_t cur_tok = first_tok;

    // =========================================================================
    // 4. Autoregressive Decode Loop (Zero-Recapture CUDA Graphs!)
    // =========================================================================
    if (!cfg.is_eos(cur_tok) && static_cast<int32_t>(res.generated_ids.size()) < opts.max_new_tokens) {
        if (!use_mtp) {
            // Standard M=1 Greedy Decode (Zero-Recapture CUDA Graph!)
            cudaGraphExec_t exec_m1 = get_or_capture_decode_m1(opts.use_mxfp8_decoder);
            while (static_cast<int32_t>(res.generated_ids.size()) < opts.max_new_tokens) {
                h_dec_i32_[0]  = cur_pos;
                h_dec_i32_[8]  = kv_len;
                h_dec_i32_[16] = cur_tok;
                GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_dec_i32_, h_dec_i32_, 17 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                GLMOCR_CUDA_CHECK(cudaGraphLaunch(exec_m1, stream_));
                GLMOCR_CUDA_CHECK(cudaMemcpyAsync(h_dec_i32_ + 24, dev_pred, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream_));

                const int32_t next_tok = h_dec_i32_[24];
                res.generated_ids.push_back(next_tok);
                kv_len  += 1;
                cur_pos += 1;
                cur_tok  = next_tok;
                if (cfg.is_eos(next_tok)) break;
            }
        } else {
            // Native Layer-16 MTP Self-Speculative Decoding (100% Mathematically Lossless Greedy!)
            constexpr int32_t kMaxVerify = 8;
            int32_t h_draft_fallback[kMaxVerify];
            int32_t h_vin_fallback[kMaxVerify];
            int32_t h_vpos_fallback[kMaxVerify];
            int32_t h_vpred_fallback[kMaxVerify];

            while (static_cast<int32_t>(res.generated_ids.size()) < opts.max_new_tokens) {
                const int32_t rem = opts.max_new_tokens - static_cast<int32_t>(res.generated_ids.size());
                const int32_t K   = std::min(opts.mtp_draft_k, std::max(0, rem - 1));

                if (K == 0) {
                    // Only 1 final token left: run M=1 CUDA Graph
                    cudaGraphExec_t exec_m1 = get_or_capture_decode_m1(opts.use_mxfp8_decoder);
                    h_dec_i32_[0]  = cur_pos;
                    h_dec_i32_[8]  = kv_len;
                    h_dec_i32_[16] = cur_tok;
                    GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_dec_i32_, h_dec_i32_, 17 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                    GLMOCR_CUDA_CHECK(cudaGraphLaunch(exec_m1, stream_));
                    GLMOCR_CUDA_CHECK(cudaMemcpyAsync(h_dec_i32_ + 24, dev_pred, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                    GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    res.generated_ids.push_back(h_dec_i32_[24]);
                    break;
                }

                const int32_t M_ver = K + 1;
                const bool use_graph_step = opts.use_mxfp8_decoder || (M_ver <= 4);

                const int32_t* h_draft = nullptr;
                const int32_t* h_vpred = nullptr;

                if (use_graph_step) {
                    // Fused Draft-K + Verify-(K+1) Mega-Graph: ONE launch, ONE sync per K+1 tokens!
                    cudaGraphExec_t exec_step = get_or_capture_mtp_step(opts.use_mxfp8_decoder, K);

                    h_dec_i32_[16] = cur_tok;
                    for (int32_t k = 0; k <= K; ++k) {
                        h_dec_i32_[k]     = cur_pos + k;
                        h_dec_i32_[8 + k] = (kv_len - 1) + k; // [8+k] = MTP draft k offset; [9] = kv_len = Main verify offset!
                    }
                    GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_dec_i32_, h_dec_i32_, 17 * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                    GLMOCR_CUDA_CHECK(cudaGraphLaunch(exec_step, stream_));
                    GLMOCR_CUDA_CHECK(cudaMemcpyAsync(h_dec_i32_ + 17, dev_dec_i32_ + 17, 15 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                    GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream_));

                    h_draft = h_dec_i32_ + 17;
                    h_vpred = h_dec_i32_ + 24;
                } else {
                    // Eager fallback for BF16 M_ver >= 5 (cuBLASLt Tensor Core path)
                    int32_t tok_in = cur_tok;
                    const bf16* h_in = dev_h_prev;
                    for (int32_t k = 0; k < K; ++k) {
                        const int32_t p_k = cur_pos + k;
                        bf16* h_out = (k % 2 == 0) ? dev_h_mtp_a : dev_h_mtp_b;
                        GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_toks_v, &tok_in, sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                        GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_pos_v,  &p_k,    sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                        decoder_.embed_tokens(dev_toks_v, dev_e_tmp, 1, stream_);
                        decoder_.forward_mtp(
                            dev_e_tmp, h_in, dev_pos_v, dev_pos_v, dev_pos_v,
                            1, (kv_len - 1) + k, kv_, decode_scratch_, stream_, opts.use_mxfp8_decoder,
                            h_out, 1, dev_pred);
                        GLMOCR_CUDA_CHECK(cudaMemcpyAsync(&h_draft_fallback[k], dev_pred, sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                        GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream_));
                        tok_in = h_draft_fallback[k];
                        h_in   = h_out;
                    }
                    h_vin_fallback[0]  = cur_tok;
                    h_vpos_fallback[0] = cur_pos;
                    for (int32_t k = 0; k < K; ++k) {
                        h_vin_fallback[k + 1]  = h_draft_fallback[k];
                        h_vpos_fallback[k + 1] = cur_pos + k + 1;
                    }
                    GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_toks_v, h_vin_fallback,  M_ver * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                    GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_pos_v,  h_vpos_fallback, M_ver * sizeof(int32_t), cudaMemcpyHostToDevice, stream_));
                    decoder_.embed_tokens(dev_toks_v, dev_h_ver, M_ver, stream_);
                    decoder_.forward_main(
                        dev_h_ver, dev_pos_v, dev_pos_v, dev_pos_v, M_ver, kv_len,
                        kv_, decode_scratch_, stream_, opts.use_mxfp8_decoder, M_ver, dev_pred);
                    GLMOCR_CUDA_CHECK(cudaMemcpyAsync(h_vpred_fallback, dev_pred, M_ver * sizeof(int32_t), cudaMemcpyDeviceToHost, stream_));
                    GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream_));
                    h_draft = h_draft_fallback;
                    h_vpred = h_vpred_fallback;
                }

                // Step C: Exact Greedy Longest-Prefix Acceptance (+ 1 bonus token)
                int32_t n_acc = 0;
                while (n_acc < K && h_vpred[n_acc] == h_draft[n_acc]) {
                    ++n_acc;
                }
                res.mtp_verify_steps    += 1;
                res.mtp_total_drafts    += K;
                res.mtp_accepted_drafts += n_acc;

                bool hit_stop = false;
                for (int32_t j = 0; j < n_acc; ++j) {
                    res.generated_ids.push_back(h_draft[j]);
                    if (cfg.is_eos(h_draft[j]) || static_cast<int32_t>(res.generated_ids.size()) >= opts.max_new_tokens) {
                        hit_stop = true;
                        break;
                    }
                }
                const int32_t bonus = h_vpred[n_acc];
                if (!hit_stop) {
                    res.generated_ids.push_back(bonus);
                    if (cfg.is_eos(bonus) || static_cast<int32_t>(res.generated_ids.size()) >= opts.max_new_tokens) {
                        hit_stop = true;
                    }
                }
                if (hit_stop) break;

                // Step D: Sync h_prev & refresh MTP KV slots [kv_len .. kv_len + n_acc - 1] with TRUE main hiddens!
                const bool use_graph_sync = use_graph_step && (opts.use_mxfp8_decoder || (n_acc <= 4));
                cudaGraphExec_t exec_sync = (n_acc > 0 && use_graph_sync)
                    ? get_or_capture_mtp_sync(opts.use_mxfp8_decoder, n_acc)
                    : nullptr;

                GLMOCR_CUDA_CHECK(cudaMemcpyAsync(
                    dev_h_prev, dev_h_ver + static_cast<size_t>(n_acc) * D,
                    static_cast<size_t>(D) * sizeof(bf16),
                    cudaMemcpyDeviceToDevice, stream_));

                if (n_acc > 0) {
                    if (exec_sync != nullptr) {
                        GLMOCR_CUDA_CHECK(cudaGraphLaunch(exec_sync, stream_));
                    } else {
                        decoder_.embed_tokens(dev_toks_v + 1, dev_e_tmp, n_acc, stream_);
                        decoder_.forward_mtp(
                            dev_e_tmp, dev_h_ver,
                            dev_pos_v + 1, dev_pos_v + 1, dev_pos_v + 1,
                            n_acc, kv_len, kv_, decode_scratch_, stream_, opts.use_mxfp8_decoder,
                            dev_h_sync, 0, nullptr);
                    }
                }

                kv_len  += (n_acc + 1);
                cur_pos += (n_acc + 1);
                cur_tok  = bonus;
            }
        }
    }

    GLMOCR_CUDA_CHECK(cudaEventRecord(ev_dec, stream_));
    GLMOCR_CUDA_CHECK(cudaEventSynchronize(ev_dec));

    res.vision_ms  = elapsed_ms(ev_start, ev_vis);
    res.prefill_ms = elapsed_ms(ev_vis,   ev_pre);
    res.decode_ms  = elapsed_ms(ev_pre,   ev_dec);
    res.total_ms   = elapsed_ms(ev_start, ev_dec);

    cudaEventDestroy(ev_start);
    cudaEventDestroy(ev_vis);
    cudaEventDestroy(ev_pre);
    cudaEventDestroy(ev_dec);

    return res;
}

} // namespace glmocr
