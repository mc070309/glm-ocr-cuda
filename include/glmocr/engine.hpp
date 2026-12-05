#pragma once

#include "glmocr/arena.hpp"
#include "glmocr/common.hpp"
#include "glmocr/decoder.hpp"
#include "glmocr/model_loader.hpp"
#include "glmocr/ops/gemm.hpp"
#include "glmocr/vision.hpp"

#include <cstdint>
#include <vector>

namespace glmocr {

struct GenerateOptions {
    int32_t max_new_tokens    = 512;
    bool    use_mxfp8_vision  = false;
    bool    use_mxfp8_decoder = false;
    int32_t mtp_draft_k       = 0;     // 0 = standard greedy; 1..7 = Native Layer-16 MTP lossless speculative decode
};

struct GenerateResult {
    std::vector<int32_t> generated_ids;
    int32_t n_vis_tokens        = 0;
    int32_t prompt_len          = 0;
    double  vision_ms           = 0.0;
    double  prefill_ms          = 0.0;
    double  decode_ms           = 0.0;
    double  total_ms            = 0.0;

    // MTP telemetry (populated when mtp_draft_k > 0)
    int32_t mtp_verify_steps    = 0;
    int32_t mtp_total_drafts    = 0;
    int32_t mtp_accepted_drafts = 0;

    double avg_tokens_per_step() const noexcept {
        return (mtp_verify_steps > 0)
            ? static_cast<double>(mtp_accepted_drafts + mtp_verify_steps) / static_cast<double>(mtp_verify_steps)
            : 1.0;
    }

    double mtp_accept_rate() const noexcept {
        return (mtp_total_drafts > 0)
            ? static_cast<double>(mtp_accepted_drafts) / static_cast<double>(mtp_total_drafts)
            : 0.0;
    }

    double decode_tok_per_sec() const noexcept {
        const int32_t n_dec = static_cast<int32_t>(generated_ids.size()) > 1
            ? static_cast<int32_t>(generated_ids.size()) - 1
            : 0;
        return (decode_ms > 0.0 && n_dec > 0) ? (static_cast<double>(n_dec) * 1000.0 / decode_ms) : 0.0;
    }
};

class GlmOcrEngine {
public:
    GlmOcrEngine(
        const GlmOcrWeights& weights,
        int32_t max_seq_len = 4096,
        size_t  arena_bytes = 256ULL * 1024 * 1024);
    ~GlmOcrEngine();

    GlmOcrEngine(const GlmOcrEngine&)            = delete;
    GlmOcrEngine& operator=(const GlmOcrEngine&) = delete;

    // End-to-end OCR generation:
    //   Prompt layout = prefix_ids + [N_vis visual tokens] + suffix_ids
    //   rgb_u8: host RGB image [height, width, 3], height & width divisible by 28.
    GenerateResult generate_ocr(
        const uint8_t*              rgb_u8,
        int32_t                     height,
        int32_t                     width,
        const std::vector<int32_t>& prefix_ids,
        const std::vector<int32_t>& suffix_ids,
        const GenerateOptions&      opts = GenerateOptions{});

    size_t kv_cache_bytes() const noexcept { return kv_.vram_bytes(); }
    size_t arena_peak_bytes() const noexcept { return arena_.peak_bytes(); }

private:
    cudaGraphExec_t get_or_capture_decode_m1(bool use_mxfp8);
    cudaGraphExec_t get_or_capture_mtp_step(bool use_mxfp8, int32_t K);
    cudaGraphExec_t get_or_capture_mtp_sync(bool use_mxfp8, int32_t n_acc);

    const GlmOcrWeights& weights_;
    GemmEngine           gemm_;
    VisionEncoder        vision_;
    TextDecoder          decoder_;
    KvCache              kv_;
    GpuArena             arena_;
    GpuArena             decode_scratch_;
    cudaStream_t         stream_ = nullptr;

    // Persistent fixed-address decode I/O + pinned host staging for Zero-Recapture CUDA Graphs
    // int32 layout [32]: [0..7]=pos, [8..15]=kv_off, [16]=tok0, [17..23]=draft[0..6], [24..31]=pred[0..7]
    int32_t*             dev_dec_i32_  = nullptr;
    int32_t*             h_dec_i32_    = nullptr;
    bf16*                dev_dec_bf16_ = nullptr; // [27 * text_hidden]

    cudaGraphExec_t      graph_decode_m1_[2]   = {};
    cudaGraphExec_t      graph_mtp_step_[2][8] = {};
    cudaGraphExec_t      graph_mtp_sync_[2][8] = {};
};

} // namespace glmocr
