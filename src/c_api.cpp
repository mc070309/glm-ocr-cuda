#include "glmocr/c_api.h"
#include "glmocr/engine.hpp"
#include "glmocr/model_loader.hpp"

#include <algorithm>
#include <cstring>
#include <exception>
#include <memory>
#include <string>
#include <vector>

struct GlmOcrHandle {
    glmocr::LoadedGlmOcrModel          model;
    std::unique_ptr<glmocr::GlmOcrEngine> engine;
    std::string                        last_error;
};

namespace {
thread_local std::string g_last_error;
} // namespace

extern "C" {

GLMOCR_API GlmOcrHandle* glmocr_create(
    const char* model_safetensors_path,
    int32_t     precision_mode,
    int32_t     max_seq_len) {
    try {
        if (model_safetensors_path == nullptr || model_safetensors_path[0] == '\0') {
            g_last_error = "glmocr_create: model_safetensors_path is empty";
            return nullptr;
        }
        if (max_seq_len <= 0) max_seq_len = 4096;

        glmocr::LoadOptions opts{};
        opts.load_vision  = true;
        opts.load_decoder = true;
        opts.load_mtp     = true;
        if (precision_mode == GLMOCR_PREC_MXFP8) {
            opts.build_bf16  = false;
            opts.build_mxfp8 = true;
        } else if (precision_mode == GLMOCR_PREC_BF16) {
            opts.build_bf16  = true;
            opts.build_mxfp8 = false;
        } else {
            opts.build_bf16  = true;
            opts.build_mxfp8 = true;
        }

        auto handle = std::make_unique<GlmOcrHandle>();
        handle->model  = glmocr::LoadedGlmOcrModel::load_safetensors(model_safetensors_path, opts);
        handle->engine = std::make_unique<glmocr::GlmOcrEngine>(
            handle->model.weights(), max_seq_len, 256ULL * 1024 * 1024);
        g_last_error.clear();
        return handle.release();
    } catch (const std::exception& e) {
        g_last_error = e.what();
        return nullptr;
    } catch (...) {
        g_last_error = "glmocr_create: unknown C++ exception";
        return nullptr;
    }
}

GLMOCR_API void glmocr_destroy(GlmOcrHandle* handle) {
    delete handle;
}

GLMOCR_API double glmocr_weights_vram_mb(const GlmOcrHandle* handle) {
    if (!handle) return 0.0;
    return static_cast<double>(handle->model.vram_bytes()) / (1024.0 * 1024.0);
}

GLMOCR_API double glmocr_kv_vram_mb(const GlmOcrHandle* handle) {
    if (!handle || !handle->engine) return 0.0;
    return static_cast<double>(handle->engine->kv_cache_bytes()) / (1024.0 * 1024.0);
}

GLMOCR_API int32_t glmocr_generate_ocr(
    GlmOcrHandle*  handle,
    const uint8_t* rgb_u8,
    int32_t        height,
    int32_t        width,
    const int32_t* prefix_ids,
    int32_t        n_prefix,
    const int32_t* suffix_ids,
    int32_t        n_suffix,
    int32_t        max_new_tokens,
    int32_t        use_mxfp8_vision,
    int32_t        use_mxfp8_decoder,
    int32_t        mtp_draft_k,
    int32_t*       out_ids,
    int32_t        out_cap,
    GlmOcrStats*   out_stats) {
    if (!handle || !handle->engine) {
        g_last_error = "glmocr_generate_ocr: invalid handle";
        return -1;
    }
    try {
        std::vector<int32_t> pre(prefix_ids, prefix_ids + n_prefix);
        std::vector<int32_t> suf(suffix_ids, suffix_ids + n_suffix);

        glmocr::GenerateOptions opts{};
        opts.max_new_tokens    = max_new_tokens;
        opts.use_mxfp8_vision  = (use_mxfp8_vision != 0);
        opts.use_mxfp8_decoder = (use_mxfp8_decoder != 0);
        opts.mtp_draft_k       = mtp_draft_k;

        auto res = handle->engine->generate_ocr(rgb_u8, height, width, pre, suf, opts);

        const int32_t n_gen = static_cast<int32_t>(res.generated_ids.size());
        const int32_t n_copy = std::min(n_gen, out_cap);
        if (out_ids != nullptr && n_copy > 0) {
            std::memcpy(out_ids, res.generated_ids.data(), static_cast<size_t>(n_copy) * sizeof(int32_t));
        }

        if (out_stats != nullptr) {
            out_stats->n_vis_tokens        = res.n_vis_tokens;
            out_stats->prompt_len          = res.prompt_len;
            out_stats->generated_tokens    = n_gen;
            out_stats->mtp_verify_steps    = res.mtp_verify_steps;
            out_stats->mtp_total_drafts    = res.mtp_total_drafts;
            out_stats->mtp_accepted_drafts = res.mtp_accepted_drafts;
            out_stats->vision_ms           = res.vision_ms;
            out_stats->prefill_ms          = res.prefill_ms;
            out_stats->decode_ms           = res.decode_ms;
            out_stats->total_ms            = res.total_ms;
            out_stats->decode_tok_per_sec  = res.decode_tok_per_sec();
            out_stats->weights_vram_mb     = static_cast<double>(handle->model.vram_bytes()) / (1024.0 * 1024.0);
            out_stats->kv_vram_mb          = static_cast<double>(handle->engine->kv_cache_bytes()) / (1024.0 * 1024.0);
        }

        handle->last_error.clear();
        return n_gen;
    } catch (const std::exception& e) {
        handle->last_error = e.what();
        g_last_error       = e.what();
        return -1;
    } catch (...) {
        handle->last_error = "glmocr_generate_ocr: unknown C++ exception";
        g_last_error       = handle->last_error;
        return -1;
    }
}

GLMOCR_API const char* glmocr_last_error(const GlmOcrHandle* handle) {
    return handle ? handle->last_error.c_str() : g_last_error.c_str();
}

GLMOCR_API const char* glmocr_global_last_error(void) {
    return g_last_error.c_str();
}

} // extern "C"
