#pragma once

#include <stdint.h>

#ifdef _WIN32
  #ifdef GLMOCR_BUILD_SHARED
    #define GLMOCR_API __declspec(dllexport)
  #else
    #define GLMOCR_API __declspec(dllimport)
  #endif
#else
  #define GLMOCR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

typedef struct GlmOcrHandle GlmOcrHandle;

// Precision loading mode for glmocr_create():
//   0 = MXFP8 only (lowest VRAM ~1.4 GB weights, default for Blackwell sm_120)
//   1 = BF16 only  (~2.3 GB weights)
//   2 = BOTH       (allows runtime comparison between BF16 and MXFP8)
enum GlmOcrPrecisionMode {
    GLMOCR_PREC_MXFP8 = 0,
    GLMOCR_PREC_BF16  = 1,
    GLMOCR_PREC_BOTH  = 2,
};

typedef struct GlmOcrStats {
    int32_t n_vis_tokens;
    int32_t prompt_len;
    int32_t generated_tokens;
    int32_t mtp_verify_steps;
    int32_t mtp_total_drafts;
    int32_t mtp_accepted_drafts;
    double  vision_ms;
    double  prefill_ms;
    double  decode_ms;
    double  total_ms;
    double  decode_tok_per_sec;
    double  weights_vram_mb;
    double  kv_vram_mb;
} GlmOcrStats;

// Load GLM-OCR safetensors model onto GPU and create engine handle.
// Returns NULL on failure (call glmocr_global_last_error() for details).
GLMOCR_API GlmOcrHandle* glmocr_create(
    const char* model_safetensors_path,
    int32_t     precision_mode,
    int32_t     max_seq_len);

GLMOCR_API void glmocr_destroy(GlmOcrHandle* handle);

// Query VRAM usage (MB)
GLMOCR_API double glmocr_weights_vram_mb(const GlmOcrHandle* handle);
GLMOCR_API double glmocr_kv_vram_mb(const GlmOcrHandle* handle);

// Run end-to-end OCR generation on raw RGB uint8 image [height, width, 3] (H, W multiples of 28).
// Writes generated token IDs into out_ids[0..out_cap-1].
// Returns number of generated tokens (>= 0), or -1 on error (see glmocr_last_error()).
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
    GlmOcrStats*   out_stats);

GLMOCR_API const char* glmocr_last_error(const GlmOcrHandle* handle);
GLMOCR_API const char* glmocr_global_last_error(void);

#ifdef __cplusplus
} // extern "C"
#endif
