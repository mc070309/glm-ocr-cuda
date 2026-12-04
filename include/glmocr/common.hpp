#pragma once

#include <cuda_bf16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

namespace glmocr {

using bf16     = __nv_bfloat16;
using fp8_e4m3 = __nv_fp8_e4m3;

inline void cuda_check(cudaError_t err, const char* expr, const char* file, int line) {
    if (err != cudaSuccess) {
        char buf[512];
        std::snprintf(buf, sizeof(buf), "CUDA error %d (%s) at %s:%d in `%s`",
                      static_cast<int>(err), cudaGetErrorString(err), file, line, expr);
        throw std::runtime_error(buf);
    }
}

#define GLMOCR_CUDA_CHECK(expr) ::glmocr::cuda_check((expr), #expr, __FILE__, __LINE__)

constexpr size_t align_up(size_t n, size_t align) noexcept {
    return (n + align - 1) & ~(align - 1);
}

// Exact GLM-OCR (0.9B, zai-org/GLM-OCR) architecture configuration
struct GlmOcrConfig {
    // Vision Encoder (24L CogViT)
    int32_t vis_depth          = 24;
    int32_t vis_hidden         = 1024;
    int32_t vis_intermediate   = 4096;
    int32_t vis_num_heads      = 16;
    int32_t vis_head_dim       = 64;
    int32_t vis_patch_size     = 14;
    int32_t vis_temporal_patch = 2;
    int32_t vis_merge_size     = 2;
    int32_t vis_out_hidden     = 1536;
    int32_t vis_merger_inter   = 4608;
    float   vis_rms_eps        = 1e-5f;
    float   vis_rope_theta     = 10000.0f;

    // Text Decoder (16L GLM + 1L Native MTP NextN)
    int32_t text_layers        = 16;
    int32_t text_hidden        = 1536;
    int32_t text_intermediate  = 4608;
    int32_t text_num_heads     = 16;
    int32_t text_num_kv_heads  = 8;
    int32_t text_head_dim      = 128;
    int32_t vocab_size         = 59392;
    int32_t mrope_sec[3]       = {16, 24, 24}; // sum = 64 pairs = 128 dims
    float   text_rms_eps       = 1e-5f;
    float   text_rope_theta    = 10000.0f;
    int32_t num_mtp_layers     = 1;

    // Special token IDs (verified from zai-org/GLM-OCR config.json)
    int32_t image_start_id     = 59256;
    int32_t image_end_id       = 59257;
    int32_t image_token_id     = 59280;
    int32_t pad_token_id       = 59246;
    int32_t eos_token_id_0     = 59246;
    int32_t eos_token_id_1     = 59253;

    bool is_eos(int32_t tok) const noexcept {
        return tok == eos_token_id_0 || tok == eos_token_id_1;
    }
};

struct MxFp8Weight {
    const fp8_e4m3* data = nullptr; // [N, K] row-major E4M3
    const uint8_t*  sf   = nullptr; // swizzled UE8M0 block-32 scale factors
};

} // namespace glmocr
