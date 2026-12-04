#pragma once

#include "glmocr/common.hpp"

#include <cstddef>
#include <string>
#include <vector>

namespace glmocr {

struct LoadOptions {
    bool load_vision  = true;
    bool load_decoder = true;
    bool load_mtp     = true;
    bool build_bf16   = true;
    bool build_mxfp8  = true;
};

struct VisionBlockWeights {
    const bf16* norm1_w        = nullptr; // [1024]
    const bf16* qkv_w          = nullptr; // [3072, 1024]
    const bf16* qkv_b          = nullptr; // [3072]
    const bf16* q_norm_w       = nullptr; // [64]
    const bf16* k_norm_w       = nullptr; // [64]
    const bf16* proj_w         = nullptr; // [1024, 1024]
    const bf16* proj_b         = nullptr; // [1024]
    const bf16* norm2_w        = nullptr; // [1024]
    const bf16* gate_up_w      = nullptr; // [8192, 1024] fused (gate[0:4096], up[4096:8192])
    const bf16* gate_up_b      = nullptr; // [8192]
    const bf16* down_w         = nullptr; // [1024, 4096]
    const bf16* down_b         = nullptr; // [1024]

    // Blackwell Native MXFP8 (VEC32_UE8M0) weights
    MxFp8Weight qkv_mxfp8;
    MxFp8Weight proj_mxfp8;
    MxFp8Weight gate_up_mxfp8;
    MxFp8Weight down_mxfp8;
};

struct VisionWeights {
    // Folded Conv3d(t=2) -> HWC [1024, 14*14*3 = 588] BF16 (kept BF16 for exact fidelity)
    const bf16* patch_embed_w       = nullptr; // [1024, 588]
    const bf16* patch_embed_b       = nullptr; // [1024]

    std::vector<VisionBlockWeights> blocks; // 24 blocks

    const bf16* post_layernorm_w    = nullptr; // [1024] (RMSNorm)

    // Transposed Conv2d(k=2,s=2) [1536, 1024, 2, 2] -> [1536, 2, 2, 1024] = [1536, 4096] BF16
    const bf16* downsample_w        = nullptr; // [1536, 4096]
    const bf16* downsample_b        = nullptr; // [1536]

    // PatchMerger (all linear layers have NO bias; only LayerNorm has bias!)
    const bf16* merger_proj_w       = nullptr; // [1536, 1536]
    const bf16* merger_ln_w         = nullptr; // [1536]
    const bf16* merger_ln_b         = nullptr; // [1536]
    const bf16* merger_gate_up_w    = nullptr; // [9216, 1536] fused (gate[0:4608], up[4608:9216])
    const bf16* merger_down_w       = nullptr; // [1536, 4608]

    MxFp8Weight merger_proj_mxfp8;
    MxFp8Weight merger_gate_up_mxfp8;
    MxFp8Weight merger_down_mxfp8;
};

struct DecoderLayerWeights {
    const bf16* input_ln_w          = nullptr; // [1536] Pre-Attn RMSNorm
    const bf16* qkv_w               = nullptr; // [4096, 1536] fused Q(2048)+K(1024)+V(1024)
    const bf16* o_w                 = nullptr; // [1536, 2048]
    const bf16* post_self_attn_ln_w = nullptr; // [1536] Post-Attn RMSNorm (before res add!)
    const bf16* post_attn_ln_w      = nullptr; // [1536] Pre-MLP RMSNorm
    const bf16* gate_up_w           = nullptr; // [9216, 1536]
    const bf16* down_w              = nullptr; // [1536, 4608]
    const bf16* post_mlp_ln_w       = nullptr; // [1536] Post-MLP RMSNorm (before res add!)

    MxFp8Weight qkv_mxfp8;
    MxFp8Weight o_mxfp8;
    MxFp8Weight gate_up_mxfp8;
    MxFp8Weight down_mxfp8;
};

struct MtpWeights {
    bool        loaded          = false;
    const bf16* enorm_w         = nullptr; // [1536]
    const bf16* hnorm_w         = nullptr; // [1536]
    const bf16* eh_proj_w       = nullptr; // [1536, 3072]
    const bf16* shared_head_ln  = nullptr; // [1536]
    MxFp8Weight eh_proj_mxfp8;
    DecoderLayerWeights layer;
};

struct GlmOcrWeights {
    GlmOcrConfig cfg;
    bool         has_vision  = false;
    bool         has_decoder = false;
    bool         has_mtp     = false;
    bool         has_bf16    = false;
    bool         has_mxfp8   = false;

    VisionWeights vision;

    // Text Decoder
    const bf16* embed_tokens = nullptr; // [59392, 1536] BF16 (shared with MTP)
    std::vector<DecoderLayerWeights> decoder_layers; // 16 layers
    const bf16* final_norm_w = nullptr; // [1536]
    const bf16* lm_head_w    = nullptr; // [59392, 1536] BF16 (shared with MTP)
    MxFp8Weight lm_head_mxfp8;          // [59392, 1536] W8A16 MXFP8 (94 MB vs 182 MB!)

    MtpWeights mtp;
};

// RAII owner for all GPU buffers backing GlmOcrWeights
class LoadedGlmOcrModel {
public:
    LoadedGlmOcrModel() = default;
    ~LoadedGlmOcrModel();

    LoadedGlmOcrModel(const LoadedGlmOcrModel&)            = delete;
    LoadedGlmOcrModel& operator=(const LoadedGlmOcrModel&) = delete;
    LoadedGlmOcrModel(LoadedGlmOcrModel&& other) noexcept;
    LoadedGlmOcrModel& operator=(LoadedGlmOcrModel&& other) noexcept;

    static LoadedGlmOcrModel load_safetensors(
        const std::string& path,
        const LoadOptions& opts = LoadOptions{});

    const GlmOcrWeights& weights() const noexcept { return weights_; }
    size_t               vram_bytes() const noexcept { return vram_bytes_; }

private:
    void release() noexcept;

    GlmOcrWeights      weights_;
    std::vector<void*> gpu_allocs_;
    size_t             vram_bytes_ = 0;
};

} // namespace glmocr
