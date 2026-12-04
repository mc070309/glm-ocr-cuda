#pragma once

#include "glmocr/arena.hpp"
#include "glmocr/common.hpp"
#include "glmocr/model_loader.hpp"
#include "glmocr/ops/gemm.hpp"

#include <cstdint>

namespace glmocr {

// 24-layer CogViT Vision Encoder + 2x2 Spatial Downsample + PatchMerger
// Supports both exact BF16 and Zero-Quantization Blackwell MXFP8 (VEC32_UE8M0 + m16n8k32.e4m3 FP8 FlashAttention).
class VisionEncoder {
public:
    VisionEncoder(const GlmOcrWeights& weights, const GemmEngine& gemm);

    // Encode raw device RGB image [height, width, 3] (uint8) -> visual tokens [N_vis, 1536] (BF16).
    // height and width must be positive multiples of (patch_size * merge_size) = 28.
    // Returns N_vis = (height / 28) * (width / 28).
    int32_t forward(
        const uint8_t* dev_rgb,
        int32_t        height,
        int32_t        width,
        bf16*          out_vis_tokens,
        GpuArena&      arena,
        cudaStream_t   stream,
        bool           use_mxfp8 = false) const;

    static size_t required_arena_bytes(int32_t height, int32_t width, bool use_mxfp8);

private:
    void forward_bf16(
        const uint8_t* dev_rgb,
        int32_t        height,
        int32_t        width,
        bf16*          out_vis_tokens,
        GpuArena&      arena,
        cudaStream_t   stream) const;

    void forward_mxfp8(
        const uint8_t* dev_rgb,
        int32_t        height,
        int32_t        width,
        bf16*          out_vis_tokens,
        GpuArena&      arena,
        cudaStream_t   stream) const;

    const GlmOcrWeights& weights_;
    const GemmEngine&    gemm_;
};

} // namespace glmocr
