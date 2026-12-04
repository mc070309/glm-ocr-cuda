#include "glmocr/vision.hpp"
#include "glmocr/ops/attention.hpp"
#include "glmocr/ops/fp8.hpp"
#include "glmocr/ops/kernels.hpp"

#include <cmath>
#include <stdexcept>

namespace glmocr {

VisionEncoder::VisionEncoder(const GlmOcrWeights& weights, const GemmEngine& gemm)
    : weights_(weights), gemm_(gemm) {
    if (!weights_.has_vision) {
        throw std::invalid_argument("VisionEncoder: GlmOcrWeights does not have vision weights loaded");
    }
}

size_t VisionEncoder::required_arena_bytes(int32_t height, int32_t width, bool use_mxfp8) {
    const int64_t N      = static_cast<int64_t>(height / 14) * (width / 14);
    const int64_t pad_N  = static_cast<int64_t>(align_up(static_cast<size_t>(N), 128));
    const int64_t N_vis  = N / 4;
    const int64_t pad_Nv = static_cast<int64_t>(align_up(static_cast<size_t>(N_vis), 128));

    // Generous upper bound for simultaneous live buffers (residual + pos + peak block scratch)
    const size_t base = static_cast<size_t>(N) * 1024 * sizeof(bf16)          // x
                      + static_cast<size_t>(N) * 2 * sizeof(int32_t)         // pos_y, pos_x
                      + static_cast<size_t>(pad_N) * 8192 * sizeof(bf16)     // gate_up
                      + static_cast<size_t>(pad_N) * 4096 * sizeof(bf16)     // swiglu / qkv
                      + static_cast<size_t>(pad_N) * 3072 * sizeof(bf16)     // extra scratch
                      + static_cast<size_t>(pad_Nv) * 9216 * sizeof(bf16)    // merger gate_up
                      + 16ULL * 1024 * 1024;                                 // safety headroom
    return use_mxfp8 ? (base + static_cast<size_t>(pad_N) * 4096 * 2) : base;
}

int32_t VisionEncoder::forward(
    const uint8_t* dev_rgb,
    int32_t        height,
    int32_t        width,
    bf16*          out_vis_tokens,
    GpuArena&      arena,
    cudaStream_t   stream,
    bool           use_mxfp8) const {

    const auto& cfg = weights_.cfg;
    const int32_t unit = cfg.vis_patch_size * cfg.vis_merge_size; // 28
    if (height <= 0 || width <= 0 || (height % unit) != 0 || (width % unit) != 0) {
        throw std::invalid_argument("VisionEncoder::forward: height and width must be positive multiples of 28");
    }

    if (use_mxfp8) {
        if (!weights_.has_mxfp8) {
            throw std::runtime_error("VisionEncoder::forward: MXFP8 weights not loaded");
        }
        forward_mxfp8(dev_rgb, height, width, out_vis_tokens, arena, stream);
    } else {
        if (!weights_.has_bf16) {
            throw std::runtime_error("VisionEncoder::forward: BF16 weights not loaded");
        }
        forward_bf16(dev_rgb, height, width, out_vis_tokens, arena, stream);
    }

    return (height / unit) * (width / unit);
}

void VisionEncoder::forward_bf16(
    const uint8_t* dev_rgb,
    int32_t        height,
    int32_t        width,
    bf16*          out_vis_tokens,
    GpuArena&      arena,
    cudaStream_t   stream) const {

    GpuArena::Scope scope(arena);

    const auto& cfg = weights_.cfg;
    const auto& v   = weights_.vision;

    const int32_t P     = cfg.vis_patch_size;    // 14
    const int32_t MS    = cfg.vis_merge_size;    // 2
    const int32_t D     = cfg.vis_hidden;        // 1024
    const int32_t D_ff  = cfg.vis_intermediate;  // 4096
    const int32_t H     = cfg.vis_num_heads;     // 16
    const int32_t d     = cfg.vis_head_dim;      // 64
    const int32_t D_o   = cfg.vis_out_hidden;    // 1536
    const int32_t D_mf  = cfg.vis_merger_inter;  // 4608
    const float   eps   = cfg.vis_rms_eps;       // 1e-5
    const float   theta = cfg.vis_rope_theta;    // 10000.0
    const float   scale = 1.0f / std::sqrt(static_cast<float>(d)); // 0.125

    const int32_t N     = (height / P) * (width / P);
    const int32_t N_vis = N / (MS * MS);
    const int32_t K_pe  = P * P * 3; // 588

    // Persistent across vision encoder
    bf16*    x        = arena.alloc<bf16>(static_cast<size_t>(N) * D);
    bf16*    norm_buf = arena.alloc<bf16>(static_cast<size_t>(N) * D);
    int32_t* pos_y    = arena.alloc<int32_t>(N);
    int32_t* pos_x    = arena.alloc<int32_t>(N);

    // 1. Patch Extract + BF16 PatchEmbed
    {
        GpuArena::Scope s_pe(arena);
        bf16* patches = arena.alloc<bf16>(static_cast<size_t>(N) * K_pe);
        launch_vision_patch_extract(dev_rgb, patches, pos_y, pos_x, height, width, P, MS, stream);
        gemm_.gemm_bf16_nt(patches, v.patch_embed_w, x, N, D, K_pe, stream, v.patch_embed_b);
    }

    // 2. 24 CogViT Blocks
    {
        GpuArena::Scope s_blk(arena);
        bf16* sub_out = arena.alloc<bf16>(static_cast<size_t>(N) * D);

        // Attention & MLP scratch share arena sub-scopes so peak memory stays compact
        launch_rms_norm(x, v.blocks[0].norm1_w, norm_buf, N, D, eps, stream);

        for (int32_t i = 0; i < cfg.vis_depth; ++i) {
            const auto& blk = v.blocks[i];

            // Self-Attention
            {
                GpuArena::Scope s_attn(arena);
                bf16* qkv      = arena.alloc<bf16>(static_cast<size_t>(N) * 3 * D);
                bf16* q        = arena.alloc<bf16>(static_cast<size_t>(N) * D);
                bf16* k        = arena.alloc<bf16>(static_cast<size_t>(N) * D);
                bf16* v_buf    = arena.alloc<bf16>(static_cast<size_t>(N) * D);
                bf16* attn_out = arena.alloc<bf16>(static_cast<size_t>(N) * D);

                gemm_.gemm_bf16_nt(norm_buf, blk.qkv_w, qkv, N, 3 * D, D, stream, blk.qkv_b);
                launch_vision_qkv_rope_bf16(
                    qkv, blk.q_norm_w, blk.k_norm_w, pos_y, pos_x,
                    q, k, v_buf, N, H, d, theta, eps, stream);
                launch_vision_attn_bf16(q, k, v_buf, attn_out, N, H, d, scale, stream);
                gemm_.gemm_bf16_nt(attn_out, blk.proj_w, sub_out, N, D, D, stream, blk.proj_b);
            }

            // Residual Add + Norm2
            launch_postnorm_res_prenorm(sub_out, nullptr, x, blk.norm2_w, norm_buf, N, D, eps, stream);

            // SwiGLU MLP
            {
                GpuArena::Scope s_mlp(arena);
                bf16* gate_up = arena.alloc<bf16>(static_cast<size_t>(N) * 2 * D_ff);
                bf16* swiglu  = arena.alloc<bf16>(static_cast<size_t>(N) * D_ff);

                gemm_.gemm_bf16_nt(norm_buf, blk.gate_up_w, gate_up, N, 2 * D_ff, D, stream, blk.gate_up_b);
                launch_fused_swiglu(gate_up, swiglu, N, D_ff, stream);
                gemm_.gemm_bf16_nt(swiglu, blk.down_w, sub_out, N, D, D_ff, stream, blk.down_b);
            }

            // Residual Add + Next Block Norm1 (or Post-LayerNorm after last block!)
            const bf16* next_w = (i + 1 < cfg.vis_depth) ? v.blocks[i + 1].norm1_w : v.post_layernorm_w;
            launch_postnorm_res_prenorm(sub_out, nullptr, x, next_w, norm_buf, N, D, eps, stream);
        }
    }

    // 3. Downsample (2x2 spatial merge -> single GEMM!) + PatchMerger
    {
        GpuArena::Scope s_mrg(arena);
        bf16* ds_out = arena.alloc<bf16>(static_cast<size_t>(N_vis) * D_o);
        bf16* mp_out = arena.alloc<bf16>(static_cast<size_t>(N_vis) * D_o);
        bf16* ln_out = arena.alloc<bf16>(static_cast<size_t>(N_vis) * D_o);
        bf16* m_gu   = arena.alloc<bf16>(static_cast<size_t>(N_vis) * 2 * D_mf);
        bf16* m_sw   = arena.alloc<bf16>(static_cast<size_t>(N_vis) * D_mf);

        // norm_buf is [N, 1024] in 2x2 merge-block order == [N_vis, 4096]
        gemm_.gemm_bf16_nt(norm_buf, v.downsample_w, ds_out, N_vis, D_o, MS * MS * D, stream, v.downsample_b);
        gemm_.gemm_bf16_nt(ds_out, v.merger_proj_w, mp_out, N_vis, D_o, D_o, stream);
        launch_layernorm_gelu_erf(mp_out, v.merger_ln_w, v.merger_ln_b, ln_out, N_vis, D_o, 1e-5f, stream);
        gemm_.gemm_bf16_nt(ln_out, v.merger_gate_up_w, m_gu, N_vis, 2 * D_mf, D_o, stream);
        launch_fused_swiglu(m_gu, m_sw, N_vis, D_mf, stream);
        gemm_.gemm_bf16_nt(m_sw, v.merger_down_w, out_vis_tokens, N_vis, D_o, D_mf, stream);
    }
}

void VisionEncoder::forward_mxfp8(
    const uint8_t* dev_rgb,
    int32_t        height,
    int32_t        width,
    bf16*          out_vis_tokens,
    GpuArena&      arena,
    cudaStream_t   stream) const {

    GpuArena::Scope scope(arena);

    const auto& cfg = weights_.cfg;
    const auto& v   = weights_.vision;

    const int32_t P     = cfg.vis_patch_size;    // 14
    const int32_t MS    = cfg.vis_merge_size;    // 2
    const int32_t D     = cfg.vis_hidden;        // 1024
    const int32_t D_ff  = cfg.vis_intermediate;  // 4096
    const int32_t H     = cfg.vis_num_heads;     // 16
    const int32_t d     = cfg.vis_head_dim;      // 64
    const int32_t D_o   = cfg.vis_out_hidden;    // 1536
    const int32_t D_mf  = cfg.vis_merger_inter;  // 4608
    const float   eps   = cfg.vis_rms_eps;       // 1e-5
    const float   theta = cfg.vis_rope_theta;    // 10000.0
    const float   scale = 1.0f / std::sqrt(static_cast<float>(d)); // 0.125

    const int32_t N     = (height / P) * (width / P);
    const int32_t pad_N = static_cast<int32_t>(align_up(static_cast<size_t>(N), 128));
    const int32_t N_vis = N / (MS * MS);
    const int32_t K_pe  = P * P * 3; // 588

    bf16*    x         = arena.alloc<bf16>(static_cast<size_t>(N) * D);
    bf16*    norm_bf16 = arena.alloc<bf16>(static_cast<size_t>(N) * D);
    int32_t* pos_y     = arena.alloc<int32_t>(N);
    int32_t* pos_x     = arena.alloc<int32_t>(N);

    // 1. Patch Extract + BF16 PatchEmbed (exact fidelity)
    {
        GpuArena::Scope s_pe(arena);
        bf16* patches = arena.alloc<bf16>(static_cast<size_t>(N) * K_pe);
        launch_vision_patch_extract(dev_rgb, patches, pos_y, pos_x, height, width, P, MS, stream);
        gemm_.gemm_bf16_nt(patches, v.patch_embed_w, x, N, D, K_pe, stream, v.patch_embed_b);
    }

    // 2. 24 CogViT Blocks — Zero-Quantization Blackwell MXFP8 Pipeline!
    {
        GpuArena::Scope s_blk(arena);
        fp8_e4m3* act_fp8 = arena.alloc<fp8_e4m3>(static_cast<size_t>(pad_N) * D);
        uint8_t*  act_sf  = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_N, D));
        bf16*     sub_out = arena.alloc<bf16>(static_cast<size_t>(pad_N) * D);

        // Initial Norm1 directly into MXFP8
        launch_rms_norm_mxfp8(x, v.blocks[0].norm1_w, act_fp8, act_sf, N, pad_N, D, eps, stream);

        for (int32_t i = 0; i < cfg.vis_depth; ++i) {
            const auto& blk = v.blocks[i];

            // Self-Attention (MXFP8 QKV -> Fused q/k_norm+2D RoPE+FP8 -> m16n8k32 FP8 FlashAttn -> MXFP8 Proj)
            {
                GpuArena::Scope s_attn(arena);
                bf16*     qkv   = arena.alloc<bf16>(static_cast<size_t>(pad_N) * 3 * D);
                fp8_e4m3* q_fp8 = arena.alloc<fp8_e4m3>(static_cast<size_t>(N) * D);
                fp8_e4m3* k_fp8 = arena.alloc<fp8_e4m3>(static_cast<size_t>(N) * D);
                fp8_e4m3* v_fp8 = arena.alloc<fp8_e4m3>(static_cast<size_t>(N) * D);
                float*    q_s   = arena.alloc<float>(static_cast<size_t>(N) * H);
                float*    k_s   = arena.alloc<float>(static_cast<size_t>(N) * H);
                float*    v_s   = arena.alloc<float>(static_cast<size_t>(N) * H);

                gemm_.gemm_mxfp8_nt(
                    act_fp8, act_sf, blk.qkv_mxfp8.data, blk.qkv_mxfp8.sf,
                    qkv, pad_N, 3 * D, D, stream, blk.qkv_b);

                launch_vision_qkv_rope_fp8(
                    qkv, blk.q_norm_w, blk.k_norm_w, pos_y, pos_x,
                    q_fp8, k_fp8, v_fp8, q_s, k_s, v_s,
                    N, H, d, theta, eps, stream);

                launch_vision_attn_fp8_mxfp8_out(
                    q_fp8, k_fp8, v_fp8, q_s, k_s, v_s,
                    act_fp8, act_sf, N, pad_N, H, d, scale, stream);

                gemm_.gemm_mxfp8_nt(
                    act_fp8, act_sf, blk.proj_mxfp8.data, blk.proj_mxfp8.sf,
                    sub_out, pad_N, D, D, stream, blk.proj_b);
            }

            // Fused Residual Add + Norm2 -> direct MXFP8
            launch_postnorm_res_prenorm_mxfp8(
                sub_out, nullptr, x, blk.norm2_w, act_fp8, act_sf, N, pad_N, D, eps, stream);

            // SwiGLU MLP (MXFP8 Gate+Up -> Fused SwiGLU->MXFP8 -> MXFP8 Down)
            {
                GpuArena::Scope s_mlp(arena);
                bf16*     gate_up = arena.alloc<bf16>(static_cast<size_t>(pad_N) * 2 * D_ff);
                fp8_e4m3* sw_fp8  = arena.alloc<fp8_e4m3>(static_cast<size_t>(pad_N) * D_ff);
                uint8_t*  sw_sf   = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_N, D_ff));

                gemm_.gemm_mxfp8_nt(
                    act_fp8, act_sf, blk.gate_up_mxfp8.data, blk.gate_up_mxfp8.sf,
                    gate_up, pad_N, 2 * D_ff, D, stream, blk.gate_up_b);

                launch_fused_swiglu_mxfp8(gate_up, sw_fp8, sw_sf, N, pad_N, D_ff, stream);

                gemm_.gemm_mxfp8_nt(
                    sw_fp8, sw_sf, blk.down_mxfp8.data, blk.down_mxfp8.sf,
                    sub_out, pad_N, D, D_ff, stream, blk.down_b);
            }

            // Fused Residual Add + Next Block Norm1 (MXFP8) or Post-LayerNorm (BF16 for Downsample)
            if (i + 1 < cfg.vis_depth) {
                launch_postnorm_res_prenorm_mxfp8(
                    sub_out, nullptr, x, v.blocks[i + 1].norm1_w, act_fp8, act_sf, N, pad_N, D, eps, stream);
            } else {
                launch_postnorm_res_prenorm(
                    sub_out, nullptr, x, v.post_layernorm_w, norm_bf16, N, D, eps, stream);
            }
        }
    }

    // 3. Downsample (BF16) + PatchMerger (MXFP8 — works even when build_bf16=false!)
    {
        GpuArena::Scope s_mrg(arena);
        const int32_t pad_Nv = static_cast<int32_t>(align_up(static_cast<size_t>(N_vis), 128));

        bf16*     ds_out   = arena.alloc<bf16>(static_cast<size_t>(N_vis) * D_o);
        fp8_e4m3* m_fp8    = arena.alloc<fp8_e4m3>(static_cast<size_t>(pad_Nv) * D_o);
        uint8_t*  m_sf     = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_Nv, D_o));
        bf16*     mp_out   = arena.alloc<bf16>(static_cast<size_t>(pad_Nv) * D_o);
        bf16*     ln_out   = arena.alloc<bf16>(static_cast<size_t>(N_vis) * D_o);
        bf16*     m_gu     = arena.alloc<bf16>(static_cast<size_t>(pad_Nv) * 2 * D_mf);
        fp8_e4m3* m_sw_fp8 = arena.alloc<fp8_e4m3>(static_cast<size_t>(pad_Nv) * D_mf);
        uint8_t*  m_sw_sf  = arena.alloc<uint8_t>(mxfp8_sf_bytes(pad_Nv, D_mf));

        gemm_.gemm_bf16_nt(norm_bf16, v.downsample_w, ds_out, N_vis, D_o, MS * MS * D, stream, v.downsample_b);

        launch_quantize_bf16_to_mxfp8(ds_out, m_fp8, m_sf, N_vis, pad_Nv, D_o, stream);
        gemm_.gemm_mxfp8_nt(
            m_fp8, m_sf, v.merger_proj_mxfp8.data, v.merger_proj_mxfp8.sf,
            mp_out, pad_Nv, D_o, D_o, stream);

        launch_layernorm_gelu_erf(mp_out, v.merger_ln_w, v.merger_ln_b, ln_out, N_vis, D_o, 1e-5f, stream);

        launch_quantize_bf16_to_mxfp8(ln_out, m_fp8, m_sf, N_vis, pad_Nv, D_o, stream);
        gemm_.gemm_mxfp8_nt(
            m_fp8, m_sf, v.merger_gate_up_mxfp8.data, v.merger_gate_up_mxfp8.sf,
            m_gu, pad_Nv, 2 * D_mf, D_o, stream);

        launch_fused_swiglu_mxfp8(m_gu, m_sw_fp8, m_sw_sf, N_vis, pad_Nv, D_mf, stream);

        if (pad_Nv == N_vis) {
            gemm_.gemm_mxfp8_nt(
                m_sw_fp8, m_sw_sf, v.merger_down_mxfp8.data, v.merger_down_mxfp8.sf,
                out_vis_tokens, pad_Nv, D_o, D_mf, stream);
        } else {
            bf16* m_down_pad = arena.alloc<bf16>(static_cast<size_t>(pad_Nv) * D_o);
            gemm_.gemm_mxfp8_nt(
                m_sw_fp8, m_sw_sf, v.merger_down_mxfp8.data, v.merger_down_mxfp8.sf,
                m_down_pad, pad_Nv, D_o, D_mf, stream);
            GLMOCR_CUDA_CHECK(cudaMemcpyAsync(
                out_vis_tokens, m_down_pad,
                static_cast<size_t>(N_vis) * D_o * sizeof(bf16),
                cudaMemcpyDeviceToDevice, stream));
        }
    }
}

} // namespace glmocr
