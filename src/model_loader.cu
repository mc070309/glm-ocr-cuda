#include "glmocr/model_loader.hpp"
#include "glmocr/ops/fp8.hpp"
#include "glmocr/safetensors.hpp"

#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace glmocr {

namespace {

class GpuPool {
public:
    GpuPool(std::vector<void*>& allocs, size_t& total_bytes, cudaStream_t stream)
        : allocs_(allocs), total_bytes_(total_bytes), stream_(stream) {}

    template <typename T>
    T* alloc(size_t count) {
        const size_t bytes = align_up(count * sizeof(T), 256);
        void* ptr = nullptr;
        GLMOCR_CUDA_CHECK(cudaMalloc(&ptr, bytes));
        allocs_.push_back(ptr);
        total_bytes_ += bytes;
        return static_cast<T*>(ptr);
    }

    const bf16* upload_bf16(const std::vector<bf16>& host) {
        bf16* dev = alloc<bf16>(host.size());
        GLMOCR_CUDA_CHECK(cudaMemcpyAsync(
            dev, host.data(), host.size() * sizeof(bf16), cudaMemcpyHostToDevice, stream_));
        return dev;
    }

    // Upload a BF16 weight matrix [rows, cols], optionally keeping BF16 and/or quantizing to MXFP8.
    void upload_linear(
        const std::vector<bf16>& host,
        int32_t rows,
        int32_t cols,
        bool keep_bf16,
        bool make_mxfp8,
        const bf16*& out_bf16,
        MxFp8Weight& out_mxfp8) {

        if (static_cast<int64_t>(host.size()) != static_cast<int64_t>(rows) * cols) {
            throw std::runtime_error("upload_linear: unexpected element count");
        }

        const bf16* dev_bf16 = nullptr;
        bf16* tmp_bf16 = nullptr;
        if (keep_bf16) {
            dev_bf16 = upload_bf16(host);
            out_bf16 = dev_bf16;
        } else if (make_mxfp8) {
            const size_t bytes = host.size() * sizeof(bf16);
            GLMOCR_CUDA_CHECK(cudaMalloc(&tmp_bf16, bytes));
            GLMOCR_CUDA_CHECK(cudaMemcpyAsync(tmp_bf16, host.data(), bytes, cudaMemcpyHostToDevice, stream_));
            dev_bf16 = tmp_bf16;
            out_bf16 = nullptr;
        }

        if (make_mxfp8) {
            fp8_e4m3* w_fp8 = alloc<fp8_e4m3>(static_cast<size_t>(rows) * cols);
            uint8_t*  w_sf  = alloc<uint8_t>(mxfp8_sf_bytes(rows, cols));
            quantize_weight_bf16_to_mxfp8(dev_bf16, w_fp8, w_sf, rows, cols, stream_);
            out_mxfp8.data = w_fp8;
            out_mxfp8.sf   = w_sf;
        }

        if (tmp_bf16 != nullptr) {
            GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream_));
            cudaFree(tmp_bf16);
        }
    }

private:
    std::vector<void*>& allocs_;
    size_t&             total_bytes_;
    cudaStream_t        stream_;
};

std::vector<bf16> concat_vectors(const std::vector<bf16>& a, const std::vector<bf16>& b) {
    std::vector<bf16> out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

std::vector<bf16> concat_vectors3(
    const std::vector<bf16>& a, const std::vector<bf16>& b, const std::vector<bf16>& c) {
    std::vector<bf16> out;
    out.reserve(a.size() + b.size() + c.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    out.insert(out.end(), c.begin(), c.end());
    return out;
}

// Offline fold Conv3d [out_c, in_c=3, t=2, kh=14, kw=14] -> HWC [out_c, kh=14, kw=14, in_c=3]
// Because still images repeat the identical frame across t=0 and t=1:
//   w_folded[oc, ky, kx, c] = w[oc, c, 0, ky, kx] + w[oc, c, 1, ky, kx]
std::vector<bf16> fold_patch_embed_conv3d(
    const std::vector<bf16>& w, int32_t out_c, int32_t in_c, int32_t tp, int32_t p) {
    const int64_t expected = static_cast<int64_t>(out_c) * in_c * tp * p * p;
    if (static_cast<int64_t>(w.size()) != expected) {
        throw std::runtime_error("patch_embed.proj.weight size mismatch");
    }
    const int32_t k_dim = p * p * in_c;
    std::vector<bf16> folded(static_cast<size_t>(out_c) * k_dim);
    for (int32_t oc = 0; oc < out_c; ++oc) {
        for (int32_t ky = 0; ky < p; ++ky) {
            for (int32_t kx = 0; kx < p; ++kx) {
                for (int32_t c = 0; c < in_c; ++c) {
                    float acc = 0.0f;
                    for (int32_t t = 0; t < tp; ++t) {
                        const int64_t src_idx =
                            ((((static_cast<int64_t>(oc) * in_c + c) * tp + t) * p + ky) * p + kx);
                        acc += __bfloat162float(w[src_idx]);
                    }
                    const int64_t dst_idx = static_cast<int64_t>(oc) * k_dim + (ky * p + kx) * in_c + c;
                    folded[dst_idx] = __float2bfloat16_rn(acc);
                }
            }
        }
    }
    return folded;
}

// Offline transpose downsample Conv2d [out_c=1536, in_c=1024, my=2, mx=2] -> [out_c=1536, my=2, mx=2, in_c=1024]
// Matches 2x2 merge-block token order [N_vis, 2, 2, 1024] for zero-copy single-GEMM downsample!
std::vector<bf16> transpose_downsample_conv2d(
    const std::vector<bf16>& w, int32_t out_c, int32_t in_c, int32_t ms) {
    const int64_t expected = static_cast<int64_t>(out_c) * in_c * ms * ms;
    if (static_cast<int64_t>(w.size()) != expected) {
        throw std::runtime_error("downsample.weight size mismatch");
    }
    const int32_t k_dim = ms * ms * in_c;
    std::vector<bf16> out(static_cast<size_t>(out_c) * k_dim);
    for (int32_t oc = 0; oc < out_c; ++oc) {
        for (int32_t my = 0; my < ms; ++my) {
            for (int32_t mx = 0; mx < ms; ++mx) {
                const int32_t blk_off = (my * ms + mx) * in_c;
                for (int32_t ic = 0; ic < in_c; ++ic) {
                    const int64_t src_idx =
                        (((static_cast<int64_t>(oc) * in_c + ic) * ms + my) * ms + mx);
                    const int64_t dst_idx = static_cast<int64_t>(oc) * k_dim + blk_off + ic;
                    out[dst_idx] = w[src_idx];
                }
            }
        }
    }
    return out;
}

void load_decoder_layer(
    const SafetensorsFile& st,
    const std::string& prefix,
    const GlmOcrConfig& cfg,
    const LoadOptions& opts,
    GpuPool& pool,
    DecoderLayerWeights& dst) {

    const int32_t D    = cfg.text_hidden;        // 1536
    const int32_t D_ff = cfg.text_intermediate;  // 4608
    const int32_t Qdim = cfg.text_num_heads * cfg.text_head_dim;       // 2048
    const int32_t Kdim = cfg.text_num_kv_heads * cfg.text_head_dim;    // 1024

    dst.input_ln_w          = pool.upload_bf16(st.read_bf16(prefix + "input_layernorm.weight"));
    dst.post_self_attn_ln_w = pool.upload_bf16(st.read_bf16(prefix + "post_self_attn_layernorm.weight"));
    dst.post_attn_ln_w      = pool.upload_bf16(st.read_bf16(prefix + "post_attention_layernorm.weight"));
    dst.post_mlp_ln_w       = pool.upload_bf16(st.read_bf16(prefix + "post_mlp_layernorm.weight"));

    auto q_w = st.read_bf16(prefix + "self_attn.q_proj.weight");
    auto k_w = st.read_bf16(prefix + "self_attn.k_proj.weight");
    auto v_w = st.read_bf16(prefix + "self_attn.v_proj.weight");
    auto qkv_w = concat_vectors3(q_w, k_w, v_w);
    pool.upload_linear(qkv_w, Qdim + 2 * Kdim, D, opts.build_bf16, opts.build_mxfp8, dst.qkv_w, dst.qkv_mxfp8);

    auto o_w = st.read_bf16(prefix + "self_attn.o_proj.weight");
    pool.upload_linear(o_w, D, Qdim, opts.build_bf16, opts.build_mxfp8, dst.o_w, dst.o_mxfp8);

    auto gate_up_w = st.read_bf16(prefix + "mlp.gate_up_proj.weight");
    pool.upload_linear(gate_up_w, 2 * D_ff, D, opts.build_bf16, opts.build_mxfp8, dst.gate_up_w, dst.gate_up_mxfp8);

    auto down_w = st.read_bf16(prefix + "mlp.down_proj.weight");
    pool.upload_linear(down_w, D, D_ff, opts.build_bf16, opts.build_mxfp8, dst.down_w, dst.down_mxfp8);
}

} // namespace

LoadedGlmOcrModel::~LoadedGlmOcrModel() {
    release();
}

LoadedGlmOcrModel::LoadedGlmOcrModel(LoadedGlmOcrModel&& other) noexcept
    : weights_(std::move(other.weights_)),
      gpu_allocs_(std::move(other.gpu_allocs_)),
      vram_bytes_(other.vram_bytes_) {
    other.vram_bytes_ = 0;
}

LoadedGlmOcrModel& LoadedGlmOcrModel::operator=(LoadedGlmOcrModel&& other) noexcept {
    if (this != &other) {
        release();
        weights_          = std::move(other.weights_);
        gpu_allocs_       = std::move(other.gpu_allocs_);
        vram_bytes_       = other.vram_bytes_;
        other.vram_bytes_ = 0;
    }
    return *this;
}

void LoadedGlmOcrModel::release() noexcept {
    for (void* p : gpu_allocs_) {
        if (p != nullptr) cudaFree(p);
    }
    gpu_allocs_.clear();
    vram_bytes_ = 0;
}

LoadedGlmOcrModel LoadedGlmOcrModel::load_safetensors(
    const std::string& path,
    const LoadOptions& opts) {

    if (!opts.build_bf16 && !opts.build_mxfp8) {
        throw std::invalid_argument("LoadOptions: at least one of build_bf16 / build_mxfp8 must be true");
    }

    SafetensorsFile st(path);
    LoadedGlmOcrModel model;
    auto& w   = model.weights_;
    auto& cfg = w.cfg;
    w.has_bf16  = opts.build_bf16;
    w.has_mxfp8 = opts.build_mxfp8;

    cudaStream_t stream = nullptr;
    GLMOCR_CUDA_CHECK(cudaStreamCreate(&stream));
    GpuPool pool(model.gpu_allocs_, model.vram_bytes_, stream);

    try {
        // ---------------------------------------------------------------------
        // 1. Vision Encoder (24L CogViT + Downsample + PatchMerger)
        // ---------------------------------------------------------------------
        if (opts.load_vision) {
            auto& v = w.vision;
            const int32_t D_v  = cfg.vis_hidden;       // 1024
            const int32_t D_ff = cfg.vis_intermediate; // 4096
            const int32_t D_o  = cfg.vis_out_hidden;   // 1536
            const int32_t D_mf = cfg.vis_merger_inter; // 4608

            // PatchEmbed (kept BF16)
            auto pe_w = fold_patch_embed_conv3d(
                st.read_bf16("model.visual.patch_embed.proj.weight"),
                D_v, 3, cfg.vis_temporal_patch, cfg.vis_patch_size);
            v.patch_embed_w = pool.upload_bf16(pe_w);
            v.patch_embed_b = pool.upload_bf16(st.read_bf16("model.visual.patch_embed.proj.bias"));

            // 24 CogViT Blocks
            v.blocks.resize(cfg.vis_depth);
            for (int32_t i = 0; i < cfg.vis_depth; ++i) {
                const std::string pfx = "model.visual.blocks." + std::to_string(i) + ".";
                auto& b = v.blocks[i];

                b.norm1_w  = pool.upload_bf16(st.read_bf16(pfx + "norm1.weight"));
                b.q_norm_w = pool.upload_bf16(st.read_bf16(pfx + "attn.q_norm.weight"));
                b.k_norm_w = pool.upload_bf16(st.read_bf16(pfx + "attn.k_norm.weight"));
                b.qkv_b    = pool.upload_bf16(st.read_bf16(pfx + "attn.qkv.bias"));
                b.proj_b   = pool.upload_bf16(st.read_bf16(pfx + "attn.proj.bias"));
                b.norm2_w  = pool.upload_bf16(st.read_bf16(pfx + "norm2.weight"));
                b.down_b   = pool.upload_bf16(st.read_bf16(pfx + "mlp.down_proj.bias"));

                auto gate_b = st.read_bf16(pfx + "mlp.gate_proj.bias");
                auto up_b   = st.read_bf16(pfx + "mlp.up_proj.bias");
                b.gate_up_b = pool.upload_bf16(concat_vectors(gate_b, up_b));

                pool.upload_linear(st.read_bf16(pfx + "attn.qkv.weight"),
                                   3 * D_v, D_v, opts.build_bf16, opts.build_mxfp8, b.qkv_w, b.qkv_mxfp8);
                pool.upload_linear(st.read_bf16(pfx + "attn.proj.weight"),
                                   D_v, D_v, opts.build_bf16, opts.build_mxfp8, b.proj_w, b.proj_mxfp8);

                auto gate_w = st.read_bf16(pfx + "mlp.gate_proj.weight");
                auto up_w   = st.read_bf16(pfx + "mlp.up_proj.weight");
                pool.upload_linear(concat_vectors(gate_w, up_w),
                                   2 * D_ff, D_v, opts.build_bf16, opts.build_mxfp8, b.gate_up_w, b.gate_up_mxfp8);

                pool.upload_linear(st.read_bf16(pfx + "mlp.down_proj.weight"),
                                   D_v, D_ff, opts.build_bf16, opts.build_mxfp8, b.down_w, b.down_mxfp8);
            }

            // Post-RMSNorm + Downsample (kept BF16) + PatchMerger
            v.post_layernorm_w = pool.upload_bf16(st.read_bf16("model.visual.post_layernorm.weight"));

            auto ds_w = transpose_downsample_conv2d(
                st.read_bf16("model.visual.downsample.weight"), D_o, D_v, cfg.vis_merge_size);
            v.downsample_w = pool.upload_bf16(ds_w);
            v.downsample_b = pool.upload_bf16(st.read_bf16("model.visual.downsample.bias"));

            v.merger_ln_w = pool.upload_bf16(st.read_bf16("model.visual.merger.post_projection_norm.weight"));
            v.merger_ln_b = pool.upload_bf16(st.read_bf16("model.visual.merger.post_projection_norm.bias"));

            pool.upload_linear(st.read_bf16("model.visual.merger.proj.weight"),
                               D_o, D_o, opts.build_bf16, opts.build_mxfp8,
                               v.merger_proj_w, v.merger_proj_mxfp8);

            auto mg_w = st.read_bf16("model.visual.merger.gate_proj.weight");
            auto mu_w = st.read_bf16("model.visual.merger.up_proj.weight");
            pool.upload_linear(concat_vectors(mg_w, mu_w),
                               2 * D_mf, D_o, opts.build_bf16, opts.build_mxfp8,
                               v.merger_gate_up_w, v.merger_gate_up_mxfp8);

            pool.upload_linear(st.read_bf16("model.visual.merger.down_proj.weight"),
                               D_o, D_mf, opts.build_bf16, opts.build_mxfp8,
                               v.merger_down_w, v.merger_down_mxfp8);

            w.has_vision = true;
        }

        // ---------------------------------------------------------------------
        // 2. Main Text Decoder (16L GLM)
        // ---------------------------------------------------------------------
        if (opts.load_decoder) {
            w.embed_tokens = pool.upload_bf16(st.read_bf16("model.language_model.embed_tokens.weight"));
            w.final_norm_w = pool.upload_bf16(st.read_bf16("model.language_model.norm.weight"));
            auto lm_w = st.read_bf16("lm_head.weight");
            pool.upload_linear(lm_w, cfg.vocab_size, cfg.text_hidden,
                               opts.build_bf16, opts.build_mxfp8, w.lm_head_w, w.lm_head_mxfp8);

            w.decoder_layers.resize(cfg.text_layers);
            for (int32_t i = 0; i < cfg.text_layers; ++i) {
                const std::string pfx = "model.language_model.layers." + std::to_string(i) + ".";
                load_decoder_layer(st, pfx, cfg, opts, pool, w.decoder_layers[i]);
            }
            w.has_decoder = true;
        }

        // ---------------------------------------------------------------------
        // 3. Native Layer-16 MTP (NextN) — shares embed_tokens & lm_head!
        // ---------------------------------------------------------------------
        if (opts.load_mtp && st.has_tensor("model.language_model.layers.16.eh_proj.weight")) {
            const std::string pfx = "model.language_model.layers.16.";
            auto& m = w.mtp;
            m.enorm_w        = pool.upload_bf16(st.read_bf16(pfx + "enorm.weight"));
            m.hnorm_w        = pool.upload_bf16(st.read_bf16(pfx + "hnorm.weight"));
            m.shared_head_ln = pool.upload_bf16(st.read_bf16(pfx + "shared_head.norm.weight"));

            auto eh_w = st.read_bf16(pfx + "eh_proj.weight");
            pool.upload_linear(eh_w, cfg.text_hidden, 2 * cfg.text_hidden,
                               opts.build_bf16, opts.build_mxfp8, m.eh_proj_w, m.eh_proj_mxfp8);

            load_decoder_layer(st, pfx, cfg, opts, pool, m.layer);
            m.loaded  = true;
            w.has_mtp = true;
        }

        GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream));
    } catch (...) {
        cudaStreamDestroy(stream);
        throw;
    }

    cudaStreamDestroy(stream);
    return model;
}

} // namespace glmocr
