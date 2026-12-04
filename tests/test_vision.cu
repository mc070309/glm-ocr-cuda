#include "glmocr/arena.hpp"
#include "glmocr/common.hpp"
#include "glmocr/model_loader.hpp"
#include "glmocr/ops/gemm.hpp"
#include "glmocr/vision.hpp"

#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

using namespace glmocr;

namespace {

struct ParityStats {
    double cos_sim     = 0.0;
    double rmse        = 0.0;
    double max_abs     = 0.0;
    double rel_l2      = 0.0;
};

ParityStats compute_parity(const std::vector<bf16>& a, const std::vector<bf16>& b) {
    ParityStats s{};
    double dot = 0.0, na = 0.0, nb = 0.0, sq_err = 0.0;
    for (size_t i = 0; i < a.size(); ++i) {
        const double va = static_cast<double>(__bfloat162float(a[i]));
        const double vb = static_cast<double>(__bfloat162float(b[i]));
        dot += va * vb;
        na  += va * va;
        nb  += vb * vb;
        const double d = std::abs(va - vb);
        sq_err += d * d;
        if (d > s.max_abs) s.max_abs = d;
    }
    s.cos_sim = (na > 0.0 && nb > 0.0) ? (dot / (std::sqrt(na) * std::sqrt(nb))) : 0.0;
    s.rmse    = std::sqrt(sq_err / static_cast<double>(a.size()));
    s.rel_l2  = (na > 0.0) ? std::sqrt(sq_err / na) : 0.0;
    return s;
}

void dump_f32(const std::string& path, const std::vector<bf16>& v) {
    std::vector<float> f(v.size());
    for (size_t i = 0; i < v.size(); ++i) f[i] = __bfloat162float(v[i]);
    std::ofstream ofs(path, std::ios::binary);
    if (!ofs) throw std::runtime_error("Cannot write file: " + path);
    ofs.write(reinterpret_cast<const char*>(f.data()), static_cast<std::streamsize>(f.size() * sizeof(float)));
}

std::vector<uint8_t> make_synthetic_doc_rgb(int32_t H, int32_t W) {
    std::vector<uint8_t> rgb(static_cast<size_t>(H) * W * 3, 245);
    // Deterministic crisp document-like pattern (text lines + table grid)
    for (int32_t y = 0; y < H; ++y) {
        const bool is_h_rule = (y % 64 == 0);
        const bool is_text_band = ((y % 32) >= 8 && (y % 32) < 20);
        for (int32_t x = 0; x < W; ++x) {
            const bool is_v_rule = (x % 128 == 0);
            uint8_t c = 248;
            if (is_h_rule || is_v_rule) {
                c = 40;
            } else if (is_text_band && (((x * 13 + y * 7) % 19) < 7)) {
                c = static_cast<uint8_t>(20 + ((x ^ y) & 31));
            }
            const size_t off = (static_cast<size_t>(y) * W + x) * 3;
            rgb[off + 0] = c;
            rgb[off + 1] = c;
            rgb[off + 2] = static_cast<uint8_t>(c > 10 ? c - 5 : c);
        }
    }
    return rgb;
}

double vision_flops(int32_t H, int32_t W) {
    const double N     = static_cast<double>((H / 14) * (W / 14));
    const double N_vis = N / 4.0;
    // PatchEmbed: 2 * N * 1024 * 588
    double f = 2.0 * N * 1024.0 * 588.0;
    // 24 blocks:
    //   QKV (1024->3072) + Proj (1024->1024) + GateUp (1024->8192) + Down (4096->1024)
    //   = 2 * N * (3*1024*1024 + 1024*1024 + 8192*1024 + 4096*1024) = 2 * N * 16*1024*1024
    //   Attn (QK^T + PV): 2 * (2 * 16 * N * N * 64) = 4 * N * N * 1024
    f += 24.0 * (2.0 * N * 16.0 * 1024.0 * 1024.0 + 4.0 * N * N * 1024.0);
    // Downsample (4096->1536) + Merger (1536->1536, 1536->9216, 4608->1536)
    f += 2.0 * N_vis * (4096.0 * 1536.0 + 1536.0 * 1536.0 + 9216.0 * 1536.0 + 4608.0 * 1536.0);
    return f;
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::string model_path = R"(D:\00000HPY\models\GLM-OCR\model.safetensors)";
        std::string rgb_path;
        std::string dump_bf16_path;
        std::string dump_mxfp8_path;
        int32_t H = 448, W = 448;
        bool do_bench = false;
        int32_t warmup = 3, iters = 15;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--model" && i + 1 < argc) model_path = argv[++i];
            else if (a == "--rgb" && i + 1 < argc) rgb_path = argv[++i];
            else if (a == "--h" && i + 1 < argc) H = std::atoi(argv[++i]);
            else if (a == "--w" && i + 1 < argc) W = std::atoi(argv[++i]);
            else if (a == "--dump-bf16" && i + 1 < argc) dump_bf16_path = argv[++i];
            else if (a == "--dump-mxfp8" && i + 1 < argc) dump_mxfp8_path = argv[++i];
            else if (a == "--bench") do_bench = true;
            else if (a == "--iters" && i + 1 < argc) iters = std::atoi(argv[++i]);
        }

        cudaDeviceProp prop{};
        GLMOCR_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("GPU: %s (sm_%d%d, %d SMs, %.2f GB VRAM)\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

        auto t0 = std::chrono::steady_clock::now();
        LoadOptions opts{};
        opts.load_vision  = true;
        opts.load_decoder = false;
        opts.load_mtp     = false;
        opts.build_bf16   = true;
        opts.build_mxfp8  = true;
        auto model = LoadedGlmOcrModel::load_safetensors(model_path, opts);
        auto t1 = std::chrono::steady_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("Loaded Vision Encoder (BF16 + MXFP8): %.1f ms, Weight VRAM: %.1f MB\n",
                    load_ms, static_cast<double>(model.vram_bytes()) / (1024.0 * 1024.0));

        GemmEngine    gemm;
        VisionEncoder vision(model.weights(), gemm);
        cudaStream_t  stream = nullptr;
        GLMOCR_CUDA_CHECK(cudaStreamCreate(&stream));

        auto run_case = [&](int32_t h, int32_t w, const std::vector<uint8_t>& rgb, bool dump) {
            const int32_t N     = (h / 14) * (w / 14);
            const int32_t N_vis = N / 4;
            const size_t  out_elems = static_cast<size_t>(N_vis) * 1536;

            uint8_t* dev_rgb  = nullptr;
            bf16*    dev_out0 = nullptr;
            bf16*    dev_out1 = nullptr;
            GLMOCR_CUDA_CHECK(cudaMalloc(&dev_rgb, rgb.size()));
            GLMOCR_CUDA_CHECK(cudaMalloc(&dev_out0, out_elems * sizeof(bf16)));
            GLMOCR_CUDA_CHECK(cudaMalloc(&dev_out1, out_elems * sizeof(bf16)));
            GLMOCR_CUDA_CHECK(cudaMemcpyAsync(dev_rgb, rgb.data(), rgb.size(), cudaMemcpyHostToDevice, stream));

            const size_t arena_bytes = VisionEncoder::required_arena_bytes(h, w, true);
            GpuArena arena(arena_bytes);

            // Correctness run (both BF16 & MXFP8)
            vision.forward(dev_rgb, h, w, dev_out0, arena, stream, false);
            vision.forward(dev_rgb, h, w, dev_out1, arena, stream, true);
            GLMOCR_CUDA_CHECK(cudaStreamSynchronize(stream));

            std::vector<bf16> host_bf16(out_elems), host_mx(out_elems);
            GLMOCR_CUDA_CHECK(cudaMemcpy(host_bf16.data(), dev_out0, out_elems * sizeof(bf16), cudaMemcpyDeviceToHost));
            GLMOCR_CUDA_CHECK(cudaMemcpy(host_mx.data(),   dev_out1, out_elems * sizeof(bf16), cudaMemcpyDeviceToHost));

            auto st = compute_parity(host_bf16, host_mx);

            if (dump) {
                if (!dump_bf16_path.empty()) dump_f32(dump_bf16_path, host_bf16);
                if (!dump_mxfp8_path.empty()) dump_f32(dump_mxfp8_path, host_mx);
            }

            // Timing
            cudaEvent_t ev0{}, ev1{};
            GLMOCR_CUDA_CHECK(cudaEventCreate(&ev0));
            GLMOCR_CUDA_CHECK(cudaEventCreate(&ev1));

            auto time_mode = [&](bool mxfp8) {
                for (int i = 0; i < warmup; ++i) vision.forward(dev_rgb, h, w, dev_out0, arena, stream, mxfp8);
                GLMOCR_CUDA_CHECK(cudaEventRecord(ev0, stream));
                for (int i = 0; i < iters; ++i) vision.forward(dev_rgb, h, w, dev_out0, arena, stream, mxfp8);
                GLMOCR_CUDA_CHECK(cudaEventRecord(ev1, stream));
                GLMOCR_CUDA_CHECK(cudaEventSynchronize(ev1));
                float ms = 0.0f;
                GLMOCR_CUDA_CHECK(cudaEventElapsedTime(&ms, ev0, ev1));
                return static_cast<double>(ms) / static_cast<double>(iters);
            };

            const double ms_bf16 = time_mode(false);
            const double ms_mx   = time_mode(true);
            const double flops   = vision_flops(h, w);
            const double tf_bf16 = flops / (ms_bf16 * 1e9);
            const double tf_mx   = flops / (ms_mx   * 1e9);

            std::printf("  %4dx%-4d (N=%4d -> N_vis=%4d) | BF16: %7.2f ms (%5.1f TF/s) | MXFP8: %7.2f ms (%5.1f TF/s) | Speedup: %.2fx | CosSim: %.6f | RelL2: %.4f | Arena: %.1f MB\n",
                        h, w, N, N_vis, ms_bf16, tf_bf16, ms_mx, tf_mx, ms_bf16 / ms_mx,
                        st.cos_sim, st.rel_l2, static_cast<double>(arena.peak_bytes()) / (1024.0 * 1024.0));

            cudaEventDestroy(ev0);
            cudaEventDestroy(ev1);
            cudaFree(dev_rgb);
            cudaFree(dev_out0);
            cudaFree(dev_out1);
        };

        if (do_bench) {
            std::printf("\n=== GLM-OCR 24L Vision Encoder Benchmark (BF16 vs Blackwell Zero-Quant MXFP8) ===\n");
            const std::pair<int32_t, int32_t> shapes[] = {
                {448, 448},
                {672, 672},
                {896, 896},
                {1120, 896},
                {1344, 1008},
            };
            for (auto [h, w] : shapes) {
                auto rgb = make_synthetic_doc_rgb(h, w);
                run_case(h, w, rgb, false);
            }
        } else {
            std::vector<uint8_t> rgb;
            if (!rgb_path.empty()) {
                std::ifstream ifs(rgb_path, std::ios::binary);
                if (!ifs) throw std::runtime_error("Cannot open RGB file: " + rgb_path);
                rgb.resize(static_cast<size_t>(H) * W * 3);
                ifs.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
            } else {
                rgb = make_synthetic_doc_rgb(H, W);
            }
            std::printf("\n=== GLM-OCR 24L Vision Encoder Single Image Test ===\n");
            run_case(H, W, rgb, true);
        }

        cudaStreamDestroy(stream);
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
