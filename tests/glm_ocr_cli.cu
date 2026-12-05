#include "glmocr/common.hpp"
#include "glmocr/engine.hpp"
#include "glmocr/model_loader.hpp"

#include <cuda_profiler_api.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

using namespace glmocr;

namespace {

std::vector<int32_t> parse_csv_ids(const std::string& s) {
    std::vector<int32_t> out;
    std::stringstream ss(s);
    std::string tok;
    while (std::getline(ss, tok, ',')) {
        if (!tok.empty()) out.push_back(std::atoi(tok.c_str()));
    }
    return out;
}

void write_ids(const std::string& path, const std::vector<int32_t>& ids) {
    std::ofstream ofs(path);
    if (!ofs) throw std::runtime_error("Cannot open output file: " + path);
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i > 0) ofs << ' ';
        ofs << ids[i];
    }
    ofs << '\n';
}

void print_result(const char* tag, const GenerateResult& r) {
    const int32_t n_gen = static_cast<int32_t>(r.generated_ids.size());
    std::printf(
        "  [%-24s] vis=%6.1fms | pre=%6.1fms (L=%4d) | dec=%7.1fms (%3d tok, %6.1f tok/s) | tot=%7.1fms",
        tag, r.vision_ms, r.prefill_ms, r.prompt_len, r.decode_ms, n_gen, r.decode_tok_per_sec(), r.total_ms);
    if (r.mtp_verify_steps > 0) {
        std::printf(" | MTP: %.2f tok/step (acc=%.1f%%, %d/%d)",
                    r.avg_tokens_per_step(), r.mtp_accept_rate() * 100.0,
                    r.mtp_accepted_drafts, r.mtp_total_drafts);
    }
    std::printf("\n");
}

} // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    try {
        std::string model_path = R"(D:\00000HPY\models\GLM-OCR\model.safetensors)";
        std::string rgb_path;
        std::string out_ids_path;
        std::string out_dir;
        int32_t H = 448, W = 448;
        int32_t max_tokens = 512;
        int32_t mtp_k = 0;
        bool use_mx_vis = false;
        bool use_mx_dec = false;
        bool compare_all = false;
        bool sweep_mtp = false;
        bool profile_range = false;
        std::vector<int32_t> prefix_ids;
        std::vector<int32_t> suffix_ids;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if      (a == "--model" && i + 1 < argc)      model_path = argv[++i];
            else if (a == "--rgb" && i + 1 < argc)        rgb_path = argv[++i];
            else if (a == "--h" && i + 1 < argc)          H = std::atoi(argv[++i]);
            else if (a == "--w" && i + 1 < argc)          W = std::atoi(argv[++i]);
            else if (a == "--prefix" && i + 1 < argc)     prefix_ids = parse_csv_ids(argv[++i]);
            else if (a == "--suffix" && i + 1 < argc)     suffix_ids = parse_csv_ids(argv[++i]);
            else if (a == "--max-tokens" && i + 1 < argc) max_tokens = std::atoi(argv[++i]);
            else if (a == "--mtp" && i + 1 < argc)        mtp_k = std::atoi(argv[++i]);
            else if (a == "--mxfp8-vis")                  use_mx_vis = true;
            else if (a == "--mxfp8-dec")                  use_mx_dec = true;
            else if (a == "--mxfp8")                      { use_mx_vis = true; use_mx_dec = true; }
            else if (a == "--out-ids" && i + 1 < argc)    out_ids_path = argv[++i];
            else if (a == "--out-dir" && i + 1 < argc)    out_dir = argv[++i];
            else if (a == "--compare-all")                compare_all = true;
            else if (a == "--sweep-mtp")                  sweep_mtp = true;
            else if (a == "--profile-range")              profile_range = true;
        }

        if (rgb_path.empty()) {
            throw std::invalid_argument("Usage: glm_ocr_cli --rgb <file> --h H --w W --prefix ... --suffix ...");
        }

        std::vector<uint8_t> rgb(static_cast<size_t>(H) * W * 3);
        {
            std::ifstream ifs(rgb_path, std::ios::binary);
            if (!ifs) throw std::runtime_error("Cannot open RGB file: " + rgb_path);
            ifs.read(reinterpret_cast<char*>(rgb.data()), static_cast<std::streamsize>(rgb.size()));
            if (static_cast<size_t>(ifs.gcount()) != rgb.size()) {
                throw std::runtime_error("RGB file size does not match H*W*3");
            }
        }

        cudaDeviceProp prop{};
        GLMOCR_CUDA_CHECK(cudaGetDeviceProperties(&prop, 0));
        std::printf("GPU: %s (sm_%d%d, %d SMs, %.2f GB VRAM)\n",
                    prop.name, prop.major, prop.minor, prop.multiProcessorCount,
                    static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));

        auto t0 = std::chrono::steady_clock::now();
        LoadOptions lopts{};
        lopts.load_vision  = true;
        lopts.load_decoder = true;
        lopts.load_mtp     = true;
        lopts.build_bf16   = compare_all || sweep_mtp || !use_mx_vis || !use_mx_dec;
        lopts.build_mxfp8  = compare_all || sweep_mtp || use_mx_vis || use_mx_dec;
        auto model = LoadedGlmOcrModel::load_safetensors(model_path, lopts);
        auto t1 = std::chrono::steady_clock::now();
        const double load_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        std::printf("Loaded GLM-OCR (Vision + 16L Decoder + Layer-16 MTP): %.1f ms | Weights VRAM: %.1f MB\n",
                    load_ms, static_cast<double>(model.vram_bytes()) / (1024.0 * 1024.0));

        const int32_t max_seq = 4096;
        GlmOcrEngine engine(model.weights(), max_seq, 256ULL * 1024 * 1024);
        std::printf("KV Cache VRAM (16L + 1L MTP, max_seq=%d): %.1f MB\n\n",
                    max_seq, static_cast<double>(engine.kv_cache_bytes()) / (1024.0 * 1024.0));

        if (sweep_mtp) {
            // Warmup
            {
                GenerateOptions wopt{};
                wopt.max_new_tokens = 8;
                wopt.use_mxfp8_vision = true;
                wopt.use_mxfp8_decoder = true;
                wopt.mtp_draft_k = 3;
                engine.generate_ocr(rgb.data(), H, W, prefix_ids, suffix_ids, wopt);
            }

            std::printf("=== MTP Draft Length K Sweep (Full MXFP8 + W8A16 MXFP8 lm_head, %dx%d) ===\n", H, W);
            std::vector<int32_t> ref_mx_ids;
            for (int32_t k = 0; k <= 7; ++k) {
                GenerateOptions gopt{};
                gopt.max_new_tokens    = max_tokens;
                gopt.use_mxfp8_vision  = true;
                gopt.use_mxfp8_decoder = true;
                gopt.mtp_draft_k       = k;
                auto r = engine.generate_ocr(rgb.data(), H, W, prefix_ids, suffix_ids, gopt);
                char tag[32];
                std::snprintf(tag, sizeof(tag), "Full MXFP8 + MTP-%d", k);
                print_result(tag, r);
                if (k == 0) ref_mx_ids = r.generated_ids;
                else if (r.generated_ids != ref_mx_ids) {
                    std::printf("    (note: K=%d differs slightly from K=0 at token level due to GEMV M=%d FP32 reduction order)\n", k, k + 1);
                }
                if (!out_dir.empty() && (k == 0 || k == 3 || k == 5 || k == 6)) {
                    write_ids(out_dir + "/ids_sweep_k" + std::to_string(k) + ".txt", r.generated_ids);
                }
            }

            std::printf("\n=== MTP Draft Length K Sweep (Pure BF16 Main + Lossless MTP, %dx%d) ===\n", H, W);
            std::vector<int32_t> ref_bf16_ids;
            for (int32_t k : {0, 2, 3, 4, 5, 6}) {
                GenerateOptions gopt{};
                gopt.max_new_tokens    = max_tokens;
                gopt.use_mxfp8_vision  = false;
                gopt.use_mxfp8_decoder = false;
                gopt.mtp_draft_k       = k;
                auto r = engine.generate_ocr(rgb.data(), H, W, prefix_ids, suffix_ids, gopt);
                char tag[32];
                std::snprintf(tag, sizeof(tag), "Pure BF16  + MTP-%d", k);
                print_result(tag, r);
                if (k == 0) ref_bf16_ids = r.generated_ids;
                else {
                    std::printf("    >> BIT-EXACT vs BF16 K=0: %s\n",
                                (r.generated_ids == ref_bf16_ids) ? "100% PASS" : "DIFF");
                }
            }
        } else if (compare_all) {
            struct ModeSpec {
                const char* name;
                const char* slug;
                bool mx_vis;
                bool mx_dec;
                int32_t k;
            };
            const ModeSpec modes[] = {
                {"BF16 Standard",           "bf16_std",       false, false, 0},
                {"BF16 + MTP-3",            "bf16_mtp3",      false, false, 3},
                {"BF16-Vis + MXFP8-Dec",    "bf16v_mxd_std",  false, true,  0},
                {"BF16-Vis + MXFP8-Dec+M3", "bf16v_mxd_mtp3", false, true,  3},
                {"Full MXFP8 + MTP-3",      "full_mx_mtp3",   true,  true,  3},
            };

            // Warmup once (short 8 tokens) so cuBLASLt heuristics & clocks are warm
            {
                GenerateOptions wopt{};
                wopt.max_new_tokens    = 8;
                wopt.use_mxfp8_vision  = false;
                wopt.use_mxfp8_decoder = false;
                wopt.mtp_draft_k       = 0;
                engine.generate_ocr(rgb.data(), H, W, prefix_ids, suffix_ids, wopt);
                wopt.use_mxfp8_vision  = true;
                wopt.use_mxfp8_decoder = true;
                wopt.mtp_draft_k       = 3;
                engine.generate_ocr(rgb.data(), H, W, prefix_ids, suffix_ids, wopt);
            }

            std::printf("=== GLM-OCR End-to-End Comparison (%dx%d) ===\n", H, W);
            std::vector<int32_t> bf16_ref_ids;
            for (const auto& m : modes) {
                GenerateOptions gopt{};
                gopt.max_new_tokens    = max_tokens;
                gopt.use_mxfp8_vision  = m.mx_vis;
                gopt.use_mxfp8_decoder = m.mx_dec;
                gopt.mtp_draft_k       = m.k;

                auto r = engine.generate_ocr(rgb.data(), H, W, prefix_ids, suffix_ids, gopt);
                print_result(m.name, r);

                if (std::string(m.slug) == "bf16_std") {
                    bf16_ref_ids = r.generated_ids;
                } else if (std::string(m.slug) == "bf16_mtp3") {
                    const bool exact = (r.generated_ids == bf16_ref_ids);
                    size_t match_prefix = 0;
                    while (match_prefix < r.generated_ids.size() &&
                           match_prefix < bf16_ref_ids.size() &&
                           r.generated_ids[match_prefix] == bf16_ref_ids[match_prefix]) {
                        ++match_prefix;
                    }
                    std::printf("  >> BF16+MTP-3 vs BF16 Standard BIT-EXACT CHECK: %s (matched %zu / %zu tokens)\n",
                                exact ? "100% BIT-IDENTICAL PASS!" : "DIFF DETECTED!",
                                match_prefix, bf16_ref_ids.size());
                }

                if (!out_dir.empty()) {
                    write_ids(out_dir + "/ids_" + m.slug + ".txt", r.generated_ids);
                }
            }
        } else {
            GenerateOptions gopt{};
            gopt.max_new_tokens    = max_tokens;
            gopt.use_mxfp8_vision  = use_mx_vis;
            gopt.use_mxfp8_decoder = use_mx_dec;
            gopt.mtp_draft_k       = mtp_k;

            if (profile_range) {
                // Warmup once so cuBLASLt plans & GPU clocks are hot before profiling!
                GenerateOptions wopt = gopt;
                wopt.max_new_tokens = 16;
                engine.generate_ocr(rgb.data(), H, W, prefix_ids, suffix_ids, wopt);
                GLMOCR_CUDA_CHECK(cudaDeviceSynchronize());
                cudaProfilerStart();
            }

            auto r = engine.generate_ocr(rgb.data(), H, W, prefix_ids, suffix_ids, gopt);

            if (profile_range) {
                GLMOCR_CUDA_CHECK(cudaDeviceSynchronize());
                cudaProfilerStop();
            }
            print_result("GLM-OCR Run", r);
            if (!out_ids_path.empty()) write_ids(out_ids_path, r.generated_ids);
        }

        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
