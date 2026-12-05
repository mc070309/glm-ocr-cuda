<div align="center">

# glm-ocr-cuda

**Zero-PyTorch NVIDIA Blackwell (`sm_120`) MXFP8 + Native Layer-16 MTP CUDA C++20 Inference Engine for [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR)**

[![CUDA](https://img.shields.io/badge/CUDA-Blackwell%20sm__120-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Precision](https://img.shields.io/badge/Precision-OCP%20MXFP8%20(VEC32__UE8M0)-2EA043?style=flat-square)]()
[![Speculative](https://img.shields.io/badge/Speculative-Native%20Layer--16%20MTP-58A6FF?style=flat-square)]()
[![Speedup](https://img.shields.io/badge/vs%20llama.cpp%20Q8__0-2.68x%20Faster-F0883E?style=flat-square)]()
[![GPU Active](https://img.shields.io/badge/Nsight%20GPU%20Active-96.3%25-39D353?style=flat-square)]()
[![VRAM](https://img.shields.io/badge/Weights%20VRAM-1.19%20GB-BC8CFF?style=flat-square)]()
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

*Reads official `model.safetensors` directly &bull; **829–836 tok/s** decode on RTX 5060 Laptop (GDDR7) &bull; **2.68&times; faster than `llama.cpp` Q8_0** with 100% identical OCR text*

</div>

---

<p align="center">
  <img src="assets/benchmark_vs_llamacpp.png" alt="glm-ocr-cuda vs llama.cpp and Native Layer-16 MTP Benchmarks" width="100%"/>
</p>

## Why `glm-ocr-cuda`?

1. **Unlocks GLM-OCR's Hidden Layer-16 MTP (`NextN`) Speculative Head** — Both HuggingFace `transformers` (`modeling_glm_ocr.py`) and `llama.cpp` (`glm4.cpp`) skip `model.language_model.layers.16.*` completely. We wire this built-in 35M-param layer (sharing `embed_tokens` & `lm_head` with the main model to save 364 MB VRAM) with a dedicated 1-layer KV cache and **100% mathematically lossless greedy verification**, achieving **86.5%–90.9% draft acceptance (`3.60–4.29 tok/step` at `K=3..4`)**.
2. **Fused Zero-Recapture CUDA Mega-Graph (`96.3%` GPU Active)** — Dynamic device-side `dev_kv_offset` lets us capture **all `K` sequential MTP draft steps + the parallel `(K+1)` 16-layer Main Verify pass into a single `cudaGraphLaunch`** (~190 kernels, zero intermediate CPU-GPU syncs), cutting Decode GPU idle bubbles **6.9&times;** (`120.2 ms` &rarr; `17.4 ms` in Nsight Systems).
3. **Zero-Quantization Blackwell OCP MXFP8 (`VEC32_UE8M0`) Pipeline** — RMSNorm, Sandwich PostNorm+Res+PreNorm, SwiGLU, and hand-written PTX `m16n8k32.e4m3` FP8 FlashAttention all write `128×4` swizzled MXFP8 directly with **zero standalone activation quantization kernels**, cutting total model weights to **1.19 GB VRAM**.
4. **GDDR7-Saturated W8A16 GEMV + Register-Only GQA FlashDecoding** — Vectorized 64/128-bit W8A16 MXFP8 GEMV (`M = 1..8`) reads weights **once** from GDDR7 (`1.03 B/param`) across all `M` verification tokens, paired with zero-SMEM register-only 32-split GQA 2:1 FlashDecoding (`8×` KV reuse at `M=4`) and 2-stage multi-SM `float4` GPU Argmax (**33&times;** faster, `0.78 ms`).
5. **Zero PyTorch Runtime Dependency** — Pure C++20/CUDA 20 shared library (`glmocr_cuda.dll`) + `pip install -e .` Python package depending only on `numpy`, `Pillow`, and `tokenizers`.

---

## Real Document OCR Verification

<p align="center">
  <img src="assets/ocr_demo_comparison.png" alt="Real Bilingual Document + Table OCR Comparison" width="100%"/>
</p>

> Tested on an `896×896` bilingual Chinese/English + 5&times;4 table + formula document page (`1024` visual tokens, `356` generated tokens). `glm-ocr-cuda` (`MXFP8 + MTP-3`) matches both **BF16 Standard** and **`llama.cpp` Q8_0** character-for-character (`Exact string match: True`).

---

## Architecture & Zero-Quant MXFP8 Dataflow

```mermaid
flowchart LR
    IMG["RGB Image (H x W x 3)\n28-aligned dynamic resize"] --> PE["Folded Conv3d PatchEmbed\n(BF16, 2x2 merge-block order)"]
    PE --> VIT["24L CogViT Vision Encoder\nZero-Quant MXFP8 + 2D Axial RoPE\nm16n8k32.e4m3 FP8 FlashAttn"]
    VIT --> MRG["Zero-Copy 2x2 Downsample\n+ PatchMerger (LN + GELU_erf + SwiGLU)"]
    MRG --> PRE["16L GLM Decoder Prefill\n3D Interleaved M-RoPE [16,24,24]\nMXFP8 GEMM + FP8 Causal GQA"]
    PRE --> MTP["Layer-16 MTP Draft (K=3)\nW8A16 MXFP8 + 1L MTP KV Cache\n~87-90% accept rate"]
    MTP --> VER["16L Main Parallel Verify (M=K+1)\nW8A16 MXFP8 GEMV (read weights 1x)\n+ Split-KV FlashDecoding"]
    VER -->|"Lossless Greedy Prefix Match\n(+1 bonus token, 3.6-3.7 tok/step)"| MTP
    VER --> OUT["Decoded Markdown / Text"]
```

---

## Benchmarks (NVIDIA GeForce RTX 5060 Laptop GPU, Blackwell `sm_120`, 26 SMs)

### 1. Head-to-Head vs `llama.cpp` (`896×896` Document, `L = 1036`, `354–355` Tokens)

Both engines run at **8-bit weight precision** on the same GPU and image (`Exact string match: True`):

| Stage | `llama.cpp` (`Q8_0` + `mmproj-Q8_0`, FA + CUDA Graph) | `glm_ocr_cuda` (`MXFP8 + MTP-3`, Python) | Speedup |
| :--- | :---: | :---: | :---: |
| **Vision Encode (24L CogViT)** | 378.0 ms | **109.5 ms** | **3.45&times;** |
| **Prompt Prefill (`L = 1036`)** | 49.0 ms (img) / 96.8 ms (incl. text + overhead) | **20.7 ms** | **2.37&times; – 4.68&times;** |
| **Decode (`354–355 tok`)** | 1017.8 ms (`347.8 tok/s`) | **426.9 ms (`829.2 tok/s`)** *(C++ CLI `836 tok/s`)* | **2.38&times;** |
| **Total Inference Time** | **1492.6 ms** | **557.1 ms** (`562.2 ms` Python E2E) | **2.68&times;** |
| **OCR Output Parity** | Reference | **100% Exact String Match** | Lossless |

### 2. Nsight Systems (`nsys`) Profiling Breakdown (`896×896`, Full MXFP8 + MTP-3)

Verified with NVIDIA Nsight Systems (`--cuda-graph-trace=node --capture-range=cudaProfilerApi`):

| Metric / Hotspot Kernel | Before Optimization | After Optimization | Gain |
| :--- | :---: | :---: | :---: |
| **Full-Page Wall Time (`896×896`, 355 tok)** | 714.59 ms | **552.94 ms** | **1.29&times; faster** |
| **Overall GPU Active %** | 82.7% | **96.3%** | **+13.6 pts** |
| **Decode GPU Idle Bubbles** | 120.23 ms (21.2%) | **17.39 ms (4.1%)** | **6.9&times; smaller** |
| **FlashDecoding Split Kernel** (1955 calls) | 75.0 ms (38.0 &mu;s) | **53.43 ms (27.3 &mu;s)** | **1.40&times; faster** |
| **GPU Argmax (`59,392` vocab)** (393 calls) | 26.0 ms (65.5 &mu;s) | **0.78 ms (2.0 &mu;s)** | **33.3&times; faster** |
| **Vision Bias Add** (96 calls) | 20.4 ms | **12.05 ms** | **1.69&times; faster** |
| **Vision QKV + RMSNorm + 2D RoPE** (24L) | 10.6 ms | **3.10 ms** | **3.42&times; faster** |

### 3. Native Layer-16 MTP Draft Length Sweep (`K = 0..7`)

| Mode | Decode Latency | Decode Throughput | Avg Tokens / Step | Draft Accept Rate | Total Page Time | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure BF16 (`K = 0`) | 1499.7 ms | 236.1 tok/s | 1.00 | — | 1792.4 ms | Baseline |
| **Pure BF16 + `MTP-3`** | **645.6 ms** | **548.4 tok/s** | **3.62** | **87.4%** | **942.1 ms (1.90&times;)** | **355/355 Bit-Exact** |
| Pure BF16 + `MTP-6` | 710.4 ms | 498.3 tok/s | **5.24** | 70.6% | 1009.7 ms (1.78&times;) | **355/355 Bit-Exact** |
| Full MXFP8 (`K = 0`) | 906.6 ms | 390.5 tok/s | 1.00 | — | 1038.7 ms (1.73&times;) | 100% Text Match |
| Full MXFP8 + `MTP-1` | 578.9 ms | 611.5 tok/s | 1.97 | **97.2%** | 712.7 ms (2.51&times;) | 100% Text Match |
| Full MXFP8 + `MTP-2` | 469.5 ms | 754.0 tok/s | 2.88 | 93.9% | 602.5 ms (2.97&times;) | 100% Text Match |
| **Full MXFP8 + `MTP-3`** | **426.9–436.4 ms** | **811.2–829.2 tok/s** | **3.60–3.62** | **86.5%** | **557.1–571.4 ms (3.22&times;)** | **100% Text Match** |
| **Full MXFP8 + `MTP-4`** | **427.8 ms** | **827.5 tok/s** | **4.29** | **82.2%** | **562.9 ms (3.18&times;)** | **100% Text Match** |

### 4. Vision Encoder Resolution Scaling (24L CogViT + PatchMerger)

<p align="center">
  <img src="assets/vision_scaling.png" alt="24L CogViT Vision Encoder Resolution Scaling" width="90%"/>
</p>

| Resolution | Patches &rarr; Vis Tokens | BF16 (`m16n8k16`) | Blackwell MXFP8 (`m16n8k32`) | Speedup | Peak Arena |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `448 × 448` | 1024 &rarr; 256 | 34.32 ms (27.5 TF/s) | **16.76 ms (56.3 TF/s)** | **2.05&times;** | 30.0 MB |
| `672 × 672` | 2304 &rarr; 576 | 89.13 ms (27.1 TF/s) | **49.73 ms (48.6 TF/s)** | **1.79&times;** | 67.5 MB |
| `896 × 896` | 4096 &rarr; 1024 | 189.22 ms (26.5 TF/s) | **117.91 ms (42.5 TF/s)** *(steady `109.5 ms`)* | **1.60&times;** | 120.0 MB |
| `1120 × 896` (A4) | 5120 &rarr; 1280 | 258.89 ms (26.2 TF/s) | **165.97 ms (40.9 TF/s)** | **1.56&times;** | 150.0 MB |
| `1344 × 1008` (HD) | 6912 &rarr; 1728 | 420.31 ms (24.7 TF/s) | **264.84 ms (39.2 TF/s)** | **1.59&times;** | 202.6 MB |

---

## Quick Start

### Prerequisites
- NVIDIA Blackwell GPU (`sm_120`, RTX 50 series) + CUDA Toolkit 12.8+ / 13.x
- CMake 3.24+, Ninja, MSVC 2022 (Windows) or GCC/Clang (Linux)
- Official [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR) weights directory (`model.safetensors` + `tokenizer.json`)

### 1. Build Native Library & CLI
```bash
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target glmocr_cuda glm_ocr_cli test_vision
```

### 2. Install Python Package (Zero PyTorch Dependency)
```bash
pip install --no-build-isolation -e .
```

### 3. Run OCR in 3 Lines of Python
```python
import glm_ocr_cuda

engine = glm_ocr_cuda.GlmOcrEngine("/path/to/GLM-OCR")  # defaults to precision="mxfp8" (~1.19 GB VRAM)
result = engine.ocr("document.png", prompt="Text Recognition:", mtp_k=3)

print(result.text)
print(
    f"Vision: {result.vision_ms:.1f} ms | Prefill: {result.prefill_ms:.1f} ms | "
    f"Decode: {result.decode_tok_per_sec:.1f} tok/s | E2E: {result.e2e_ms:.1f} ms | "
    f"MTP: {result.avg_tokens_per_step:.2f} tok/step"
)
```

<details>
<summary><b>C ABI Usage (<code>include/glmocr/c_api.h</code>)</b></summary>

```c
#include "glmocr/c_api.h"

GlmOcrHandle* h = glmocr_create("/path/to/GLM-OCR/model.safetensors", GLMOCR_PREC_MXFP8, 4096);
int32_t out_ids[1024];
GlmOcrStats stats;
int32_t n = glmocr_generate_ocr(
    h, rgb_u8, height, width,
    prefix_ids, n_prefix, suffix_ids, n_suffix,
    512, /*use_mxfp8_vis=*/1, /*use_mxfp8_dec=*/1, /*mtp_k=*/3,
    out_ids, 1024, &stats);
glmocr_destroy(h);
```

</details>

---

## Reproducible Verification Scripts

| Script | Purpose |
| :--- | :--- |
| `tests/verify_vision_parity.py` | Verifies exact numerical parity between `glm-ocr-cuda` Vision Encoder and pure PyTorch `GlmOcrVisionModel` |
| `tests/run_ocr_e2e.py` | End-to-end bilingual document + table OCR verification across BF16, BF16+MTP-3 (bit-exact check), and Full MXFP8+MTP-3 |
| `tests/bench_vs_llamacpp.py` | Head-to-head reproducible benchmark against `llama.cpp` (`llama-mtmd-cli`, `ggml-org/GLM-OCR-GGUF` `Q8_0`) |
| `tests/gen_readme_assets.py` | Regenerates all README benchmark and demo visuals |

---

## Related Blackwell (`sm_120`) Projects

- **[`blackwell-kernels`](https://github.com/mc070309/blackwell-kernels)** — Standalone reusable C++20/CUDA 20 operator library extracted from this engine (OCP MXFP8, W8A16 Decode GEMV, PTX FP8/BF16 FlashAttention, Split-KV FlashDecoding, Zero-Quant Norms & SwiGLU/GeGLU).
- **[`eg2-cuda`](https://github.com/mc070309/eg2-cuda)** — Zero-PyTorch Blackwell `sm_120` CUDA inference engine for Google EmbeddingGemma 2 (`123,642 tok/s` E2E from Python).

---

## License

MIT License — see [LICENSE](LICENSE).
