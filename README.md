<div align="center">

# glm-ocr-cuda

**Zero-PyTorch NVIDIA Blackwell (`sm_120`) MXFP8 + Native Layer-16 MTP CUDA C++20 Inference Engine for [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR)**

[![CUDA](https://img.shields.io/badge/CUDA-Blackwell%20sm__120-76B900?style=flat-square&logo=nvidia&logoColor=white)](https://developer.nvidia.com/cuda-toolkit)
[![Precision](https://img.shields.io/badge/Precision-OCP%20MXFP8%20(VEC32__UE8M0)-2EA043?style=flat-square)]()
[![Speculative](https://img.shields.io/badge/Speculative-Native%20Layer--16%20MTP-58A6FF?style=flat-square)]()
[![Speedup](https://img.shields.io/badge/vs%20llama.cpp%20Q8__0-2.06x%20Faster-F0883E?style=flat-square)]()
[![VRAM](https://img.shields.io/badge/Weights%20VRAM-1.19%20GB-BC8CFF?style=flat-square)]()
[![License](https://img.shields.io/badge/License-MIT-blue?style=flat-square)](LICENSE)

*Reads official `model.safetensors` directly &bull; **641 tok/s** peak decode on RTX 5060 Laptop &bull; **2.06&times; faster than `llama.cpp` Q8_0** with 100% identical OCR text*

</div>

---

<p align="center">
  <img src="assets/benchmark_vs_llamacpp.png" alt="glm-ocr-cuda vs llama.cpp and Native Layer-16 MTP Benchmarks" width="100%"/>
</p>

## Why `glm-ocr-cuda`?

1. **Unlocks GLM-OCR's Hidden Layer-16 MTP (`NextN`) Speculative Head** — Both HuggingFace `transformers` (`modeling_glm_ocr.py`) and `llama.cpp` (`glm4.cpp`) skip `model.language_model.layers.16.*` completely. We wire this built-in 35M-param layer (sharing `embed_tokens` & `lm_head` with the main model to save 364 MB VRAM) with a dedicated 1-layer KV cache and **100% mathematically lossless greedy verification**, achieving **86.5%–89.9% draft acceptance (`3.60–3.70 tok/step` at `K=3`)**.
2. **Zero-Quantization Blackwell OCP MXFP8 (`VEC32_UE8M0`) Pipeline** — RMSNorm, Sandwich PostNorm+Res+PreNorm, SwiGLU, and hand-written PTX `m16n8k32.e4m3` FP8 FlashAttention all write `128×4` swizzled MXFP8 directly with **zero standalone activation quantization kernels**, cutting total model weights to **1.19 GB VRAM**.
3. **Vectorized W8A16 MXFP8 Decode GEMV (`M = 1..8`)** — Reads MXFP8 weights **once** from HBM (`1.03 B/param`) via 64-bit/128-bit loads and reuses them across all `M = K + 1` parallel MTP verification tokens (including the 59,392-vocab `lm_head`), saturating **328 GB/s** (~1.94&times; vs BF16) on RTX 5060 GDDR7.
4. **Zero PyTorch Runtime Dependency** — Pure C++20/CUDA 20 shared library (`glmocr_cuda.dll`) + `pip install -e .` Python package depending only on `numpy`, `Pillow`, and `tokenizers`.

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

### 1. Head-to-Head vs `llama.cpp` (`896×896` Document, `L = 1036`, `354–356` Tokens)

Both engines run at **8-bit weight precision** on the same GPU and image (`Exact string match: True`):

| Stage | `llama.cpp` (`Q8_0` + `mmproj-Q8_0`, FA + CUDA Graph) | `glm_ocr_cuda` (`MXFP8 + MTP-3`, Python) | Speedup |
| :--- | :---: | :---: | :---: |
| **Vision Encode (24L CogViT)** | 379.0 ms | **133.6 ms** | **2.84&times;** |
| **Prompt Prefill (`L = 1036`)** | 46.0 ms (img) / 99.3 ms (incl. text + overhead) | **21.3 ms** | **2.16&times; – 4.67&times;** |
| **Decode (`354–356 tok`)** | 1056.1 ms (`335.2 tok/s`) | **591.2 ms (`600.5 tok/s`)** *(peak `641.2 tok/s`)* | **1.79&times;** |
| **Total Inference Time** | **1534.4 ms** | **746.1 ms** (`753.3 ms` Python E2E) | **2.06&times;** |
| **OCR Output Parity** | Reference | **100% Exact String Match** | Lossless |

### 2. Native Layer-16 MTP Draft Length Sweep (`K = 0..7`)

| Mode | Decode Latency | Decode Throughput | Avg Tokens / Step | Draft Accept Rate | Total Page Time | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure BF16 (`K = 0`) | 1833.4 ms | 193.1 tok/s | 1.00 | — | 2146.2 ms | Baseline |
| Pure BF16 + `MTP-3` | 776.8 ms | 455.7 tok/s | 3.59 | 86.2% | 1099.6 ms (1.95&times;) | **355/355 Bit-Exact** |
| Pure BF16 + `MTP-6` | 751.6 ms | 471.0 tok/s | **5.22** | 70.3% | 1073.1 ms (**2.00&times;**) | **355/355 Bit-Exact** |
| Full MXFP8 (`K = 0`) | 1187.4 ms | 299.0 tok/s | 1.00 | — | 1338.7 ms (1.60&times;) | 100% Text Match |
| Full MXFP8 + `MTP-1` | 768.5 ms | 461.9 tok/s | 1.96 | **95.6%** | 919.0 ms (2.34&times;) | 100% Text Match |
| Full MXFP8 + `MTP-2` | 646.1 ms | 549.4 tok/s | 2.82 | 90.9% | 797.0 ms (2.69&times;) | 100% Text Match |
| **Full MXFP8 + `MTP-3`** | **580.8 ms** | **611.3 tok/s** | **3.60** | **86.5%** | **727.3 ms (2.95&times;)** | **100% Text Match** |
| Full MXFP8 + `MTP-4` | 588.4 ms | 603.3 tok/s | 4.35 | 83.8% | 738.1 ms (2.91&times;) | 100% Text Match |

### 3. Vision Encoder Resolution Scaling (24L CogViT + PatchMerger)

<p align="center">
  <img src="assets/vision_scaling.png" alt="24L CogViT Vision Encoder Resolution Scaling" width="90%"/>
</p>

| Resolution | Patches &rarr; Vis Tokens | BF16 (`m16n8k16`) | Blackwell MXFP8 (`m16n8k32`) | Speedup | Peak Arena |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `448 × 448` | 1024 &rarr; 256 | 40.04 ms (23.6 TF/s) | **21.36 ms (44.2 TF/s)** | **1.87&times;** | 30.0 MB |
| `672 × 672` | 2304 &rarr; 576 | 104.34 ms (23.1 TF/s) | **60.36 ms (40.0 TF/s)** | **1.73&times;** | 67.5 MB |
| `896 × 896` | 4096 &rarr; 1024 | 217.12 ms (23.1 TF/s) | **131.61 ms (38.1 TF/s)** | **1.65&times;** | 120.0 MB |
| `1120 × 896` (A4) | 5120 &rarr; 1280 | 298.94 ms (22.7 TF/s) | **184.24 ms (36.8 TF/s)** | **1.62&times;** | 150.0 MB |
| `1344 × 1008` (HD) | 6912 &rarr; 1728 | 477.29 ms (21.7 TF/s) | **286.84 ms (36.2 TF/s)** | **1.66&times;** | 202.6 MB |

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
