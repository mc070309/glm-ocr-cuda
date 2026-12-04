# glm-ocr-cuda

Zero-PyTorch-dependency **NVIDIA Blackwell (`sm_120`) CUDA C++20** inference engine for [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR) (0.9B), featuring:

- **Native Blackwell OCP MXFP8 (`VEC32_UE8M0`)** across the entire 24L CogViT Vision Encoder, 16L GLM Decoder Prefill, and W8A16 Decode GEMV (only **1.19 GB** weight VRAM + **272 MB** 4K KV cache).
- **Zero-Quantization Fused Pipelines**: RMSNorm, Sandwich PostNorm+Res+PreNorm, SwiGLU, and `m16n8k32.e4m3` FP8 FlashAttention all write Blackwell swizzled `128×4` MXFP8 directly with zero standalone activation quantization kernels.
- **Native Layer-16 MTP (`NextN`) Self-Speculative Decoding**: Uses GLM-OCR's built-in Layer-16 MTP weights (skipped by both HuggingFace `transformers` and `llama.cpp`) with a dedicated 1-layer MTP KV cache and **100% mathematically lossless greedy verification**, achieving **~87–90% draft acceptance rate (`3.6–3.7 tok/step` at `K=3`)**.
- **W8A16 Vectorized Decode GEMV (`M = 1..8`)**: Reads MXFP8 weights once from HBM (`1.03 B/param`) via 64-bit/128-bit vectorized loads and reuses them across all `M = K + 1` MTP verification tokens — including the 59,392-vocab `lm_head`.
- **Clean C ABI Shared Library + Python Package**: `pip install -e .` with zero PyTorch runtime dependency (`numpy`, `Pillow`, `tokenizers` only).

---

## Benchmarks (NVIDIA GeForce RTX 5060 Laptop GPU, Blackwell `sm_120`, 26 SMs)

### 1. Head-to-Head vs `llama.cpp` (`896×896` Bilingual Chinese/English + Table Document, `L = 1036`, `354–356` Output Tokens)

Both engines run at **8-bit weight precision** on the exact same GPU and document image (`Exact string match: True` — 100% character-for-character identical OCR output):

| Stage | `llama.cpp` (`Q8_0` + `mmproj-Q8_0`, FA + CUDA Graph) | `glm_ocr_cuda` (`MXFP8 + MTP-3`, Python) | Speedup |
| :--- | :---: | :---: | :---: |
| **Vision Encode (24L CogViT)** | 379.0 ms | **133.6 ms** | **2.84×** |
| **Prompt Prefill (`L = 1036`)** | 46.0 ms (img) / 99.3 ms (incl. text+overhead) | **21.3 ms** | **2.16× – 4.67×** |
| **Decode (`354–356 tok`)** | 1056.1 ms (`335.2 tok/s`) | **591.2 ms (`600.5 tok/s`)** *(peak `641.2 tok/s`)* | **1.79×** |
| **Total Inference Time** | **1534.4 ms** | **746.1 ms** (`753.3 ms` Python E2E) | **2.06×** |
| **OCR Output Parity** | Reference | **100% Exact String Match** | Lossless |

### 2. Native Layer-16 MTP Draft Length Sweep (`K = 0..7`, `896×896` Document)

| Mode | Decode Latency | Decode Throughput | Avg Tokens / Step | Draft Accept Rate | Total Page Time | Parity |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Pure BF16 (`K = 0`) | 1833.4 ms | 193.1 tok/s | 1.00 | — | 2146.2 ms | Baseline |
| Pure BF16 + `MTP-3` | 776.8 ms | 455.7 tok/s | 3.59 | 86.2% | 1099.6 ms (1.95×) | **355/355 Bit-Exact** |
| Pure BF16 + `MTP-6` | 751.6 ms | 471.0 tok/s | **5.22** | 70.3% | 1073.1 ms (**2.00×**) | **355/355 Bit-Exact** |
| Full MXFP8 (`K = 0`) | 1187.4 ms | 299.0 tok/s | 1.00 | — | 1338.7 ms (1.60×) | 100% Text Match |
| Full MXFP8 + `MTP-1` | 768.5 ms | 461.9 tok/s | 1.96 | **95.6%** | 919.0 ms (2.34×) | 100% Text Match |
| Full MXFP8 + `MTP-2` | 646.1 ms | 549.4 tok/s | 2.82 | 90.9% | 797.0 ms (2.69×) | 100% Text Match |
| **Full MXFP8 + `MTP-3`** | **580.8 ms** | **611.3 tok/s** | **3.60** | **86.5%** | **727.3 ms (2.95×)** | **100% Text Match** |
| Full MXFP8 + `MTP-4` | 588.4 ms | 603.3 tok/s | 4.35 | 83.8% | 738.1 ms (2.91×) | 100% Text Match |

### 3. Vision Encoder Standalone Scaling (24L CogViT + PatchMerger, BF16 `m16n8k16` vs Blackwell MXFP8 `m16n8k32`)

| Resolution | Patches → Vis Tokens | BF16 (`m16n8k16`) | Blackwell MXFP8 (`m16n8k32`) | Speedup | Peak Arena |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `448 × 448` | 1024 → 256 | 40.04 ms (23.6 TF/s) | **21.36 ms (44.2 TF/s)** | **1.87×** | 30.0 MB |
| `672 × 672` | 2304 → 576 | 104.34 ms (23.1 TF/s) | **60.36 ms (40.0 TF/s)** | **1.73×** | 67.5 MB |
| `896 × 896` | 4096 → 1024 | 217.12 ms (23.1 TF/s) | **131.61 ms (38.1 TF/s)** | **1.65×** | 120.0 MB |
| `1120 × 896` | 5120 → 1280 | 298.94 ms (22.7 TF/s) | **184.24 ms (36.8 TF/s)** | **1.62×** | 150.0 MB |
| `1344 × 1008` | 6912 → 1728 | 477.29 ms (21.7 TF/s) | **286.84 ms (36.2 TF/s)** | **1.66×** | 202.6 MB |

---

## Architecture Highlights

- **Direct Safetensors Loader** (`src/safetensors.cpp`, `src/model_loader.cu`): Zero-dependency C++20 reader loading official `zai-org/GLM-OCR` `model.safetensors` directly — offline folds `Conv3d(t=2)` `PatchEmbed`, offline transposes `2×2` `Downsample` for zero-copy single-GEMM spatial merge, fuses `gate+up` & `Q+K+V`, and shares `embed_tokens` + `lm_head` with Layer-16 MTP (saving 364 MB VRAM).
- **Vision Encoder** (`src/vision.cu`): 24L CogViT with `q_norm`/`k_norm`, 2D Axial Split-Half RoPE, Tensor Core BF16 (`m16n8k16`) & FP8 (`m16n8k32.e4m3`) Bidirectional FlashAttention, and `LayerNorm + GELU_erf + SwiGLU` PatchMerger.
- **Text Decoder + Native Layer-16 MTP** (`src/decoder.cu`, `src/engine.cu`): 16L GLM with Sandwich Norm (4 RMSNorms/layer), Interleaved 3D M-RoPE `[16, 24, 24]`, GQA (`16Q/8KV, d=128`), Split-KV FlashDecoding, W8A16 MXFP8 Decode GEMV (`M=1..8`), and exact-KV-synced Layer-16 MTP speculative decoding.

---

## Build & Install

### Prerequisites
- NVIDIA Blackwell GPU (`sm_120`, e.g. RTX 50 series) + CUDA Toolkit 12.8+ / 13.x
- CMake 3.24+, Ninja, MSVC 2022 (Windows) or GCC/Clang (Linux)
- Official [`zai-org/GLM-OCR`](https://huggingface.co/zai-org/GLM-OCR) directory containing `model.safetensors` and `tokenizer.json`

### Build Native Library & CLI
```powershell
cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --target glmocr_cuda glm_ocr_cli test_vision
```

### Install Python Package (Zero PyTorch Dependency)
```powershell
pip install --no-build-isolation -e .
```

### Quick Start (Python)
```python
import glm_ocr_cuda

engine = glm_ocr_cuda.GlmOcrEngine(r"D:\path\to\GLM-OCR")  # defaults to precision="mxfp8" (~1.2 GB VRAM)
result = engine.ocr("document.png", prompt="Text Recognition:", mtp_k=3)

print(result.text)
print(
    f"Vision: {result.vision_ms:.1f} ms | Prefill: {result.prefill_ms:.1f} ms | "
    f"Decode: {result.decode_tok_per_sec:.1f} tok/s | E2E: {result.e2e_ms:.1f} ms | "
    f"MTP: {result.avg_tokens_per_step:.2f} tok/step"
)
```

---

## Verification & Reproducibility Scripts

- `tests/verify_vision_parity.py`: Verifies exact numerical parity between `glm-ocr-cuda` Vision Encoder and pure PyTorch `GlmOcrVisionModel`.
- `tests/run_ocr_e2e.py`: End-to-end bilingual document + table OCR verification across BF16, BF16+MTP-3 (bit-exact check), and Full MXFP8+MTP-3.
- `tests/bench_vs_llamacpp.py`: Head-to-head reproducible benchmark against `llama.cpp` (`llama-mtmd-cli`, `ggml-org/GLM-OCR-GGUF` `Q8_0`).

---

## License

MIT License — see [LICENSE](LICENSE).
