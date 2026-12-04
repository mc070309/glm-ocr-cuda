"""Head-to-head end-to-end benchmark: glm_ocr_cuda (MXFP8 + Native Layer-16 MTP) vs llama.cpp (Q8_0 CUDA sm_120).

Runs the EXACT same real rendered 896x896 bilingual document + table image and prompt on the same RTX 5060 GPU.
Compares:
  1. Vision encode latency (ms)
  2. Prompt prefill latency (ms)
  3. Decode throughput (tok/s) & latency (ms)
  4. Total end-to-end latency (ms)
  5. Exact OCR text output accuracy
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import run_ocr_e2e as e2e
import glm_ocr_cuda


MODEL_DIR      = r"D:\00000HPY\models\GLM-OCR"
GGUF_DIR       = r"D:\00000HPY\models\GLM-OCR-GGUF"
LLAMA_MTMD_CLI = r"D:\00000HPY\llama.cpp\build-cuda120\bin\llama-mtmd-cli.exe"


def run_llamacpp(img_png: str, max_tokens: int = 512) -> dict:
    model_gguf  = os.path.join(GGUF_DIR, "GLM-OCR-Q8_0.gguf")
    mmproj_gguf = os.path.join(GGUF_DIR, "mmproj-GLM-OCR-Q8_0.gguf")

    cmd = [
        LLAMA_MTMD_CLI,
        "-m", model_gguf,
        "--mmproj", mmproj_gguf,
        "--image", img_png,
        "-p", "Text Recognition:",
        "-n", str(max_tokens),
        "-c", "4096",
        "-ngl", "99",
        "--temp", "0",
        "--top-k", "1",
        "--flash-attn", "on",
        "--perf",
        "-v",
    ]
    env = os.environ.copy()
    env["PATH"] = os.path.dirname(LLAMA_MTMD_CLI) + os.pathsep + env.get("PATH", "")

    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", env=env)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        print("llama-mtmd-cli STDERR:\n", proc.stderr)
        raise RuntimeError(f"llama-mtmd-cli exited with code {proc.returncode}")

    stderr = proc.stderr
    stdout = proc.stdout.strip()

    # Exact llama-mtmd-cli verbose timing fields:
    #   mtmd batch encoding done in 398 ms
    #   image decoded (batch 1/1) in 50 ms
    #   eval time = 1055.39 ms / 354 runs ( 2.98 ms per token, 335.42 tokens per second)
    vis_m = re.search(r"mtmd batch encoding done in\s+([\d.]+)\s+ms", stderr)
    img_pre_m = re.search(r"image decoded \(batch \d+/\d+\) in\s+([\d.]+)\s+ms", stderr)
    pre_m = re.search(r"prompt eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*tokens", stderr)
    dec_m = re.search(r"(?<!prompt )eval time\s*=\s*([\d.]+)\s*ms\s*/\s*(\d+)\s*runs.*?([\d.]+)\s*tokens per second", stderr)

    # Exact timestamp span from start of vision encode to end of decode:
    # format: "0.01.383.104 I encoding mtmd batch" -> 1383.104 ms
    def parse_ts_ms(pattern: str) -> float | None:
        m = re.search(r"(\d+)\.(\d+)\.(\d+)\.(\d+)\s+\w\s+" + pattern, stderr)
        if not m:
            return None
        mins, secs, ms, us = int(m.group(1)), int(m.group(2)), int(m.group(3)), int(m.group(4))
        return (mins * 60 + secs) * 1000.0 + ms + us / 1000.0

    t_vis_start = parse_ts_ms(r"encoding mtmd batch")
    t_perf_end  = parse_ts_ms(r"llama_perf_context_print:\s+load time")

    vis_ms = float(vis_m.group(1)) if vis_m else 0.0
    img_pre_ms = float(img_pre_m.group(1)) if img_pre_m else 0.0
    dec_ms = float(dec_m.group(1)) if dec_m else 0.0
    dec_tok = int(dec_m.group(2)) if dec_m else 0
    dec_tps = float(dec_m.group(3)) if dec_m else 0.0
    total_infer_ms = (t_perf_end - t_vis_start) if (t_vis_start is not None and t_perf_end is not None) else (vis_ms + img_pre_ms + dec_ms)
    # Prompt prefill = total_infer - vision - decode (captures image batch prefill + text prefix/suffix prefill accurately!)
    pre_ms = max(img_pre_ms, total_infer_ms - vis_ms - dec_ms)

    return {
        "text": stdout,
        "vision_ms": vis_ms,
        "prefill_ms": pre_ms,
        "decode_ms": dec_ms,
        "total_infer_ms": total_infer_ms,
        "wall_ms": wall_ms,
        "gen_tokens": dec_tok,
        "decode_tps": dec_tps,
        "raw_stderr": stderr,
    }


def main() -> None:
    H, W = 896, 896
    with tempfile.TemporaryDirectory() as td:
        img_png = os.path.join(td, "doc_896x896.png")
        e2e.render_document_image(H, W, save_path=img_png)

        print("=== 1. Benchmarking glm_ocr_cuda (Python Package, MXFP8-only + Native Layer-16 MTP-3) ===")
        engine = glm_ocr_cuda.GlmOcrEngine(MODEL_DIR, precision="mxfp8", max_seq_len=4096)
        print(f"Loaded MXFP8-only: Weights VRAM = {engine.weights_vram_mb:.1f} MB, KV VRAM = {engine.kv_vram_mb:.1f} MB")

        # Warmup
        _ = engine.ocr(img_png, max_new_tokens=32, mtp_k=3)

        # Timed runs (3 repeats, take median)
        runs_m3 = [engine.ocr(img_png, max_new_tokens=512, mtp_k=3) for _ in range(3)]
        runs_m0 = [engine.ocr(img_png, max_new_tokens=512, mtp_k=0) for _ in range(3)]
        r_m3 = sorted(runs_m3, key=lambda x: x.gpu_total_ms)[1]
        r_m0 = sorted(runs_m0, key=lambda x: x.gpu_total_ms)[1]
        engine.close()

        print(f"  [glm_ocr_cuda MXFP8 + MTP-0] vis={r_m0.vision_ms:6.1f}ms | pre={r_m0.prefill_ms:5.1f}ms | dec={r_m0.decode_ms:6.1f}ms ({r_m0.generated_tokens} tok, {r_m0.decode_tok_per_sec:6.1f} tok/s) | total={r_m0.gpu_total_ms:6.1f}ms (Py E2E={r_m0.e2e_ms:6.1f}ms)")
        print(f"  [glm_ocr_cuda MXFP8 + MTP-3] vis={r_m3.vision_ms:6.1f}ms | pre={r_m3.prefill_ms:5.1f}ms | dec={r_m3.decode_ms:6.1f}ms ({r_m3.generated_tokens} tok, {r_m3.decode_tok_per_sec:6.1f} tok/s) | total={r_m3.gpu_total_ms:6.1f}ms (Py E2E={r_m3.e2e_ms:6.1f}ms) | MTP={r_m3.avg_tokens_per_step:.2f} tok/step")

        print("\n=== 2. Benchmarking llama.cpp (llama-mtmd-cli, CUDA sm_120, Q8_0 + mmproj-Q8_0, FA=on) ===")
        # 1 warmup + 2 timed runs
        _ = run_llamacpp(img_png, max_tokens=32)
        l_runs = [run_llamacpp(img_png, max_tokens=512) for _ in range(2)]
        rl = min(l_runs, key=lambda x: x["total_infer_ms"])
        print(f"  [llama.cpp Q8_0 + FA=on    ] vis={rl['vision_ms']:6.1f}ms | pre={rl['prefill_ms']:5.1f}ms | dec={rl['decode_ms']:6.1f}ms ({rl['gen_tokens']} tok, {rl['decode_tps']:6.1f} tok/s) | total={rl['total_infer_ms']:6.1f}ms (CLI wall={rl['wall_ms']:6.1f}ms)")

        print("\n=== 3. Speedup Summary (glm_ocr_cuda MXFP8+MTP-3 vs llama.cpp Q8_0) ===")
        if rl["vision_ms"] > 0:
            print(f"  Vision Encode Speedup : {rl['vision_ms'] / r_m3.vision_ms:.2f}x ({rl['vision_ms']:.1f} ms -> {r_m3.vision_ms:.1f} ms)")
        if rl["prefill_ms"] > 0:
            print(f"  Prefill Speedup       : {rl['prefill_ms'] / r_m3.prefill_ms:.2f}x ({rl['prefill_ms']:.1f} ms -> {r_m3.prefill_ms:.1f} ms)")
        if rl["decode_tps"] > 0:
            print(f"  Decode Throughput     : {r_m3.decode_tok_per_sec / rl['decode_tps']:.2f}x ({rl['decode_tps']:.1f} tok/s -> {r_m3.decode_tok_per_sec:.1f} tok/s)")
        if rl["total_infer_ms"] > 0:
            print(f"  Total Inference Time  : {rl['total_infer_ms'] / r_m3.gpu_total_ms:.2f}x ({rl['total_infer_ms']:.1f} ms -> {r_m3.gpu_total_ms:.1f} ms)")

        print("\n=== 4. OCR Output Parity Check ===")
        t_ours  = r_m3.text.strip()
        t_llama = rl["text"].strip()
        print(f"  Exact string match: {t_ours == t_llama}")
        if t_ours != t_llama:
            print("\n--- glm_ocr_cuda output ---")
            print(t_ours)
            print("\n--- llama.cpp output ---")
            print(t_llama)
        else:
            print("  Both engines produced 100% IDENTICAL OCR text!")

        # Print raw llama.cpp timing lines for full transparency
        print("\n--- llama.cpp raw timing lines ---")
        for line in rl["raw_stderr"].splitlines():
            if any(k in line.lower() for k in ("encoded in", "decoded", "eval time", "load time", "total time", "perf", "ms /", "tokens per")):
                print(" ", line)


if __name__ == "__main__":
    main()
