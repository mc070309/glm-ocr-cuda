"""End-to-end real document OCR verification & benchmark for glm-ocr-cuda (BF16 / MXFP8 / Native Layer-16 MTP)."""

import os
import subprocess
import tempfile
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from tokenizers import Tokenizer


MODEL_DIR  = r"D:\00000HPY\models\GLM-OCR"
MODEL_PATH = os.path.join(MODEL_DIR, "model.safetensors")
TOK_PATH   = os.path.join(MODEL_DIR, "tokenizer.json")
CLI_BIN    = r"D:\00000HPY\glm-ocr-cuda\build\glm_ocr_cli.exe"


def load_font(size: int) -> ImageFont.FreeTypeFont:
    for path in [
        r"C:\Windows\Fonts\msyh.ttc",
        r"C:\Windows\Fonts\simhei.ttf",
        r"C:\Windows\Fonts\arial.ttf",
    ]:
        if os.path.exists(path):
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def render_document_image(h: int = 896, w: int = 896, save_path: str | None = None) -> np.ndarray:
    img = Image.new("RGB", (w, h), (255, 255, 255))
    draw = ImageDraw.Draw(img)

    f_title = load_font(34)
    f_h2    = load_font(26)
    f_body  = load_font(22)
    f_small = load_font(20)

    # Header
    draw.text((48, 36), "Blackwell sm_120 CUDA 推理引擎性能报告", fill=(10, 10, 10), font=f_title)
    draw.line([(48, 86), (w - 48, 86)], fill=(40, 40, 40), width=2)

    # Paragraph 1 (Chinese + English mixed)
    y = 108
    paras = [
        "1. 项目概述 (Overview)",
        "GLM-OCR 是一个 0.9B 参数的多模态文档识别模型，包含 24 层 CogViT",
        "视觉编码器、16 层 GLM 文本解码器以及 1 层原生 MTP (NextN) 投机头。",
        "在 RTX 5060 Laptop GPU 上，结合 OCP MXFP8 与自投机解码可大幅加速。",
    ]
    for idx, line in enumerate(paras):
        draw.text((48, y), line, fill=(20, 20, 20), font=f_h2 if idx == 0 else f_body)
        y += 40 if idx == 0 else 34

    # Table section
    y += 18
    draw.text((48, y), "2. 核心算子实测数据 (Benchmark Table)", fill=(20, 20, 20), font=f_h2)
    y += 44

    cols = [48, 280, 460, 640, w - 48]
    rows = [
        ["Module",          "Precision", "Latency",  "Speedup"],
        ["Vision 24L",      "BF16",      "217.1 ms", "1.00x"],
        ["Vision 24L",      "MXFP8",     "131.6 ms", "1.65x"],
        ["Decoder 16L",     "W8A16",     "18.5 ms",  "1.94x"],
        ["MTP Layer-16",    "Lossless",  "2.8 tok/s","2.40x"],
    ]
    row_h = 44
    for r_i, row in enumerate(rows):
        y0 = y + r_i * row_h
        y1 = y0 + row_h
        if r_i == 0:
            draw.rectangle([cols[0], y0, cols[-1], y1], fill=(235, 240, 248))
        draw.rectangle([cols[0], y0, cols[-1], y1], outline=(80, 80, 80), width=1)
        for c_i, cell in enumerate(row):
            draw.line([(cols[c_i], y0), (cols[c_i], y1)], fill=(80, 80, 80), width=1)
            draw.text((cols[c_i] + 12, y0 + 10), cell, fill=(15, 15, 15), font=f_small)

    # Formula & Notes
    y += len(rows) * row_h + 32
    draw.text((48, y), "3. 关键结论 (Key Notes)", fill=(20, 20, 20), font=f_h2)
    y += 42
    notes = [
        "- M-RoPE 坐标分段: [16, 24, 24] 对应时间 T、高度 H、宽度 W。",
        "- 注意力缩放因子: scale = 1 / sqrt(128) = 0.088388。",
        "- Greedy 贪心解码下，MTP 校验在数学上保证 100% 无损等价。",
        "- 测试编号: GLM-OCR-2026-RTX5060-SM120。",
    ]
    for line in notes:
        draw.text((48, y), line, fill=(25, 25, 25), font=f_body)
        y += 36

    if save_path:
        img.save(save_path)
    return np.asarray(img, dtype=np.uint8)


def build_prompt_ids(tok: Tokenizer, task_prompt: str = "Text Recognition:") -> tuple[list[int], list[int]]:
    # Exact chat_template.jinja layout:
    #   [gMASK]<sop><|user|>\n<|begin_of_image|>[IMAGE TOKENS]<|end_of_image|>Text Recognition:<|assistant|>\n
    prefix_str = "[gMASK]<sop><|user|>\n<|begin_of_image|>"
    suffix_str = f"<|end_of_image|>{task_prompt}<|assistant|>\n"
    prefix_ids = tok.encode(prefix_str, add_special_tokens=False).ids
    suffix_ids = tok.encode(suffix_str, add_special_tokens=False).ids
    return prefix_ids, suffix_ids


def decode_ids_file(tok: Tokenizer, path: str) -> tuple[list[int], str]:
    with open(path, "r", encoding="utf-8") as f:
        ids = [int(x) for x in f.read().strip().split() if x]
    # Strip trailing EOS
    clean = [t for t in ids if t not in (59246, 59253)]
    return ids, tok.decode(clean, skip_special_tokens=True)


def main() -> None:
    tok = Tokenizer.from_file(TOK_PATH)
    prefix_ids, suffix_ids = build_prompt_ids(tok, "Text Recognition:")
    print(f"Prompt prefix IDs ({len(prefix_ids)}): {prefix_ids}")
    print(f"Prompt suffix IDs ({len(suffix_ids)}): {suffix_ids}")

    H, W = 896, 896
    with tempfile.TemporaryDirectory() as td:
        img_png = os.path.join(td, "doc.png")
        rgb_bin = os.path.join(td, "doc.rgb")
        rgb = render_document_image(H, W, save_path=img_png)
        rgb.tofile(rgb_bin)

        cmd = [
            CLI_BIN,
            "--model", MODEL_PATH,
            "--rgb", rgb_bin,
            "--h", str(H),
            "--w", str(W),
            "--prefix", ",".join(map(str, prefix_ids)),
            "--suffix", ",".join(map(str, suffix_ids)),
            "--max-tokens", "512",
            "--compare-all",
            "--out-dir", td,
        ]
        print("\nRunning glm_ocr_cli --compare-all...\n")
        subprocess.run(cmd, check=True)

        modes = [
            ("BF16 Standard",           "bf16_std"),
            ("BF16 + MTP-3",            "bf16_mtp3"),
            ("BF16-Vis + MXFP8-Dec+M3", "bf16v_mxd_mtp3"),
            ("Full MXFP8 + MTP-3",      "full_mx_mtp3"),
        ]
        ref_text = None
        for name, slug in modes:
            p = os.path.join(td, f"ids_{slug}.txt")
            if not os.path.exists(p):
                continue
            ids, text = decode_ids_file(tok, p)
            if ref_text is None:
                ref_text = text
            print(f"\n==================== {name} ({len(ids)} tokens) ====================")
            print(text)
            if slug != "bf16_std":
                same = (text == ref_text)
                print(f"--> Text exact match vs BF16 Standard: {same}")


if __name__ == "__main__":
    main()
