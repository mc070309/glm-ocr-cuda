"""High-level zero-PyTorch Python API for glm-ocr-cuda (Blackwell sm_120 MXFP8 + Native Layer-16 MTP)."""

from __future__ import annotations

import ctypes
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, Union

import numpy as np
from PIL import Image
from tokenizers import Tokenizer

from ._native import (
    PREC_BF16,
    PREC_BOTH,
    PREC_MXFP8,
    GlmOcrStats,
    load_library,
)

ImageInput = Union[str, Path, Image.Image, np.ndarray]

_EOS_IDS = (59246, 59253)


@dataclass
class OcrResult:
    text: str
    token_ids: list[int]
    width: int
    height: int
    n_vis_tokens: int
    prompt_len: int
    generated_tokens: int
    vision_ms: float
    prefill_ms: float
    decode_ms: float
    gpu_total_ms: float
    e2e_ms: float
    decode_tok_per_sec: float
    mtp_verify_steps: int
    mtp_total_drafts: int
    mtp_accepted_drafts: int

    @property
    def avg_tokens_per_step(self) -> float:
        if self.mtp_verify_steps <= 0:
            return 1.0
        return (self.mtp_accepted_drafts + self.mtp_verify_steps) / self.mtp_verify_steps

    @property
    def mtp_accept_rate(self) -> float:
        if self.mtp_total_drafts <= 0:
            return 0.0
        return self.mtp_accepted_drafts / self.mtp_total_drafts


def smart_resize(
    height: int,
    width: int,
    factor: int = 28,
    min_pixels: int = 12544,
    max_pixels: int = 1568000,
) -> tuple[int, int]:
    """Resize (H, W) to exact multiples of `factor` (28 = patch 14 * merge 2), preserving aspect ratio."""
    h_bar = max(factor, round(height / factor) * factor)
    w_bar = max(factor, round(width / factor) * factor)
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((height * width) / max_pixels)
        h_bar = max(factor, math.floor(height / beta / factor) * factor)
        w_bar = max(factor, math.floor(width / beta / factor) * factor)
    elif h_bar * w_bar < min_pixels:
        beta = math.sqrt(min_pixels / (height * width))
        h_bar = max(factor, math.ceil(height * beta / factor) * factor)
        w_bar = max(factor, math.ceil(width * beta / factor) * factor)
    return int(h_bar), int(w_bar)


class GlmOcrEngine:
    """Blackwell sm_120 CUDA C++ inference engine for zai-org/GLM-OCR.

    Defaults to `precision="mxfp8"` (~1.4 GB weights VRAM) and `mtp_k=3` (Native Layer-16 MTP).
    """

    def __init__(
        self,
        model_dir: str | Path,
        precision: Literal["mxfp8", "bf16", "both"] = "mxfp8",
        max_seq_len: int = 4096,
    ) -> None:
        model_dir = Path(model_dir)
        safetensors_path = model_dir / "model.safetensors" if model_dir.is_dir() else model_dir
        tok_path = (model_dir if model_dir.is_dir() else model_dir.parent) / "tokenizer.json"

        if not safetensors_path.is_file():
            raise FileNotFoundError(f"model.safetensors not found at {safetensors_path}")
        if not tok_path.is_file():
            raise FileNotFoundError(f"tokenizer.json not found at {tok_path}")

        self._precision = precision.lower()
        prec_map = {"mxfp8": PREC_MXFP8, "bf16": PREC_BF16, "both": PREC_BOTH}
        if self._precision not in prec_map:
            raise ValueError(f"precision must be one of {list(prec_map)}, got {precision!r}")

        self._lib = load_library()
        self._tokenizer = Tokenizer.from_file(str(tok_path))

        handle = self._lib.glmocr_create(
            str(safetensors_path).encode("utf-8"),
            prec_map[self._precision],
            int(max_seq_len),
        )
        if not handle:
            err = self._lib.glmocr_global_last_error()
            raise RuntimeError(f"Failed to load GLM-OCR: {err.decode('utf-8', 'replace') if err else 'unknown'}")
        self._handle = handle
        self._prompt_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    @property
    def weights_vram_mb(self) -> float:
        return float(self._lib.glmocr_weights_vram_mb(self._handle))

    @property
    def kv_vram_mb(self) -> float:
        return float(self._lib.glmocr_kv_vram_mb(self._handle))

    def _get_prompt_ids(self, prompt: str) -> tuple[np.ndarray, np.ndarray]:
        cached = self._prompt_cache.get(prompt)
        if cached is not None:
            return cached
        pre_ids = self._tokenizer.encode("[gMASK]<sop><|user|>\n<|begin_of_image|>", add_special_tokens=False).ids
        suf_ids = self._tokenizer.encode(f"<|end_of_image|>{prompt}<|assistant|>\n", add_special_tokens=False).ids
        pair = (np.asarray(pre_ids, dtype=np.int32), np.asarray(suf_ids, dtype=np.int32))
        self._prompt_cache[prompt] = pair
        return pair

    @staticmethod
    def _prepare_rgb(image: ImageInput, max_pixels: int) -> np.ndarray:
        if isinstance(image, (str, Path)):
            pil_img = Image.open(image).convert("RGB")
        elif isinstance(image, Image.Image):
            pil_img = image.convert("RGB")
        elif isinstance(image, np.ndarray):
            if image.ndim != 3 or image.shape[2] != 3:
                raise ValueError(f"Expected [H, W, 3] RGB array, got shape {image.shape}")
            arr = np.ascontiguousarray(image, dtype=np.uint8)
            h, w, _ = arr.shape
            if h % 28 == 0 and w % 28 == 0 and h * w <= max_pixels:
                return arr
            pil_img = Image.fromarray(arr, mode="RGB")
        else:
            raise TypeError(f"Unsupported image input type: {type(image)}")

        w, h = pil_img.size
        nh, nw = smart_resize(h, w, factor=28, max_pixels=max_pixels)
        if (nh, nw) != (h, w):
            pil_img = pil_img.resize((nw, nh), Image.Resampling.BICUBIC)
        return np.ascontiguousarray(np.asarray(pil_img, dtype=np.uint8))

    def ocr(
        self,
        image: ImageInput,
        prompt: str = "Text Recognition:",
        max_new_tokens: int = 1024,
        mtp_k: int = 3,
        use_mxfp8_vision: bool | None = None,
        use_mxfp8_decoder: bool | None = None,
        max_pixels: int = 1568000,
    ) -> OcrResult:
        """Run end-to-end OCR on an image path, PIL Image, or RGB numpy array."""
        t0 = time.perf_counter()
        rgb = self._prepare_rgb(image, max_pixels=max_pixels)
        h, w, _ = rgb.shape
        pre_ids, suf_ids = self._get_prompt_ids(prompt)

        default_mx = self._precision != "bf16"
        mx_v = default_mx if use_mxfp8_vision is None else bool(use_mxfp8_vision)
        mx_d = default_mx if use_mxfp8_decoder is None else bool(use_mxfp8_decoder)

        out_buf = np.empty(max_new_tokens, dtype=np.int32)
        stats = GlmOcrStats()

        n_gen = self._lib.glmocr_generate_ocr(
            self._handle,
            rgb.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            int(h),
            int(w),
            pre_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(pre_ids.size),
            suf_ids.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(suf_ids.size),
            int(max_new_tokens),
            int(mx_v),
            int(mx_d),
            int(mtp_k),
            out_buf.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            int(max_new_tokens),
            ctypes.byref(stats),
        )
        if n_gen < 0:
            err = self._lib.glmocr_last_error(self._handle)
            raise RuntimeError(f"glmocr_generate_ocr failed: {err.decode('utf-8', 'replace') if err else 'unknown'}")

        ids = out_buf[:n_gen].tolist()
        clean_ids = [t for t in ids if t not in _EOS_IDS]
        text = self._tokenizer.decode(clean_ids, skip_special_tokens=True)
        e2e_ms = (time.perf_counter() - t0) * 1000.0

        return OcrResult(
            text=text,
            token_ids=ids,
            width=w,
            height=h,
            n_vis_tokens=stats.n_vis_tokens,
            prompt_len=stats.prompt_len,
            generated_tokens=n_gen,
            vision_ms=stats.vision_ms,
            prefill_ms=stats.prefill_ms,
            decode_ms=stats.decode_ms,
            gpu_total_ms=stats.total_ms,
            e2e_ms=e2e_ms,
            decode_tok_per_sec=stats.decode_tok_per_sec,
            mtp_verify_steps=stats.mtp_verify_steps,
            mtp_total_drafts=stats.mtp_total_drafts,
            mtp_accepted_drafts=stats.mtp_accepted_drafts,
        )

    def close(self) -> None:
        if getattr(self, "_handle", None):
            self._lib.glmocr_destroy(self._handle)
            self._handle = None

    def __del__(self) -> None:
        self.close()

    def __enter__(self) -> "GlmOcrEngine":
        return self

    def __exit__(self, *args) -> None:
        self.close()
