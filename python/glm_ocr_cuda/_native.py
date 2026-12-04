"""Low-level ctypes bindings for glmocr_cuda.dll / libglmocr_cuda.so."""

from __future__ import annotations

import ctypes
import os
from pathlib import Path


PREC_MXFP8 = 0
PREC_BF16  = 1
PREC_BOTH  = 2


class GlmOcrStats(ctypes.Structure):
    _fields_ = [
        ("n_vis_tokens",        ctypes.c_int32),
        ("prompt_len",          ctypes.c_int32),
        ("generated_tokens",    ctypes.c_int32),
        ("mtp_verify_steps",    ctypes.c_int32),
        ("mtp_total_drafts",    ctypes.c_int32),
        ("mtp_accepted_drafts", ctypes.c_int32),
        ("vision_ms",           ctypes.c_double),
        ("prefill_ms",          ctypes.c_double),
        ("decode_ms",           ctypes.c_double),
        ("total_ms",            ctypes.c_double),
        ("decode_tok_per_sec",  ctypes.c_double),
        ("weights_vram_mb",     ctypes.c_double),
        ("kv_vram_mb",          ctypes.c_double),
    ]


def _add_cuda_dll_dirs() -> None:
    if os.name != "nt":
        return
    candidates = []
    cuda_path = os.environ.get("CUDA_PATH")
    if cuda_path:
        candidates.append(Path(cuda_path) / "bin")
        candidates.append(Path(cuda_path) / "bin" / "x64")
    for p in Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA").glob("v*/bin"):
        candidates.append(p)
        if (p / "x64").is_dir():
            candidates.append(p / "x64")
    for d in candidates:
        if d.is_dir():
            try:
                os.add_dll_directory(str(d))
            except OSError:
                pass


def _find_library() -> Path:
    env_path = os.environ.get("GLMOCR_CUDA_LIB")
    if env_path and Path(env_path).is_file():
        return Path(env_path)

    lib_name = "glmocr_cuda.dll" if os.name == "nt" else "libglmocr_cuda.so"
    pkg_dir = Path(__file__).resolve().parent
    repo_root = pkg_dir.parent.parent
    candidates = [
        pkg_dir / lib_name,
        repo_root / "build" / lib_name,
        repo_root / "build" / "Release" / lib_name,
    ]
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(
        f"Cannot locate {lib_name}. Build target `glmocr_cuda` first or set GLMOCR_CUDA_LIB."
    )


def load_library() -> ctypes.CDLL:
    _add_cuda_dll_dirs()
    lib_path = _find_library()
    if os.name == "nt":
        try:
            os.add_dll_directory(str(lib_path.parent))
        except OSError:
            pass
    lib = ctypes.CDLL(str(lib_path))

    lib.glmocr_create.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_int32]
    lib.glmocr_create.restype  = ctypes.c_void_p

    lib.glmocr_destroy.argtypes = [ctypes.c_void_p]
    lib.glmocr_destroy.restype  = None

    lib.glmocr_weights_vram_mb.argtypes = [ctypes.c_void_p]
    lib.glmocr_weights_vram_mb.restype  = ctypes.c_double

    lib.glmocr_kv_vram_mb.argtypes = [ctypes.c_void_p]
    lib.glmocr_kv_vram_mb.restype  = ctypes.c_double

    lib.glmocr_generate_ocr.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.POINTER(ctypes.c_int32),
        ctypes.c_int32,
        ctypes.POINTER(GlmOcrStats),
    ]
    lib.glmocr_generate_ocr.restype = ctypes.c_int32

    lib.glmocr_last_error.argtypes = [ctypes.c_void_p]
    lib.glmocr_last_error.restype  = ctypes.c_char_p

    lib.glmocr_global_last_error.argtypes = []
    lib.glmocr_global_last_error.restype  = ctypes.c_char_p

    return lib
