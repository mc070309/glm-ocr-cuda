"""glm_ocr_cuda — Blackwell sm_120 MXFP8 + Native Layer-16 MTP inference engine for zai-org/GLM-OCR."""

from .engine import GlmOcrEngine, OcrResult, smart_resize

__all__ = ["GlmOcrEngine", "OcrResult", "smart_resize"]
__version__ = "0.1.0"
