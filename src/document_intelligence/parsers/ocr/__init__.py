"""Provider-independent OCR interfaces and adapters."""

from document_intelligence.parsers.ocr.base import (
    BoundingBox,
    OCRDependencyError,
    OCREngine,
    OCREngineError,
    OCRInputError,
    OCRPageImage,
    OCRResult,
    OCRTextRegion,
    normalize_ocr_text,
    recognize_pending_pages,
)
from document_intelligence.parsers.ocr.paddleocr import PaddleOCREngine
from document_intelligence.parsers.ocr.tesseract import TesseractOCREngine

__all__ = [
    "BoundingBox",
    "OCRDependencyError",
    "OCREngine",
    "OCREngineError",
    "OCRInputError",
    "OCRPageImage",
    "OCRResult",
    "OCRTextRegion",
    "PaddleOCREngine",
    "TesseractOCREngine",
    "normalize_ocr_text",
    "recognize_pending_pages",
]