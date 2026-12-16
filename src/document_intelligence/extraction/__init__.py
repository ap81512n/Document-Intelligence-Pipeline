"""PDF classification and extraction support."""

from document_intelligence.extraction.document_classifier import DocumentClassifier
from document_intelligence.extraction.models import (
    ClassificationThresholds,
    DocumentClassification,
    DocumentClassificationResult,
    ImageStatistics,
    PageClassification,
    ProcessingRoute,
    TextStatistics,
)
from document_intelligence.extraction.pdf_utils import (
    PDFInspectionError,
    get_page_count,
    get_page_image_statistics,
    get_page_text_statistics,
    inspect_pdf,
    open_pdf_document,
)

__all__ = [
    "ClassificationThresholds",
    "DocumentClassification",
    "DocumentClassificationResult",
    "DocumentClassifier",
    "ImageStatistics",
    "PDFInspectionError",
    "PageClassification",
    "ProcessingRoute",
    "TextStatistics",
    "get_page_count",
    "get_page_image_statistics",
    "get_page_text_statistics",
    "inspect_pdf",
    "open_pdf_document",
]