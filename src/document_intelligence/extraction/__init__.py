"""PDF classification and extraction support."""

from document_intelligence.extraction.document_classifier import DocumentClassifier
from document_intelligence.extraction.models import (
    ClassificationThresholds,
    DocumentClassification,
    DocumentClassificationResult,
    ExtractionMethod,
    ImageStatistics,
    PageClassification,
    ParsedDocument,
    ParsedPage,
    ProcessingRoute,
    TextStatistics,
)
from document_intelligence.extraction.pdf_parser import PDFParser
from document_intelligence.extraction.pdf_utils import (
    PDFInspectionError,
    get_page_count,
    get_page_image_statistics,
    get_page_text_statistics,
    get_text_statistics,
    inspect_pdf,
    open_pdf_document,
)

__all__ = [
    "ClassificationThresholds",
    "DocumentClassification",
    "DocumentClassificationResult",
    "DocumentClassifier",
    "ExtractionMethod",
    "ImageStatistics",
    "PDFInspectionError",
    "PageClassification",
    "ParsedDocument",
    "ParsedPage",
    "PDFParser",
    "ProcessingRoute",
    "TextStatistics",
    "get_page_count",
    "get_page_image_statistics",
    "get_page_text_statistics",
    "get_text_statistics",
    "inspect_pdf",
    "open_pdf_document",
]