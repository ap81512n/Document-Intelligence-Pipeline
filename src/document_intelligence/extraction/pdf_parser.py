"""Native PDF text extraction using PyMuPDF."""

# PyMuPDF 1.x exposes several runtime methods without type annotations.
# mypy: disable-error-code="no-untyped-call"

import re
from pathlib import Path

import pymupdf

from document_intelligence.extraction.document_classifier import DocumentClassifier
from document_intelligence.extraction.models import (
    DocumentClassification,
    ExtractionMethod,
    ParsedDocument,
    ParsedPage,
    route_for_classification,
)
from document_intelligence.extraction.pdf_utils import (
    get_page_count,
    get_page_image_statistics,
    get_text_statistics,
    open_pdf_document,
)


class PDFParser:
    """Extract selectable PDF text without invoking OCR."""

    def __init__(self, classifier: DocumentClassifier | None = None) -> None:
        self.classifier = classifier if classifier is not None else DocumentClassifier()

    def parse(self, source: Path | str) -> ParsedDocument:
        """Parse native text and return pages plus any OCR work still required."""
        source_path = Path(source)
        parsed_pages: list[ParsedPage] = []

        with open_pdf_document(source_path) as document:
            for page_number in range(1, get_page_count(document) + 1):
                page: pymupdf.Page = document.load_page(page_number - 1)
                raw_text = page.get_text("text", sort=True)
                text_statistics = get_text_statistics(raw_text)
                image_statistics = get_page_image_statistics(page)
                classification = self.classifier.classify_page(
                    page_number,
                    text_statistics,
                    image_statistics,
                )
                normalized_text = self._normalize_whitespace(raw_text)
                requires_ocr = classification.classification in {
                    DocumentClassification.SCANNED,
                    DocumentClassification.MIXED,
                }
                page_warnings = self._page_warnings(
                    classification.classification,
                    normalized_text,
                )
                parsed_pages.append(
                    ParsedPage(
                        page_number=page_number,
                        source_path=source_path,
                        classification=classification.classification,
                        route=classification.route,
                        text_statistics=text_statistics,
                        image_statistics=image_statistics,
                        extraction_method=ExtractionMethod.NATIVE_PDF,
                        text=normalized_text,
                        warnings=page_warnings,
                        requires_ocr=requires_ocr,
                    )
                )

        page_classes = {page.classification for page in parsed_pages}
        document_classification = (
            next(iter(page_classes))
            if len(page_classes) == 1
            else DocumentClassification.MIXED
        )
        pending_ocr_pages = tuple(page.page_number for page in parsed_pages if page.requires_ocr)
        document_warnings = tuple(
            f"Page {page.page_number}: {warning}"
            for page in parsed_pages
            for warning in page.warnings
        )
        return ParsedDocument(
            source_path=source_path,
            extraction_method=ExtractionMethod.NATIVE_PDF,
            classification=document_classification,
            route=route_for_classification(document_classification),
            page_count=len(parsed_pages),
            pages=tuple(parsed_pages),
            warnings=document_warnings,
            pending_ocr_pages=pending_ocr_pages,
        )

    @staticmethod
    def _normalize_whitespace(text: str) -> str:
        """Normalize line endings and horizontal whitespace while preserving paragraphs."""
        normalized_lines = [
            re.sub(r"[\t\f\v ]+", " ", line).strip()
            for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        ]
        normalized_text = "\n".join(normalized_lines)
        return re.sub(r"\n{3,}", "\n\n", normalized_text).strip()

    @staticmethod
    def _page_warnings(
        classification: DocumentClassification,
        text: str,
    ) -> tuple[str, ...]:
        """Build actionable warnings without treating blank pages as OCR work."""
        if classification is DocumentClassification.SCANNED:
            return ("No native text detected; page requires OCR.",)
        if classification is DocumentClassification.MIXED:
            return ("Raster content may contain text that requires OCR.",)
        if not text:
            return ("No selectable text detected on this page.",)
        return ()