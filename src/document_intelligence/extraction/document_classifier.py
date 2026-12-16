"""Classify PDF pages and choose appropriate extraction routes."""

from pathlib import Path

from document_intelligence.extraction.models import (
    ClassificationThresholds,
    DocumentClassification,
    DocumentClassificationResult,
    ImageStatistics,
    PageClassification,
    TextStatistics,
    route_for_classification,
)
from document_intelligence.extraction.pdf_utils import inspect_pdf


class DocumentClassifier:
    """Classify digital, scanned and mixed PDF content for downstream processors."""

    def __init__(
        self,
        thresholds: ClassificationThresholds | None = None,
        *,
        min_text_characters: int | None = None,
        min_image_area_ratio: float | None = None,
    ) -> None:
        if thresholds is not None and (
            min_text_characters is not None or min_image_area_ratio is not None
        ):
            raise ValueError("Pass either thresholds or individual threshold values")

        self.thresholds = thresholds or ClassificationThresholds(
            min_text_characters=(
                20 if min_text_characters is None else min_text_characters
            ),
            min_image_area_ratio=(
                0.25 if min_image_area_ratio is None else min_image_area_ratio
            ),
        )

    def classify_document(self, source: Path | str) -> DocumentClassificationResult:
        """Inspect a PDF and return the shared downstream processing contract."""
        inspection = inspect_pdf(source)
        if inspection.source_path is None:
            raise ValueError("Document classification requires a filesystem path")

        page_classifications = tuple(
            self._classify_page(page.page_number, page.text_statistics, page.image_statistics)
            for page in inspection.pages
        )
        page_classes = {page.classification for page in page_classifications}
        document_classification = (
            next(iter(page_classes))
            if len(page_classes) == 1
            else DocumentClassification.MIXED
        )

        return DocumentClassificationResult(
            source_path=inspection.source_path,
            classification=document_classification,
            route=route_for_classification(document_classification),
            page_count=inspection.page_count,
            pages=page_classifications,
        )

    def classify(self, source: Path | str) -> DocumentClassificationResult:
        """Alias for :meth:`classify_document`."""
        return self.classify_document(source)

    def _classify_page(
        self,
        page_number: int,
        text_statistics: TextStatistics,
        image_statistics: ImageStatistics,
    ) -> PageClassification:
        """Classify a page from its selectable text and raster coverage."""
        has_text = (
            text_statistics.non_whitespace_character_count > 0
            and text_statistics.non_whitespace_character_count
            >= self.thresholds.min_text_characters
        )
        has_significant_image = (
            image_statistics.image_area_ratio >= self.thresholds.min_image_area_ratio
        )

        if has_text and has_significant_image:
            classification = DocumentClassification.MIXED
        elif has_text:
            classification = DocumentClassification.DIGITAL
        elif has_significant_image:
            classification = DocumentClassification.SCANNED
        else:
            classification = DocumentClassification.UNKNOWN

        return PageClassification(
            page_number=page_number,
            classification=classification,
            route=route_for_classification(classification),
            text_statistics=text_statistics,
            image_statistics=image_statistics,
        )