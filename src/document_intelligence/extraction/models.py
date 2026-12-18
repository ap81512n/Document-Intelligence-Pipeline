"""Shared document classification and processing-route contracts."""

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class DocumentClassification(StrEnum):
    """Content characteristics detected in a PDF page or document."""

    DIGITAL = "digital"
    SCANNED = "scanned"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class ProcessingRoute(StrEnum):
    """Extraction strategy selected for a document or page."""

    PDF = "pdf"
    OCR = "ocr"
    HYBRID = "hybrid"


class ExtractionMethod(StrEnum):
    """Method that produced the text currently present in a parsed page."""

    NATIVE_PDF = "native_pdf"
    OCR = "ocr"
    HYBRID = "hybrid"
    VISION = "vision"


def route_for_classification(classification: DocumentClassification) -> ProcessingRoute:
    """Map a detected content class to a supported downstream processor."""
    if classification is DocumentClassification.DIGITAL:
        return ProcessingRoute.PDF
    if classification is DocumentClassification.SCANNED:
        return ProcessingRoute.OCR
    return ProcessingRoute.HYBRID


class ClassificationThresholds(BaseModel):
    """Tunable minimum text and image coverage used for classification."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    min_text_characters: int = Field(default=20, ge=0)
    min_image_area_ratio: float = Field(default=0.25, gt=0.0, le=1.0)


class TextStatistics(BaseModel):
    """Selectable text statistics for one PDF page."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    character_count: int = Field(ge=0)
    non_whitespace_character_count: int = Field(ge=0)
    word_count: int = Field(ge=0)


class ImageStatistics(BaseModel):
    """Raster image coverage statistics for one PDF page."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image_count: int = Field(ge=0)
    image_area_points: float = Field(ge=0.0)
    page_area_points: float = Field(gt=0.0)
    image_area_ratio: float = Field(ge=0.0, le=1.0)


class PageClassification(BaseModel):
    """Classification and selected route for a single 1-based PDF page."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_number: int = Field(ge=1)
    classification: DocumentClassification
    route: ProcessingRoute
    text_statistics: TextStatistics
    image_statistics: ImageStatistics

    @model_validator(mode="after")
    def route_matches_classification(self) -> "PageClassification":
        """Ensure the selected processor matches the page classification."""
        if self.route is not route_for_classification(self.classification):
            raise ValueError("route does not match page classification")
        return self


class DocumentClassificationResult(BaseModel):
    """Shared downstream contract for document-level PDF processing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_path: Path
    classification: DocumentClassification
    route: ProcessingRoute
    page_count: int = Field(ge=1)
    pages: tuple[PageClassification, ...]

    @model_validator(mode="after")
    def validate_classification_contract(self) -> "DocumentClassificationResult":
        """Keep page ordering, count and the document route internally consistent."""
        if self.page_count != len(self.pages):
            raise ValueError("page_count must match the number of page classifications")
        if tuple(page.page_number for page in self.pages) != tuple(
            range(1, self.page_count + 1)
        ):
            raise ValueError("page classifications must be ordered and cover every page")

        page_classes = {page.classification for page in self.pages}
        expected_classification = (
            next(iter(page_classes))
            if len(page_classes) == 1
            else DocumentClassification.MIXED
        )
        if self.classification is not expected_classification:
            raise ValueError("document classification does not match its page classifications")
        if self.route is not route_for_classification(self.classification):
            raise ValueError("route does not match document classification")
        return self


class ParsedPage(PageClassification):
    """Normalized text and provenance for one parsed PDF page."""

    extraction_method: ExtractionMethod
    text: str
    warnings: tuple[str, ...] = ()
    requires_ocr: bool = False
    source_path: Path | None = None
    transcription_verified: bool = True
    structured_data: dict[str, object] | None = None
    provider: str | None = None
    model: str | None = None

    @model_validator(mode="after")
    def validate_ocr_requirement(self) -> "ParsedPage":
        """Keep pending OCR flags aligned with native-page classification."""
        expected = (
            self.extraction_method is ExtractionMethod.NATIVE_PDF
            and self.classification
            in {
                DocumentClassification.SCANNED,
                DocumentClassification.MIXED,
            }
        )
        if self.requires_ocr is not expected:
            raise ValueError("requires_ocr does not match extraction method and classification")
        return self


class ParsedDocument(BaseModel):
    """Standardized native-text parse output consumed by downstream processors."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source_path: Path
    extraction_method: ExtractionMethod
    classification: DocumentClassification
    route: ProcessingRoute
    page_count: int = Field(ge=1)
    pages: tuple[ParsedPage, ...]
    warnings: tuple[str, ...] = ()
    pending_ocr_pages: tuple[int, ...] = ()

    @model_validator(mode="after")
    def validate_parsed_document(self) -> "ParsedDocument":
        """Ensure page provenance and the OCR queue match the parsed pages."""
        if self.page_count != len(self.pages):
            raise ValueError("page_count must match the number of parsed pages")
        if tuple(page.page_number for page in self.pages) != tuple(
            range(1, self.page_count + 1)
        ):
            raise ValueError("parsed pages must be ordered and cover every page")

        page_classes = {page.classification for page in self.pages}
        expected_classification = (
            next(iter(page_classes))
            if len(page_classes) == 1
            else DocumentClassification.MIXED
        )
        if self.classification is not expected_classification:
            raise ValueError("document classification does not match parsed pages")
        if self.route is not route_for_classification(self.classification):
            raise ValueError("route does not match document classification")

        expected_pending_pages = tuple(
            page.page_number for page in self.pages if page.requires_ocr
        )
        if self.pending_ocr_pages != expected_pending_pages:
            raise ValueError("pending_ocr_pages must match pages that require OCR")
        return self