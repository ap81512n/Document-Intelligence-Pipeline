"""Shared OCR models, errors and provider interface."""

from __future__ import annotations

import re
from collections.abc import Iterable
from typing import TYPE_CHECKING, Protocol

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from document_intelligence.extraction.models import ParsedDocument

if TYPE_CHECKING:
    from document_intelligence.processing.image_preprocessor import ImagePreprocessor


def normalize_ocr_text(text: str) -> str:
    """Normalize line endings and whitespace while preserving line boundaries."""
    lines = [
        re.sub(r"\s+", " ", line).strip()
        for line in text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    ]
    return re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()


class OCRInputError(ValueError):
    """Raised when OCR input pages are missing, malformed or duplicated."""


class OCREngineError(RuntimeError):
    """Raised when an installed OCR provider cannot process an input image."""


class OCRDependencyError(OCREngineError):
    """Raised when an optional OCR package or its native runtime is unavailable."""


class OCRPageImage(BaseModel):
    """Rasterized PDF page passed to an OCR engine; boxes use pixel coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_number: int = Field(ge=1)
    image_bytes: bytes = Field(min_length=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    image_format: str = "png"


class BoundingBox(BaseModel):
    """Top-left-origin pixel bounds; right and bottom edges are exclusive."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x0: float = Field(ge=0.0)
    y0: float = Field(ge=0.0)
    x1: float = Field(ge=0.0)
    y1: float = Field(ge=0.0)

    @model_validator(mode="after")
    def validate_ordered_edges(self) -> BoundingBox:
        """Reject inverted bounding boxes."""
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("bounding-box right/bottom edges must not precede left/top")
        return self


class OCRTextRegion(BaseModel):
    """Recognized text and its location, with confidence when provided."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(min_length=1)
    bounding_box: BoundingBox
    confidence: float | None = Field(default=None, ge=0.0, le=100.0)

    @field_validator("text")
    @classmethod
    def normalize_region_text(cls, value: str) -> str:
        """Normalize whitespace consistently for every provider."""
        return normalize_ocr_text(value)


class OCRResult(BaseModel):
    """Standard result returned by every OCR provider."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_number: int = Field(ge=1)
    image_width: int = Field(gt=0)
    image_height: int = Field(gt=0)
    text: str
    regions: tuple[OCRTextRegion, ...] = ()
    confidence: float | None = Field(default=None, ge=0.0, le=100.0)
    warnings: tuple[str, ...] = ()

    @model_validator(mode="before")
    @classmethod
    def normalize_result_text(cls, value: object) -> object:
        """Normalize provider text before validating the shared output model."""
        if isinstance(value, dict) and isinstance(value.get("text"), str):
            value = {**value, "text": normalize_ocr_text(value["text"])}
        return value

    @model_validator(mode="after")
    def validate_regions_within_image(self) -> OCRResult:
        """Reject provider boxes outside the image coordinate space."""
        for region in self.regions:
            box = region.bounding_box
            if box.x1 > self.image_width or box.y1 > self.image_height:
                raise ValueError("OCR bounding box exceeds image dimensions")
        return self


class OCREngine(Protocol):
    """Provider-independent interface implemented by OCR engine adapters."""

    def recognize(self, page_image: OCRPageImage) -> OCRResult:
        """Recognize text in one rasterized PDF page."""
        ...


def recognize_pending_pages(
    document: ParsedDocument,
    page_images: Iterable[OCRPageImage],
    engine: OCREngine,
    preprocessor: ImagePreprocessor | None = None,
) -> tuple[OCRResult, ...]:
    """Run OCR only for parsed pages explicitly marked as pending.

    ``page_images`` may include all document pages. Images for pages not in the
    document's OCR backlog are ignored. Every pending page must have exactly one
    supplied image.
    """
    images_by_page: dict[int, OCRPageImage] = {}
    for page_image in page_images:
        if page_image.page_number in images_by_page:
            raise OCRInputError(f"Duplicate page image for page {page_image.page_number}")
        images_by_page[page_image.page_number] = page_image

    pending_images: list[OCRPageImage] = []
    for page_number in document.pending_ocr_pages:
        pending_image = images_by_page.get(page_number)
        if pending_image is None:
            raise OCRInputError(f"Missing image for pending OCR page {page_number}")
        pending_images.append(pending_image)

    results: list[OCRResult] = []
    for page_image in pending_images:
        processed_image = preprocessor.preprocess(page_image) if preprocessor else None
        ocr_input = (
            processed_image.as_ocr_page_image() if processed_image is not None else page_image
        )
        result = engine.recognize(ocr_input)
        if result.page_number != page_image.page_number:
            raise OCREngineError(
                f"OCR engine returned page {result.page_number} for input page "
                f"{page_image.page_number}"
            )
        if processed_image is not None:
            result = processed_image.map_result_to_original(result)
        results.append(result)
    return tuple(results)