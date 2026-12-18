"""Canonical document and layout schemas shared across extraction methods."""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from enum import StrEnum
from pathlib import Path
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict, Field, model_validator

from document_intelligence.extraction.models import (
    DocumentClassification,
    ExtractionMethod,
    ParsedDocument,
    ParsedPage,
    ProcessingRoute,
    route_for_classification,
)

if TYPE_CHECKING:
    from document_intelligence.parsers.ocr.base import OCRResult


class CoordinateUnit(StrEnum):
    """Units used by stored page coordinates."""

    PDF_POINTS = "pdf_points"
    IMAGE_PIXELS = "image_pixels"


class LayoutElementType(StrEnum):
    """Recognized semantic structure in a document page."""

    HEADING = "heading"
    PARAGRAPH = "paragraph"
    TABLE = "table"
    TABLE_ROW = "table_row"
    LIST_ITEM = "list_item"
    HEADER = "header"
    FOOTER = "footer"
    OTHER = "other"


class LayoutCoordinates(BaseModel):
    """Axis-aligned page coordinates with an explicit unit and origin."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    x0: float = Field(ge=0.0)
    y0: float = Field(ge=0.0)
    x1: float = Field(ge=0.0)
    y1: float = Field(ge=0.0)
    unit: CoordinateUnit

    @model_validator(mode="after")
    def validate_ordered_edges(self) -> LayoutCoordinates:
        if self.x1 < self.x0 or self.y1 < self.y0:
            raise ValueError("coordinate edges must be ordered left-to-right and top-to-bottom")
        return self


class TextBlock(BaseModel):
    """Text with both normalized content and its original page transcription."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    block_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    reading_order: int = Field(ge=0)
    element_type: LayoutElementType
    text: str
    original_text: str
    extraction_method: ExtractionMethod
    coordinates: LayoutCoordinates | None = None
    source_start: int = Field(ge=0)
    source_end: int = Field(ge=0)

    @model_validator(mode="after")
    def validate_source_range(self) -> TextBlock:
        """Ensure page offsets describe a valid half-open source range."""
        if self.source_end < self.source_start:
            raise ValueError("source_end must be at least source_start")
        if self.source_end - self.source_start != len(self.original_text):
            raise ValueError("source offsets must cover the exact original_text range")
        return self


class LayoutElement(BaseModel):
    """Semantic layout grouping that points to one or more text blocks."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    element_id: str = Field(min_length=1)
    page_number: int = Field(ge=1)
    reading_order: int = Field(ge=0)
    element_type: LayoutElementType
    block_ids: tuple[str, ...] = ()
    coordinates: LayoutCoordinates | None = None


class DocumentPage(ParsedPage):
    """Canonical page retaining shared extraction fields and layout structure."""

    text_blocks: tuple[TextBlock, ...] = ()
    layout_elements: tuple[LayoutElement, ...] = ()
    removed_repeated_headers: tuple[str, ...] = ()

    @classmethod
    def from_ocr_result(
        cls,
        source_page: ParsedPage,
        result: OCRResult,
    ) -> DocumentPage:
        """Adapt OCR output into the canonical page/block representation."""
        if source_page.page_number != result.page_number:
            raise ValueError("OCR result page must match its source classification page")
        from document_intelligence.extraction.pdf_utils import get_text_statistics

        blocks: list[TextBlock] = []
        search_offset = 0
        for reading_order, region in enumerate(result.regions):
            start = result.text.find(region.text, search_offset)
            if start < 0:
                start = search_offset
            end = min(len(result.text), start + len(region.text))
            if start >= len(result.text) or end <= start:
                continue
            search_offset = end
            block_id = f"page-{result.page_number}-ocr-{reading_order + 1}"
            coordinates = LayoutCoordinates(
                x0=region.bounding_box.x0,
                y0=region.bounding_box.y0,
                x1=region.bounding_box.x1,
                y1=region.bounding_box.y1,
                unit=CoordinateUnit.IMAGE_PIXELS,
            )
            blocks.append(
                TextBlock(
                    block_id=block_id,
                    page_number=result.page_number,
                    reading_order=len(blocks),
                    element_type=LayoutElementType.PARAGRAPH,
                    text=region.text,
                    original_text=region.text,
                    extraction_method=ExtractionMethod.OCR,
                    coordinates=coordinates,
                    source_start=start,
                    source_end=end,
                )
            )
        elements = tuple(
            LayoutElement(
                element_id=f"page-{result.page_number}-ocr-element-{index + 1}",
                page_number=result.page_number,
                reading_order=index,
                element_type=block.element_type,
                block_ids=(block.block_id,),
                coordinates=block.coordinates,
            )
            for index, block in enumerate(blocks)
        )
        page_data = source_page.model_dump()
        page_data.update(
            {
                "text": result.text,
                "text_statistics": get_text_statistics(result.text),
                "extraction_method": ExtractionMethod.OCR,
                "requires_ocr": False,
                "transcription_verified": False,
                "warnings": tuple((*source_page.warnings, *result.warnings)),
                "provider": "ocr",
                "model": None,
                "text_blocks": tuple(blocks),
                "layout_elements": elements,
            }
        )
        return cls.model_validate(page_data)

    @model_validator(mode="after")
    def validate_layout_provenance(self) -> DocumentPage:
        """Keep block and element references anchored to the containing page."""
        if any(block.page_number != self.page_number for block in self.text_blocks):
            raise ValueError("text-block page numbers must match their document page")
        if tuple(block.reading_order for block in self.text_blocks) != tuple(
            range(len(self.text_blocks))
        ):
            raise ValueError("text blocks must have sequential reading-order values")
        block_ids = {block.block_id for block in self.text_blocks}
        for element in self.layout_elements:
            if element.page_number != self.page_number:
                raise ValueError("layout-element page numbers must match their document page")
            if not set(element.block_ids).issubset(block_ids):
                raise ValueError("layout elements may reference only existing page text blocks")
        return self


class Document(BaseModel):
    """Canonical document representation for PDF, OCR, and vision results."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(min_length=1)
    source_path: Path
    extraction_method: ExtractionMethod
    classification: DocumentClassification
    route: ProcessingRoute
    page_count: int = Field(ge=1)
    pages: tuple[DocumentPage, ...]
    warnings: tuple[str, ...] = ()
    pending_ocr_pages: tuple[int, ...] = ()

    @classmethod
    def from_parsed_document(
        cls,
        parsed_document: ParsedDocument,
        document_id: str | None = None,
    ) -> Document:
        """Adapt shared extraction output without discarding page provenance."""
        canonical_id = document_id or hashlib.sha256(
            str(parsed_document.source_path.resolve()).encode("utf-8")
        ).hexdigest()
        return cls.model_validate(
            {
                **parsed_document.model_dump(),
                "document_id": canonical_id,
            }
        )

    @classmethod
    def from_parsed_pages(
        cls,
        pages: Sequence[ParsedPage],
        source_path: Path,
        document_id: str | None = None,
    ) -> Document:
        """Create a document from pages produced by multiple extraction methods."""
        if not pages:
            raise ValueError("at least one parsed page is required")
        ordered_pages = tuple(sorted(pages, key=lambda page: page.page_number))
        classes = {page.classification for page in ordered_pages}
        classification = next(iter(classes)) if len(classes) == 1 else DocumentClassification.MIXED
        methods = {page.extraction_method for page in ordered_pages}
        extraction_method = next(iter(methods)) if len(methods) == 1 else ExtractionMethod.HYBRID
        canonical_id = document_id or hashlib.sha256(
            str(source_path.resolve()).encode("utf-8")
        ).hexdigest()
        warnings = tuple(
            f"Page {page.page_number}: {warning}"
            for page in ordered_pages
            for warning in page.warnings
        )
        document_pages = tuple(
            page
            if isinstance(page, DocumentPage)
            else DocumentPage.model_validate(page.model_dump())
            for page in ordered_pages
        )
        return cls(
            document_id=canonical_id,
            source_path=source_path,
            extraction_method=extraction_method,
            classification=classification,
            route=route_for_classification(classification),
            page_count=len(document_pages),
            pages=document_pages,
            warnings=warnings,
            pending_ocr_pages=tuple(
                page.page_number for page in document_pages if page.requires_ocr
            ),
        )

    @model_validator(mode="after")
    def validate_document_pages(self) -> Document:
        if self.page_count != len(self.pages):
            raise ValueError("page_count must match the number of document pages")
        if tuple(page.page_number for page in self.pages) != tuple(
            range(1, self.page_count + 1)
        ):
            raise ValueError("document pages must be ordered and cover every page")
        expected_pending = tuple(page.page_number for page in self.pages if page.requires_ocr)
        if self.pending_ocr_pages != expected_pending:
            raise ValueError("pending_ocr_pages must match page OCR requirements")
        page_classes = {page.classification for page in self.pages}
        expected_classification = (
            next(iter(page_classes))
            if len(page_classes) == 1
            else DocumentClassification.MIXED
        )
        if self.classification is not expected_classification:
            raise ValueError("document classification must match its pages")
        if self.route is not route_for_classification(self.classification):
            raise ValueError("document route must match its classification")
        return self


class SegmentSourceReference(BaseModel):
    """Provenance for a piece of a segment within a source page and text block."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_number: int = Field(ge=1)
    block_id: str = Field(min_length=1)
    extraction_method: ExtractionMethod
    start_offset: int = Field(ge=0)
    end_offset: int = Field(ge=0)
    coordinates: LayoutCoordinates | None = None

    @model_validator(mode="after")
    def validate_reference_range(self) -> SegmentSourceReference:
        if self.end_offset < self.start_offset:
            raise ValueError("end_offset must be at least start_offset")
        return self


class DocumentSegment(BaseModel):
    """Token-bounded extraction segment with source page and text ranges."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    segment_id: str = Field(min_length=1)
    document_id: str = Field(min_length=1)
    segment_index: int = Field(ge=0)
    text: str = Field(min_length=1)
    token_count: int = Field(ge=1)
    page_numbers: tuple[int, ...] = Field(min_length=1)
    source_references: tuple[SegmentSourceReference, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_page_references(self) -> DocumentSegment:
        referenced_pages = tuple(
            dict.fromkeys(reference.page_number for reference in self.source_references)
        )
        if self.page_numbers != referenced_pages:
            raise ValueError("page_numbers must match source reference order")
        return self