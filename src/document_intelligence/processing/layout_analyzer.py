"""Semantic layout analysis for extracted legal-document pages."""

# PyMuPDF 1.x exposes several runtime methods without type annotations.
# mypy: disable-error-code="no-untyped-call"

import re
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from document_intelligence.extraction.models import ParsedDocument, ParsedPage
from document_intelligence.extraction.pdf_utils import open_pdf_document
from document_intelligence.processing.text_cleaner import CleanedTextBlock, TextCleaner
from document_intelligence.schemas.document import (
    CoordinateUnit,
    Document,
    DocumentPage,
    LayoutCoordinates,
    LayoutElement,
    LayoutElementType,
    TextBlock,
)


@dataclass(frozen=True, slots=True)
class _PDFTextRegion:
    text: str
    coordinates: LayoutCoordinates


class LayoutAnalyzer:
    """Detect headings, paragraphs, tables, list items, and reading order."""

    def __init__(self, text_cleaner: TextCleaner | None = None) -> None:
        self.text_cleaner = text_cleaner or TextCleaner()

    def analyze(
        self,
        parsed_document: ParsedDocument | Document,
        document_id: str | None = None,
    ) -> Document:
        """Convert common extraction output into the canonical layout document."""
        parsed_pages: tuple[ParsedPage, ...]
        if isinstance(parsed_document, Document):
            document = parsed_document
            parsed_pages = parsed_document.pages
        else:
            document = Document.from_parsed_document(parsed_document, document_id)
            parsed_pages = parsed_document.pages

        repeated_headers = self.text_cleaner.find_repeated_headers(
            (page.page_number, page.text) for page in parsed_pages
        )
        result_pages: list[DocumentPage] = []
        for parsed_page in parsed_pages:
            cleaned = self.text_cleaner.clean(parsed_page.text, repeated_headers)
            pdf_regions = self._pdf_regions(parsed_page.source_path, parsed_page.page_number)
            blocks: list[TextBlock] = []
            elements: list[LayoutElement] = []

            for reading_order, cleaned_block in enumerate(cleaned.blocks):
                element_type = self._element_type(cleaned_block)
                block_id = f"page-{parsed_page.page_number}-block-{reading_order + 1}"
                coordinates = self._find_coordinates(cleaned_block, pdf_regions)
                block = TextBlock(
                    block_id=block_id,
                    page_number=parsed_page.page_number,
                    reading_order=reading_order,
                    element_type=element_type,
                    text=cleaned_block.text,
                    original_text=cleaned_block.original_text,
                    extraction_method=parsed_page.extraction_method,
                    coordinates=coordinates,
                    source_start=cleaned_block.source_start,
                    source_end=cleaned_block.source_end,
                )
                blocks.append(block)
                elements.append(
                    LayoutElement(
                        element_id=f"page-{parsed_page.page_number}-element-{reading_order + 1}",
                        page_number=parsed_page.page_number,
                        reading_order=reading_order,
                        element_type=element_type,
                        block_ids=(block_id,),
                        coordinates=coordinates,
                    )
                )

            page_data = parsed_page.model_dump()
            page_data.update(
                {
                    "text_blocks": tuple(blocks),
                    "layout_elements": tuple(elements),
                    "removed_repeated_headers": cleaned.removed_repeated_lines,
                }
            )
            result_pages.append(DocumentPage.model_validate(page_data))

        document_data = document.model_dump()
        document_data["pages"] = tuple(result_pages)
        return Document.model_validate(document_data)

    @staticmethod
    def _element_type(block: CleanedTextBlock) -> LayoutElementType:
        mapping = {
            "heading": LayoutElementType.HEADING,
            "paragraph": LayoutElementType.PARAGRAPH,
            "table": LayoutElementType.TABLE,
            "list_item": LayoutElementType.LIST_ITEM,
            "header": LayoutElementType.HEADER,
            "footer": LayoutElementType.FOOTER,
        }
        return mapping.get(block.kind, LayoutElementType.OTHER)

    @staticmethod
    def _pdf_regions(source_path: Path | None, page_number: int) -> tuple[_PDFTextRegion, ...]:
        if source_path is None or not source_path.is_file():
            return ()
        regions: list[_PDFTextRegion] = []
        try:
            with open_pdf_document(source_path) as document:
                if page_number > document.page_count:
                    return ()
                page: pymupdf.Page = document.load_page(page_number - 1)
                for block in page.get_text("blocks", sort=True):
                    if len(block) < 5 or not str(block[4]).strip():
                        continue
                    x0, y0, x1, y1 = (float(value) for value in block[:4])
                    regions.append(
                        _PDFTextRegion(
                            text=str(block[4]),
                            coordinates=LayoutCoordinates(
                                x0=max(0.0, x0),
                                y0=max(0.0, y0),
                                x1=max(max(0.0, x0), x1),
                                y1=max(max(0.0, y0), y1),
                                unit=CoordinateUnit.PDF_POINTS,
                            ),
                        )
                    )
        except (OSError, ValueError, RuntimeError):
            return ()
        return tuple(regions)

    @staticmethod
    def _find_coordinates(
        block: CleanedTextBlock,
        regions: tuple[_PDFTextRegion, ...],
    ) -> LayoutCoordinates | None:
        target = _normalize_for_match(block.original_text)
        if not target:
            return None
        matches: list[LayoutCoordinates] = []
        for region in regions:
            candidate = _normalize_for_match(region.text)
            if len(candidate) >= 3 and (
                target == candidate or target in candidate or candidate in target
            ):
                matches.append(region.coordinates)
        if not matches:
            return None
        return LayoutCoordinates(
            x0=min(coordinates.x0 for coordinates in matches),
            y0=min(coordinates.y0 for coordinates in matches),
            x1=max(coordinates.x1 for coordinates in matches),
            y1=max(coordinates.y1 for coordinates in matches),
            unit=CoordinateUnit.PDF_POINTS,
        )


def _normalize_for_match(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().casefold()