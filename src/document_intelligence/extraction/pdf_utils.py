"""Reusable, context-managed PyMuPDF inspection utilities."""

# PyMuPDF 1.x exposes several runtime methods without type annotations.
# mypy: disable-error-code="no-untyped-call"

from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path

import pymupdf

from document_intelligence.extraction.models import ImageStatistics, TextStatistics


class PDFInspectionError(ValueError):
    """Raised when a source cannot be safely opened and inspected as a PDF."""


@dataclass(frozen=True, slots=True)
class PDFPageInspection:
    """Text and image measurements for one PDF page."""

    page_number: int
    text_statistics: TextStatistics
    image_statistics: ImageStatistics


@dataclass(frozen=True, slots=True)
class PDFInspection:
    """Summary of page-level measurements for a PDF source."""

    source_path: Path | None
    page_count: int
    pages: tuple[PDFPageInspection, ...]


@contextmanager
def open_pdf_document(source: Path | str | bytes) -> Iterator[pymupdf.Document]:
    """Open a PDF safely and always close its PyMuPDF document handle.

    Paths must refer to existing files. Byte sources are opened explicitly as
    PDFs. Password-protected and zero-page documents are rejected.
    """
    source_path: Path | None = None
    try:
        if isinstance(source, bytes):
            if not source:
                raise PDFInspectionError("PDF source is empty")
            document = pymupdf.open(stream=source, filetype="pdf")
        else:
            source_path = Path(source)
            if not source_path.is_file():
                raise FileNotFoundError(source_path)
            document = pymupdf.open(source_path, filetype="pdf")
    except FileNotFoundError:
        raise
    except PDFInspectionError:
        raise
    except Exception as exc:
        raise PDFInspectionError("Unable to open source as a PDF") from exc

    try:
        if document.needs_pass:
            raise PDFInspectionError("Password-protected PDFs are not supported")
        if document.page_count < 1:
            raise PDFInspectionError("PDF contains no pages")
        yield document
    finally:
        document.close()


def get_page_count(document: pymupdf.Document) -> int:
    """Return the number of pages in an already-open PDF document."""
    return int(document.page_count)


def get_text_statistics(text: str) -> TextStatistics:
    """Return selectable-text counts from extracted page text."""
    return TextStatistics(
        character_count=len(text),
        non_whitespace_character_count=sum(not character.isspace() for character in text),
        word_count=len(text.split()),
    )


def get_page_text_statistics(page: pymupdf.Page) -> TextStatistics:
    """Return selectable-text counts for a PDF page."""
    return get_text_statistics(page.get_text("text", sort=True))


def get_page_image_statistics(page: pymupdf.Page) -> ImageStatistics:
    """Return placed-image count and page-area coverage for a PDF page."""
    page_area = page.rect.width * page.rect.height
    image_area = 0.0
    image_count = 0

    for image_info in page.get_image_info(xrefs=True):
        bbox = image_info.get("bbox")
        if bbox is None:
            continue
        image_rect = pymupdf.Rect(bbox)
        clipped_rect = image_rect & page.rect
        if clipped_rect.is_empty:
            continue
        image_count += 1
        image_area += clipped_rect.width * clipped_rect.height

    area_ratio = min(1.0, image_area / page_area) if page_area > 0 else 0.0
    return ImageStatistics(
        image_count=image_count,
        image_area_points=image_area,
        page_area_points=page_area,
        image_area_ratio=area_ratio,
    )


def inspect_pdf(source: Path | str | bytes) -> PDFInspection:
    """Open a PDF and collect page count, text and raster-image statistics."""
    source_path = None if isinstance(source, bytes) else Path(source)
    with open_pdf_document(source) as document:
        pages_list: list[PDFPageInspection] = []
        for page_number in range(1, get_page_count(document) + 1):
            page: pymupdf.Page = document.load_page(page_number - 1)
            pages_list.append(
                PDFPageInspection(
                    page_number=page_number,
                    text_statistics=get_page_text_statistics(page),
                    image_statistics=get_page_image_statistics(page),
                )
            )
        return PDFInspection(
            source_path=source_path,
            page_count=get_page_count(document),
            pages=tuple(pages_list),
        )