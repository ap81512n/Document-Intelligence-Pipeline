# mypy: disable-error-code="no-untyped-call"
import os
from collections.abc import Iterator
from pathlib import Path

import pymupdf
import pytest


@pytest.fixture(autouse=True)
def isolate_document_intelligence_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Prevent local configuration from affecting unit tests."""

    for key in list(os.environ):
        if key.upper().startswith("DI_"):
            monkeypatch.delenv(key, raising=False)

    temporary_directory = tmp_path_factory.mktemp("settings")

    monkeypatch.chdir(temporary_directory)

    yield


def _insert_scanned_page(document: pymupdf.Document, add_text_layer: bool = False) -> None:
    """Create a full-page raster image, optionally with a selectable text layer."""
    page = document.new_page(width=612, height=792)
    pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 160), 0)
    pixmap.clear_with(245)
    page.insert_image(page.rect, stream=pixmap.tobytes("png"), keep_proportion=False)
    if add_text_layer:
        page.insert_text((72, 72), "Recognized text layer on scanned content", fontsize=12)


@pytest.fixture
def digital_pdf(tmp_path: Path) -> Path:
    """A one-page PDF with selectable digital text and no embedded images."""
    pdf_path = tmp_path / "digital.pdf"
    with pymupdf.open() as document:
        page = document.new_page(width=612, height=792)
        page.insert_text(
            (72, 72),
            "This digitally generated contract contains selectable   text.",
            fontsize=12,
        )
        document.save(pdf_path)
    return pdf_path


@pytest.fixture
def scanned_pdf(tmp_path: Path) -> Path:
    """A one-page PDF whose page content is a full-page raster image."""
    pdf_path = tmp_path / "scanned.pdf"
    with pymupdf.open() as document:
        _insert_scanned_page(document)
        document.save(pdf_path)
    return pdf_path


@pytest.fixture
def mixed_pdf(tmp_path: Path) -> Path:
    """A PDF containing digital, scanned-only, and mixed-content pages."""
    pdf_path = tmp_path / "mixed.pdf"
    with pymupdf.open() as document:
        digital_page = document.new_page(width=612, height=792)
        digital_page.insert_text(
            (72, 72),
            "This page has searchable text and no raster background.",
            fontsize=12,
        )
        _insert_scanned_page(document)
        _insert_scanned_page(document, add_text_layer=True)
        document.save(pdf_path)
    return pdf_path


@pytest.fixture
def blank_pdf(tmp_path: Path) -> Path:
    """A one-page PDF without detectable text or raster images."""
    pdf_path = tmp_path / "blank.pdf"
    with pymupdf.open() as document:
        document.new_page(width=612, height=792)
        document.save(pdf_path)
    return pdf_path
