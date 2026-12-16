from pathlib import Path

import pytest

from document_intelligence.extraction import (
    DocumentClassification,
    ExtractionMethod,
    PDFInspectionError,
    PDFParser,
    ProcessingRoute,
)


def test_parse_digital_pdf_extracts_normalized_native_text(digital_pdf: Path) -> None:
    parsed = PDFParser().parse(digital_pdf)

    assert parsed.source_path == digital_pdf
    assert parsed.extraction_method is ExtractionMethod.NATIVE_PDF
    assert parsed.classification is DocumentClassification.DIGITAL
    assert parsed.route is ProcessingRoute.PDF
    assert parsed.page_count == 1
    assert parsed.pending_ocr_pages == ()
    assert parsed.warnings == ()
    assert parsed.pages[0].page_number == 1
    assert parsed.pages[0].extraction_method is ExtractionMethod.NATIVE_PDF
    assert parsed.pages[0].text
    assert "  " not in parsed.pages[0].text
    assert parsed.pages[0].requires_ocr is False


def test_parse_mixed_pdf_preserves_provenance_and_ocr_backlog(mixed_pdf: Path) -> None:
    parsed = PDFParser().parse(mixed_pdf)

    assert parsed.classification is DocumentClassification.MIXED
    assert parsed.route is ProcessingRoute.HYBRID
    assert parsed.page_count == 3
    assert [page.page_number for page in parsed.pages] == [1, 2, 3]
    assert [page.extraction_method for page in parsed.pages] == [
        ExtractionMethod.NATIVE_PDF,
        ExtractionMethod.NATIVE_PDF,
        ExtractionMethod.NATIVE_PDF,
    ]
    assert [page.requires_ocr for page in parsed.pages] == [False, True, True]
    assert parsed.pending_ocr_pages == (2, 3)
    assert parsed.pages[0].text
    assert parsed.pages[1].text == ""
    assert "Recognized text layer" in parsed.pages[2].text
    assert any("Page 2:" in warning for warning in parsed.warnings)
    assert any("Page 3:" in warning for warning in parsed.warnings)


def test_parse_empty_page_returns_warning_without_ocr(blank_pdf: Path) -> None:
    parsed = PDFParser().parse(blank_pdf)

    assert parsed.classification is DocumentClassification.UNKNOWN
    assert parsed.route is ProcessingRoute.HYBRID
    assert parsed.pages[0].page_number == 1
    assert parsed.pages[0].text == ""
    assert parsed.pages[0].warnings == ("No selectable text detected on this page.",)
    assert parsed.pages[0].requires_ocr is False
    assert parsed.pending_ocr_pages == ()
    assert parsed.warnings == ("Page 1: No selectable text detected on this page.",)


def test_parse_rejects_corrupted_pdf(tmp_path: Path) -> None:
    corrupted_path = tmp_path / "corrupted.pdf"
    corrupted_path.write_bytes(b"%PDF-1.7\nthis is not a valid PDF structure")

    with pytest.raises(PDFInspectionError, match="Unable to open"):
        PDFParser().parse(corrupted_path)