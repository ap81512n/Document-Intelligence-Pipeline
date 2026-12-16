from pathlib import Path

import pytest

from document_intelligence.extraction import (
    DocumentClassification,
    DocumentClassifier,
    PDFInspectionError,
    ProcessingRoute,
    get_page_count,
    inspect_pdf,
    open_pdf_document,
)


def test_classifies_digital_pdf_for_native_text_extraction(digital_pdf: Path) -> None:
    result = DocumentClassifier().classify_document(digital_pdf)

    assert result.classification is DocumentClassification.DIGITAL
    assert result.route is ProcessingRoute.PDF
    assert result.page_count == 1
    assert result.pages[0].classification is DocumentClassification.DIGITAL
    assert result.pages[0].route is ProcessingRoute.PDF
    assert result.pages[0].text_statistics.word_count > 0
    assert result.pages[0].image_statistics.image_count == 0


def test_classifies_scanned_pdf_for_ocr(scanned_pdf: Path) -> None:
    result = DocumentClassifier().classify(scanned_pdf)

    assert result.classification is DocumentClassification.SCANNED
    assert result.route is ProcessingRoute.OCR
    assert result.pages[0].classification is DocumentClassification.SCANNED
    assert result.pages[0].route is ProcessingRoute.OCR
    assert result.pages[0].image_statistics.image_count == 1
    assert result.pages[0].image_statistics.image_area_ratio >= 0.99


def test_classifies_mixed_pdf_and_routes_pages_individually(mixed_pdf: Path) -> None:
    result = DocumentClassifier().classify_document(mixed_pdf)

    assert result.classification is DocumentClassification.MIXED
    assert result.route is ProcessingRoute.HYBRID
    assert [page.classification for page in result.pages] == [
        DocumentClassification.DIGITAL,
        DocumentClassification.SCANNED,
        DocumentClassification.MIXED,
    ]
    assert [page.route for page in result.pages] == [
        ProcessingRoute.PDF,
        ProcessingRoute.OCR,
        ProcessingRoute.HYBRID,
    ]


def test_classifies_blank_pdf_as_unknown(blank_pdf: Path) -> None:
    result = DocumentClassifier().classify_document(blank_pdf)

    assert result.classification is DocumentClassification.UNKNOWN
    assert result.route is ProcessingRoute.HYBRID
    assert result.pages[0].classification is DocumentClassification.UNKNOWN
    assert result.pages[0].route is ProcessingRoute.HYBRID


def test_classifier_thresholds_are_configurable(digital_pdf: Path) -> None:
    classifier = DocumentClassifier(min_text_characters=10_000)

    result = classifier.classify_document(digital_pdf)

    assert result.classification is DocumentClassification.UNKNOWN
    assert result.route is ProcessingRoute.HYBRID


def test_pdf_inspection_exposes_page_count_and_statistics(digital_pdf: Path) -> None:
    inspection = inspect_pdf(digital_pdf)

    assert inspection.page_count == 1
    assert len(inspection.pages) == 1
    assert inspection.pages[0].text_statistics.character_count > 0
    assert inspection.pages[0].image_statistics.page_area_points > 0

    with open_pdf_document(digital_pdf) as document:
        assert get_page_count(document) == 1
    assert document.is_closed


def test_safe_open_rejects_non_pdf_and_missing_paths(tmp_path: Path) -> None:
    text_path = tmp_path / "not-a-pdf.pdf"
    text_path.write_text("not a PDF", encoding="utf-8")

    with pytest.raises(PDFInspectionError, match="Unable to open"):
        inspect_pdf(text_path)

    with pytest.raises(FileNotFoundError):
        inspect_pdf(tmp_path / "missing.pdf")