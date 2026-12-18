# mypy: disable-error-code="no-untyped-call"
from pathlib import Path

import pymupdf

from document_intelligence.extraction.models import (
    DocumentClassification,
    ParsedPage,
    ProcessingRoute,
)
from document_intelligence.extraction.pdf_parser import PDFParser
from document_intelligence.parsers.ocr import BoundingBox, OCRResult, OCRTextRegion
from document_intelligence.processing.layout_analyzer import LayoutAnalyzer
from document_intelligence.processing.text_cleaner import TextCleaner
from document_intelligence.schemas.document import (
    CoordinateUnit,
    Document,
    DocumentPage,
    LayoutElementType,
)


def make_legal_pdf(path: Path) -> Path:
    with pymupdf.open() as document:
        first = document.new_page(width=612, height=792)
        first.insert_text((72, 60), "MASTER SERVICES AGREEMENT", fontsize=16)
        first.insert_text((72, 105), "SECTION 1. PAYMENT TERMS", fontsize=12)
        first.insert_text((72, 130), "The Licensee shall pay $1,250.00 within", fontsize=11)
        first.insert_text((72, 145), "thirty (30) days after receiving an invoice.", fontsize=11)
        first.insert_text((72, 190), "Item | Amount", fontsize=11)
        first.insert_text((72, 205), "Annual fee | $1,250.00", fontsize=11)

        second = document.new_page(width=612, height=792)
        second.insert_text((72, 60), "MASTER SERVICES AGREEMENT", fontsize=16)
        second.insert_text((72, 105), "SECTION 2. LIMITATION OF LIABILITY", fontsize=12)
        second.insert_text(
            (72, 130),
            "Neither party waives any rights except as expressly stated in this Agreement.",
            fontsize=11,
        )
        document.save(path)
    return path


def test_layout_analysis_preserves_contract_structure_and_provenance(tmp_path: Path) -> None:
    source_path = make_legal_pdf(tmp_path / "contract.pdf")
    parsed = PDFParser().parse(source_path)

    document = LayoutAnalyzer().analyze(parsed, document_id="contract-123")

    assert document.document_id == "contract-123"
    assert document.page_count == 2
    assert document.pages[0].page_number == 1
    assert document.pages[1].page_number == 2
    assert document.pages[0].removed_repeated_headers == ("MASTER SERVICES AGREEMENT",)
    assert document.pages[1].removed_repeated_headers == ("MASTER SERVICES AGREEMENT",)
    assert all(
        block.extraction_method == parsed.pages[0].extraction_method
        for block in document.pages[0].text_blocks
    )
    assert all(block.page_number == 1 for block in document.pages[0].text_blocks)
    assert any(
        block.element_type is LayoutElementType.HEADING
        for block in document.pages[0].text_blocks
    )
    assert any(
        block.element_type is LayoutElementType.TABLE
        for block in document.pages[0].text_blocks
    )

    paragraph_text = " ".join(
        block.text for block in document.pages[0].text_blocks
    )
    assert "The Licensee shall pay $1,250.00 within thirty (30) days" in paragraph_text
    assert "Neither party waives any rights" in document.pages[1].text
    assert "$1,250.00" in paragraph_text
    assert any(
        block.coordinates is not None
        and block.coordinates.unit is CoordinateUnit.PDF_POINTS
        for block in document.pages[0].text_blocks
    )

    table = next(
        block for block in document.pages[0].text_blocks
        if block.element_type is LayoutElementType.TABLE
    )
    assert "Annual fee | $1,250.00" in table.text
    assert "Annual fee | $1,250.00" in table.original_text


def test_ocr_results_convert_to_canonical_page_with_pixel_provenance(tmp_path: Path) -> None:
    source_path = make_legal_pdf(tmp_path / "ocr-contract.pdf")
    parsed = PDFParser().parse(source_path)
    source_page = ParsedPage.model_validate(
        {
            **parsed.pages[0].model_dump(),
            "classification": DocumentClassification.SCANNED,
            "route": ProcessingRoute.OCR,
            "requires_ocr": True,
        }
    )
    text = "The Licensee shall pay $1,250.00 within thirty (30) days."
    result = OCRResult(
        page_number=1,
        image_width=500,
        image_height=700,
        text=text,
        regions=(
            OCRTextRegion(
                text=text,
                bounding_box=BoundingBox(x0=12, y0=20, x1=440, y1=55),
                confidence=93.0,
            ),
        ),
        warnings=("OCR transcription requires verification.",),
    )

    page = DocumentPage.from_ocr_result(source_page, result)
    document = Document.from_parsed_pages((page,), source_path, "ocr-contract-id")

    assert document.document_id == "ocr-contract-id"
    assert document.pages[0].extraction_method.value == "ocr"
    assert document.pages[0].page_number == 1
    assert document.pages[0].text == text
    assert document.pages[0].transcription_verified is False
    assert document.pending_ocr_pages == ()
    assert document.pages[0].text_blocks[0].coordinates is not None
    assert document.pages[0].text_blocks[0].coordinates.unit is CoordinateUnit.IMAGE_PIXELS
    assert document.pages[0].text_blocks[0].source_end == len(text)
    assert "$1,250.00" in document.pages[0].text_blocks[0].text

def test_text_cleaner_joins_wrapped_lines_without_losing_source() -> None:
    original = (
        "Section 4. Indemnification\n"
        "The Supplier shall defend, indemnify and hold harmless\n"
        "the Customer from any third-party claim involving $8,400."
    )

    cleaned = TextCleaner().clean(original)

    assert cleaned.original_text == original
    assert "The Supplier shall defend, indemnify and hold harmless the Customer" in cleaned.text
    assert "$8,400" in cleaned.text
    assert "harmless\nthe Customer" in cleaned.blocks[1].original_text
    assert cleaned.blocks[1].source_start < cleaned.blocks[1].source_end


def test_repeated_headers_are_removed_from_cleaned_text_but_retained_in_original() -> None:
    cleaner = TextCleaner()
    pages = (
        (1, "CONFIDENTIAL AGREEMENT\nPage 1 of 2\nSection 1. Term"),
        (2, "CONFIDENTIAL AGREEMENT\nPage 2 of 2\nSection 2. Payment"),
    )
    repeated = cleaner.find_repeated_headers(pages)
    first_page = cleaner.clean(pages[0][1], repeated)
    second_page = cleaner.clean(pages[1][1], repeated)

    assert "CONFIDENTIAL AGREEMENT" in repeated
    assert "CONFIDENTIAL AGREEMENT" not in first_page.text
    assert first_page.removed_repeated_lines == ("CONFIDENTIAL AGREEMENT",)
    assert "CONFIDENTIAL AGREEMENT" in first_page.original_text
    assert "Page 1 of 2" in first_page.text
    assert "Page 2 of 2" in second_page.text


def test_layout_analyzer_accepts_existing_canonical_documents(tmp_path: Path) -> None:
    source_path = make_legal_pdf(tmp_path / "canonical.pdf")
    parsed = PDFParser().parse(source_path)
    analyzer = LayoutAnalyzer()
    canonical = analyzer.analyze(parsed, document_id="canonical")

    reanalyzed = analyzer.analyze(canonical)

    assert reanalyzed.document_id == canonical.document_id
    assert reanalyzed.page_count == canonical.page_count
    assert reanalyzed.pages[0].text_blocks
    assert reanalyzed.pages[0].text_blocks[0].page_number == 1