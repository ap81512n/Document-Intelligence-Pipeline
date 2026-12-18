"""End-to-end tests for the local Day 1 document-processing workflow."""

# PyMuPDF's runtime API is not fully typed.
# mypy: disable-error-code="no-untyped-call"

from pathlib import Path

import pymupdf
import pytest

from document_intelligence.extraction import (
    DocumentClassification,
    DocumentClassifier,
    ExtractionMethod,
    PDFInspectionError,
    PDFParser,
    ProcessingRoute,
)
from document_intelligence.extraction.models import ImageStatistics, TextStatistics
from document_intelligence.ingestion import (
    IngestionService,
    InvalidDocumentError,
    LocalDocumentStorage,
)
from document_intelligence.models.vision_adapter import (
    VisionImage,
    VisionRequest,
    VisionResponse,
)
from document_intelligence.parsers.multimodal_parser import MultimodalParser
from document_intelligence.parsers.ocr import (
    BoundingBox,
    OCRPageImage,
    OCRResult,
    OCRTextRegion,
    recognize_pending_pages,
)
from document_intelligence.processing.context_window import (
    ContextWindowConfig,
    ContextWindowManager,
)
from document_intelligence.processing.layout_analyzer import LayoutAnalyzer
from document_intelligence.processing.segmenter import DocumentSegmenter
from document_intelligence.schemas.document import Document, DocumentPage
from document_intelligence.utils.token_counter import TokenCounter


def _write_mixed_pdf(destination: Path) -> Path:
    with pymupdf.open() as pdf:
        digital_page = pdf.new_page(width=612, height=792)
        digital_page.insert_text(
            (72, 72),
            "This contract page contains sufficient selectable native text for classification.",
            fontsize=12,
        )
        scanned_page = pdf.new_page(width=612, height=792)
        pixmap = pymupdf.Pixmap(pymupdf.csRGB, pymupdf.IRect(0, 0, 120, 160), 0)
        pixmap.clear_with(245)
        scanned_page.insert_image(scanned_page.rect, stream=pixmap.tobytes("png"))
        pdf.save(destination)
    return destination


class _FakeOCREngine:
    def recognize(self, page_image: OCRPageImage) -> OCRResult:
        return OCRResult(
            page_number=page_image.page_number,
            image_width=page_image.width,
            image_height=page_image.height,
            text="Recognized scanned contract clause",
            regions=(
                OCRTextRegion(
                    text="Recognized scanned contract clause",
                    bounding_box=BoundingBox(x0=5, y0=8, x1=90, y1=24),
                    confidence=96,
                ),
            ),
        )


class _FakeVisionModel:
    def process_page(self, request: VisionRequest) -> VisionResponse:
        return VisionResponse(
            page_number=request.image.page_number,
            text="Vision path transcription",
            structured_data={"kind": "contract"},
            provider="test-double",
            model="test-model",
        )


class _WordTokenCounter(TokenCounter):
    def __init__(self) -> None:
        pass

    def count_tokens(self, text: str) -> int:
        return len(text.split())


@pytest.mark.integration
def test_ingestion_classification_parsing_ocr_layout_and_segmentation(
    tmp_path: Path,
) -> None:
    source = _write_mixed_pdf(tmp_path / "mixed-contract.pdf")
    ingestion = IngestionService(storage=LocalDocumentStorage(tmp_path / "stored"))

    ingested = ingestion.ingest(source)
    classification = DocumentClassifier().classify_document(source)
    parsed = PDFParser().parse(source)

    assert ingested.metadata.document_id == ingested.metadata.checksum_sha256
    assert ingested.metadata.storage_path.is_file()
    assert classification.page_count == parsed.page_count == 2
    assert classification.classification is DocumentClassification.MIXED
    assert classification.route is ProcessingRoute.HYBRID
    assert [page.route for page in classification.pages] == [
        ProcessingRoute.PDF,
        ProcessingRoute.OCR,
    ]
    assert parsed.pending_ocr_pages == (2,)
    assert [page.page_number for page in parsed.pages] == [1, 2]

    ocr_image = OCRPageImage(
        page_number=2,
        image_bytes=b"test-raster-data",
        width=100,
        height=120,
    )
    (ocr_result,) = recognize_pending_pages(parsed, (ocr_image,), _FakeOCREngine())
    ocr_page = DocumentPage.from_ocr_result(parsed.pages[1], ocr_result)
    combined = Document.from_parsed_pages(
        (parsed.pages[0], ocr_page),
        source_path=source,
        document_id=ingested.metadata.document_id,
    )
    laid_out = LayoutAnalyzer().analyze(combined)

    assert laid_out.document_id == ingested.metadata.document_id
    assert laid_out.page_count == 2
    assert laid_out.extraction_method is ExtractionMethod.HYBRID
    assert laid_out.pages[0].extraction_method is ExtractionMethod.NATIVE_PDF
    assert laid_out.pages[1].extraction_method is ExtractionMethod.OCR
    assert laid_out.pages[1].text_blocks[0].page_number == 2
    assert laid_out.pages[1].text_blocks[0].extraction_method is ExtractionMethod.OCR
    assert laid_out.pending_ocr_pages == ()

    context = ContextWindowManager(
        ContextWindowConfig(
            model="test-model",
            max_context_tokens=128,
            instruction_reserve_tokens=0,
            schema_reserve_tokens=0,
            output_reserve_tokens=0,
            safety_margin_tokens=0,
        ),
        token_counter=_WordTokenCounter(),
    )
    segments = DocumentSegmenter(context).segment(laid_out)

    assert segments
    assert all(segment.document_id == ingested.metadata.document_id for segment in segments)
    assert {
        reference.page_number for segment in segments for reference in segment.source_references
    } == {1, 2}
    assert {
        reference.extraction_method
        for segment in segments
        for reference in segment.source_references
    } == {ExtractionMethod.NATIVE_PDF, ExtractionMethod.OCR}


@pytest.mark.integration
def test_multimodal_parser_preserves_page_provenance_without_live_model(
    tmp_path: Path,
) -> None:
    source = _write_mixed_pdf(tmp_path / "vision-contract.pdf")
    image = VisionImage(
        page_number=2,
        image_bytes=b"test-image-bytes",
        width=100,
        height=120,
        source_path=source,
    )

    parsed_page = MultimodalParser(_FakeVisionModel()).parse_page(
        image,
        classification=DocumentClassification.SCANNED,
        text_statistics=TextStatistics(
            character_count=0,
            non_whitespace_character_count=0,
            word_count=0,
        ),
        image_statistics=ImageStatistics(
            image_count=1,
            image_area_points=1,
            page_area_points=1,
            image_area_ratio=1,
        ),
    )

    assert parsed_page.page_number == 2
    assert parsed_page.source_path == source
    assert parsed_page.route is ProcessingRoute.OCR
    assert parsed_page.extraction_method is ExtractionMethod.VISION
    assert parsed_page.text == "Vision path transcription"
    assert parsed_page.transcription_verified is False
    assert parsed_page.provider == "test-double"


@pytest.mark.integration
def test_workflow_reports_invalid_inputs_and_corrupt_pdfs(tmp_path: Path) -> None:
    invalid_path = tmp_path / "invalid.pdf"
    invalid_path.write_bytes(b"not a PDF")
    service = IngestionService(storage=LocalDocumentStorage(tmp_path / "stored"))

    with pytest.raises(InvalidDocumentError, match="PDF signature"):
        service.ingest(invalid_path)

    corrupt_path = tmp_path / "corrupt.pdf"
    corrupt_path.write_bytes(b"%PDF-1.7\nthis is not a valid PDF structure")
    with pytest.raises(PDFInspectionError, match="Unable to open"):
        PDFParser().parse(corrupt_path)
