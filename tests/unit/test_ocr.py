from pathlib import Path

import pytest

from document_intelligence.extraction import ExtractionMethod, PDFParser
from document_intelligence.parsers.ocr import (
    BoundingBox,
    OCRDependencyError,
    OCREngineError,
    OCRPageImage,
    OCRResult,
    OCRTextRegion,
    PaddleOCREngine,
    TesseractOCREngine,
    normalize_ocr_text,
    paddleocr,
    recognize_pending_pages,
    tesseract,
)


class MockOCREngine:
    """Record page inputs and return deterministic shared OCR results."""

    def __init__(self) -> None:
        self.page_numbers: list[int] = []

    def recognize(self, page_image: OCRPageImage) -> OCRResult:
        self.page_numbers.append(page_image.page_number)
        return OCRResult(
            page_number=page_image.page_number,
            image_width=page_image.width,
            image_height=page_image.height,
            text="  OCR   result\nfrom page  ",
            regions=(
                OCRTextRegion(
                    text="OCR   result",
                    bounding_box=BoundingBox(x0=5, y0=7, x1=40, y1=18),
                    confidence=91.0,
                ),
            ),
            confidence=91.0,
        )


class FakeImage:
    def __enter__(self) -> "FakeImage":
        return self

    def __exit__(self, *_: object) -> None:
        return None

    def convert(self, mode: str) -> "FakeImage":
        assert mode == "RGB"
        return self


class FakeImageModule:
    def open(self, image_stream: object) -> FakeImage:
        return FakeImage()


class FakeNumpyModule:
    @staticmethod
    def asarray(image: object) -> object:
        return image


def make_page_image(page_number: int) -> OCRPageImage:
    return OCRPageImage(
        page_number=page_number,
        image_bytes=b"mock-image-bytes",
        width=100,
        height=200,
    )


def test_ocr_dispatch_processes_only_pending_pages(mixed_pdf: Path) -> None:
    parsed_document = PDFParser().parse(mixed_pdf)
    engine = MockOCREngine()
    all_page_images = tuple(make_page_image(page_number) for page_number in (1, 2, 3))

    results = recognize_pending_pages(parsed_document, all_page_images, engine)

    assert engine.page_numbers == [2, 3]
    assert [result.page_number for result in results] == [2, 3]
    assert results[0].text == "OCR result\nfrom page"
    assert results[0].regions[0].text == "OCR result"
    assert results[0].regions[0].bounding_box.x0 == 5
    assert results[0].confidence == 91.0
    assert all(
        page.extraction_method is ExtractionMethod.NATIVE_PDF
        for page in parsed_document.pages
    )


def test_ocr_dispatch_skips_all_pages_when_no_ocr_is_pending(digital_pdf: Path) -> None:
    parsed_document = PDFParser().parse(digital_pdf)
    engine = MockOCREngine()

    results = recognize_pending_pages(parsed_document, (), engine)

    assert results == ()
    assert engine.page_numbers == []


def test_ocr_dispatch_rejects_missing_pending_page_image(mixed_pdf: Path) -> None:
    parsed_document = PDFParser().parse(mixed_pdf)

    with pytest.raises(ValueError, match="Missing image for pending OCR page 2"):
        recognize_pending_pages(parsed_document, (make_page_image(1),), MockOCREngine())


def test_normalize_ocr_text_preserves_line_breaks_and_collapses_spaces() -> None:
    assert normalize_ocr_text(" First   line\r\n\tSecond\n\n\nThird ") == (
        "First line\nSecond\n\nThird"
    )


def test_tesseract_adapter_converts_words_to_line_regions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pytesseract = type(
        "FakeTesseract",
        (),
        {
            "Output": type("Output", (), {"DICT": "dict"}),
            "image_to_data": staticmethod(
                lambda *_args, **_kwargs: {
                    "text": ["Contract", "terms"],
                    "left": [10, 55],
                    "top": [20, 20],
                    "width": [40, 30],
                    "height": [12, 12],
                    "conf": [90, 80],
                    "block_num": [1, 1],
                    "par_num": [1, 1],
                    "line_num": [1, 1],
                }
            ),
        },
    )()
    fake_image_module = FakeImageModule()

    def fake_import(module_name: str) -> object:
        return {
            "pytesseract": fake_pytesseract,
            "PIL.Image": fake_image_module,
        }[module_name]

    monkeypatch.setattr(tesseract, "import_module", fake_import)

    result = TesseractOCREngine().recognize(make_page_image(4))

    assert result.page_number == 4
    assert result.text == "Contract terms"
    assert len(result.regions) == 1
    assert result.regions[0].bounding_box == BoundingBox(x0=10, y0=20, x1=85, y1=32)
    assert result.confidence == 85.0


def test_paddle_adapter_converts_legacy_result_to_shared_model(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    class FakePaddleEngine:
        def ocr(self, image: object, cls: bool = True) -> list[object]:
            assert isinstance(image, FakeImage)
            assert cls is True
            return [
                [
                    [
                        [[1, 2], [40, 2], [40, 15], [1, 15]],
                        ("Complex   clauses", 0.96),
                    ]
                ]
            ]

    monkeypatch.setattr(
        paddleocr.PaddleOCREngine,
        "_load_image_dependencies",
        staticmethod(lambda: (FakeImageModule(), FakeNumpyModule())),
    )

    result = PaddleOCREngine(engine=FakePaddleEngine()).recognize(make_page_image(8))

    assert result.page_number == 8
    assert result.text == "Complex clauses"
    assert result.regions[0].confidence == 96.0
    assert result.regions[0].bounding_box == BoundingBox(x0=1, y0=2, x1=40, y1=15)


def test_optional_ocr_dependencies_fail_with_actionable_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_dependency(module_name: str) -> object:
        raise ImportError(f"missing {module_name}")

    monkeypatch.setattr(tesseract, "import_module", missing_dependency)
    with pytest.raises(OCRDependencyError, match="pytesseract"):
        TesseractOCREngine().recognize(make_page_image(1))

    monkeypatch.setattr(
        paddleocr.PaddleOCREngine,
        "_load_image_dependencies",
        staticmethod(lambda: (FakeImageModule(), FakeNumpyModule())),
    )
    monkeypatch.setattr(paddleocr, "import_module", missing_dependency)
    with pytest.raises(OCRDependencyError, match="PaddleOCR is optional"):
        PaddleOCREngine().recognize(make_page_image(1))


def test_ocr_dispatch_rejects_wrong_result_page_number(mixed_pdf: Path) -> None:
    class WrongPageEngine:
        def recognize(self, page_image: OCRPageImage) -> OCRResult:
            return OCRResult(
                page_number=page_image.page_number + 1,
                image_width=page_image.width,
                image_height=page_image.height,
                text="Wrong page",
            )

    parsed_document = PDFParser().parse(mixed_pdf)
    with pytest.raises(OCREngineError, match="returned page"):
        recognize_pending_pages(
            parsed_document,
            (make_page_image(2), make_page_image(3)),
            WrongPageEngine(),
        )