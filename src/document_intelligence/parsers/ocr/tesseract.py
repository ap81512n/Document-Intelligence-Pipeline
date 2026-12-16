"""Tesseract OCR adapter with lazy optional dependencies."""

# Optional provider packages expose APIs without complete type annotations.
# mypy: disable-error-code="no-untyped-call"

from collections import defaultdict
from collections.abc import Mapping, Sequence
from importlib import import_module
from io import BytesIO
from statistics import mean
from typing import Any

from document_intelligence.parsers.ocr.base import (
    BoundingBox,
    OCRDependencyError,
    OCREngineError,
    OCRPageImage,
    OCRResult,
    OCRTextRegion,
    normalize_ocr_text,
)


class TesseractOCREngine:
    """Recognize page text with the local Tesseract executable."""

    def __init__(
        self,
        language: str = "eng",
        config: str = "",
        timeout_seconds: float = 60.0,
    ) -> None:
        if not language.strip():
            raise ValueError("language must not be empty")
        if timeout_seconds <= 0:
            raise ValueError("timeout_seconds must be greater than zero")
        self.language = language
        self.config = config
        self.timeout_seconds = timeout_seconds

    def recognize(self, page_image: OCRPageImage) -> OCRResult:
        """Return normalized text and line-level pixel boxes for one page."""
        try:
            pytesseract: Any = import_module("pytesseract")
            image_module: Any = import_module("PIL.Image")
        except ImportError as exc:
            raise OCRDependencyError(
                "Tesseract OCR requires pytesseract, Pillow, and the Tesseract executable"
            ) from exc

        try:
            with image_module.open(BytesIO(page_image.image_bytes)) as image:
                output = pytesseract.image_to_data(
                    image.convert("RGB"),
                    lang=self.language,
                    config=self.config,
                    output_type=pytesseract.Output.DICT,
                    timeout=self.timeout_seconds,
                )
        except Exception as exc:
            if type(exc).__name__ == "TesseractNotFoundError":
                raise OCRDependencyError(
                    "Tesseract executable was not found; install Tesseract and add it to PATH"
                ) from exc
            raise OCREngineError("Tesseract failed to process the page image") from exc

        if not isinstance(output, Mapping):
            raise OCREngineError("Tesseract returned an unsupported result format")
        regions = self._regions_from_data(output, page_image)
        text = "\n".join(region.text for region in regions)
        confidences = [region.confidence for region in regions if region.confidence is not None]
        return OCRResult(
            page_number=page_image.page_number,
            image_width=page_image.width,
            image_height=page_image.height,
            text=normalize_ocr_text(text),
            regions=tuple(regions),
            confidence=mean(confidences) if confidences else None,
        )

    @staticmethod
    def _regions_from_data(
        output: Mapping[str, object],
        page_image: OCRPageImage,
    ) -> list[OCRTextRegion]:
        texts = _as_sequence(output.get("text"))
        line_words: dict[tuple[int, int, int], list[tuple[str, BoundingBox, float | None]]] = (
            defaultdict(list)
        )

        for index, value in enumerate(texts):
            word = str(value).strip()
            if not word:
                continue
            left = _data_int(output, "left", index)
            top = _data_int(output, "top", index)
            width = _data_int(output, "width", index)
            height = _data_int(output, "height", index)
            if left is None or top is None or width is None or height is None:
                continue
            if width <= 0 or height <= 0:
                continue

            x0 = max(0, min(page_image.width, left))
            y0 = max(0, min(page_image.height, top))
            x1 = max(x0, min(page_image.width, left + width))
            y1 = max(y0, min(page_image.height, top + height))
            if x1 <= x0 or y1 <= y0:
                continue

            confidence = _data_float(output, "conf", index)
            if confidence is not None and confidence < 0:
                confidence = None
            key = (
                _data_int(output, "block_num", index) or 0,
                _data_int(output, "par_num", index) or 0,
                _data_int(output, "line_num", index) or index,
            )
            line_words[key].append(
                (
                    word,
                    BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1),
                    confidence,
                )
            )

        regions: list[OCRTextRegion] = []
        for words in line_words.values():
            boxes = [word[1] for word in words]
            confidences = [word[2] for word in words if word[2] is not None]
            regions.append(
                OCRTextRegion(
                    text=normalize_ocr_text(" ".join(word[0] for word in words)),
                    bounding_box=BoundingBox(
                        x0=min(box.x0 for box in boxes),
                        y0=min(box.y0 for box in boxes),
                        x1=max(box.x1 for box in boxes),
                        y1=max(box.y1 for box in boxes),
                    ),
                    confidence=mean(confidences) if confidences else None,
                )
            )
        return regions


def _as_sequence(value: object) -> Sequence[object]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value
    return ()


def _data_int(output: Mapping[str, object], name: str, index: int) -> int | None:
    values = _as_sequence(output.get(name))
    if index >= len(values):
        return None
    try:
        return int(float(str(values[index])))
    except (TypeError, ValueError):
        return None


def _data_float(output: Mapping[str, object], name: str, index: int) -> float | None:
    values = _as_sequence(output.get(name))
    if index >= len(values):
        return None
    try:
        return float(str(values[index]))
    except (TypeError, ValueError):
        return None