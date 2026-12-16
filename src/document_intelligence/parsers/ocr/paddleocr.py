"""Optional PaddleOCR adapter for complex page images."""

# PaddleOCR and its runtime expose APIs without complete type annotations.
# mypy: disable-error-code="no-untyped-call"

import json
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


class PaddleOCREngine:
    """Recognize page text with PaddleOCR when its optional dependencies exist."""

    def __init__(self, language: str = "en", engine: object | None = None) -> None:
        if not language.strip():
            raise ValueError("language must not be empty")
        self.language = language
        self._engine = engine

    def recognize(self, page_image: OCRPageImage) -> OCRResult:
        """Return normalized text and pixel-coordinate regions for one page."""
        image_module, numpy_module = self._load_image_dependencies()
        engine = self._engine if self._engine is not None else self._load_engine()

        try:
            with image_module.open(BytesIO(page_image.image_bytes)) as image:
                image_array = numpy_module.asarray(image.convert("RGB"))
            raw_result = self._run_engine(engine, image_array)
        except OCRDependencyError:
            raise
        except Exception as exc:
            raise OCREngineError("PaddleOCR failed to process the page image") from exc

        regions = self._parse_result(raw_result, page_image)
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
    def _load_image_dependencies() -> tuple[Any, Any]:
        try:
            return import_module("PIL.Image"), import_module("numpy")
        except ImportError as exc:
            raise OCRDependencyError(
                "PaddleOCR image decoding requires Pillow and NumPy"
            ) from exc

    def _load_engine(self) -> object:
        try:
            paddleocr_module: Any = import_module("paddleocr")
        except ImportError as exc:
            raise OCRDependencyError(
                "PaddleOCR is optional; install the PaddleOCR provider dependencies"
            ) from exc

        try:
            constructor = paddleocr_module.PaddleOCR
            try:
                return constructor(lang=self.language, use_angle_cls=True)
            except TypeError:
                # PaddleOCR 3.x removed the legacy angle-classifier argument.
                return constructor(lang=self.language)
        except ImportError as exc:
            raise OCRDependencyError(
                "PaddleOCR runtime dependencies are not installed"
            ) from exc
        except Exception as exc:
            raise OCREngineError("Unable to initialize PaddleOCR") from exc

    @staticmethod
    def _run_engine(engine: object, image_array: Any) -> object:
        ocr_method = getattr(engine, "ocr", None)
        if callable(ocr_method):
            try:
                return ocr_method(image_array, cls=True)
            except TypeError:
                return ocr_method(image_array)

        predict_method = getattr(engine, "predict", None)
        if callable(predict_method):
            return predict_method(image_array)
        raise OCREngineError("PaddleOCR engine exposes neither ocr() nor predict()")

    @classmethod
    def _parse_result(
        cls,
        raw_result: object,
        page_image: OCRPageImage,
    ) -> list[OCRTextRegion]:
        regions: list[OCRTextRegion] = []
        for result_item in _as_sequence(raw_result):
            normalized_item = _unwrap_result_item(result_item)
            if isinstance(normalized_item, Mapping):
                regions.extend(cls._parse_prediction_mapping(normalized_item, page_image))
            else:
                regions.extend(cls._parse_legacy_result(normalized_item, page_image))
        if not regions:
            normalized_result = _unwrap_result_item(raw_result)
            if isinstance(normalized_result, Mapping):
                regions.extend(cls._parse_prediction_mapping(normalized_result, page_image))
            else:
                regions.extend(cls._parse_legacy_result(normalized_result, page_image))
        return regions

    @classmethod
    def _parse_prediction_mapping(
        cls,
        result: Mapping[str, object],
        page_image: OCRPageImage,
    ) -> list[OCRTextRegion]:
        nested_result = result.get("res", result)
        if not isinstance(nested_result, Mapping):
            return []
        texts = _as_sequence(nested_result.get("rec_texts"))
        scores = _as_sequence(nested_result.get("rec_scores"))
        boxes_value = nested_result.get("dt_polys")
        if boxes_value is None:
            boxes_value = nested_result.get("rec_polys")
        if boxes_value is None:
            boxes_value = nested_result.get("rec_boxes")
        boxes = _as_sequence(boxes_value)
        regions: list[OCRTextRegion] = []
        for index, value in enumerate(texts):
            text = normalize_ocr_text(str(value))
            if not text or index >= len(boxes):
                continue
            box = _box_from_points(boxes[index], page_image)
            if box is None:
                continue
            confidence = _confidence(scores[index]) if index < len(scores) else None
            regions.append(OCRTextRegion(text=text, bounding_box=box, confidence=confidence))
        return regions

    @classmethod
    def _parse_legacy_result(
        cls,
        result: object,
        page_image: OCRPageImage,
    ) -> list[OCRTextRegion]:
        sequence = _as_sequence(result)
        if len(sequence) == 2:
            recognition = _as_sequence(sequence[1])
            if len(recognition) >= 1 and isinstance(recognition[0], str):
                text = normalize_ocr_text(recognition[0])
                box = _box_from_points(sequence[0], page_image)
                if not text or box is None:
                    return []
                confidence = _confidence(recognition[1]) if len(recognition) > 1 else None
                return [OCRTextRegion(text=text, bounding_box=box, confidence=confidence)]

        regions: list[OCRTextRegion] = []
        for item in sequence:
            unwrapped = _unwrap_result_item(item)
            if isinstance(unwrapped, Mapping):
                regions.extend(cls._parse_prediction_mapping(unwrapped, page_image))
            else:
                regions.extend(cls._parse_legacy_result(unwrapped, page_image))
        return regions


def _as_sequence(value: object) -> Sequence[object]:
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        return value
    tolist = getattr(value, "tolist", None)
    if callable(tolist):
        converted = tolist()
        if isinstance(converted, Sequence) and not isinstance(converted, (str, bytes)):
            return converted
    return ()


def _unwrap_result_item(value: object) -> object:
    json_value = getattr(value, "json", None)
    if callable(json_value):
        json_value = json_value()
    if isinstance(json_value, str):
        try:
            return json.loads(json_value)
        except json.JSONDecodeError:
            return value
    return json_value if isinstance(json_value, Mapping) else value


def _box_from_points(value: object, page_image: OCRPageImage) -> BoundingBox | None:
    coordinates = _as_sequence(value)
    if len(coordinates) == 4 and all(_as_float(item) is not None for item in coordinates):
        x0, y0, x1, y1 = (_as_float(item) for item in coordinates)
        if x0 is not None and y0 is not None and x1 is not None and y1 is not None:
            return _clip_box(x0, y0, x1, y1, page_image)

    points = [
        (_as_sequence(point))
        for point in coordinates
    ]
    parsed_points = [
        (_as_float(point[0]), _as_float(point[1]))
        for point in points
        if len(point) >= 2
    ]
    valid_points = [
        (x, y) for x, y in parsed_points if x is not None and y is not None
    ]
    if not valid_points:
        return None
    return _clip_box(
        min(x for x, _ in valid_points),
        min(y for _, y in valid_points),
        max(x for x, _ in valid_points),
        max(y for _, y in valid_points),
        page_image,
    )


def _clip_box(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    page_image: OCRPageImage,
) -> BoundingBox | None:
    left = max(0.0, min(float(page_image.width), x0))
    top = max(0.0, min(float(page_image.height), y0))
    right = max(left, min(float(page_image.width), x1))
    bottom = max(top, min(float(page_image.height), y1))
    if right <= left or bottom <= top:
        return None
    return BoundingBox(x0=left, y0=top, x1=right, y1=bottom)


def _as_float(value: object) -> float | None:
    try:
        return float(str(value))
    except (TypeError, ValueError):
        return None


def _confidence(value: object) -> float | None:
    confidence = _as_float(value)
    if confidence is None:
        return None
    if 0.0 <= confidence <= 1.0:
        return confidence * 100.0
    if 0.0 <= confidence <= 100.0:
        return confidence
    return None