from pathlib import Path

import cv2
import numpy as np
import pytest

from document_intelligence.extraction import PDFParser
from document_intelligence.parsers.ocr import (
    BoundingBox,
    OCRPageImage,
    OCRResult,
    OCRTextRegion,
    recognize_pending_pages,
)
from document_intelligence.processing import (
    CoordinateMapping,
    ImagePreprocessor,
    ImagePreprocessorConfig,
    ImageQualityAssessor,
    ImageQualityReport,
    ImageQualityThresholds,
    PreprocessingOperation,
)


def make_page_image(image: np.ndarray, page_number: int = 1) -> OCRPageImage:
    success, encoded = cv2.imencode(".png", image)
    assert success
    height, width = image.shape[:2]
    return OCRPageImage(
        page_number=page_number,
        image_bytes=encoded.tobytes(),
        width=width,
        height=height,
    )


def make_test_report(width: int, height: int, angle: float = 4.0) -> ImageQualityReport:
    return ImageQualityReport(
        width=width,
        height=height,
        blur_variance=200.0,
        brightness=128.0,
        contrast_stddev=60.0,
        noise_score=2.0,
        skew_angle_degrees=angle,
        saturation_mean=0.0,
        is_blurry=False,
        is_noisy=False,
        is_low_contrast=False,
        is_underexposed=False,
        is_overexposed=False,
        is_low_resolution=False,
        recommendations=(PreprocessingOperation.DESKEW,),
    )


class FixedQualityAssessor:
    def __init__(self, angle: float) -> None:
        self.angle = angle

    def assess(self, image: np.ndarray) -> ImageQualityReport:
        return make_test_report(image.shape[1], image.shape[0], self.angle)


class MockEngine:
    def __init__(self) -> None:
        self.pages: list[int] = []

    def recognize(self, page_image: OCRPageImage) -> OCRResult:
        self.pages.append(page_image.page_number)
        return OCRResult(
            page_number=page_image.page_number,
            image_width=page_image.width,
            image_height=page_image.height,
            text="recognized",
            regions=(
                OCRTextRegion(
                    text="recognized",
                    bounding_box=BoundingBox(
                        x0=50,
                        y0=50,
                        x1=min(100, page_image.width),
                        y1=min(70, page_image.height),
                    ),
                    confidence=90.0,
                ),
            ),
        )


def test_quality_assessor_reports_blur_exposure_contrast_and_resolution() -> None:
    image = np.full((300, 400), 20, dtype=np.uint8)

    report = ImageQualityAssessor().assess(image)

    assert report.width == 400
    assert report.height == 300
    assert report.is_blurry is True
    assert report.is_underexposed is True
    assert report.is_low_contrast is True
    assert report.is_low_resolution is True
    assert report.is_difficult_to_process is True
    assert PreprocessingOperation.ENHANCE_CONTRAST in report.recommendations


def test_quality_assessor_detects_noisy_image() -> None:
    random = np.random.default_rng(42)
    image = np.clip(128 + random.normal(0, 40, (700, 900)), 0, 255).astype(np.uint8)

    report = ImageQualityAssessor().assess(image)

    assert report.is_noisy is True
    assert PreprocessingOperation.DENOISE in report.recommendations


def test_quality_thresholds_reject_reversed_brightness_range() -> None:
    with pytest.raises(ValueError, match="brightness_min"):
        ImageQualityThresholds(brightness_min=220.0, brightness_max=40.0)


def test_preprocessor_keeps_original_when_no_operation_is_recommended() -> None:
    rows, columns = np.indices((800, 900))
    checker = ((rows // 40 + columns // 40) % 2).astype(bool)
    image = np.empty((800, 900, 3), dtype=np.uint8)
    image[checker] = (20, 50, 220)
    image[~checker] = (220, 220, 20)
    page_image = make_page_image(image)
    preprocessor = ImagePreprocessor(
        quality_thresholds=ImageQualityThresholds(contrast_stddev_min=20.0)
    )

    processed = preprocessor.preprocess(page_image)

    assert processed.original_image_bytes == page_image.image_bytes
    assert processed.image_bytes == page_image.image_bytes
    assert processed.operations_applied == ()
    assert processed.coordinate_mapping == CoordinateMapping()


def test_preprocessor_can_apply_configured_grayscale_and_contrast() -> None:
    image = np.full((700, 800, 3), 30, dtype=np.uint8)
    cv2.putText(image, "FADED CONTRACT", (20, 350), cv2.FONT_HERSHEY_SIMPLEX, 2, (90, 90, 90), 3)
    page_image = make_page_image(image)
    preprocessor = ImagePreprocessor(
        config=ImagePreprocessorConfig(
            grayscale=True,
            deskew=False,
            denoise=False,
            enhance_contrast=True,
            apply_recommendations_only=False,
        )
    )

    processed = preprocessor.preprocess(page_image)
    decoded = cv2.imdecode(
        np.frombuffer(processed.image_bytes, dtype=np.uint8),
        cv2.IMREAD_UNCHANGED,
    )

    assert decoded is not None
    assert processed.original_image_bytes == page_image.image_bytes
    assert processed.image_bytes != page_image.image_bytes
    assert decoded.ndim == 2
    assert processed.operations_applied == (
        PreprocessingOperation.GRAYSCALE,
        PreprocessingOperation.ENHANCE_CONTRAST,
    )
    assert (processed.width, processed.height) == (page_image.width, page_image.height)


def test_preprocessor_denoises_only_when_noise_is_recommended() -> None:
    random = np.random.default_rng(42)
    image = np.clip(128 + random.normal(0, 40, (700, 900)), 0, 255).astype(np.uint8)
    page_image = make_page_image(image)
    preprocessor = ImagePreprocessor(
        config=ImagePreprocessorConfig(
            grayscale=False,
            deskew=False,
            denoise=True,
            enhance_contrast=False,
            apply_recommendations_only=True,
        )
    )

    processed = preprocessor.preprocess(page_image)

    assert processed.operations_applied == (PreprocessingOperation.DENOISE,)
    assert processed.image_bytes != page_image.image_bytes
    assert processed.original_image_bytes == page_image.image_bytes
    assert processed.coordinate_mapping == CoordinateMapping()


def test_deskew_preserves_mapping_and_maps_ocr_boxes_to_original() -> None:
    image = np.full((240, 320, 3), 255, dtype=np.uint8)
    cv2.putText(image, "Rotate", (30, 120), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 0), 2)
    page_image = make_page_image(image)
    preprocessor = ImagePreprocessor(
        config=ImagePreprocessorConfig(
            grayscale=False,
            deskew=True,
            denoise=False,
            enhance_contrast=False,
            apply_recommendations_only=True,
        ),
        quality_assessor=FixedQualityAssessor(angle=4.0),  # type: ignore[arg-type]
    )

    processed = preprocessor.preprocess(page_image)
    processed_page = processed.as_ocr_page_image()
    raw_result = OCRResult(
        page_number=1,
        image_width=processed_page.width,
        image_height=processed_page.height,
        text="Rotate",
        regions=(
            OCRTextRegion(
                text="Rotate",
                bounding_box=BoundingBox(x0=80, y0=100, x1=160, y1=140),
            ),
        ),
    )

    mapped = processed.map_result_to_original(raw_result)

    assert processed.operations_applied == (PreprocessingOperation.DESKEW,)
    assert processed.coordinate_mapping != CoordinateMapping()
    assert mapped.image_width == page_image.width
    assert mapped.image_height == page_image.height
    assert mapped.regions[0].bounding_box != raw_result.regions[0].bounding_box
    assert "Applied preprocessing: deskew" in mapped.warnings[0]


def test_ocr_integration_preprocesses_only_pending_pages(
    mixed_pdf: Path,
) -> None:
    parsed_document = PDFParser().parse(mixed_pdf)
    images = [
        make_page_image(np.full((200, 300, 3), 180, dtype=np.uint8), page_number)
        for page_number in (1, 2, 3)
    ]
    engine = MockEngine()
    preprocessor = ImagePreprocessor(
        quality_assessor=FixedQualityAssessor(angle=0.0),  # type: ignore[arg-type]
        config=ImagePreprocessorConfig(
            grayscale=False,
            deskew=False,
            denoise=False,
            enhance_contrast=False,
            apply_recommendations_only=True,
        ),
    )

    results = recognize_pending_pages(parsed_document, images, engine, preprocessor)

    assert engine.pages == [2, 3]
    assert [result.page_number for result in results] == [2, 3]
    assert all(result.image_width == 300 and result.image_height == 200 for result in results)


def test_preprocessor_rejects_bad_image_payload() -> None:
    invalid_image = OCRPageImage(
        page_number=1,
        image_bytes=b"not an image",
        width=10,
        height=10,
    )

    with pytest.raises(ValueError, match="Unable to decode"):
        ImagePreprocessor().preprocess(invalid_image)