"""Selective OCR image enhancement with reversible coordinate mapping."""

# OpenCV and NumPy expose native APIs without complete type annotations.
# mypy: disable-error-code="no-untyped-call"

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from document_intelligence.parsers.ocr.base import (
    BoundingBox,
    OCRPageImage,
    OCRResult,
    OCRTextRegion,
)
from document_intelligence.processing.image_quality import (
    ImageQualityAssessor,
    ImageQualityReport,
    ImageQualityThresholds,
    PreprocessingOperation,
)

__all__ = [
    "CoordinateMapping",
    "ImagePreprocessor",
    "ImagePreprocessorConfig",
    "PreprocessedImage",
    "PreprocessingOperation",
]


class ImagePreprocessorConfig(BaseModel):
    """Controls preprocessing operations and their intensity."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    grayscale: bool = True
    deskew: bool = True
    denoise: bool = True
    enhance_contrast: bool = True
    apply_recommendations_only: bool = True
    denoise_strength: int = Field(default=10, ge=1, le=30)
    clahe_clip_limit: float = Field(default=2.0, gt=0.0, le=10.0)
    clahe_tile_size: int = Field(default=8, ge=2, le=32)
    deskew_min_degrees: float = Field(default=0.5, ge=0.0, le=12.0)
    deskew_max_degrees: float = Field(default=12.0, gt=0.0, le=45.0)

    @model_validator(mode="after")
    def validate_deskew_range(self) -> "ImagePreprocessorConfig":
        """Require the deskew minimum to be within the supported angle maximum."""
        if self.deskew_min_degrees > self.deskew_max_degrees:
            raise ValueError("deskew_min_degrees must not exceed deskew_max_degrees")
        return self


class CoordinateMapping(BaseModel):
    """Homogeneous affine transform from processed pixels to original pixels."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    matrix: tuple[
        tuple[float, float, float],
        tuple[float, float, float],
        tuple[float, float, float],
    ] = ((1.0, 0.0, 0.0), (0.0, 1.0, 0.0), (0.0, 0.0, 1.0))

    def map_point(self, x: float, y: float) -> tuple[float, float]:
        """Map one processed image point into original image coordinates."""
        mapped_x = self.matrix[0][0] * x + self.matrix[0][1] * y + self.matrix[0][2]
        mapped_y = self.matrix[1][0] * x + self.matrix[1][1] * y + self.matrix[1][2]
        scale = self.matrix[2][0] * x + self.matrix[2][1] * y + self.matrix[2][2]
        if scale == 0:
            raise ValueError("coordinate transform maps point to infinity")
        return mapped_x / scale, mapped_y / scale

    def map_box_to_original(self, box: BoundingBox, width: int, height: int) -> BoundingBox:
        """Transform all box corners and clip them to the original page bounds."""
        points = (
            self.map_point(box.x0, box.y0),
            self.map_point(box.x1, box.y0),
            self.map_point(box.x0, box.y1),
            self.map_point(box.x1, box.y1),
        )
        x0 = max(0.0, min(float(width), min(point[0] for point in points)))
        y0 = max(0.0, min(float(height), min(point[1] for point in points)))
        x1 = max(x0, min(float(width), max(point[0] for point in points)))
        y1 = max(y0, min(float(height), max(point[1] for point in points)))
        return BoundingBox(x0=x0, y0=y0, x1=x1, y1=y1)


class PreprocessedImage(BaseModel):
    """Original and OCR-ready image, quality data and coordinate provenance."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    original_page: OCRPageImage
    image_bytes: bytes = Field(min_length=1)
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    coordinate_mapping: CoordinateMapping
    quality: ImageQualityReport
    operations_applied: tuple[PreprocessingOperation, ...] = ()

    @property
    def original_image_bytes(self) -> bytes:
        """Return the unchanged source raster bytes."""
        return self.original_page.image_bytes

    def as_ocr_page_image(self) -> OCRPageImage:
        """Build the standardized OCR input for the processed raster."""
        return OCRPageImage(
            page_number=self.original_page.page_number,
            image_bytes=self.image_bytes,
            width=self.width,
            height=self.height,
            image_format="png",
        )

    def map_result_to_original(self, result: OCRResult) -> OCRResult:
        """Map processed-image OCR boxes back to the original page coordinate space."""
        if result.page_number != self.original_page.page_number:
            raise ValueError("OCR result page does not match the preprocessed image")
        mapped_regions = tuple(
            OCRTextRegion(
                text=region.text,
                bounding_box=self.coordinate_mapping.map_box_to_original(
                    region.bounding_box,
                    self.original_page.width,
                    self.original_page.height,
                ),
                confidence=region.confidence,
            )
            for region in result.regions
        )
        warning_list = list(result.warnings)
        if self.operations_applied:
            warning_list.append(
                "Applied preprocessing: "
                + ", ".join(operation.value for operation in self.operations_applied)
            )
        return result.model_copy(
            update={
                "image_width": self.original_page.width,
                "image_height": self.original_page.height,
                "regions": mapped_regions,
                "warnings": tuple(warning_list),
            }
        )


class ImagePreprocessor:
    """Assess and selectively improve page images before OCR."""

    def __init__(
        self,
        config: ImagePreprocessorConfig | None = None,
        quality_thresholds: ImageQualityThresholds | None = None,
        quality_assessor: ImageQualityAssessor | None = None,
    ) -> None:
        self.config = config or ImagePreprocessorConfig()
        self.quality_assessor = quality_assessor or ImageQualityAssessor(quality_thresholds)

    def preprocess(self, page_image: OCRPageImage) -> PreprocessedImage:
        """Return enhanced image data without modifying the supplied source bytes."""
        image = cv2.imdecode(
            np.frombuffer(page_image.image_bytes, dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        if image is None or image.size == 0:
            raise ValueError("Unable to decode page image")
        height, width = image.shape[:2]
        if width != page_image.width or height != page_image.height:
            raise ValueError("Page-image dimensions do not match the encoded image")

        quality = self.quality_assessor.assess(image)
        operations = self._selected_operations(quality)
        processed = image.copy()
        output_to_original = np.eye(3, dtype=np.float64)
        applied: list[PreprocessingOperation] = []

        for operation in operations:
            if operation is PreprocessingOperation.GRAYSCALE:
                processed = self._grayscale(processed)
            elif operation is PreprocessingOperation.DESKEW:
                processed, output_to_original = self._deskew(
                    processed,
                    quality.skew_angle_degrees,
                    output_to_original,
                )
            elif operation is PreprocessingOperation.DENOISE:
                processed = self._denoise(processed)
            elif operation is PreprocessingOperation.ENHANCE_CONTRAST:
                processed = self._enhance_contrast(processed)
            applied.append(operation)

        if not applied:
            processed_bytes = page_image.image_bytes
        else:
            success, encoded = cv2.imencode(".png", processed)
            if not success:
                raise RuntimeError("OpenCV could not encode the preprocessed page")
            processed_bytes = encoded.tobytes()

        return PreprocessedImage(
            original_page=page_image,
            image_bytes=processed_bytes,
            width=width,
            height=height,
            coordinate_mapping=CoordinateMapping(matrix=_matrix_tuple(output_to_original)),
            quality=quality,
            operations_applied=tuple(applied),
        )

    def _selected_operations(
        self,
        quality: ImageQualityReport,
    ) -> tuple[PreprocessingOperation, ...]:
        enabled = {
            PreprocessingOperation.GRAYSCALE: self.config.grayscale,
            PreprocessingOperation.DESKEW: self.config.deskew,
            PreprocessingOperation.DENOISE: self.config.denoise,
            PreprocessingOperation.ENHANCE_CONTRAST: self.config.enhance_contrast,
        }
        if self.config.apply_recommendations_only:
            recommended = set(quality.recommendations)
            return tuple(
                operation
                for operation, active in enabled.items()
                if active and operation in recommended
            )
        return tuple(operation for operation, active in enabled.items() if active)

    @staticmethod
    def _grayscale(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        if image.shape[2] == 1:
            return image[:, :, 0]
        conversion = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(image, conversion)

    def _denoise(self, image: np.ndarray) -> np.ndarray:
        # A small median kernel removes isolated speckle while retaining glyph
        # edges; increase the kernel only when the configured strength is high.
        kernel_size = 3 if self.config.denoise_strength < 15 else 5
        return cv2.medianBlur(image, kernel_size)

    def _enhance_contrast(self, image: np.ndarray) -> np.ndarray:
        clahe = cv2.createCLAHE(
            clipLimit=self.config.clahe_clip_limit,
            tileGridSize=(self.config.clahe_tile_size, self.config.clahe_tile_size),
        )
        if image.ndim == 2:
            return clahe.apply(image)

        alpha = image[:, :, 3] if image.shape[2] == 4 else None
        color = image[:, :, :3] if alpha is not None else image
        lab = cv2.cvtColor(color, cv2.COLOR_BGR2LAB)
        lightness, a_channel, b_channel = cv2.split(lab)
        enhanced = cv2.merge((clahe.apply(lightness), a_channel, b_channel))
        converted = cv2.cvtColor(enhanced, cv2.COLOR_LAB2BGR)
        return np.dstack((converted, alpha)) if alpha is not None else converted

    def _deskew(
        self,
        image: np.ndarray,
        skew_angle_degrees: float,
        mapping_to_original: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        angle = skew_angle_degrees
        if not (
            self.config.deskew_min_degrees <= abs(angle) <= self.config.deskew_max_degrees
        ):
            return image, mapping_to_original

        height, width = image.shape[:2]
        transform = cv2.getRotationMatrix2D((width / 2.0, height / 2.0), angle, 1.0)
        warped = cv2.warpAffine(
            image,
            transform,
            (width, height),
            flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REPLICATE,
        )
        transform_homogeneous = np.vstack((transform, (0.0, 0.0, 1.0)))
        output_to_input = np.linalg.inv(transform_homogeneous)
        return warped, mapping_to_original @ output_to_input


def _matrix_tuple(matrix: np.ndarray) -> tuple[
    tuple[float, float, float],
    tuple[float, float, float],
    tuple[float, float, float],
]:
    return tuple(tuple(float(value) for value in row) for row in matrix)  # type: ignore[return-value]