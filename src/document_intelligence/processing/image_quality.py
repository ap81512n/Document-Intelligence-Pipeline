"""OpenCV-based quality metrics and preprocessing recommendations."""

# OpenCV and NumPy expose native APIs without complete type annotations.
# mypy: disable-error-code="no-untyped-call"

from enum import StrEnum

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator


class PreprocessingOperation(StrEnum):
    """Available image enhancement operations."""

    GRAYSCALE = "grayscale"
    DESKEW = "deskew"
    DENOISE = "denoise"
    ENHANCE_CONTRAST = "enhance_contrast"


class ImageQualityThresholds(BaseModel):
    """Tunable thresholds for quality classification and recommendations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    blur_variance_min: float = Field(default=80.0, ge=0.0)
    brightness_min: float = Field(default=50.0, ge=0.0, le=255.0)
    brightness_max: float = Field(default=205.0, ge=0.0, le=255.0)
    contrast_stddev_min: float = Field(default=35.0, ge=0.0, le=127.5)
    noise_score_max: float = Field(default=12.0, ge=0.0)
    min_dimension_pixels: int = Field(default=600, gt=0)
    skew_angle_min_degrees: float = Field(default=0.5, ge=0.0)
    skew_angle_max_degrees: float = Field(default=12.0, gt=0.0, le=45.0)
    grayscale_saturation_max: float = Field(default=45.0, ge=0.0, le=255.0)

    @model_validator(mode="after")
    def validate_threshold_ranges(self) -> "ImageQualityThresholds":
        """Require ordered exposure and skew ranges."""
        if self.brightness_min > self.brightness_max:
            raise ValueError("brightness_min must not exceed brightness_max")
        if self.skew_angle_min_degrees > self.skew_angle_max_degrees:
            raise ValueError("skew_angle_min_degrees must not exceed skew_angle_max_degrees")
        return self


class ImageQualityReport(BaseModel):
    """Measured page quality and suggested enhancement operations."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    width: int = Field(gt=0)
    height: int = Field(gt=0)
    blur_variance: float = Field(ge=0.0)
    brightness: float = Field(ge=0.0, le=255.0)
    contrast_stddev: float = Field(ge=0.0, le=127.5)
    noise_score: float = Field(ge=0.0)
    skew_angle_degrees: float
    saturation_mean: float | None = Field(default=None, ge=0.0, le=255.0)
    is_blurry: bool
    is_noisy: bool
    is_low_contrast: bool
    is_underexposed: bool
    is_overexposed: bool
    is_low_resolution: bool
    recommendations: tuple[PreprocessingOperation, ...] = ()

    @property
    def is_difficult_to_process(self) -> bool:
        """Whether one or more measured properties may hinder OCR."""
        return any(
            (
                self.is_blurry,
                self.is_noisy,
                self.is_low_contrast,
                self.is_underexposed,
                self.is_overexposed,
                self.is_low_resolution,
            )
        )


class ImageQualityAssessor:
    """Assess blur, exposure, contrast, noise, skew, and resolution."""

    def __init__(self, thresholds: ImageQualityThresholds | None = None) -> None:
        self.thresholds = thresholds or ImageQualityThresholds()

    def assess(self, image: np.ndarray) -> ImageQualityReport:
        """Measure an OpenCV image (BGR, BGRA or grayscale) and recommend operations."""
        if image.size == 0 or image.ndim not in {2, 3}:
            raise ValueError("image must be a non-empty grayscale or color array")
        if image.ndim == 3 and image.shape[2] not in {1, 3, 4}:
            raise ValueError("color image must have 1, 3, or 4 channels")

        gray = self._to_grayscale(image)
        gray_float = gray.astype(np.float32)
        blur_variance = float(cv2.Laplacian(gray, cv2.CV_64F).var())
        brightness = float(gray_float.mean())
        contrast = float(gray_float.std())
        median = cv2.medianBlur(gray, 3)
        noise_score = float(cv2.absdiff(gray, median).mean())
        skew_angle = self._estimate_skew(gray)

        saturation_mean: float | None = None
        has_color_channels = image.ndim == 3 and image.shape[2] >= 3
        if has_color_channels:
            bgr = image[:, :, :3]
            saturation_mean = float(cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)[:, :, 1].mean())

        thresholds = self.thresholds
        is_blurry = blur_variance < thresholds.blur_variance_min
        is_noisy = noise_score > thresholds.noise_score_max
        is_low_contrast = contrast < thresholds.contrast_stddev_min
        is_underexposed = brightness < thresholds.brightness_min
        is_overexposed = brightness > thresholds.brightness_max
        is_low_resolution = min(image.shape[:2]) < thresholds.min_dimension_pixels

        recommendations: list[PreprocessingOperation] = []
        if has_color_channels and saturation_mean is not None:
            if saturation_mean <= thresholds.grayscale_saturation_max:
                recommendations.append(PreprocessingOperation.GRAYSCALE)
        if thresholds.skew_angle_min_degrees <= abs(skew_angle) <= (
            thresholds.skew_angle_max_degrees
        ):
            recommendations.append(PreprocessingOperation.DESKEW)
        if is_noisy:
            recommendations.append(PreprocessingOperation.DENOISE)
        if is_low_contrast or is_underexposed or is_overexposed:
            recommendations.append(PreprocessingOperation.ENHANCE_CONTRAST)

        return ImageQualityReport(
            width=int(image.shape[1]),
            height=int(image.shape[0]),
            blur_variance=blur_variance,
            brightness=brightness,
            contrast_stddev=contrast,
            noise_score=noise_score,
            skew_angle_degrees=skew_angle,
            saturation_mean=saturation_mean,
            is_blurry=is_blurry,
            is_noisy=is_noisy,
            is_low_contrast=is_low_contrast,
            is_underexposed=is_underexposed,
            is_overexposed=is_overexposed,
            is_low_resolution=is_low_resolution,
            recommendations=tuple(recommendations),
        )

    @staticmethod
    def _to_grayscale(image: np.ndarray) -> np.ndarray:
        if image.ndim == 2:
            return image
        if image.shape[2] == 1:
            return image[:, :, 0]
        conversion = cv2.COLOR_BGRA2GRAY if image.shape[2] == 4 else cv2.COLOR_BGR2GRAY
        return cv2.cvtColor(image, conversion)

    @staticmethod
    def _estimate_skew(gray: np.ndarray) -> float:
        """Estimate small page rotation from the dominant text-line angle."""
        blurred = cv2.GaussianBlur(gray, (3, 3), 0)
        edges = cv2.Canny(blurred, 50, 150, apertureSize=3)
        lines = cv2.HoughLinesP(
            edges,
            rho=1,
            theta=np.pi / 180,
            threshold=max(30, gray.shape[1] // 20),
            minLineLength=max(30, gray.shape[1] // 12),
            maxLineGap=10,
        )
        if lines is None:
            return 0.0
        angles: list[float] = []
        for line in lines.reshape(-1, 4):
            x0, y0, x1, y1 = (int(value) for value in line)
            angle = float(np.degrees(np.arctan2(y1 - y0, x1 - x0)))
            if abs(angle) <= 15.0:
                angles.append(angle)
        return float(np.median(angles)) if angles else 0.0