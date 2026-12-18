"""Vision-based extraction for difficult document pages."""

from document_intelligence.extraction.models import (
    DocumentClassification,
    ExtractionMethod,
    ImageStatistics,
    ParsedPage,
    TextStatistics,
    route_for_classification,
)
from document_intelligence.extraction.pdf_utils import get_text_statistics
from document_intelligence.models.vision_adapter import (
    VisionImage,
    VisionModel,
    VisionRequest,
)
from document_intelligence.parsers.ocr.base import normalize_ocr_text


class MultimodalParser:
    """Use a vision model for page transcription and layout-aware extraction."""

    UNVERIFIED_WARNING = (
        "Vision-model transcription is unverified and requires downstream validation."
    )

    def __init__(self, vision_model: VisionModel, instructions: str | None = None) -> None:
        self.vision_model = vision_model
        self.instructions = instructions or (
            "Transcribe all readable document text in reading order. Preserve table rows and "
            "columns in a clear text representation. Include uncertain or illegible areas in "
            "warnings and return useful key-value structure when possible."
        )

    def parse_page(
        self,
        image: VisionImage,
        *,
        instructions: str | None = None,
        classification: DocumentClassification = DocumentClassification.UNKNOWN,
        text_statistics: TextStatistics | None = None,
        image_statistics: ImageStatistics | None = None,
    ) -> ParsedPage:
        """Parse one page and return a provenance-bearing, explicitly unverified result."""
        request = VisionRequest(
            image=image,
            instructions=instructions or self.instructions,
        )
        response = self.vision_model.process_page(request)
        if response.page_number != image.page_number:
            raise ValueError(
                f"Vision model returned page {response.page_number} for input page "
                f"{image.page_number}"
            )

        text = normalize_ocr_text(response.text)
        page_text_statistics = text_statistics or get_text_statistics(text)
        page_image_statistics = image_statistics or self._default_image_statistics(image)
        warnings = (self.UNVERIFIED_WARNING, *response.warnings)
        return ParsedPage(
            source_path=image.source_path,
            page_number=image.page_number,
            classification=classification,
            route=route_for_classification(classification),
            text_statistics=page_text_statistics,
            image_statistics=page_image_statistics,
            extraction_method=ExtractionMethod.VISION,
            text=text,
            warnings=warnings,
            requires_ocr=False,
            transcription_verified=False,
            structured_data=response.structured_data,
            provider=response.provider,
            model=response.model,
        )

    @staticmethod
    def _default_image_statistics(image: VisionImage) -> ImageStatistics:
        """Represent the supplied raster as a page-sized image when PDF metrics are absent."""
        page_area = float(image.width * image.height)
        return ImageStatistics(
            image_count=1,
            image_area_points=page_area,
            page_area_points=page_area,
            image_area_ratio=1.0,
        )