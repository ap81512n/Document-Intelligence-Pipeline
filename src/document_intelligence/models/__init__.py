"""Provider-independent model contracts."""

from document_intelligence.models.vision_adapter import (
    OpenAIVisionAdapter,
    VisionAdapterConfig,
    VisionDependencyError,
    VisionError,
    VisionImage,
    VisionModel,
    VisionRequest,
    VisionResponse,
    VisionResponseError,
    VisionUsage,
)

__all__ = [
    "OpenAIVisionAdapter",
    "VisionAdapterConfig",
    "VisionDependencyError",
    "VisionError",
    "VisionImage",
    "VisionModel",
    "VisionRequest",
    "VisionResponse",
    "VisionResponseError",
    "VisionUsage",
]