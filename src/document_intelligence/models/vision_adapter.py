"""Provider-independent interface and OpenAI vision model adapter."""

from __future__ import annotations

import base64
import json
from collections.abc import Mapping
from importlib import import_module
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator


class VisionError(RuntimeError):
    """Base exception for vision model processing failures."""


class VisionDependencyError(VisionError):
    """Raised when an adapter's optional provider SDK is unavailable."""


class VisionResponseError(VisionError):
    """Raised when a provider response cannot satisfy the shared response schema."""


class VisionImage(BaseModel):
    """A document page image supplied to a vision model."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_number: int = Field(ge=1)
    image_bytes: bytes = Field(min_length=1)
    media_type: str = "image/png"
    width: int = Field(gt=0)
    height: int = Field(gt=0)
    source_path: Path | None = None

    @model_validator(mode="after")
    def validate_media_type(self) -> VisionImage:
        """Accept only raster formats supported by the adapter."""
        if self.media_type not in {"image/png", "image/jpeg", "image/webp"}:
            raise ValueError("media_type must be PNG, JPEG, or WEBP")
        return self


class VisionRequest(BaseModel):
    """Page image and extraction instructions for a vision provider."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    image: VisionImage
    instructions: str = Field(min_length=1)


class VisionUsage(BaseModel):
    """Token usage reported by a vision provider when available."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class VisionResponse(BaseModel):
    """Normalized structured extraction, source provenance and model usage."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    page_number: int = Field(ge=1)
    text: str
    structured_data: dict[str, object] = Field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    usage: VisionUsage = Field(default_factory=VisionUsage)


class VisionModel(Protocol):
    """Provider-independent page-processing contract for vision models."""

    def process_page(self, request: VisionRequest) -> VisionResponse:
        """Analyze a page image according to the supplied instructions."""
        ...


class VisionAdapterConfig(BaseModel):
    """Limits and model settings for the OpenAI-compatible vision adapter."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(default="gpt-4o-mini", min_length=1)
    timeout_seconds: float = Field(default=60.0, gt=0.0, le=600.0)
    max_image_bytes: int = Field(default=20 * 1024 * 1024, gt=0)
    max_retries: int = Field(default=2, ge=0, le=5)


class OpenAIVisionAdapter:
    """OpenAI Chat Completions implementation of the common vision contract.

    The SDK is imported lazily so other providers and tests can use the shared
    models without installing or initializing OpenAI. Provider retries are
    disabled in the SDK and bounded explicitly by ``VisionAdapterConfig``.
    """

    provider_name = "openai"

    def __init__(
        self,
        config: VisionAdapterConfig | None = None,
        api_key: str | None = None,
        client: object | None = None,
    ) -> None:
        self.config = config or VisionAdapterConfig()
        self._api_key = api_key
        self._client = client
        self._retryable_error_types: tuple[type[BaseException], ...] = (
            TimeoutError,
            ConnectionError,
        )

    def process_page(self, request: VisionRequest) -> VisionResponse:
        """Send one image to the configured model and validate its JSON response."""
        image = request.image
        if len(image.image_bytes) > self.config.max_image_bytes:
            raise VisionError(
                f"Page image is {len(image.image_bytes)} bytes; limit is "
                f"{self.config.max_image_bytes} bytes"
            )

        client = self._get_client()
        image_data = base64.b64encode(image.image_bytes).decode("ascii")
        payload = {
            "model": self.config.model,
            "messages": [
                {
                    "role": "system",
                    "content": (
                        "Extract information from document page images. Return one JSON object "
                        'with keys "text", "structured_data", and "warnings". Preserve '
                        "visible wording; mark uncertain or illegible portions in warnings."
                    ),
                },
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": request.instructions},
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:{image.media_type};base64,{image_data}",
                                "detail": "high",
                            },
                        },
                    ],
                },
            ],
            "response_format": {"type": "json_object"},
            "timeout": self.config.timeout_seconds,
        }

        response: object | None = None
        for attempt in range(self.config.max_retries + 1):
            try:
                response = self._create_completion(client, payload)
                break
            except Exception as exc:
                if attempt >= self.config.max_retries or not self._is_retryable(exc):
                    raise VisionError(
                        f"OpenAI vision request failed after {attempt + 1} attempt(s)"
                    ) from exc

        if response is None:
            raise VisionError("OpenAI vision request returned no response")
        return self._normalize_response(response, image.page_number)

    def _get_client(self) -> object:
        if self._client is not None:
            return self._client
        try:
            openai_module = import_module("openai")
        except ImportError as exc:
            raise VisionDependencyError(
                "OpenAI vision support requires the openai package"
            ) from exc

        try:
            self._client = openai_module.OpenAI(
                api_key=self._api_key,
                timeout=self.config.timeout_seconds,
                max_retries=0,
            )
            self._retryable_error_types = tuple(
                error_type
                for error_type in (
                    getattr(openai_module, "APIConnectionError", None),
                    getattr(openai_module, "APITimeoutError", None),
                    getattr(openai_module, "RateLimitError", None),
                    getattr(openai_module, "InternalServerError", None),
                )
                if isinstance(error_type, type)
            )
        except Exception as exc:
            raise VisionDependencyError("Unable to initialize the OpenAI client") from exc
        return self._client

    def _is_retryable(self, error: BaseException) -> bool:
        return bool(self._retryable_error_types) and isinstance(
            error,
            self._retryable_error_types,
        )

    @staticmethod
    def _create_completion(client: object, payload: dict[str, object]) -> object:
        chat = getattr(client, "chat", None)
        completions = getattr(chat, "completions", None)
        create = getattr(completions, "create", None)
        if not callable(create):
            raise VisionDependencyError("Vision client must expose chat.completions.create")
        return create(**payload)

    def _normalize_response(self, response: object, page_number: int) -> VisionResponse:
        try:
            provider_response: Any = response
            choices = provider_response.choices
            message = choices[0].message
            content = message.content
            if not isinstance(content, str):
                raise TypeError("response content is not text")
            decoded = json.loads(content)
            if not isinstance(decoded, Mapping):
                raise TypeError("response JSON is not an object")

            text = decoded.get("text")
            structured_data = decoded.get("structured_data", {})
            warnings = decoded.get("warnings", [])
            if not isinstance(text, str):
                raise TypeError('response JSON must contain a string "text" field')
            if not isinstance(structured_data, Mapping):
                raise TypeError('response "structured_data" must be an object')
            if not isinstance(warnings, list) or not all(
                isinstance(warning, str) for warning in warnings
            ):
                raise TypeError('response "warnings" must be a list of strings')

            usage_object = getattr(provider_response, "usage", None)
            usage = VisionUsage(
                input_tokens=_optional_int(getattr(usage_object, "prompt_tokens", None)),
                output_tokens=_optional_int(getattr(usage_object, "completion_tokens", None)),
                total_tokens=_optional_int(getattr(usage_object, "total_tokens", None)),
            )
            returned_model = getattr(provider_response, "model", None)
            return VisionResponse(
                page_number=page_number,
                text=text,
                structured_data=dict(structured_data),
                warnings=tuple(warnings),
                provider=self.provider_name,
                model=returned_model if isinstance(returned_model, str) else self.config.model,
                usage=usage,
            )
        except VisionError:
            raise
        except Exception as exc:
            raise VisionResponseError(
                "OpenAI vision response did not match the structured response contract"
            ) from exc


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    try:
        parsed = int(str(value))
    except (TypeError, ValueError):
        return None
    return parsed if parsed >= 0 else None