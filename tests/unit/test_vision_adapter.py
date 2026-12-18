import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from document_intelligence.extraction.models import (
    DocumentClassification,
    ExtractionMethod,
)
from document_intelligence.models.vision_adapter import (
    OpenAIVisionAdapter,
    VisionAdapterConfig,
    VisionDependencyError,
    VisionError,
    VisionImage,
    VisionRequest,
    VisionResponse,
    VisionResponseError,
)
from document_intelligence.parsers.multimodal_parser import MultimodalParser


class MockCompletions:
    def __init__(self, outcomes: list[object]) -> None:
        self.outcomes = outcomes
        self.calls: list[dict[str, object]] = []

    def create(self, **kwargs: object) -> object:
        self.calls.append(kwargs)
        outcome = self.outcomes.pop(0)
        if isinstance(outcome, BaseException):
            raise outcome
        return outcome


class MockVisionClient:
    def __init__(self, outcomes: list[object]) -> None:
        completions = MockCompletions(outcomes)
        self.chat = SimpleNamespace(completions=completions)
        self.completions = completions


def make_image(source_path: Path | None = None) -> VisionImage:
    return VisionImage(
        page_number=3,
        image_bytes=b"raster-page-bytes",
        media_type="image/png",
        width=320,
        height=240,
        source_path=source_path,
    )


def make_provider_response(
    content: str | None = None,
    *,
    model: str = "vision-test-model",
    prompt_tokens: int = 120,
    completion_tokens: int = 45,
    total_tokens: int = 165,
) -> object:
    payload = content or json.dumps(
        {
            "text": "Agreement text\nTable: Amount | 100",
            "structured_data": {"amount": 100, "currency": "USD"},
            "warnings": ["One handwritten note is uncertain."],
        }
    )
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=payload))],
        usage=SimpleNamespace(
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            total_tokens=total_tokens,
        ),
        model=model,
    )


def test_openai_adapter_returns_structured_response_and_usage() -> None:
    client = MockVisionClient([make_provider_response()])
    adapter = OpenAIVisionAdapter(
        config=VisionAdapterConfig(
            model="configured-model",
            timeout_seconds=18.0,
            max_image_bytes=1024,
            max_retries=1,
        ),
        client=client,
    )

    result = adapter.process_page(
        VisionRequest(image=make_image(), instructions="Read the contract page and table.")
    )

    call = client.completions.calls[0]
    assert call["model"] == "configured-model"
    assert call["timeout"] == 18.0
    assert call["response_format"] == {"type": "json_object"}
    assert result.page_number == 3
    assert result.provider == "openai"
    assert result.model == "vision-test-model"
    assert result.text == "Agreement text\nTable: Amount | 100"
    assert result.structured_data == {"amount": 100, "currency": "USD"}
    assert result.warnings == ("One handwritten note is uncertain.",)
    assert result.usage.input_tokens == 120
    assert result.usage.output_tokens == 45
    assert result.usage.total_tokens == 165
    messages = call["messages"]
    assert isinstance(messages, list)
    user_message = messages[1]
    assert isinstance(user_message, dict)
    user_content = user_message["content"]
    assert isinstance(user_content, list)
    instruction_content = user_content[0]
    assert isinstance(instruction_content, dict)
    assert instruction_content["text"] == "Read the contract page and table."


def test_openai_adapter_enforces_image_size_before_provider_call() -> None:
    client = MockVisionClient([make_provider_response()])
    adapter = OpenAIVisionAdapter(
        config=VisionAdapterConfig(max_image_bytes=4),
        client=client,
    )

    with pytest.raises(VisionError, match="image is"):
        adapter.process_page(VisionRequest(image=make_image(), instructions="Read this."))

    assert client.completions.calls == []


def test_openai_adapter_retries_transient_errors_with_a_bound() -> None:
    client = MockVisionClient(
        [
            TimeoutError("temporary timeout"),
            ConnectionError("temporary connection"),
            make_provider_response(),
        ]
    )
    adapter = OpenAIVisionAdapter(
        config=VisionAdapterConfig(max_retries=2),
        client=client,
    )

    result = adapter.process_page(VisionRequest(image=make_image(), instructions="Read."))

    assert result.page_number == 3
    assert len(client.completions.calls) == 3


def test_openai_adapter_stops_after_configured_retry_limit() -> None:
    client = MockVisionClient([TimeoutError("transient") for _ in range(5)])
    adapter = OpenAIVisionAdapter(
        config=VisionAdapterConfig(max_retries=2),
        client=client,
    )

    with pytest.raises(VisionError, match="after 3 attempt"):
        adapter.process_page(VisionRequest(image=make_image(), instructions="Read."))

    assert len(client.completions.calls) == 3


def test_openai_adapter_rejects_malformed_structured_response() -> None:
    client = MockVisionClient([make_provider_response(content="not json")])
    adapter = OpenAIVisionAdapter(client=client)

    with pytest.raises(VisionResponseError, match="structured response contract"):
        adapter.process_page(VisionRequest(image=make_image(), instructions="Read."))


def test_openai_adapter_allows_missing_usage_metadata() -> None:
    response = SimpleNamespace(
        choices=[
            SimpleNamespace(
                message=SimpleNamespace(
                    content=json.dumps({"text": "Readable page", "structured_data": {}})
                )
            )
        ]
    )
    adapter = OpenAIVisionAdapter(client=MockVisionClient([response]))

    result = adapter.process_page(VisionRequest(image=make_image(), instructions="Read."))

    assert result.text == "Readable page"
    assert result.usage.input_tokens is None
    assert result.usage.output_tokens is None
    assert result.usage.total_tokens is None


def test_openai_adapter_reports_missing_optional_sdk(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def missing_sdk(_: str) -> object:
        raise ImportError("openai package missing")

    monkeypatch.setattr(
        "document_intelligence.models.vision_adapter.import_module",
        missing_sdk,
    )
    adapter = OpenAIVisionAdapter()

    with pytest.raises(VisionDependencyError, match="requires the openai package"):
        adapter.process_page(VisionRequest(image=make_image(), instructions="Read."))


class MockVisionModel:
    def __init__(self, response: VisionResponse | None = None) -> None:
        self.request: VisionRequest | None = None
        self.response = response or VisionResponse(
            page_number=3,
            text="  Clauses   and\n amounts ",
            structured_data={"clauses": ["assignment", "term"]},
            warnings=("Signature text is unclear.",),
            provider="mock-vision",
            model="layout-model-v2",
        )

    def process_page(self, request: VisionRequest) -> VisionResponse:
        self.request = request
        return self.response


def test_multimodal_parser_returns_unverified_page_provenance() -> None:
    source_path = Path("contracts/sample.pdf")
    model = MockVisionModel()
    parser = MultimodalParser(model, instructions="Extract tables and clauses.")

    parsed = parser.parse_page(
        make_image(source_path),
        classification=DocumentClassification.MIXED,
    )

    assert parsed.source_path == source_path
    assert parsed.page_number == 3
    assert parsed.extraction_method is ExtractionMethod.VISION
    assert parsed.classification is DocumentClassification.MIXED
    assert parsed.text == "Clauses and\namounts"
    assert parsed.transcription_verified is False
    assert parsed.requires_ocr is False
    assert parsed.structured_data == {"clauses": ["assignment", "term"]}
    assert parsed.provider == "mock-vision"
    assert parsed.model == "layout-model-v2"
    assert parsed.warnings[0] == parser.UNVERIFIED_WARNING
    assert parsed.warnings[1] == "Signature text is unclear."
    assert parsed.image_statistics.image_area_ratio == 1.0
    assert model.request is not None
    assert model.request.instructions == "Extract tables and clauses."


def test_multimodal_parser_rejects_page_provenance_mismatch() -> None:
    model = MockVisionModel(
        VisionResponse(
            page_number=4,
            text="Wrong page",
            provider="mock",
            model="mock",
        )
    )
    parser = MultimodalParser(model)

    with pytest.raises(ValueError, match="returned page 4 for input page 3"):
        parser.parse_page(make_image())
