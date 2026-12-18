from pathlib import Path

import pytest

from document_intelligence.extraction.models import (
    DocumentClassification,
    ExtractionMethod,
    ImageStatistics,
    ParsedPage,
    ProcessingRoute,
    TextStatistics,
)
from document_intelligence.processing.context_window import (
    ContextWindowConfig,
    ContextWindowExceededError,
    ContextWindowManager,
)
from document_intelligence.processing.segmenter import DocumentSegmenter
from document_intelligence.schemas.document import (
    Document,
    DocumentPage,
    LayoutElementType,
    TextBlock,
)


def make_document(page_blocks: list[list[tuple[str, LayoutElementType]]]) -> Document:
    source_path = Path("contracts/long-contract.pdf")
    pages: list[DocumentPage] = []
    for page_number, blocks in enumerate(page_blocks, start=1):
        page_text = "\n\n".join(text for text, _ in blocks)
        parsed_page = ParsedPage(
            page_number=page_number,
            source_path=source_path,
            classification=DocumentClassification.DIGITAL,
            route=ProcessingRoute.PDF,
            text_statistics=TextStatistics(
                character_count=len(page_text),
                non_whitespace_character_count=sum(not char.isspace() for char in page_text),
                word_count=len(page_text.split()),
            ),
            image_statistics=ImageStatistics(
                image_count=0,
                image_area_points=0.0,
                page_area_points=612.0 * 792.0,
                image_area_ratio=0.0,
            ),
            extraction_method=ExtractionMethod.NATIVE_PDF,
            text=page_text,
            requires_ocr=False,
        )
        text_blocks: list[TextBlock] = []
        cursor = 0
        for order, (text, element_type) in enumerate(blocks):
            if order:
                cursor += 2
            start = cursor
            end = start + len(text)
            text_blocks.append(
                TextBlock(
                    block_id=f"p{page_number}-b{order + 1}",
                    page_number=page_number,
                    reading_order=order,
                    element_type=element_type,
                    text=text,
                    original_text=text,
                    extraction_method=ExtractionMethod.NATIVE_PDF,
                    source_start=start,
                    source_end=end,
                )
            )
            cursor = end
        page_data = parsed_page.model_dump()
        page_data["text_blocks"] = tuple(text_blocks)
        pages.append(DocumentPage.model_validate(page_data))

    return Document(
        document_id="stable-document-id",
        source_path=source_path,
        extraction_method=ExtractionMethod.NATIVE_PDF,
        classification=DocumentClassification.DIGITAL,
        route=ProcessingRoute.PDF,
        page_count=len(pages),
        pages=tuple(pages),
    )


def make_context_manager(
    max_context_tokens: int = 256,
    instruction_reserve_tokens: int = 20,
    schema_reserve_tokens: int = 15,
    output_reserve_tokens: int = 25,
    safety_margin_tokens: int = 10,
) -> ContextWindowManager:
    return ContextWindowManager(
        ContextWindowConfig(
            model="gpt-4o-mini",
            max_context_tokens=max_context_tokens,
            instruction_reserve_tokens=instruction_reserve_tokens,
            schema_reserve_tokens=schema_reserve_tokens,
            output_reserve_tokens=output_reserve_tokens,
            safety_margin_tokens=safety_margin_tokens,
        )
    )


def test_context_window_reserves_instructions_schema_and_output() -> None:
    manager = make_context_manager()

    assert manager.content_token_budget == 186
    assert manager.available_content_tokens("Detailed extraction instructions" * 10) < 186
    usage = manager.ensure_fits("Extract the payment clause.", "Extract fields", '{"amount": 0}')
    assert usage.fits
    assert usage.reserved_output_tokens == 25
    assert usage.total_tokens <= usage.max_context_tokens


def test_context_window_rejects_over_budget_request() -> None:
    manager = make_context_manager(max_context_tokens=100)
    content = "important contract language " * 100

    with pytest.raises(ContextWindowExceededError, match="exceeding the 100-token context limit"):
        manager.ensure_fits(content)


def test_long_document_is_split_at_page_and_block_boundaries() -> None:
    repeated_clause = "The licensee shall pay $1,250.00 within thirty (30) days. " * 8
    document = make_document(
        [
            [
                ("SECTION 1. PAYMENT", LayoutElementType.HEADING),
                (repeated_clause, LayoutElementType.PARAGRAPH),
                ("SECTION 2. CONFIDENTIALITY", LayoutElementType.HEADING),
                (
                    "The parties shall protect confidential information. " * 6,
                    LayoutElementType.PARAGRAPH,
                ),
            ],
            [
                ("SECTION 3. TERM", LayoutElementType.HEADING),
                ("Term lasts five years. " * 8, LayoutElementType.PARAGRAPH),
            ],
        ]
    )
    manager = make_context_manager()
    segmenter = DocumentSegmenter(manager, max_segment_tokens=55)

    segments = segmenter.segment(document, instructions="Extract key contract fields.")

    assert len(segments) > 3
    assert all(segment.token_count <= 55 for segment in segments)
    assert all(len(segment.page_numbers) == 1 for segment in segments)
    assert all(segment.segment_id.startswith("stable-document-id:segment:") for segment in segments)
    assert [segment.segment_index for segment in segments] == list(range(len(segments)))
    all_text = "\n".join(segment.text for segment in segments)
    assert "$1,250.00" in all_text
    assert "thirty (30) days" in all_text
    assert "confidential information" in all_text
    assert "five years" in all_text


def test_oversized_paragraph_splits_with_exact_source_offsets() -> None:
    long_paragraph = " ".join(
        f"Clause {index} requires payment of ${index},250.00 on day {index + 1}."
        for index in range(1, 45)
    )
    document = make_document([[(long_paragraph, LayoutElementType.PARAGRAPH)]])
    segmenter = DocumentSegmenter(make_context_manager(), max_segment_tokens=35)

    segments = segmenter.segment(document)

    assert len(segments) > 1
    assert all(segment.token_count <= 35 for segment in segments)
    references = [segment.source_references[0] for segment in segments]
    assert all(reference.start_offset < reference.end_offset for reference in references)
    assert references[0].start_offset == 0
    assert references[-1].end_offset == len(long_paragraph)
    assert all(
        left.end_offset == right.start_offset
        for left, right in zip(references, references[1:], strict=False)
    )
    joined = " ".join(segment.text for segment in segments)
    assert "Clause 1" in joined
    assert "Clause 44" in joined
    assert "$44,250.00" in joined


def test_actual_instructions_reduce_segment_budget() -> None:
    manager = make_context_manager(max_context_tokens=300)
    document = make_document(
        [[("Payment obligations apply for thirty (30) days.", LayoutElementType.PARAGRAPH)]]
    )
    short_instructions = manager.available_content_tokens("Read the clauses.")
    long_instructions = manager.available_content_tokens("Read and validate legal clauses. " * 20)
    segmenter = DocumentSegmenter(manager, max_segment_tokens=10_000)

    segments = segmenter.segment(document, instructions="Read and validate legal clauses. " * 20)

    assert long_instructions < short_instructions
    assert len(segments) == 1
    assert manager.fits(segments[0].text, "Read and validate legal clauses. " * 20)


def test_segmenter_falls_back_to_page_text_without_layout_blocks() -> None:
    document = make_document(
        [[("Section 1. Payment obligations survive termination.", LayoutElementType.PARAGRAPH)]]
    )
    page_data = document.pages[0].model_dump()
    page_data["text_blocks"] = ()
    page_data["layout_elements"] = ()
    document = document.model_copy(
        update={"pages": (DocumentPage.model_validate(page_data),)}
    )

    segments = DocumentSegmenter(make_context_manager()).segment(document)

    assert len(segments) == 1
    assert segments[0].text == "Section 1. Payment obligations survive termination."
    assert segments[0].source_references[0].block_id == "page-1-full-text"
