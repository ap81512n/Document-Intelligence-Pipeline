"""Token-aware segmentation for long document-extraction inputs."""

import re

from document_intelligence.processing.context_window import (
    ContextWindowExceededError,
    ContextWindowManager,
)
from document_intelligence.processing.text_cleaner import TextCleaner
from document_intelligence.schemas.document import (
    Document,
    DocumentPage,
    DocumentSegment,
    LayoutElementType,
    SegmentSourceReference,
    TextBlock,
)


class DocumentSegmenter:
    """Split long contracts while retaining logical boundaries and provenance."""

    def __init__(
        self,
        context_window: ContextWindowManager,
        max_segment_tokens: int | None = None,
        text_cleaner: TextCleaner | None = None,
    ) -> None:
        if max_segment_tokens is not None and max_segment_tokens <= 0:
            raise ValueError("max_segment_tokens must be positive")
        self.context_window = context_window
        self.max_segment_tokens = max_segment_tokens
        self.text_cleaner = text_cleaner or TextCleaner()

    def segment(
        self,
        document: Document,
        instructions: str = "",
        schema: str = "",
    ) -> tuple[DocumentSegment, ...]:
        """Segment document blocks without exceeding reserved context capacity."""
        context_budget = self.context_window.available_content_tokens(instructions, schema)
        token_budget = min(
            context_budget,
            self.max_segment_tokens if self.max_segment_tokens is not None else context_budget,
        )
        if token_budget < 1:
            raise ContextWindowExceededError(
                "Instructions, schema, output, and safety reservations leave no document tokens"
            )

        segments: list[DocumentSegment] = []
        current_texts: list[str] = []
        current_references: list[SegmentSourceReference] = []
        current_page: int | None = None

        def flush() -> None:
            nonlocal current_texts, current_references, current_page
            if not current_texts:
                return
            text = "\n\n".join(current_texts)
            usage = self.context_window.ensure_fits(text, instructions, schema)
            segment_index = len(segments)
            page_numbers = tuple(
                dict.fromkeys(reference.page_number for reference in current_references)
            )
            segments.append(
                DocumentSegment(
                    segment_id=f"{document.document_id}:segment:{segment_index + 1:04d}",
                    document_id=document.document_id,
                    segment_index=segment_index,
                    text=text,
                    token_count=usage.content_tokens,
                    page_numbers=page_numbers,
                    source_references=tuple(current_references),
                )
            )
            current_texts = []
            current_references = []
            current_page = None

        for page in document.pages:
            for block in self._page_blocks(page):
                if current_page is not None and page.page_number != current_page:
                    flush()
                if block.element_type is LayoutElementType.HEADING:
                    flush()

                prepared_chunks = self._block_chunks(block, token_budget)
                if len(prepared_chunks) > 1:
                    flush()
                    for chunk_text, start_offset, end_offset in prepared_chunks:
                        current_texts.append(chunk_text)
                        current_references.append(
                            self._reference(block, start_offset, end_offset)
                        )
                        current_page = page.page_number
                        flush()
                    continue

                chunk_text, start_offset, end_offset = prepared_chunks[0]
                candidate_text = "\n\n".join((*current_texts, chunk_text))
                if current_texts and self.context_window.count_tokens(
                    candidate_text
                ) > token_budget:
                    flush()
                current_texts.append(chunk_text)
                current_references.append(self._reference(block, start_offset, end_offset))
                current_page = page.page_number

        flush()
        return tuple(segments)

    @staticmethod
    def _page_blocks(page: DocumentPage) -> tuple[TextBlock, ...]:
        """Use explicit layout blocks, or a full-page text block as a safe fallback."""
        if page.text_blocks:
            return tuple(sorted(page.text_blocks, key=lambda item: item.reading_order))
        if not page.text.strip():
            return ()
        return (
            TextBlock(
                block_id=f"page-{page.page_number}-full-text",
                page_number=page.page_number,
                reading_order=0,
                element_type=LayoutElementType.PARAGRAPH,
                text=page.text,
                original_text=page.text,
                extraction_method=page.extraction_method,
                source_start=0,
                source_end=len(page.text),
            ),
        )

    def _block_chunks(
        self,
        block: TextBlock,
        token_budget: int,
    ) -> list[tuple[str, int, int]]:
        """Keep whole blocks together or split a long block at safe character boundaries."""
        source_text = block.original_text
        cleaned_text = self.text_cleaner.clean(source_text).text or block.text
        if self.context_window.count_tokens(cleaned_text) <= token_budget:
            return [(cleaned_text, block.source_start, block.source_end)]

        chunks: list[tuple[str, int, int]] = []
        start = 0
        while start < len(source_text):
            word_boundaries = [
                match.end()
                for match in re.finditer(r"\S+\s*", source_text[start:])
            ]
            candidates = sorted({start + end for end in word_boundaries if end > 0})
            if not candidates or candidates[-1] != len(source_text):
                candidates.append(len(source_text))

            end = self._largest_fitting_boundary(source_text, start, candidates, token_budget)
            if end is None:
                character_boundaries = list(range(start + 1, len(source_text) + 1))
                end = self._largest_fitting_boundary(
                    source_text,
                    start,
                    character_boundaries,
                    token_budget,
                )
            if end is None or end <= start:
                raise ContextWindowExceededError(
                    f"A single source character exceeds the {token_budget}-token segment budget"
                )

            raw_chunk = source_text[start:end]
            chunk_text = self.text_cleaner.clean(raw_chunk).text
            if chunk_text:
                if self.context_window.count_tokens(chunk_text) > token_budget:
                    raise ContextWindowExceededError(
                        "Unable to split block within the token budget"
                    )
                chunks.append(
                    (
                        chunk_text,
                        block.source_start + start,
                        block.source_start + end,
                    )
                )
            start = end

        if not chunks:
            raise ValueError(f"Text block {block.block_id} has no segmentable content")
        return chunks

    def _largest_fitting_boundary(
        self,
        source_text: str,
        start: int,
        candidates: list[int],
        token_budget: int,
    ) -> int | None:
        lower = 0
        upper = len(candidates) - 1
        best: int | None = None
        while lower <= upper:
            middle = (lower + upper) // 2
            end = candidates[middle]
            cleaned = self.text_cleaner.clean(source_text[start:end]).text
            if self.context_window.count_tokens(cleaned) <= token_budget:
                best = end
                lower = middle + 1
            else:
                upper = middle - 1
        return best

    @staticmethod
    def _reference(
        block: TextBlock,
        start_offset: int,
        end_offset: int,
    ) -> SegmentSourceReference:
        return SegmentSourceReference(
            page_number=block.page_number,
            block_id=block.block_id,
            extraction_method=block.extraction_method,
            start_offset=start_offset,
            end_offset=end_offset,
            coordinates=block.coordinates,
        )