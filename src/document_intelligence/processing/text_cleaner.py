"""Conservative text normalization that retains original source wording."""

import re
from collections.abc import Iterable

from pydantic import BaseModel, ConfigDict, Field


class CleanedTextBlock(BaseModel):
    """Normalized logical text block and its exact original page substring."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    original_text: str
    kind: str
    source_start: int = Field(ge=0)
    source_end: int = Field(ge=0)


class CleanedText(BaseModel):
    """Cleaned page text, original source, and removed recurring page furniture."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    original_text: str
    blocks: tuple[CleanedTextBlock, ...]
    removed_repeated_lines: tuple[str, ...] = ()


class TextCleaner:
    """Normalize layout artifacts without altering legal words or numbers."""

    _HEADING_RE = re.compile(
        r"^(?:(?:section|article|clause|schedule|exhibit|appendix)\b|"
        r"\d+(?:\.\d+)*\s+[A-Z])",
        re.IGNORECASE,
    )
    _LIST_RE = re.compile(r"^(?:\(?\d+(?:\.\d+)*\)?[.)]|[a-zA-Z][.)]|[•▪◦‣])\s+")

    def __init__(self, repeated_line_min_pages: int = 2, boundary_lines: int = 3) -> None:
        if repeated_line_min_pages < 2:
            raise ValueError("repeated_line_min_pages must be at least 2")
        if boundary_lines < 1:
            raise ValueError("boundary_lines must be positive")
        self.repeated_line_min_pages = repeated_line_min_pages
        self.boundary_lines = boundary_lines

    def find_repeated_headers(
        self,
        pages: Iterable[tuple[int, str]],
    ) -> frozenset[str]:
        """Find short lines repeated near the top or bottom of multiple pages."""
        page_occurrences: dict[str, set[int]] = {}
        display_text: dict[str, str] = {}
        for page_number, text in pages:
            lines = [line.strip() for line in text.splitlines() if line.strip()]
            boundary = (*lines[: self.boundary_lines], *lines[-self.boundary_lines :])
            for line in boundary:
                normalized = self._normalize_repeat_key(line)
                if not normalized or len(normalized) > 120:
                    continue
                page_occurrences.setdefault(normalized, set()).add(page_number)
                display_text[normalized] = line
        return frozenset(
            display_text[key]
            for key, pages_seen in page_occurrences.items()
            if len(pages_seen) >= self.repeated_line_min_pages
        )

    def clean(
        self,
        text: str,
        repeated_lines: Iterable[str] = (),
    ) -> CleanedText:
        """Clean one page while preserving exact source lines and offset spans."""
        repeated_keys = {self._normalize_repeat_key(line) for line in repeated_lines}
        blocks: list[CleanedTextBlock] = []
        removed: list[str] = []
        group_lines: list[str] = []
        group_start = 0
        group_end = 0
        group_type = "paragraph"
        cursor = 0

        def flush_group() -> None:
            nonlocal group_lines, group_start, group_end
            if not group_lines:
                return
            original = "".join(group_lines)
            normalized = self._normalize_group(group_lines, group_type)
            if normalized:
                blocks.append(
                    CleanedTextBlock(
                        text=normalized,
                        original_text=original,
                        kind=group_type,
                        source_start=group_start,
                        source_end=group_end,
                    )
                )
            group_lines = []

        source_lines = text.splitlines(keepends=True)
        if not source_lines and text:
            source_lines = [text]

        for source_line in source_lines:
            line_start = cursor
            cursor += len(source_line)
            line = source_line.rstrip("\r\n")
            stripped = self._normalize_line(line)
            repeated_key = self._normalize_repeat_key(stripped)
            if stripped and repeated_key in repeated_keys:
                flush_group()
                removed.append(stripped)
                continue
            if not stripped:
                flush_group()
                continue

            line_type = self._line_type(line.strip())
            if line_type == "paragraph":
                if group_lines and group_type != "paragraph":
                    flush_group()
                if not group_lines:
                    group_start = line_start
                    group_type = "paragraph"
                group_lines.append(source_line)
                group_end = cursor
                continue

            if line_type == "table_row":
                if group_lines and group_type != "table":
                    flush_group()
                if not group_lines:
                    group_start = line_start
                    group_type = "table"
                group_lines.append(source_line)
                group_end = cursor
                continue

            flush_group()
            group_lines = [source_line]
            group_start = line_start
            group_end = cursor
            group_type = line_type
            flush_group()

        flush_group()
        cleaned_text = "\n\n".join(block.text for block in blocks)
        return CleanedText(
            text=cleaned_text,
            original_text=text,
            blocks=tuple(blocks),
            removed_repeated_lines=tuple(removed),
        )

    @staticmethod
    def _normalize_repeat_key(text: str) -> str:
        return re.sub(r"\s+", " ", text).strip().casefold()

    @staticmethod
    def _normalize_line(line: str) -> str:
        line = line.replace("\u00a0", " ").replace("\u200b", "").replace("\ufeff", "")
        line = line.replace("\u00ad", "")
        line = "".join(
            character
            for character in line
            if character in "\t " or character >= " " and character != "\x7f"
        )
        return re.sub(r"[\t ]+", " ", line).strip()

    def _line_type(self, line: str) -> str:
        if self._looks_like_table_row(line):
            return "table_row"
        if self._HEADING_RE.match(line):
            return "heading"
        if (
            len(line) <= 120
            and any(character.isalpha() for character in line)
            and line == line.upper()
        ):
            return "heading"
        if self._LIST_RE.match(line):
            return "list_item"
        return "paragraph"

    @staticmethod
    def _looks_like_table_row(line: str) -> bool:
        if "|" in line or "\t" in line:
            return True
        return len(re.split(r"\s{3,}", line.strip())) >= 3

    def _normalize_group(self, source_lines: list[str], group_type: str) -> str:
        if group_type == "table":
            return "\n".join(
                normalized
                for normalized in (
                    self._normalize_table_row(line.rstrip("\r\n")) for line in source_lines
                )
                if normalized
            )
        lines = [self._normalize_line(line.rstrip("\r\n")) for line in source_lines]
        if group_type == "paragraph":
            return " ".join(line for line in lines if line)
        return next((line for line in lines if line), "")

    def _normalize_table_row(self, line: str) -> str:
        if "|" in line:
            cells = [self._normalize_line(cell) for cell in line.split("|")]
        elif "\t" in line:
            cells = [self._normalize_line(cell) for cell in line.split("\t")]
        else:
            cells = [self._normalize_line(cell) for cell in re.split(r"\s{3,}", line)]
        return " | ".join(cell for cell in cells if cell)