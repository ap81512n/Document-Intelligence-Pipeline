import hashlib
import re

from pydantic import BaseModel, Field

from document_intelligence.datasets.cuad_loader import RawContract


CATEGORY_PATTERN = re.compile(
    r'related to\s+"([^"]+)"',
    re.IGNORECASE,
)


class EvidenceSpan(BaseModel):
    text: str
    start: int
    end: int
    offset_verified: bool


class FieldAnnotation(BaseModel):
    present: bool = False
    spans: list[EvidenceSpan] = Field(default_factory=list)
    question_ids: list[str] = Field(default_factory=list)


class ContractRecord(BaseModel):
    document_id: str
    title: str
    text: str
    content_hash: str

    fields: dict[str, FieldAnnotation] = Field(default_factory=dict)


def extract_category(question: str) -> str:
    """Extract the contractual category from a CUAD question."""

    match = CATEGORY_PATTERN.search(question)

    if match is None:
        raise ValueError(f"Unable to identify category: {question}")

    return match.group(1).strip()


def content_fingerprint(text: str) -> str:
    """Detect exact duplicates after basic normalization."""

    normalized = " ".join(text.casefold().split())

    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def document_id_for(title: str) -> str:

    return hashlib.sha256(title.encode("utf-8")).hexdigest()


def build_field_registry(
    contracts: list[RawContract],
) -> dict[str, str]:
    """Build a registry of categories and extraction questions."""

    registry: dict[str, str] = {}

    for contract in contracts:
        for paragraph in contract.paragraphs:
            for qa in paragraph.qas:
                category = extract_category(qa.question)

                registry.setdefault(
                    category,
                    qa.question,
                )

    return dict(sorted(registry.items()))


def map_contracts(
    contracts: list[RawContract],
) -> list[ContractRecord]:
    """Convert CUAD annotations into document-level records."""

    records: dict[str, ContractRecord] = {}

    for contract in contracts:
        title = contract.title.strip()

        for paragraph in contract.paragraphs:
            text = paragraph.context

            if not text.strip():
                raise ValueError(f"Empty document: {title}")

            if title not in records:
                records[title] = ContractRecord(
                    document_id=document_id_for(title),
                    title=title,
                    text=text,
                    content_hash=content_fingerprint(text),
                )

            record = records[title]

            if record.text != text:
                raise ValueError(f"Different source texts for contract: {title}")

            for qa in paragraph.qas:
                category = extract_category(qa.question)

                if qa.is_impossible is not None and qa.is_impossible == bool(qa.answers):
                    raise ValueError(f"Inconsistent answer status: {qa.id}")

                field = record.fields.setdefault(
                    category,
                    FieldAnnotation(),
                )

                if qa.id not in field.question_ids:
                    field.question_ids.append(qa.id)

                for answer in qa.answers:
                    start = answer.answer_start

                    end = start + len(answer.text)

                    verified = end <= len(text) and text[start:end] == answer.text

                    span = EvidenceSpan(
                        text=answer.text,
                        start=start,
                        end=end,
                        offset_verified=verified,
                    )

                    if span not in field.spans:
                        field.spans.append(span)

                field.present = bool(field.spans)

    return sorted(
        records.values(),
        key=lambda record: record.document_id,
    )
