"""Typed models shared by document ingestion components."""

from enum import StrEnum
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator


class IngestionStatus(StrEnum):
    """Final state of a document ingestion attempt."""

    INGESTED = "ingested"
    DUPLICATE = "duplicate"


class IngestionRequest(BaseModel):
    """A local PDF supplied for ingestion."""

    model_config = ConfigDict(extra="forbid")

    source_path: Path
    filename: str | None = Field(default=None, min_length=1)


class DocumentMetadata(BaseModel):
    """Stable identity and storage metadata for a document."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    document_id: str = Field(pattern=r"^[0-9a-f]{64}$")
    checksum_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    filename: str = Field(min_length=1)
    size_bytes: int = Field(ge=0)
    storage_path: Path
    status: IngestionStatus

    @model_validator(mode="after")
    def document_id_matches_checksum(self) -> "DocumentMetadata":
        """Use the content checksum as the canonical document identity."""
        if self.document_id != self.checksum_sha256:
            raise ValueError("document_id must match checksum_sha256")
        return self


class IngestionResult(BaseModel):
    """Outcome and canonical metadata for a PDF ingestion attempt."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    metadata: DocumentMetadata
    duplicate: bool
