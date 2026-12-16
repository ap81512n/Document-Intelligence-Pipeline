"""Validate and persist supported PDF documents."""

import hashlib
from pathlib import Path

from document_intelligence.config import get_settings
from document_intelligence.ingestion.models import (
    DocumentMetadata,
    IngestionRequest,
    IngestionResult,
    IngestionStatus,
)
from document_intelligence.ingestion.storage import DocumentStorage, LocalDocumentStorage


class InvalidDocumentError(ValueError):
    """Raised when a supplied document is not a valid PDF input."""


class UnsupportedDocumentError(InvalidDocumentError):
    """Raised when the document type is not supported by this pipeline."""


class FileTooLargeError(InvalidDocumentError):
    """Raised when a document exceeds the ingestion size limit."""


class IngestionService:
    """Validate PDF inputs and coordinate checksum-based document storage."""

    MAX_FILE_SIZE_BYTES = 25 * 1024 * 1024
    PDF_SIGNATURE = b"%PDF-"

    def __init__(
        self,
        storage: DocumentStorage | None = None,
        max_file_size_bytes: int = MAX_FILE_SIZE_BYTES,
    ) -> None:
        if not 0 < max_file_size_bytes <= self.MAX_FILE_SIZE_BYTES:
            raise ValueError("max_file_size_bytes must be between 1 byte and 25 MiB")

        self.storage = storage or LocalDocumentStorage(get_settings().storage_path)
        self.max_file_size_bytes = max_file_size_bytes

    def ingest(self, request: IngestionRequest | Path | str) -> IngestionResult:
        """Validate and store a PDF, returning its canonical metadata."""
        ingestion_request = (
            request
            if isinstance(request, IngestionRequest)
            else IngestionRequest(source_path=Path(request))
        )
        source_path = ingestion_request.source_path
        filename = ingestion_request.filename or source_path.name

        if Path(filename).suffix.lower() != ".pdf":
            raise UnsupportedDocumentError("Only PDF documents are supported")

        if not source_path.is_file():
            raise FileNotFoundError(source_path)

        if source_path.stat().st_size > self.max_file_size_bytes:
            raise FileTooLargeError(
                f"Document exceeds the {self.max_file_size_bytes}-byte size limit"
            )

        with source_path.open("rb") as stream:
            content = stream.read(self.max_file_size_bytes + 1)

        if len(content) > self.max_file_size_bytes:
            raise FileTooLargeError(
                f"Document exceeds the {self.max_file_size_bytes}-byte size limit"
            )

        if not content.startswith(self.PDF_SIGNATURE):
            raise InvalidDocumentError("Document does not have a valid PDF signature")

        checksum_sha256 = hashlib.sha256(content).hexdigest()
        stored_document = self.storage.store(
            content=content,
            checksum_sha256=checksum_sha256,
            filename=filename,
        )
        status = (
            IngestionStatus.DUPLICATE
            if stored_document.duplicate
            else IngestionStatus.INGESTED
        )
        metadata = DocumentMetadata(
            document_id=checksum_sha256,
            checksum_sha256=checksum_sha256,
            filename=filename.replace("\\", "/").rsplit("/", maxsplit=1)[-1],
            size_bytes=len(content),
            storage_path=stored_document.path,
            status=status,
        )
        return IngestionResult(metadata=metadata, duplicate=stored_document.duplicate)