import hashlib
from pathlib import Path

import pytest

from document_intelligence.ingestion import (
    FileTooLargeError,
    IngestionRequest,
    IngestionService,
    IngestionStatus,
    InvalidDocumentError,
    LocalDocumentStorage,
    UnsupportedDocumentError,
)


def make_service(storage_root: Path) -> IngestionService:
    return IngestionService(storage=LocalDocumentStorage(storage_root))


def test_ingest_valid_pdf_returns_canonical_metadata(tmp_path: Path) -> None:
    pdf_content = b"%PDF-1.7\nminimal test PDF\n%%EOF"
    source_path = tmp_path / "contract.pdf"
    source_path.write_bytes(pdf_content)
    storage_root = tmp_path / "stored"

    result = make_service(storage_root).ingest(source_path)

    checksum = hashlib.sha256(pdf_content).hexdigest()
    assert result.duplicate is False
    assert result.metadata.document_id == checksum
    assert result.metadata.checksum_sha256 == checksum
    assert result.metadata.filename == "contract.pdf"
    assert result.metadata.size_bytes == len(pdf_content)
    assert result.metadata.status is IngestionStatus.INGESTED
    assert result.metadata.storage_path.is_relative_to(storage_root)
    assert result.metadata.storage_path.read_bytes() == pdf_content


def test_ingest_rejects_invalid_pdf_signature(tmp_path: Path) -> None:
    source_path = tmp_path / "not-a-pdf.pdf"
    source_path.write_bytes(b"not a PDF")
    storage_root = tmp_path / "stored"

    with pytest.raises(InvalidDocumentError, match="PDF signature"):
        make_service(storage_root).ingest(source_path)

    assert not storage_root.exists()


def test_ingest_rejects_unsupported_file_type(tmp_path: Path) -> None:
    source_path = tmp_path / "document.txt"
    source_path.write_bytes(b"%PDF-1.7\ncontent")

    with pytest.raises(UnsupportedDocumentError, match="Only PDF"):
        make_service(tmp_path / "stored").ingest(source_path)


def test_ingest_rejects_file_over_25_mib(tmp_path: Path) -> None:
    source_path = tmp_path / "oversized.pdf"
    source_path.write_bytes(b"%PDF-")
    with source_path.open("r+b") as stream:
        stream.truncate(IngestionService.MAX_FILE_SIZE_BYTES + 1)

    with pytest.raises(FileTooLargeError, match="size limit"):
        make_service(tmp_path / "stored").ingest(source_path)


def test_duplicate_content_is_not_stored_twice(tmp_path: Path) -> None:
    pdf_content = b"%PDF-1.7\nidentical content\n%%EOF"
    first_path = tmp_path / "first.pdf"
    second_path = tmp_path / "renamed.pdf"
    first_path.write_bytes(pdf_content)
    second_path.write_bytes(pdf_content)
    storage_root = tmp_path / "stored"
    service = make_service(storage_root)

    first_result = service.ingest(first_path)
    second_result = service.ingest(second_path)

    assert first_result.duplicate is False
    assert second_result.duplicate is True
    assert second_result.metadata.status is IngestionStatus.DUPLICATE
    assert second_result.metadata.document_id == first_result.metadata.document_id
    assert second_result.metadata.storage_path == first_result.metadata.storage_path
    stored_files = [path for path in storage_root.rglob("*") if path.is_file()]
    assert len(stored_files) == 1


def test_ingest_sanitizes_requested_filename(tmp_path: Path) -> None:
    source_path = tmp_path / "source.pdf"
    source_path.write_bytes(b"%PDF-1.7\ncontent")
    storage_root = tmp_path / "stored"

    result = make_service(storage_root).ingest(
        IngestionRequest(
            source_path=source_path,
            filename="../../outside.pdf",
        )
    )

    assert result.metadata.filename == "outside.pdf"
    assert result.metadata.storage_path.is_relative_to(storage_root)