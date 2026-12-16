"""Local checksum-addressed storage for ingested documents."""

import hashlib
import os
import re
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True, slots=True)
class StoredDocument:
    """Storage location and duplicate status returned by the storage layer."""

    path: Path
    duplicate: bool


class DocumentStorage(Protocol):
    """Storage interface consumed by the ingestion workflow."""

    def store(
        self,
        content: bytes,
        checksum_sha256: str,
        filename: str,
    ) -> StoredDocument: ...


class LocalDocumentStorage:
    """Store documents beneath a configured root using SHA-256 paths."""

    _CHECKSUM_PATTERN = re.compile(r"^[0-9a-f]{64}$")

    def __init__(self, root: Path) -> None:
        self.root = Path(root).expanduser().resolve()

    def store(
        self,
        content: bytes,
        checksum_sha256: str,
        filename: str,
    ) -> StoredDocument:
        """Atomically store content, returning an existing path for duplicates."""
        if not self._CHECKSUM_PATTERN.fullmatch(checksum_sha256):
            raise ValueError("checksum_sha256 must be a lowercase SHA-256 digest")

        actual_checksum = hashlib.sha256(content).hexdigest()
        if actual_checksum != checksum_sha256:
            raise ValueError("Provided checksum does not match document content")

        safe_filename = self._safe_filename(filename)
        self.root.mkdir(parents=True, exist_ok=True)
        prefix_directory = self.root / checksum_sha256[:2]
        if prefix_directory.is_symlink():
            raise ValueError("Storage path escapes the configured storage root")
        prefix_directory.mkdir(exist_ok=True)
        self._ensure_within_root(prefix_directory)

        checksum_directory = prefix_directory / checksum_sha256
        if checksum_directory.is_symlink():
            raise ValueError("Storage path escapes the configured storage root")
        checksum_directory.mkdir(exist_ok=True)
        self._ensure_within_root(checksum_directory)

        for existing_path in checksum_directory.iterdir():
            if existing_path.is_file() and not existing_path.is_symlink():
                if self._file_checksum(existing_path) == checksum_sha256:
                    return StoredDocument(path=existing_path, duplicate=True)

        destination = checksum_directory / safe_filename
        self._ensure_within_root(destination)
        self._atomic_write(destination, content)
        return StoredDocument(path=destination, duplicate=False)

    def _safe_filename(self, filename: str) -> str:
        """Reduce a supplied filename to a safe, non-empty path component."""
        normalized = filename.replace("\\", "/")
        safe_filename = normalized.rsplit("/", maxsplit=1)[-1]
        if not safe_filename or safe_filename in {".", ".."} or "\0" in safe_filename:
            raise ValueError("filename must contain a safe file name")
        return safe_filename

    def _ensure_within_root(self, path: Path) -> None:
        """Reject paths redirected outside the storage root by symlinks."""
        resolved_path = path.resolve()
        if not resolved_path.is_relative_to(self.root):
            raise ValueError("Storage path escapes the configured storage root")

    @staticmethod
    def _file_checksum(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    @staticmethod
    def _atomic_write(destination: Path, content: bytes) -> None:
        file_descriptor, temporary_name = tempfile.mkstemp(
            dir=destination.parent,
            prefix=".ingest-",
            suffix=".tmp",
        )
        temporary_path = Path(temporary_name)
        try:
            with os.fdopen(file_descriptor, "wb") as stream:
                stream.write(content)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary_path, destination)
        except BaseException:
            temporary_path.unlink(missing_ok=True)
            raise