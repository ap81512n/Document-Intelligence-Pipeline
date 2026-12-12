import os
from collections.abc import Iterator

import pytest


@pytest.fixture(autouse=True)
def isolate_document_intelligence_environment(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[None]:
    """Prevent local configuration from affecting unit tests."""

    for key in list(os.environ):
        if key.upper().startswith("DI_"):
            monkeypatch.delenv(key, raising=False)

    temporary_directory = tmp_path_factory.mktemp("settings")

    monkeypatch.chdir(temporary_directory)

    yield
