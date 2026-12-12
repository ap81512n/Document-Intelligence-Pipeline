import pytest
from pydantic import ValidationError

from document_intelligence.config import Settings, get_settings


def test_default_configuration() -> None:
    settings = Settings(_env_file=None)

    assert settings.app_version == "0.1.0"
    assert settings.environment == "development"
    assert settings.debug is False


def test_environment_variable_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("DI_MAX_FILE_SIZE_MB", "50")

    settings = Settings(_env_file=None)

    assert settings.max_file_size_mb == 50


def test_file_size_conversion() -> None:
    settings = Settings(
        _env_file=None,
        max_file_size_mb=10,
    )

    assert settings.max_file_size_bytes == 10 * 1024 * 1024


def test_invalid_file_size() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            max_file_size_mb=-10,
        )


def test_invalid_temperature() -> None:
    with pytest.raises(ValidationError):
        Settings(
            _env_file=None,
            llm_temperature=3.0,
        )


def test_invalid_environment(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "DI_ENVIRONMENT",
        "invalid-environment",
    )

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_secret_is_masked(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(
        "DI_OPENAI_API_KEY",
        "test-secret-key",
    )

    settings = Settings(_env_file=None)

    assert settings.openai_api_key is not None
    assert "test-secret-key" not in repr(settings)


def test_settings_cache() -> None:
    get_settings.cache_clear()

    try:
        first_instance = get_settings()
        second_instance = get_settings()

        assert first_instance is second_instance
    finally:
        get_settings.cache_clear()
