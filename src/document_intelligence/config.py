from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration for the application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        env_prefix="DI_",
        env_ignore_empty=True,
        extra="ignore",
    )

    # Application configuration
    app_name: str = "Enterprise Document Intelligence"
    app_version: str = "0.1.0"

    environment: Literal[
        "development",
        "testing",
        "staging",
        "production",
    ] = "development"

    debug: bool = False

    # Document processing configuration
    max_file_size_mb: int = Field(
        default=25,
        gt=0,
        le=500,
    )

    max_document_pages: int = Field(
        default=300,
        gt=0,
    )

    storage_path: Path = Path("data/documents")
    artifacts_path: Path = Path("artifacts")

    # AI configuration
    llm_provider: Literal["openai", "huggingface"] = "openai"

    llm_model: str | None = None

    openai_api_key: SecretStr | None = None

    llm_temperature: float = Field(
        default=0.0,
        ge=0.0,
        le=2.0,
    )

    llm_timeout_seconds: int = Field(
        default=60,
        gt=0,
    )

    llm_max_retries: int = Field(
        default=3,
        ge=0,
        le=10,
    )

    # Logging configuration
    log_level: Literal[
        "DEBUG",
        "INFO",
        "WARNING",
        "ERROR",
        "CRITICAL",
    ] = "INFO"

    @property
    def max_file_size_bytes(self) -> int:
        """Convert the configured file limit into bytes."""
        return self.max_file_size_mb * 1024 * 1024


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Load and reuse application configuration."""
    return Settings()
