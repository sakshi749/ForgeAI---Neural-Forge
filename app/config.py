"""Central configuration loaded from environment variables and an optional .env file.

Values typed into code stay as defaults. To change the model or folders, edit
``.env`` (see ``.env.example``) or set the variables in the shell. Nothing in
this module is specific to one business domain.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, ValidationInfo, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Runtime settings for ForgeAI.

    Environment variable names are the uppercase field aliases, for example
    ``FORGEAI_MODEL``. A ``.env`` file in the working directory is read when
    it exists. Shell variables win over the file, and the file wins over the
    defaults below.
    """

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
        populate_by_name=True,
    )

    model_name: str = Field(default="qwen2.5:3b", alias="FORGEAI_MODEL")
    ollama_base_url: str = Field(
        default="http://127.0.0.1:11434",
        alias="FORGEAI_OLLAMA_BASE_URL",
    )
    temperature: float = Field(default=0.0, alias="FORGEAI_TEMPERATURE")
    request_timeout_seconds: float = Field(
        default=120.0,
        alias="FORGEAI_REQUEST_TIMEOUT_SECONDS",
    )
    log_level: str = Field(default="INFO", alias="FORGEAI_LOG_LEVEL")
    log_dir: Path = Field(default=Path("logs"), alias="FORGEAI_LOG_DIR")
    artifacts_dir: Path = Field(default=Path("artifacts"), alias="FORGEAI_ARTIFACTS_DIR")
    embedding_model: str = Field(
        default="BAAI/bge-small-en-v1.5",
        alias="FORGEAI_EMBEDDING_MODEL",
    )
    chunk_size: int = Field(default=700, alias="FORGEAI_CHUNK_SIZE", ge=1)
    chunk_overlap: int = Field(default=120, alias="FORGEAI_CHUNK_OVERLAP", ge=0)
    retrieval_top_k: int = Field(default=5, alias="FORGEAI_RETRIEVAL_TOP_K", ge=1)
    retrieval_rrf_k: int = Field(default=60, alias="FORGEAI_RETRIEVAL_RRF_K", ge=1)
    semantic_weight: float = Field(default=1.0, alias="FORGEAI_SEMANTIC_WEIGHT", gt=0)
    bm25_weight: float = Field(default=1.0, alias="FORGEAI_BM25_WEIGHT", gt=0)

    @field_validator("model_name")
    @classmethod
    def model_name_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("FORGEAI_MODEL cannot be empty.")
        return cleaned

    @field_validator("ollama_base_url")
    @classmethod
    def base_url_must_be_http(cls, value: str) -> str:
        cleaned = value.strip().rstrip("/")
        if not cleaned.startswith(("http://", "https://")):
            raise ValueError(
                "FORGEAI_OLLAMA_BASE_URL must start with http:// or https://."
            )
        return cleaned

    @field_validator("temperature")
    @classmethod
    def temperature_in_range(cls, value: float) -> float:
        if not 0.0 <= value <= 2.0:
            raise ValueError("FORGEAI_TEMPERATURE must be between 0 and 2.")
        return value

    @field_validator("request_timeout_seconds")
    @classmethod
    def timeout_must_be_positive(cls, value: float) -> float:
        if value <= 0:
            raise ValueError("FORGEAI_REQUEST_TIMEOUT_SECONDS must be greater than 0.")
        return value

    @field_validator("log_level")
    @classmethod
    def log_level_must_be_known(cls, value: str) -> str:
        cleaned = value.strip().upper()
        allowed = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
        if cleaned not in allowed:
            names = ", ".join(sorted(allowed))
            raise ValueError(f"FORGEAI_LOG_LEVEL must be one of: {names}.")
        return cleaned

    @field_validator("embedding_model")
    @classmethod
    def embedding_model_must_not_be_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("FORGEAI_EMBEDDING_MODEL cannot be empty.")
        return cleaned

    @field_validator("chunk_overlap")
    @classmethod
    def chunk_overlap_must_be_smaller_than_chunk_size(
        cls,
        value: int,
        info: ValidationInfo,
    ) -> int:
        chunk_size = info.data.get("chunk_size", 700)
        if value >= chunk_size:
            raise ValueError("FORGEAI_CHUNK_OVERLAP must be smaller than chunk size.")
        return value


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return the process-wide settings object.

    The first call reads the environment. Later calls reuse that result so
    every module sees the same configuration.
    """

    return Settings()


def clear_settings_cache() -> None:
    """Forget cached settings. Used by tests after they change the environment."""

    get_settings.cache_clear()
