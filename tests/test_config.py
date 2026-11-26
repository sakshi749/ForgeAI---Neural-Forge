"""Tests for environment-based configuration."""

from pathlib import Path

import pytest
from pydantic import ValidationError

from app.config import Settings, get_settings


def test_defaults_use_qwen() -> None:
    settings = Settings(_env_file=None)
    assert settings.model_name == "qwen2.5:3b"
    assert settings.ollama_base_url == "http://127.0.0.1:11434"
    assert settings.temperature == 0.0
    assert settings.artifacts_dir == Path("artifacts")
    assert settings.embedding_model == "BAAI/bge-small-en-v1.5"
    assert settings.chunk_size == 700
    assert settings.chunk_overlap == 120


def test_chunk_overlap_must_be_less_than_chunk_size() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, chunk_size=100, chunk_overlap=100)


def test_environment_overrides_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGEAI_MODEL", "llama3.2:1b")
    monkeypatch.setenv("FORGEAI_TEMPERATURE", "0.4")
    settings = Settings(_env_file=None)
    assert settings.model_name == "llama3.2:1b"
    assert settings.temperature == 0.4


def test_env_file_is_read(tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text(
        "FORGEAI_MODEL=custom:7b\nFORGEAI_LOG_LEVEL=debug\n",
        encoding="utf-8",
    )
    settings = Settings(_env_file=env_file)
    assert settings.model_name == "custom:7b"
    assert settings.log_level == "DEBUG"


def test_blank_model_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, model_name="   ")


def test_bad_log_level_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="loud")


def test_get_settings_is_cached(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FORGEAI_MODEL", "first:1b")
    first = get_settings()
    monkeypatch.setenv("FORGEAI_MODEL", "second:1b")
    second = get_settings()
    assert first.model_name == "first:1b"
    assert second.model_name == "first:1b"
