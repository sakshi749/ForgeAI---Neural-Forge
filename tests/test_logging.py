"""Tests for structured logging."""

import json
from pathlib import Path

from app.logging_config import configure_logging, get_logger, log_event


def test_file_log_is_json(tmp_path: Path) -> None:
    configure_logging("INFO", tmp_path)
    logger = get_logger("storage")
    log_event(logger, "Saved artifact", path="notes.json")

    lines = (tmp_path / "forgeai.log").read_text(encoding="utf-8").strip().splitlines()
    payload = json.loads(lines[-1])
    assert payload["level"] == "INFO"
    assert payload["logger"] == "forgeai.storage"
    assert payload["message"] == "Saved artifact"
    assert payload["context"]["path"] == "notes.json"
    assert "timestamp" in payload


def test_configure_logging_replaces_handlers(tmp_path: Path) -> None:
    configure_logging("INFO", tmp_path)
    configure_logging("DEBUG", tmp_path)
    logger = get_logger("forgeai")
    assert logger.level == 10  # logging.DEBUG
    file_handlers = [handler for handler in logger.handlers if hasattr(handler, "baseFilename")]
    assert len(file_handlers) == 1
