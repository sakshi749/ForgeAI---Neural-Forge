"""Structured logging for ForgeAI.

Console lines stay readable. When a log directory is set, the same events are
also appended as one JSON object per line so later phases can search them.
"""

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class JsonLineFormatter(logging.Formatter):
    """Format one log record as a single line of JSON."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        context = getattr(record, "context", None)
        if context:
            payload["context"] = context
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


def configure_logging(level: str = "INFO", log_dir: Path | None = None) -> logging.Logger:
    """Attach console and optional file handlers to the ``forgeai`` logger.

    Calling this again replaces previous ForgeAI handlers so tests and the
    CLI do not stack duplicate handlers.
    """

    logger = logging.getLogger("forgeai")
    logger.handlers.clear()
    logger.setLevel(level.upper())
    logger.propagate = False

    console = logging.StreamHandler()
    console.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)s %(name)s %(message)s")
    )
    logger.addHandler(console)

    if log_dir is not None:
        log_dir.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_dir / "forgeai.log", encoding="utf-8")
        file_handler.setFormatter(JsonLineFormatter())
        logger.addHandler(file_handler)

    return logger


def get_logger(name: str) -> logging.Logger:
    """Return a logger under the ``forgeai`` hierarchy.

    Example: ``get_logger("storage")`` yields ``forgeai.storage``.
    """

    if name == "forgeai" or name.startswith("forgeai."):
        return logging.getLogger(name)
    return logging.getLogger(f"forgeai.{name}")


def log_event(
    logger: logging.Logger,
    message: str,
    *,
    level: int = logging.INFO,
    **context: Any,
) -> None:
    """Log a message plus optional context fields.

    Context is stored on the record and written into the JSON log line.
    It is not printed as a fake metric or score.
    """

    extra = {"context": context} if context else None
    logger.log(level, message, extra=extra)
