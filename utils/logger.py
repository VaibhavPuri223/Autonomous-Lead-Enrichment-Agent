"""Structured logging utilities for console progress and file logs."""

from __future__ import annotations

import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


class StructuredJsonFormatter(logging.Formatter):
    """Formats log records as single-line JSON entries for easy inspection."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": record.getMessage(),
        }
        event = getattr(record, "event", None)
        if event:
            payload["event"] = event
        fields = getattr(record, "fields", None)
        if isinstance(fields, dict):
            payload.update(fields)
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


class ConsoleFormatter(logging.Formatter):
    """Clean console formatter matching the CLI progress style."""

    def format(self, record: logging.LogRecord) -> str:
        level = record.levelname
        if level == "WARNING":
            tag = "WARN"
        else:
            tag = level
        return f"[{tag}] {record.getMessage()}"


def setup_logger(
    name: str = "lead_enrichment_agent",
    level: str = "INFO",
    log_file: Path | None = None,
) -> logging.Logger:
    """Configure and return the application logger without duplicating handlers."""
    logger = logging.getLogger(name)
    numeric_level = getattr(logging, level.upper(), logging.INFO)
    logger.setLevel(numeric_level)
    logger.propagate = False

    if logger.handlers:
        for handler in list(logger.handlers):
            logger.removeHandler(handler)
            handler.close()

    console_handler = logging.StreamHandler(stream=sys.stdout)
    console_handler.setLevel(numeric_level)
    console_handler.setFormatter(ConsoleFormatter())
    logger.addHandler(console_handler)

    if log_file is not None:
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file, encoding="utf-8")
        file_handler.setLevel(logging.DEBUG)
        file_handler.setFormatter(StructuredJsonFormatter())
        logger.addHandler(file_handler)

    return logger


def log_event(
    logger: logging.Logger,
    level: int,
    message: str,
    event: str,
    **fields: Any,
) -> None:
    """Emit a human-readable console message accompanied by structured JSON fields in the log file."""
    logger.log(level, message, extra={"event": event, "fields": fields})
