from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from .config import ObservabilityConfig


class JsonFormatter(logging.Formatter):
    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, Any] = {
            "level": record.levelname,
            "name": record.name,
            "message": record.getMessage(),
            "time": self.formatTime(record),
        }
        extras = getattr(record, "extras", None)
        if isinstance(extras, dict):
            payload.update(extras)
        return json.dumps(payload, ensure_ascii=False)


def build_logger(config: ObservabilityConfig) -> logging.Logger:
    logger = logging.getLogger("kislis")
    if logger.handlers:
        return logger

    logger.setLevel(logging.INFO)
    stream_handler = logging.StreamHandler()
    formatter = JsonFormatter() if config.log_json else logging.Formatter("%(message)s")
    stream_handler.setFormatter(formatter)
    logger.addHandler(stream_handler)

    if config.log_file:
        path = Path(config.log_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(path, encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    return logger


def log_event(
    logger: logging.Logger,
    event: str,
    message: str,
    **fields: Any,
) -> None:
    extras = {"event": event, **fields}
    logger.info(message, extra={"extras": extras})

