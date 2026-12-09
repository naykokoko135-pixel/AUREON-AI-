"""Structured in-memory ring-buffer + stdout logging for dashboard inspection."""

from __future__ import annotations

import logging
import threading
from collections import deque
from datetime import datetime, timezone
from typing import Any, Deque, Dict, List


class DashboardLogHandler(logging.Handler):
    """Thread-safe ring-buffer log handler exposed to /api/logs."""

    def __init__(self, maxlen: int = 500) -> None:
        super().__init__()
        self._records: Deque[Dict[str, Any]] = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def emit(self, record: logging.LogRecord) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "message": self.format(record),
        }
        with self._lock:
            self._records.append(entry)

    def get_logs(self, limit: int = 100, level: str | None = None) -> List[Dict[str, Any]]:
        with self._lock:
            items = list(self._records)
        if level:
            lvl = level.upper()
            items = [x for x in items if x["level"] == lvl]
        return items[-limit:][::-1]


_handler = DashboardLogHandler()
_handler.setFormatter(logging.Formatter("%(message)s"))


def get_logger(name: str) -> logging.Logger:
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        stream = logging.StreamHandler()
        stream.setFormatter(logging.Formatter("[%(asctime)s] %(levelname)s %(name)s: %(message)s"))
        logger.addHandler(stream)
        logger.addHandler(_handler)
        logger.propagate = False
    return logger


def get_recent_logs(limit: int = 100, level: str | None = None) -> List[Dict[str, Any]]:
    return _handler.get_logs(limit=limit, level=level)
