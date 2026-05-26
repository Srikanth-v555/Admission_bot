from __future__ import annotations

import json
import logging
import logging.handlers
from datetime import datetime, timezone
from pathlib import Path

LOG_DIR = Path(__file__).resolve().parent / "logs"
LOG_DIR.mkdir(exist_ok=True)

APP_LOG = LOG_DIR / "app.log"
AUDIT_LOG = LOG_DIR / "audit.log"


class _JsonFormatter(logging.Formatter):
    """Emit each record as a single-line JSON object."""

    _AUDIT_FIELDS = (
        "session_id",
        "session_short",
        "client_ip",
        "user_agent",
        "user_message",
        "sql",
        "source",
        "rows_count",
        "answer",
        "answer_length",
        "duration_ms",
        "error",
    )

    def format(self, record: logging.LogRecord) -> str:
        payload: dict = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(),
            "level": record.levelname,
            "logger": record.name,
            "msg": record.getMessage(),
        }
        for key in self._AUDIT_FIELDS:
            if hasattr(record, key):
                payload[key] = getattr(record, key)
        if record.exc_info:
            payload["exc"] = self.formatException(record.exc_info)
        return json.dumps(payload, ensure_ascii=False)


def _rotating_handler(path: Path, level: int, fmt: logging.Formatter) -> logging.Handler:
    handler = logging.handlers.RotatingFileHandler(
        path, maxBytes=10 * 1024 * 1024, backupCount=5, encoding="utf-8"
    )
    handler.setLevel(level)
    handler.setFormatter(fmt)
    return handler


# --- Application logger (INFO to console, DEBUG to file, both JSON in file) ---
app_logger = logging.getLogger("admissions.app")
app_logger.setLevel(logging.DEBUG)
if not app_logger.handlers:
    _console = logging.StreamHandler()
    _console.setLevel(logging.INFO)
    _console.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    app_logger.addHandler(_console)
    app_logger.addHandler(_rotating_handler(APP_LOG, logging.DEBUG, _JsonFormatter()))

# --- Audit logger (every chat interaction, JSON-only, no propagation) ---
audit_logger = logging.getLogger("admissions.audit")
audit_logger.setLevel(logging.INFO)
audit_logger.propagate = False
if not audit_logger.handlers:
    audit_logger.addHandler(_rotating_handler(AUDIT_LOG, logging.INFO, _JsonFormatter()))
