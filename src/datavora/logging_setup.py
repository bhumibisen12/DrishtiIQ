"""Structured logging configuration with automatic secret redaction."""

from __future__ import annotations

import logging
import re
import sys
from typing import Any

try:
    from loguru import logger as _loguru_logger
except ImportError:  # pragma: no cover - fallback when loguru is not yet installed
    _loguru_logger = None  # type: ignore[assignment]

_SECRET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"(Bearer\s+)[A-Za-z0-9._\-+/=]+", re.IGNORECASE), r"\1***REDACTED***"),
    (re.compile(r"\b(sk-[A-Za-z0-9_\-]{10,})\b"), "***REDACTED***"),
    (
        re.compile(
            r"((?:api[_-]?key|secret|token|password|passwd|pwd|authorization)\s*[=:]\s*)"
            r"(['\"]?)([^\s,'\";]+)\2",
            re.IGNORECASE,
        ),
        r"\1\2***REDACTED***\2",
    ),
    (
        re.compile(r"([a-zA-Z][a-zA-Z0-9+.\-]*://[^:/@\s]+:)([^@\s]+)(@)"),
        r"\1***REDACTED***\3",
    ),
)


def redact_secrets(message: str) -> str:
    """Mask API keys, bearer tokens, passwords, and DB URI credentials in log text."""
    redacted = message
    for pattern, replacement in _SECRET_PATTERNS:
        redacted = pattern.sub(replacement, redacted)
    return redacted


def _loguru_patcher(record: dict[str, Any]) -> None:
    """Loguru patcher redacting sensitive tokens in emitted log messages."""
    record["message"] = redact_secrets(str(record["message"]))


class _StdlibLoggerAdapter:
    """Minimal adapter matching loguru's `.bind(...)` and level methods."""

    def __init__(self, logger: logging.Logger, module: str | None = None) -> None:
        self._logger = logger
        self._module = module

    def _fmt(self, message: str) -> str:
        safe_msg = redact_secrets(str(message))
        return f"[{self._module}] {safe_msg}" if self._module else safe_msg

    def bind(self, **kwargs: Any) -> _StdlibLoggerAdapter:
        module = kwargs.get("module", self._module)
        return _StdlibLoggerAdapter(self._logger, module=module)

    def debug(self, message: str, *args: Any, **kwargs: Any) -> None:
        self._logger.debug(self._fmt(message), *args, **kwargs)

    def info(self, message: str, *args: Any, **kwargs: Any) -> None:
        self._logger.info(self._fmt(message), *args, **kwargs)

    def warning(self, message: str, *args: Any, **kwargs: Any) -> None:
        self._logger.warning(self._fmt(message), *args, **kwargs)

    def error(self, message: str, *args: Any, **kwargs: Any) -> None:
        self._logger.error(self._fmt(message), *args, **kwargs)

    def exception(self, message: str, *args: Any, **kwargs: Any) -> None:
        self._logger.exception(self._fmt(message), *args, **kwargs)


def configure_logging(level: str = "INFO") -> None:
    """Configure application logging level, formatting, and secret redaction."""
    normalized = level.upper()
    if _loguru_logger is not None:
        _loguru_logger.remove()
        _loguru_logger.configure(patcher=_loguru_patcher)
        _loguru_logger.add(
            sys.stderr,
            level=normalized,
            format="{time:YYYY-MM-DD HH:mm:ss} | {level:<8} | {extra[module]} | {message}",
        )
        return

    logging.basicConfig(
        level=getattr(logging, normalized, logging.INFO),
        format="%(asctime)s | %(levelname)-8s | %(message)s",
        force=True,
    )


def get_logger(module_name: str) -> Any:
    """Return a logger bound with the given module name and secret redaction."""
    if _loguru_logger is not None:
        return _loguru_logger.bind(module=module_name).patch(_loguru_patcher)
    return _StdlibLoggerAdapter(logging.getLogger(module_name), module=module_name)
