"""Structured logging configuration using loguru."""

from __future__ import annotations

import logging
import sys
from typing import Any

try:
    from loguru import logger as _loguru_logger
except ImportError:  # pragma: no cover - fallback when loguru is not yet installed
    _loguru_logger = None  # type: ignore[assignment]


class _StdlibLoggerAdapter:
    """Minimal adapter matching loguru's `.bind(...)` and level methods."""

    def __init__(self, logger: logging.Logger, module: str | None = None) -> None:
        self._logger = logger
        self._module = module

    def _fmt(self, message: str) -> str:
        return f"[{self._module}] {message}" if self._module else message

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
    """Configure application logging level and format."""
    normalized = level.upper()
    if _loguru_logger is not None:
        _loguru_logger.remove()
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
    """Return a logger bound with the given module name."""
    if _loguru_logger is not None:
        return _loguru_logger.bind(module=module_name)
    return _StdlibLoggerAdapter(logging.getLogger(module_name), module=module_name)
