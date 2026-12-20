"""Application logging built on the RootStats asynchronous log components."""

from __future__ import annotations

import logging
from pathlib import Path

from rootstats.logging.filehandler import DualRotatingFileHandler
from rootstats.logging.logger import AsyncLogger


class ApplicationLogger:
    """Small application-facing wrapper around :class:`AsyncLogger`.

    Parameters
    ----------
    base_dir:
        Application directory containing the ``logs`` output folder.
    """

    def __init__(self, base_dir: Path) -> None:
        log_dir = base_dir / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        handler = DualRotatingFileHandler(
            str(log_dir / "annotator.log"),
            backupCount=10,
            maxBytes=5 * 1024 * 1024,
            encoding="utf-8",
        )
        handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(name)s: %(message)s"))
        self._logger = AsyncLogger("irae.annotator", logging.INFO, handler)

    def info(self, message: str) -> None:
        """Write an informational application event.

        Parameters
        ----------
        message:
            Event text.
        """
        self._logger.log(logging.INFO, message)

    def warning(self, message: str) -> None:
        """Write a warning application event.

        Parameters
        ----------
        message:
            Warning text.
        """
        self._logger.log(logging.WARNING, message)

    def error(self, message: str, exc_info: BaseException | None = None) -> None:
        """Write an error event and optional exception information.

        Parameters
        ----------
        message:
            Error text.
        exc_info:
            Optional exception whose details are included in the log.
        """
        self._logger.log(logging.ERROR, message, exc_info=exc_info)

    def stop(self) -> None:
        """Flush and close the RootStats logging resources."""
        self._logger.stop()
