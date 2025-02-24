from __future__ import annotations

import logging
import logging.handlers
import queue
import typing
import lib.abc.singleton


class AsyncLogger(lib.abc.singleton.Singleton):
    """
    Asynchronous logging
    """
    def __init__(
        self, logger_name: str, level: int, *handlers: logging.Handler) -> None:
        """

        Parameters
        ----------
        logger_name: str
            logger name
        level: int
            min output log level
        handlers: tuple[logging.Handlers]
            log file handlers
        """
        self._log_queue = queue.Queue(-1)
        self._queue_handler = logging.handlers.QueueHandler(self._log_queue)
        self._listener = logging.handlers.QueueListener(self._log_queue, *handlers)
        self._listener.start()

        self._logger = logging.getLogger(logger_name)
        self._logger.setLevel(level)
        self._logger.addHandler(self._queue_handler)

    def __del__(self):
        self.stop()

    def stop(self):
        """Stops the queue listener safely."""
        self._listener.stop()

    def log(self, level: int, msg: str, exc_info: typing.Optional[BaseException] = None, stacklevel: int = 1) -> None:
        """
        Output log message

        Parameters
        ----------
        level:
            output log level
        msg: str
            log message
        exc_info: BaseException
            Exception information
        stacklevel: int
            Number of times to trace back to the caller
        """
        stacklevel += 1
        self._logger.setLevel(level)
        self._logger.log(level, msg, exc_info=exc_info, stacklevel=stacklevel)

    def setLevel(self, min_level: int) -> None:
        """
        Set minimum output log level
        Parameters
        ----------
        min_level: int
            minimum output log level
        """
        self._logger.setLevel(min_level)