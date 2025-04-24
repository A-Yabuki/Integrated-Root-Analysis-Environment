from __future__ import annotations

import logging
import logging.handlers
import queue
import typing
import time


class AsyncLogger:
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
        self._handlers = handlers
        self._is_running = True

        self._logger = logging.getLogger(logger_name)
        self._logger.setLevel(level)
        self._logger.addHandler(self._queue_handler)
        
        # Start the listener
        self._listener.start()

    def __del__(self):
        self.stop()

    def stop(self):
        """Stops the queue listener safely."""
        if not self._is_running:
            return
            
        # Remove the queue handler from the logger
        self._logger.removeHandler(self._queue_handler)
        
        # Wait for queue to be empty
        while not self._log_queue.empty():
            time.sleep(0.1)
        
        # Stop the listener and wait for queued messages to be processed
        try:
            self._listener.stop()
        except AttributeError:
            # Ignore if listener is already stopped
            pass
        
        # Close all handlers
        for handler in self._handlers:
            try:
                handler.close()
            except Exception:
                pass
                
        self._is_running = False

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
        if not self._is_running:
            return
        
        stacklevel += 1
        self._logger.log(level, msg, exc_info=exc_info, stacklevel=stacklevel)

    def setLevel(self, min_level: int) -> None:
        """
        Set minimum output log level
        Parameters
        ----------
        min_level: int
            minimum output log level
        """
        if not self._is_running:
            return
            
        self._logger.setLevel(min_level)