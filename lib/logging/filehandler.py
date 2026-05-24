import datetime
import logging.handlers
import os
import threading
import time


class DualRotatingFileHandler(logging.handlers.TimedRotatingFileHandler):
    def __init__(
        self,
        filename: str,
        when: str = "D",
        interval: int = 1,
        backupCount: int = 10,
        maxBytes: int = 10 * 1024 * 1024,
        encoding: str | None = None,
        delay: bool = False,
        utc: bool = False,
        atTime: datetime.time | None = None,
        errors: str | None = None,
    ):
        """
        TimedRotating happens based on the product of when and interval.
        FileSizeRotating happens based on the maxBytes.

        Parameters
        ----------
        filename: str
            log filename
        when: str
            specify the type of interval. The list of possible value is below. (case in-sensitive)
            Value: Type of interval: If/how atTime is used
            'S': Seconds: Ignored
            'M': Minutes: Ignored
            'H': Hours: Ignored
            'D': Days: Ignored
            'W0'-'W6': Weekday (0=Monday): Used to compute initial rollover time
            'midnight': Roll over at midnight, if atTime not specified, else at time atTime: Used to compute initial rollover time
        interval: int
            Rotating interval
        backupCount: int
            if more would be created when rollover occurs, the oldest one is deleted.
        maxBytes: int
            when the size is about to be exceeded, the file is closed and a new file is silently opened for output.
        encoding: str | None
            if not None, it is used to open the file with that encoding.
        delay: bool
            if true, the file opening is deferred until the first call to emit()
        utc: bool
            if true, times in UTC will be used; otherwise local time is used.
        atTime: datetime.time | None
            if not None, it specifies the time of day when rollover occurs.
        errors: str | None
            if specified, it's used to determine how encoding errors are handled.
            'strict': raise exception (default)
            'ignore': ignore errors
            'replace': escape characters which couldn't encode.
        """
        super().__init__(
            filename,
            when=when,
            interval=interval,
            backupCount=backupCount,
            encoding=encoding,
            delay=delay,
            utc=utc,
            atTime=atTime,
            errors=errors,
        )
        self.maxBytes = maxBytes
        # instance-specific lock to prevent multiple threads from rolling over simultaneously
        self._rollover_lock = threading.Lock()

    def shouldRollover(self, record: logging.LogRecord) -> bool:
        """
        Determines whether a rollover should occur based on either size or time.

        Parameters
        ----------
        record:  logging.LogRecord
            The log record.

        Returns
        -------
        should_rollover: bool
            True if rollover is required, False otherwise.
        """
        if super().shouldRollover(record):  # Time-based rotation check
            return True

        if self.stream:
            with self._rollover_lock:  # Ensure only one thread enters at a time
                self.stream.seek(0, os.SEEK_END)  # Get the current file size
                if self.stream.tell() >= self.maxBytes:
                    return True  # Size-based rotation check

        return False

    def doRollover(self):
        """
        Performs the log file rollover.
        - If time-based rotation, renames `.log.1`, `.log.2`, ... to `.log.YYYY-MM-DD.N`
        - If size-based rotation, follows standard `.log.1`, `.log.2`, ...
        """
        with self._rollover_lock:  # Ensure only one thread enters at a time
            try:
                self.stream.close()  # Close the current log file safely
            except Exception:
                raise
                # logging.warning(f"Failed to close log file: {e}")

            current_time = int(time.time())

            # Get time suffix based on TimedRotatingFileHandler format
            if self.utc:
                time_tuple = time.gmtime(current_time)
            else:
                time_tuple = time.localtime(current_time)
            time_suffix = time.strftime(self.suffix, time_tuple)

            # If time-based rollover, rename old size-rotated logs
            if self.shouldRolloverBasedOnTime():
                for i in range(self.backupCount, 0, -1):  # Rename in reverse order
                    old_log = f"{self.baseFilename}.{i}"
                    if os.path.exists(old_log):
                        new_log = f"{self.baseFilename}.{time_suffix}.{i}"
                        os.rename(old_log, new_log)

            # If size-based rollover, apply standard `.log.1`, `.log.2` rotation
            else:
                # Delete the oldest backup if it exists
                oldest_log = f"{self.baseFilename}.{self.backupCount}"
                if os.path.exists(oldest_log):
                    os.remove(oldest_log)

                for i in range(self.backupCount - 1, 0, -1):
                    src = f"{self.baseFilename}.{i}"
                    dst = f"{self.baseFilename}.{i + 1}"
                    if os.path.exists(src):
                        os.rename(src, dst)

                self.rotate(self.baseFilename, f"{self.baseFilename}.1")

            # Execute TimedRotatingFileHandler's rollover
            super().doRollover()

    def shouldRolloverBasedOnTime(self) -> bool:
        """
        Checks if the log should be rotated based on time.

        Returns:
            bool: True if time-based rotation should occur, False otherwise.
        """
        current_time = int(time.time())
        return current_time >= self.rolloverAt
