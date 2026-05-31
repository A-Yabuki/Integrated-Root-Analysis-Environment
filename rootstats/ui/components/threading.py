"""
Threading Module

This module provides utilities for running background tasks in Qt applications.
It includes a worker class that can execute functions in a separate thread and
emit signals when the task is completed.
"""

from typing import Any, Callable

from PySide6.QtCore import QObject, Signal


class BackgroundWorker(QObject):
    """
    A worker class for executing functions in a background thread.

    This class is designed to be used with QThread to run functions in a separate
    thread while maintaining proper Qt signal/slot communication. It emits a
    finished signal when the function completes execution.

    Attributes:
        finished (Signal): Signal emitted when the function completes execution.
    """

    finished = Signal()

    def __init__(self, func: Callable[..., Any]) -> None:
        """
        Initialize the background worker with a function to execute.

        Parameters:
            func (Callable[..., Any]): The function to be executed in the background thread.
        """
        super().__init__()
        self.func = func

    def run(self) -> None:
        """
        Execute the function and emit the finished signal.

        This method is called when the worker's thread starts. It executes the
        provided function and emits the finished signal upon completion.
        """
        self.func()
        self.finished.emit()
