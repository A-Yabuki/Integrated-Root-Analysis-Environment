"""
Training progress management module.

This module provides classes for managing and outputting deep learning training progress
using the Visitor and Observer patterns. It supports various output formats including
console, files (CSV, TSV, Excel), and GUI display.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd
from PySide6.QtCore import QObject, Signal


class TrainingProgressManager:
    """
    Manages training progress data and handles output through visitors.

    This class maintains training progress data in a DataFrame and supports
    various output methods through the Visitor pattern. It also implements
    the Subject role in the Observer pattern for GUI updates.

    Parameters
    ----------
    columns : List[str]
        Column names for the progress DataFrame.

    Attributes
    ----------
    data : pd.DataFrame
        DataFrame containing training progress data.
    observers : List[ProgressObserver]
        List of observers to be notified of data updates.
    realtime_visitors : Set[TrainingProgressVisitor]
        Set of visitors that will be called automatically on data updates.
    """

    def __init__(self, columns: List[str]):
        self.data = pd.DataFrame(columns=columns)
        self.observers: List[ProgressObserver] = []
        self.realtime_visitors: Set[TrainingProgressVisitor] = set()

    def add_observer(self, observer: ProgressObserver) -> None:
        """
        Add an observer to be notified of data updates.

        Parameters
        ----------
        observer : ProgressObserver
            Observer to be added.
        """
        self.observers.append(observer)

    def remove_observer(self, observer: ProgressObserver) -> None:
        """
        Remove an observer from the notification list.

        Parameters
        ----------
        observer : ProgressObserver
            Observer to be removed.
        """
        self.observers.remove(observer)

    def add_realtime_visitor(self, visitor: TrainingProgressVisitor) -> None:
        """
        Add a visitor for real-time output.

        The visitor will be called automatically whenever new data is added.

        Parameters
        ----------
        visitor : TrainingProgressVisitor
            Visitor to be added for real-time output.
        """
        self.realtime_visitors.add(visitor)

    def remove_realtime_visitor(self, visitor: TrainingProgressVisitor) -> None:
        """
        Remove a visitor from real-time output.

        Parameters
        ----------
        visitor : TrainingProgressVisitor
            Visitor to be removed from real-time output.
        """
        self.realtime_visitors.remove(visitor)

    def add_progress(self, progress_data: Dict[str, Any]) -> None:
        """
        Add new progress data and notify observers and real-time visitors.

        Parameters
        ----------
        progress_data : Dict[str, Any]
            Dictionary containing progress data matching DataFrame columns.
        """
        self.data = pd.concat([
            self.data,
            pd.DataFrame([progress_data])
        ], ignore_index=True)
        self._notify_observers()
        self._notify_realtime_visitors()

    def accept(self, visitor: TrainingProgressVisitor) -> None:
        """
        Accept a visitor to output the progress data.

        Parameters
        ----------
        visitor : TrainingProgressVisitor
            Visitor that implements the output method.
        """
        visitor.visit(self)

    def _notify_observers(self) -> None:
        """Notify all registered observers of data updates."""
        for observer in self.observers:
            observer.on_progress_updated(self.data)

    def _notify_realtime_visitors(self) -> None:
        """Notify all real-time visitors to output updated data."""
        for visitor in self.realtime_visitors:
            visitor.visit(self)


class TrainingProgressVisitor(ABC):
    """
    Abstract base class for training progress output visitors.

    This class defines the interface for different output methods.
    Concrete visitors should implement the visit method.
    """

    @abstractmethod
    def visit(self, progress: TrainingProgressManager) -> None:
        """
        Visit the progress manager and output its data.

        Parameters
        ----------
        progress : TrainingProgressManager
            The progress manager containing data to be output.
        """
        pass


class ConsoleProgressVisitor(TrainingProgressVisitor):
    """
    Visitor that outputs progress to the console.

    Parameters
    ----------
    show_last_n : Optional[int]
        Number of last rows to display. If None, shows all rows.
    """

    def __init__(self, show_last_n: Optional[int] = 1):
        self.show_last_n = show_last_n

    def visit(self, progress: TrainingProgressManager) -> None:
        """
        Output progress data to console.

        Parameters
        ----------
        progress : TrainingProgressManager
            The progress manager containing data to be output.
        """
        data = progress.data
        if self.show_last_n is not None:
            data = data.tail(self.show_last_n)
        print("\033[2J\033[H")  # Clear console
        print(data.to_string())


class CSVProgressVisitor(TrainingProgressVisitor):
    """
    Visitor that outputs progress to a CSV file.

    Parameters
    ----------
    output_path : Path
        Path where the CSV file will be saved.
    """

    def __init__(self, output_path: Path):
        self.output_path = output_path

    def visit(self, progress: TrainingProgressManager) -> None:
        """
        Output progress data to CSV file.

        Parameters
        ----------
        progress : TrainingProgressManager
            The progress manager containing data to be output.
        """
        progress.data.to_csv(self.output_path, index=False)


class TSVProgressVisitor(TrainingProgressVisitor):
    """
    Visitor that outputs progress to a TSV file.

    Parameters
    ----------
    output_path : Path
        Path where the TSV file will be saved.
    """

    def __init__(self, output_path: Path):
        self.output_path = output_path

    def visit(self, progress: TrainingProgressManager) -> None:
        """
        Output progress data to TSV file.

        Parameters
        ----------
        progress : TrainingProgressManager
            The progress manager containing data to be output.
        """
        progress.data.to_csv(self.output_path, sep='\t', index=False)


class ExcelProgressVisitor(TrainingProgressVisitor):
    """
    Visitor that outputs progress to an Excel file.

    Parameters
    ----------
    output_path : Path
        Path where the Excel file will be saved.
    sheet_name : str, optional
        Name of the worksheet, by default 'Training Progress'.
    """

    def __init__(self, output_path: Path, sheet_name: str = 'Training Progress'):
        self.output_path = output_path
        self.sheet_name = sheet_name

    def visit(self, progress: TrainingProgressManager) -> None:
        """
        Output progress data to Excel file.

        Parameters
        ----------
        progress : TrainingProgressManager
            The progress manager containing data to be output.
        """
        progress.data.to_excel(
            self.output_path,
            sheet_name=self.sheet_name,
            index=False
        )


class ProgressObserver:
    """
    Abstract base class for progress observers.

    This class defines the interface for objects that want to be notified
    of progress updates.
    """

    def __init__(self):
        super().__init__()

    @abstractmethod
    def on_progress_updated(self, data: pd.DataFrame) -> None:
        """
        Handle progress data updates.

        Parameters
        ----------
        data : pd.DataFrame
            Updated progress data.
        """
        pass


class GUIProgressObserver(QObject, ProgressObserver):
    """
    Observer that updates GUI components when progress data changes.

    This class bridges the TrainingProgressManager and GUI components
    by converting progress updates into Qt signals.

    Attributes
    ----------
    progress_updated : Signal
        Qt signal emitted when progress data is updated.
    """

    progress_updated = Signal(pd.DataFrame)

    def __init__(self):
        super().__init__()

    def on_progress_updated(self, data: pd.DataFrame) -> None:
        """
        Handle progress data updates by emitting a Qt signal.

        Parameters
        ----------
        data : pd.DataFrame
            Updated progress data.
        """
        self.progress_updated.emit(data)
