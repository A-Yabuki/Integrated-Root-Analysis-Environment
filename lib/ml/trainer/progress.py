"""
Training progress management module.

This module provides classes for managing and outputting deep learning training progress
using the Visitor and Observer patterns. It supports various output formats including
console, files (CSV, TSV, Excel), and GUI display.
"""

from __future__ import annotations

import numbers
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from ...logic.metrics import MultiClassConfusionMatrix
from ...ui.utils import cli_utils
from ...ui.widgets import graph_viewer


class TrainingProgressPublisher:
    """
    Manages training progress data and handles output through subscribers.

    This class maintains training progress data in a DataFrame and supports
    various output methods through the Visitor pattern.

    Parameters
    ----------
    columns : List[str]
        Column names for the progress DataFrame.

    Attributes
    ----------
    data : pd.DataFrame
        DataFrame containing training progress data.
    subscribers : Set[OutputFormatter]
        Set of subscribers that will be called automatically on data updates.
    """

    def __init__(self, columns: Optional[List[str]] = None):
        if columns is not None:
            self.data = pd.DataFrame(columns=columns)
        else:
            self.data = None

        self.subscribers: Set[OutputFormatter] = set()

    def subscribe(self, subscriber: OutputFormatter) -> None:
        """
        Add a subscriber for real-time output.

        The subscriber will be called automatically whenever new data is added.

        Parameters
        ----------
        subscriber: OutputFormatter
            Visitor to be added for real-time output.
        """
        self.subscribers.add(subscriber)

    def unsubscribe(self, subscriber: OutputFormatter) -> None:
        """
        Remove a subscriber from real-time output.

        Parameters
        ----------
        subscriber: OutputFormatter
            Visitor to be removed from real-time output.
        """
        self.subscribers.remove(subscriber)

    def publish_progress(self, progress_data: Dict[str, Any]) -> None:
        """
        Publish new progress data to subscribers.

        Parameters
        ----------
        progress_data : Dict[str, Any]
            Dictionary containing progress data matching DataFrame columns.
        """
        if self.data is None:
            self.data = pd.DataFrame(columns = list(progress_data.keys()))
        self.data.loc[len(self.data)] = progress_data
        self._publish(pd.DataFrame([progress_data]))

    def publish_all(self, formatter: OutputFormatter) -> None:
        """
        Publish all stored data to subscribers.

        Parameters
        ----------
        formatter : OutputFormatter
            Visitor that implements the output method.
        """
        formatter.output(self.data, self.data)

    def _publish(self, new_data: pd.DataFrame) -> None:
        """
        Publish updated data to all subscribers.

        Parameters
        ----------
        new_data : pd.DataFrame
            Newly added data to be published
        """
        for subscriber in self.subscribers:
            subscriber.output(existing_data=self.data, new_data=new_data)


class OutputFormatter(ABC):
    """
    Abstract base class for training progress output visitors.

    This class defines the interface for different output methods.
    Concrete visitors should implement the output method.
    """

    @abstractmethod
    def output(self, existing_data: pd.DataFrame, new_data: pd.DataFrame) -> None:
        """
        Output progress data with context.

        Parameters
        ----------
        existing_data : pd.DataFrame
            All accumulated data up to this point
        new_data : pd.DataFrame
            Newly added data in this update
        """
        pass


class ConsoleOutput(OutputFormatter):
    """
    Visitor that outputs progress to the console.

    Parameters
    ----------
    show_last_n : Optional[int]
        Number of last rows to display. If None, shows all rows.
    """

    def __init__(self, show_last_n: Optional[int] = 1):
        self.show_last_n: int = show_last_n

    def output(self, existing_data: pd.DataFrame, new_data: pd.DataFrame) -> None:
        """
        Output progress data to console with fixed header and streaming data.

        Parameters
        ----------
        existing_data : pd.DataFrame
            All accumulated data up to this point
        new_data : pd.DataFrame
            Newly added data in this update
        """
        cli_utils.clear_cli()

        # Determine what data to display
        if self.show_last_n is not None:
            display_data = existing_data.tail(self.show_last_n)
        else:
            display_data = existing_data

        # Print header
        header = str.join(",", display_data.columns)
        cli_utils.print_bold(header)  # Bold header
        cli_utils.print_bold("-" * len(header))  # Separator line
        
        # Print data rows
        print(display_data.to_string(header=False))


class CSVOutput(OutputFormatter):
    """
    Visitor that outputs progress to a CSV file.

    Parameters
    ----------
    output_path : Path
        Path where the CSV file will be saved.
    """

    def __init__(self, output_path: Path):
        self.output_path = output_path

    def output(self, existing_data: pd.DataFrame, new_data: pd.DataFrame) -> None:
        """
        Output progress data to csv, appending only new data.

        Parameters
        ----------
        existing_data : pd.DataFrame
            All accumulated data up to this point
        new_data : pd.DataFrame
            Newly added data in this update
        """
        # Write header if file doesn't exist
        if not self.output_path.exists():
            new_data.to_csv(self.output_path, index=False)
        else:
            # Append only new data without header
            new_data.to_csv(self.output_path, mode="a", header=False, index=False)


class TSVOutput(OutputFormatter):
    """
    Visitor that outputs progress to a TSV file.

    Parameters
    ----------
    output_path : Path
        Path where the TSV file will be saved.
    """

    def __init__(self, output_path: Path):
        self.output_path = output_path

    def output(self, existing_data: pd.DataFrame, new_data: pd.DataFrame) -> None:
        """
        Output progress data to tsv, appending only new data.

        Parameters
        ----------
        existing_data : pd.DataFrame
            All accumulated data up to this point
        new_data : pd.DataFrame
            Newly added data in this update
        """
        # Write header if file doesn't exist
        if not self.output_path.exists():
            new_data.to_csv(self.output_path, sep="\t", index=False)
        else:
            # Append only new data without header
            new_data.to_csv(self.output_path, sep="\t", mode="a", header=False, index=False)


class ExcelOutput(OutputFormatter):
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

    def output(self, existing_data: pd.DataFrame, new_data: pd.DataFrame) -> None:
        """
        Output all progress data to excel.

        Parameters
        ----------
        existing_data : pd.DataFrame
            All accumulated data up to this point
        new_data : pd.DataFrame
            Newly added data in this update
        """
        # Excel requires writing the entire dataset each time
        existing_data.to_excel(self.output_path, sheet_name=self.sheet_name, index=False)


class GUIOutput(OutputFormatter):
    """
    Visitor that outputs progress to registered GUI

    Parameters
    ----------
    graph_data: GraphData
        data bound to graph viewer
    """

    def __init__(self, graph_data: graph_viewer.GraphData):
        self.graph_data = graph_data

    def output(self, existing_data: pd.DataFrame, new_data: pd.DataFrame) -> None:
        """
        Output progress data to GUI, efficiently updating only new data.

        Parameters
        ----------
        existing_data : pd.DataFrame
            All accumulated data up to this point
        new_data : pd.DataFrame
            Newly added data in this update
        """
        self.graph_data.append_data(new_data)
