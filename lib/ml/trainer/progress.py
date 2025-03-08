"""
Training progress management module.

This module provides classes for managing and outputting deep learning training progress
using the Visitor and Observer patterns. It supports various output formats including
console, files (CSV, TSV, Excel), and GUI display.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any, Dict, List, Optional, Set

import pandas as pd

from ...ui.utils import cli_utils
from ...ui.widgets import graph_viewer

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
    realtime_visitors : Set[TrainingProgressVisitor]
        Set of visitors that will be called automatically on data updates.
    """

    def __init__(self, columns: List[str]):
        self.data = pd.DataFrame(columns=columns)
        self.realtime_visitors: Set[OutputFormatter] = set()

    def add_realtime_visitor(self, visitor: OutputFormatter) -> None:
        """
        Add a visitor for real-time output.

        The visitor will be called automatically whenever new data is added.

        Parameters
        ----------
        visitor : TrainingProgressVisitor
            Visitor to be added for real-time output.
        """
        self.realtime_visitors.add(visitor)

    def remove_realtime_visitor(self, visitor: OutputFormatter) -> None:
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
        self.data.loc[len(self.data)] = progress_data
        #pd.concat([
            # self.data,
            # pd.DataFrame([progress_data])
        #], ignore_index=True)
        self._notify_realtime_visitors()

    def output_all(self, formatter: OutputFormatter) -> None:
        """
        Accept a visitor to output the progress data.

        Parameters
        ----------
        formatter : OutputFormatter
            Visitor that implements the output method.
        """
        formatter.output(self.data, mode="w")

    def _notify_realtime_visitors(self) -> None:
        """Notify all real-time visitors to output updated data."""
        for visitor in self.realtime_visitors:
            visitor.output(self.data[-1:len(self.data)], mode="a")


class OutputFormatter(ABC):
    """
    Abstract base class for training progress output visitors.

    This class defines the interface for different output methods.
    Concrete visitors should implement the visit method.
    """

    @abstractmethod
    def output(self, data: pd.DataFrame, mode: str = "a") -> None:
        """
        Visit the progress manager and output its data.

        Parameters
        ----------
        data : pd.DataFrame
            Data to output
        mode : str
            'a': Add new data to existing output
            'w': Replace existing output with new data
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

    def output(self, data: pd.DataFrame, mode: str = "a") -> None:
        """
        Output progress data to console.

        Parameters
        ----------
        data : pd.DataFrame
            Data to output
        mode : str
            'a': Add new data to existing output
            'w': Replace existing output with new data
        """
        if mode == "w":
            cli_utils.clear_cli()
            if self.show_last_n is not None:
                data = data.tail(self.show_last_n)
            print(data.to_string())
        else:
            # output last record
            print(data.to_string(header=False))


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

    def output(self, data: pd.DataFrame, mode: str = "a") -> None:
        """
        Output progress data to csv.

        Parameters
        ----------
        data : pd.DataFrame
            Data to output
        mode : str
            'a': Add new data to existing output
            'w': Replace existing output with new data
        """
        if mode == "a":
            # append
            data.to_csv(
                self.output_path,
                mode="a",
                header = not Path(self.output_path).exists(),
                index=False
            )
        else:
            # overwrite
            data.to_csv(self.output_path, index = False)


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

    def output(self, data: pd.DataFrame, mode: str = "a") -> None:
        """
        Output progress data to tsv.

        Parameters
        ----------
        data : pd.DataFrame
            Data to output
        mode : str
            'a': Add new data to existing output
            'w': Replace existing output with new data
        """
        if mode == "a":
            # append
            data.to_csv(
                self.output_path,
                mode="a",
                sep="\t",
                header = not Path(self.output_path).exists(),
                index=False
            )
        else:
            # overwrite
            data.to_csv(self.output_path, sep = "\t", index = False)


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

    def output(self, data: pd.DataFrame, mode: str = "a") -> None:
        """
        Output progress data to excel.

        Parameters
        ----------
        data : pd.DataFrame
            Data to output
        mode : str
            'a': Add new data to existing output
            'w': Replace existing output with new data
        """
        # if mode == "a":
        #     # append
        #     data.to_excel(
        #         self.output_path,
        #         sheet_name=self.sheet_name,
        #         mode="a",
        #         header = not Path(self.output_path).exists(),
        #         index=False
        #     )
        # else:
        #     # overwrite
        data.to_excel(self.output_path, sheet_name = self.sheet_name, index = False)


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

    def output(self, data: pd.DataFrame, mode: str = "a") -> None:
        """
        Output progress data to tsv.

        Parameters
        ----------
        data : pd.DataFrame
            Data to output
        mode : str
            'a': Add new data to existing output
            'w': Replace existing output with new data
        """
        if mode == "w":
            self.graph_data.update_data(data)
        else:
            self.graph_data.append_data(data)
