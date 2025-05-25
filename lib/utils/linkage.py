"""
Data publication and subscription system for handling DataFrame updates.

This module provides a publisher-subscriber pattern implementation specifically
designed for handling pandas DataFrame updates with associated metadata.

Classes
-------
Packet
    Data container for DataFrame and metadata
DataPublisher
    Manages subscribers and publishes data updates
DataSubscriber
    Abstract base class for data subscribers
CsvWriter
    Subscriber that writes data to CSV files
ConsoleWriter
    Subscriber that writes data to console
QtUpdateNotifier
    Subscriber that emits Qt signals for data updates
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import pandas as pd
from PySide6.QtCore import QObject, Signal

from ..ui.utils import cli_utils

@dataclass
class Packet:
    """
    A data packet containing a DataFrame and metadata.
    This class is used to encapsulate data updates and their associated metadata.
    
    Attributes
    ----------
    data : pd.DataFrame
        The DataFrame containing the data to be processed.
    partial : bool
        Indicates whether the data is a partial update.
    index : int
        The index of the data packet.
    """
    data: pd.DataFrame
    partial: bool = False
    index: int = 0

    @classmethod
    def from_dict(cls, data: dict) -> Packet:
        """
        Create a Packet instance from a dictionary.

        Parameters
        ----------
        data : dict
            Dictionary containing the DataFrame and metadata.

        Returns
        -------
        Packet
            A new Packet instance.
        """

        # pd.DataFrame.from_dict requires a dictionary of lists, not a single dictionary
        # so we create a DataFrame with one row
        df = pd.DataFrame(columns=data.keys())
        df.loc[len(df)] = data
        return cls(df, False)


class DataPublisher:
    """
    Publisher class for managing subscribers and data distribution.

    This class implements the publisher part of the publisher-subscriber pattern,
    maintaining a set of subscribers and notifying them of data updates.

    Methods
    -------
    subscribe(subscriber: DataSubscriber)
        Add a subscriber to receive updates
    unsubscribe(subscriber: DataSubscriber)
        Remove a subscriber from updates
    publish(data: Packet)
        Send data to all subscribers
    """
    
    def __init__(self):
        """Initialize an empty set of subscribers."""
        self.subscribers = set()
    
    def subscribe(self, subscriber: DataSubscriber) -> None:
        """
        Remove a subscriber from the notification list.

        Parameters
        ----------
        subscriber : DataSubscriber
            The subscriber object to remove
        """
        self.subscribers.add(subscriber)
    
    def unsubscribe(self, subscriber):
        """
        Notify all subscribers with new data.

        Parameters
        ----------
        data : Packet
            The data packet to distribute to subscribers
        """
        self.subscribers.discard(subscriber)

    def publish(self, data: Packet) -> None:
        """
        Notify all subscribers with the new data.

        Parameters
        ----------
        data : Packet
            The data packet containing the DataFrame and metadata.
        """
        for subscriber in self.subscribers:
            subscriber.update(data)


class DataSubscriber:
    """
    Abstract base class defining the subscriber interface.

    This class provides the interface that all concrete subscribers must implement
    to receive data updates from publishers.

    Methods
    -------
    update(data: Packet)
        Abstract method to handle data updates
    """
    
    @abstractmethod
    def update(self, data: Packet) -> None:
        """
        Update method to be implemented by subclasses.

        Parameters
        ----------
        data : Packet
            Data received from the publisher.
        """
        ...


class CsvWriter(DataSubscriber):
    """
    Subscriber implementation for CSV file output.

    Writes received data updates to a CSV file, handling both complete
    and partial updates appropriately.

    Parameters
    ----------
    filename : Path
        The path where the CSV file will be saved
    sep : str, optional
        The separator to use in the CSV file, by default '.'

    Methods
    -------
    update(data: Packet)
        Write received data to CSV file
    """
    
    def __init__(self, filename: Path, sep=','):
        """
        Initialize the CSV writer.

        Parameters
        ----------
        filename : Path
            Path to the output CSV file
        sep : str, optional
            CSV field separator, by default ','
        """
        self.filename = filename
        self.sep = sep
    
    def update(self, data: Packet) -> None:
        """
        Write data to CSV file.

        Handles both partial updates (append mode) and full updates
        (overwrite mode).

        Parameters
        ----------
        data : Packet
            The data packet to write to the CSV file
        """
        if data.partial and self.filename.exists():
            # Append only new data without header
            data.data.to_csv(str(self.filename), mode="a", header=False, index=False, sep=self.sep)

        else:
            # Write header if file doesn't exist
            data.data.to_csv(str(self.filename), index=False, sep=self.sep)


class ConsoleWriter(DataSubscriber):
    """
    A concrete implementation of DataSubscriber that writes data to the console.

    This class receives data updates and prints them to the console in a formatted way,
    with options to display only the most recent entries.

    Parameters
    ----------
    show_last_n : Optional[int], optional
        Number of last rows to display. If None, shows all rows. Default is 1.

    Attributes
    ----------
    show_last_n : int
        Number of rows to display in console
    data : pd.DataFrame | None
        Stored DataFrame for maintaining state between updates

    Methods
    -------
    update(data: Packet)
        Display the received data in the console
    """

    def __init__(self, show_last_n: Optional[int] = 1):
        """
        Initialize the console writer.

        Parameters
        ----------
        show_last_n : Optional[int], optional
            Number of last rows to display. If None, shows all rows. Default is 1.
        """
        self.show_last_n: int = show_last_n
        self.data: pd.DataFrame | None = None
    
    def update(self, data: Packet) -> None:
        """
        Write the received data to the console.

        Formats and displays the data in the console, with options for
        showing only the most recent entries. Includes header formatting
        and clear screen functionality.

        Parameters
        ----------
        data : Packet
            Data packet containing the DataFrame to be displayed
        """
        cli_utils.clear_cli()

        if data.partial:
            # Append received record
            self.data = pd.concat([self.data, data.data])
        else:
            # Replace data
            self.data = data.data

        # Determine what data to display
        if self.show_last_n is not None:
            display_data = self.data.tail(self.show_last_n)
        else:
            display_data = self.data

        # Print header
        header = str.join(",", display_data.columns)
        cli_utils.print_bold(header)  # Bold header
        cli_utils.print_bold("-" * len(header))  # Separator line
        
        # Print data rows
        print(display_data.to_string(header=False))


class QtUpdateNotifier(QObject, DataSubscriber):
    """
    Qt-based subscriber that emits signals when data updates are received.

    This class bridges the gap between the data subscription system and Qt's
    signal-slot mechanism, allowing Qt GUI components to react to data updates.

    Attributes
    ----------
    updated : Signal
        Qt signal emitted when new data is received, passes the Packet object

    Methods
    -------
    update(data: Packet)
        Emit the updated signal with the received data
    """
    updated: Signal = Signal(Packet)

    def __init__(self) -> None:
        """Initialize the Qt notifier with proper parent class initialization."""
        super().__init__()

    def update(self, data: Packet) -> None:
        """
        Emit a signal with the received data packet.

        Parameters
        ----------
        data : Packet
            The data packet to be emitted through the signal
        """
        self.updated.emit(data)
