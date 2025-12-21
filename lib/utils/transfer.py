"""
Data publication and subscription system for handling DataFrame updates.

This module provides a publisher-subscriber pattern implementation specifically
designed for handling pandas DataFrame updates with associated metadata.

Classes
-------
PacketHeader
    Metadata header for data packets
PacketData
    Base class for data packet content
Packet
    Data container for DataFrame and metadata
DataPublisher
    Manages subscribers and publishes data updates
DataSubscriber
    Abstract base class for data subscribers
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from datetime import datetime
from typing import Any, Optional


@dataclass
class PacketHeader:    
    name: str
    seq_no: int
    last_seq_no: Optional[int] = None
    partial: bool = False
    timestamp: datetime = datetime.now()

@dataclass
class PacketData(ABC):
    data: Any

@dataclass
class Packet(ABC):
    header: PacketHeader
    data: PacketData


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
    def update(self, packet: Packet) -> None:
        """
        Update method to be implemented by subclasses.

        Parameters
        ----------
        packet : Packet
            Data received from the publisher.
        """
        ...
