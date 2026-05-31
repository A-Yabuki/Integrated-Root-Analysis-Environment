"""
Qt-based notifier for data updates using signals.

Classes
-------
QtUpdateNotifier
    Subscriber that emits Qt signals for data updates
"""

from PySide6.QtCore import QObject, Signal

from rootstats.utils.transfer import DataSubscriber, Packet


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

    def update(self, packet: Packet) -> None:
        """
        Emit a signal with the received data packet.

        Parameters
        ----------
        packet : Packet
            The data packet to be emitted through the signal
        """
        self.updated.emit(packet)
