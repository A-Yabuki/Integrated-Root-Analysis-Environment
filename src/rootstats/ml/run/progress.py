"""Progress subscribers for model training runs.

The subscribers in this module are deliberately independent from any user
interface.  Applications can attach them to a :class:`DataPublisher` to retain
training metrics without coupling the training loop to a GUI framework.
"""

from __future__ import annotations

import csv
from pathlib import Path
from threading import Lock
from typing import Any, Mapping

from rootstats.utils.transfer import DataSubscriber, Packet


class CsvTrainingProgressWriter(DataSubscriber):
    """Append ``TrainingProgress`` packets to a UTF-8 CSV file.

    The header is created from the first received metrics packet.  A lock keeps
    writes safe when a training runner publishes from its worker thread.

    Parameters
    ----------
    path:
        Destination CSV path. Parent directories are created on first update.
    """

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)
        self._lock = Lock()
        self._fieldnames: list[str] | None = None

    def update(self, packet: Packet) -> None:
        """Persist one training-progress packet when it contains mapping data.

        Parameters
        ----------
        packet:
            Published packet. Non-training packets and non-mapping payloads are
            ignored.
        """
        if packet.header.name != "TrainingProgress" or not isinstance(packet.data.data, Mapping):
            return

        row: dict[str, Any] = dict(packet.data.data)
        with self._lock:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            if self._fieldnames is None:
                self._fieldnames = list(row)
            new_file = not self.path.exists() or self.path.stat().st_size == 0
            with self.path.open("a", newline="", encoding="utf-8") as stream:
                writer = csv.DictWriter(stream, fieldnames=self._fieldnames, extrasaction="ignore")
                if new_file:
                    writer.writeheader()
                writer.writerow(row)
