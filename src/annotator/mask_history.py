"""Bounded undo/redo history for annotation masks."""

from __future__ import annotations

import numpy as np


class MaskHistory:
    """Store mask snapshots for one image with bounded memory usage.

    Parameters
    ----------
    max_steps:
        Maximum snapshots retained in each undo or redo direction.
    max_bytes:
        Approximate maximum bytes retained in each direction. A single mask is
        retained even when it exceeds this value.
    """

    def __init__(self, max_steps: int = 30, max_bytes: int = 256 * 1024 * 1024) -> None:
        if max_steps < 1:
            raise ValueError("max_steps must be at least 1")
        if max_bytes < 1:
            raise ValueError("max_bytes must be at least 1")
        self._max_steps = max_steps
        self._max_bytes = max_bytes
        self._undo: list[np.ndarray] = []
        self._redo: list[np.ndarray] = []
        self._pending: np.ndarray | None = None

    @property
    def can_undo(self) -> bool:
        """Return whether an earlier mask state is available.

        Returns
        -------
        bool
            ``True`` when :meth:`undo` can restore a state.
        """
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        """Return whether an undone mask state can be restored.

        Returns
        -------
        bool
            ``True`` when :meth:`redo` can restore a state.
        """
        return bool(self._redo)

    def reset(self) -> None:
        """Discard all history when another image is loaded."""
        self._undo.clear()
        self._redo.clear()
        self._pending = None

    def begin(self, mask: np.ndarray) -> None:
        """Capture the state before one logical edit begins.

        Parameters
        ----------
        mask:
            Current class-value mask. The history stores a copy.
        """
        if self._pending is None:
            self._pending = mask.copy()

    def cancel(self) -> None:
        """Discard an uncommitted edit snapshot."""
        self._pending = None

    def commit(self, mask: np.ndarray) -> bool:
        """Commit one logical edit.

        Parameters
        ----------
        mask:
            Mask state after the edit.

        Returns
        -------
        bool
            ``True`` when the mask differs from the snapshot captured by
            :meth:`begin`.
        """
        before = self._pending
        self._pending = None
        if before is None or np.array_equal(before, mask):
            return False
        self._undo.append(before)
        self._redo.clear()
        self._trim(self._undo)
        return True

    def undo(self, current: np.ndarray) -> np.ndarray | None:
        """Return the previous mask state.

        Parameters
        ----------
        current:
            Current mask to place on the redo stack.

        Returns
        -------
        numpy.ndarray or None
            Previous mask, or ``None`` when no undo state exists.
        """
        self._pending = None
        if not self._undo:
            return None
        self._redo.append(current.copy())
        self._trim(self._redo)
        return self._undo.pop()

    def redo(self, current: np.ndarray) -> np.ndarray | None:
        """Return the next mask state.

        Parameters
        ----------
        current:
            Current mask to place on the undo stack.

        Returns
        -------
        numpy.ndarray or None
            Restored redo state, or ``None`` when unavailable.
        """
        self._pending = None
        if not self._redo:
            return None
        self._undo.append(current.copy())
        self._trim(self._undo)
        return self._redo.pop()

    def _trim(self, snapshots: list[np.ndarray]) -> None:
        """Evict the oldest snapshots until configured limits are satisfied.

        Parameters
        ----------
        snapshots:
            Stack to trim in place.
        """
        while len(snapshots) > self._max_steps:
            snapshots.pop(0)
        while len(snapshots) > 1 and sum(item.nbytes for item in snapshots) > self._max_bytes:
            snapshots.pop(0)
