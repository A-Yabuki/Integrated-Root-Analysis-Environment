"""Helpers for keeping secondary windows inside the usable display area."""

from __future__ import annotations

from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QWidget


def fit_window_to_available_screen(
    window: QWidget,
    preferred_width: int,
    preferred_height: int,
    *,
    minimum_width: int = 480,
    minimum_height: int = 320,
    screen_fraction: float = 0.85,
) -> None:
    """Set a usable minimum and cap the initial size to the active screen."""
    screen = window.screen() or QGuiApplication.primaryScreen()
    if screen is None:
        width, height = preferred_width, preferred_height
        effective_minimum_width = minimum_width
        effective_minimum_height = minimum_height
    else:
        available = screen.availableGeometry()
        maximum_width = max(1, int(available.width() * screen_fraction))
        maximum_height = max(1, int(available.height() * screen_fraction))
        effective_minimum_width = min(minimum_width, maximum_width)
        effective_minimum_height = min(minimum_height, maximum_height)
        width = max(effective_minimum_width, min(preferred_width, maximum_width))
        height = max(effective_minimum_height, min(preferred_height, maximum_height))
    window.setMinimumSize(effective_minimum_width, effective_minimum_height)
    window.resize(width, height)
