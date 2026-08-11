"""Animated splash-screen widgets for Qt applications."""

from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QRect, QSize, Qt, QTimer
from PySide6.QtGui import QMovie, QPixmap, QShowEvent
from PySide6.QtWidgets import QLabel, QVBoxLayout, QWidget


def centered_square_rect(size: QSize) -> QRect:
    """Return the largest centered square contained in a size.

    Parameters
    ----------
    size:
        Source image size.

    Returns
    -------
    PySide6.QtCore.QRect
        Centered square crop rectangle. An empty rectangle is returned for an
        empty source size.
    """
    edge = min(size.width(), size.height())
    if edge <= 0:
        return QRect()
    return QRect((size.width() - edge) // 2, (size.height() - edge) // 2, edge, edge)


class AnimatedSplash(QWidget):
    """Display an animated image in a frameless splash window.

    Parameters
    ----------
    filepath:
        Path to the GIF or other image supported by :class:`QMovie`.
    duration:
        Automatic close delay in milliseconds. Set to ``None`` to keep the
        splash visible until :meth:`finish` is called.
    parent:
        Optional parent widget.
    crop_center:
        If ``True``, display the largest centered square from every frame.

    Raises
    ------
    FileNotFoundError
        If ``filepath`` does not refer to a file.
    ValueError
        If ``duration`` is negative or the image cannot be decoded by Qt.
    """

    def __init__(
        self,
        filepath: str | Path,
        duration: int | None = 3000,
        parent: QWidget | None = None,
        *,
        crop_center: bool = False,
    ) -> None:
        super().__init__(parent)
        image_path = Path(filepath)
        if not image_path.is_file():
            raise FileNotFoundError(f"Splash image does not exist: {image_path}")
        if duration is not None and duration < 0:
            raise ValueError("Splash duration must be zero or greater.")

        self._crop_center = crop_center
        self.setWindowFlags(Qt.WindowType.SplashScreen | Qt.WindowType.FramelessWindowHint)

        self.label = QLabel(self)
        self.label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)
        layout.addWidget(self.label)

        self.movie = QMovie(str(image_path))
        if not self.movie.isValid():
            raise ValueError(f"Qt cannot decode the splash image: {image_path}")
        self.movie.setCacheMode(QMovie.CacheMode.CacheAll)
        self.movie.frameChanged.connect(self._display_current_frame)
        self.movie.jumpToFrame(0)
        self._display_current_frame(0)
        self.movie.start()

        if duration is not None:
            QTimer.singleShot(duration, self.close)

    def finish(self, main_window: QWidget | None = None) -> None:
        """Stop the animation, optionally show the main window, and close.

        Parameters
        ----------
        main_window:
            Main application window to show immediately before closing the
            splash. Omit it when the caller manages the target window.
        """
        if main_window is not None:
            main_window.show()
        self.movie.stop()
        self.close()

    def showEvent(self, event: QShowEvent) -> None:  # noqa: N802 - Qt override
        """Center the splash on its current screen when it becomes visible.

        Parameters
        ----------
        event:
            Qt show event.
        """
        super().showEvent(event)
        self._center_on_screen()

    def _display_current_frame(self, _frame_number: int) -> None:
        """Display the current movie frame using the configured crop.

        Parameters
        ----------
        _frame_number:
            Current frame index supplied by :class:`QMovie`.
        """
        pixmap = self.movie.currentPixmap()
        if pixmap.isNull():
            return
        displayed = self._center_crop(pixmap) if self._crop_center else pixmap
        self.label.setPixmap(displayed)
        if self.size() != displayed.size():
            self.resize(displayed.size())
            if self.isVisible():
                self._center_on_screen()

    @staticmethod
    def _center_crop(pixmap: QPixmap) -> QPixmap:
        """Crop the largest centered square from a pixmap.

        Parameters
        ----------
        pixmap:
            Source frame.

        Returns
        -------
        PySide6.QtGui.QPixmap
            Center-cropped frame.
        """
        return pixmap.copy(centered_square_rect(pixmap.size()))

    def _center_on_screen(self) -> None:
        """Move the splash to the center of the available screen area."""
        screen = self.screen()
        if screen is None:
            return
        geometry = self.frameGeometry()
        geometry.moveCenter(screen.availableGeometry().center())
        self.move(geometry.topLeft())
