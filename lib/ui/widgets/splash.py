"""
Splash module

This module provides a custom animated splash screen widget for PyQt applications.
"""

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QMovie
from PySide6.QtWidgets import QLabel, QWidget

class AnimatedSplash(QWidget):
    """
    AnimatedSplash class

    This class creates a splash screen that displays an animated GIF image.
    """
    def __init__(self, filepath: str, duration: int=3000, parent: QWidget=None) -> None:
        """
        Animated splash screen with a GIF image.
        
        PyQt's default splash screen does not support animated GIFs, so this custom widget
        uses a QLabel with a QMovie to display the GIF animation. The splash screen will
        automatically close after a specified duration.
        
        Parameters
        ----------
        filepath : str
            Path to the image or GIF file to be displayed.
        duration : int, optional
            Duration in milliseconds for which the splash screen will be displayed (default is 3000 ms).
        parent : QWidget, optional
            Parent widget for the splash screen (default is None).
        """
        super().__init__(parent)
        self.setWindowFlags(Qt.SplashScreen | Qt.FramelessWindowHint)
        self.label = QLabel(self)
        self.movie = QMovie(filepath)
        self.label.setMovie(self.movie)
        self.movie.start()
        self.resize(self.movie.frameRect().size())

        # Close the splash screen after the specified duration
        QTimer.singleShot(duration, self.close)
