from __future__ import annotations

from pathlib import Path

import pytest
from PySide6.QtCore import QRect, QSize
from PySide6.QtGui import QMovie
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from rootstats.ui.widgets.splash import AnimatedSplash, centered_square_rect


@pytest.fixture(scope="module")
def qt_application() -> QApplication:
    """Return a Qt application shared by splash widget tests.

    Returns
    -------
    PySide6.QtWidgets.QApplication
        Existing or newly created application instance.
    """
    application = QApplication.instance()
    if application is None:
        application = QApplication([])
    return application


def test_centered_square_rect_uses_shorter_dimension() -> None:
    assert centered_square_rect(QSize(480, 270)) == QRect(105, 0, 270, 270)
    assert centered_square_rect(QSize(200, 300)) == QRect(0, 50, 200, 200)
    assert centered_square_rect(QSize()) == QRect()


def test_animated_splash_center_crops_gif(qt_application: QApplication) -> None:
    resource = Path(__file__).parents[1] / "resources" / "kidney-bean-plant-timelapse.gif"
    splash = AnimatedSplash(resource, duration=None, crop_center=True)
    initial_frame = splash.movie.currentFrameNumber()
    splash.show()

    QTest.qWait(180)

    assert splash.movie.isValid()
    assert splash.movie.currentFrameNumber() != initial_frame
    assert splash.label.pixmap() is not None
    assert splash.label.pixmap().size() == QSize(270, 270)
    assert splash.size() == QSize(270, 270)

    splash.finish()
    qt_application.processEvents()
    assert splash.movie.state() == QMovie.MovieState.NotRunning
    assert not splash.isVisible()
