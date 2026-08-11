from __future__ import annotations

import time
from pathlib import Path

import pytest
from PySide6.QtCore import QEventLoop, QThread, QTimer
from PySide6.QtWidgets import QApplication

from annotator.startup import ApplicationStartupCoordinator
from rootstats.ui.widgets.splash import AnimatedSplash


class _RecordingLogger:
    """Collect startup log messages for assertions."""

    def __init__(self) -> None:
        self.infos: list[str] = []
        self.warnings: list[str] = []
        self.errors: list[tuple[str, BaseException | None]] = []

    def info(self, message: str) -> None:
        """Record an informational message."""
        self.infos.append(message)

    def warning(self, message: str) -> None:
        """Record a warning message."""
        self.warnings.append(message)

    def error(self, message: str, exc_info: BaseException | None = None) -> None:
        """Record an error message and exception."""
        self.errors.append((message, exc_info))


@pytest.fixture(scope="module")
def qt_application() -> QApplication:
    """Return a Qt application shared by startup tests.

    Returns
    -------
    PySide6.QtWidgets.QApplication
        Existing or newly created application instance.
    """
    application = QApplication.instance()
    if application is None:
        application = QApplication([])
    return application


def test_startup_keeps_splash_animated_until_all_tabs_are_ready(
    qt_application: QApplication,
    tmp_path: Path,
) -> None:
    resource = Path(__file__).parents[1] / "resources" / "kidney-bean-plant-timelapse.gif"
    splash = AnimatedSplash(resource, duration=None, crop_center=True)
    splash.show()
    logger = _RecordingLogger()
    loader_thread_names: list[str] = []
    displayed_frames: list[int] = []
    initialized_windows: list[object] = []
    failures: list[object] = []
    splash.movie.frameChanged.connect(displayed_frames.append)

    def load_main_window():
        """Load the real main window after a deterministic worker delay."""
        loader_thread_names.append(QThread.currentThread().objectName())
        time.sleep(0.35)
        from annotator.ui.main_window import MainWindow

        return MainWindow

    coordinator = ApplicationStartupCoordinator(tmp_path, logger, splash, loader=load_main_window)
    loop = QEventLoop()
    coordinator.initialized.connect(initialized_windows.append)
    coordinator.initialized.connect(lambda _window: loop.quit())
    coordinator.failed.connect(failures.append)
    coordinator.failed.connect(lambda _error: loop.quit())
    QTimer.singleShot(15_000, loop.quit)

    coordinator.start()
    loop.exec()
    coordinator.shutdown()

    assert not failures
    assert len(initialized_windows) == 1
    window = initialized_windows[0]
    assert loader_thread_names == ["IRAE startup module loader"]
    assert window.thread() == qt_application.thread()
    assert window._workspace_tabs.count() == 5
    assert len(set(displayed_frames)) >= 3
    assert coordinator.window is window
    assert not splash.isVisible()
    assert any("Main window modules loaded" in message for message in logger.infos)
    assert any("All application tabs initialized" in message for message in logger.infos)

    window.close()


def test_startup_failure_closes_splash_and_emits_error(qt_application: QApplication, tmp_path: Path) -> None:
    resource = Path(__file__).parents[1] / "resources" / "kidney-bean-plant-timelapse.gif"
    splash = AnimatedSplash(resource, duration=None, crop_center=True)
    splash.show()
    logger = _RecordingLogger()

    def fail_loading():
        """Raise a deterministic module-loading error."""
        raise RuntimeError("simulated import failure")

    coordinator = ApplicationStartupCoordinator(tmp_path, logger, splash, loader=fail_loading)
    loop = QEventLoop()
    failures: list[object] = []
    coordinator.failed.connect(failures.append)
    coordinator.failed.connect(lambda _error: loop.quit())
    QTimer.singleShot(5_000, loop.quit)

    coordinator.start()
    loop.exec()
    coordinator.shutdown()
    qt_application.processEvents()

    assert len(failures) == 1
    assert isinstance(failures[0], RuntimeError)
    assert str(failures[0]) == "simulated import failure"
    assert logger.errors == [("Application startup failed", failures[0])]
    assert coordinator.window is None
    assert not splash.isVisible()
