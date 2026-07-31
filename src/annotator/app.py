import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from annotator.app_logging import ApplicationLogger
from annotator.ui.main_window import MainWindow


def application_base_dir() -> Path:
    """Return the writable application data directory.

    Source runs store configuration and outputs at the repository root.
    PyInstaller builds instead use the directory containing ``IRAE.exe`` so
    one-file extraction paths are never exposed to users.

    Returns
    -------
    pathlib.Path
        Application root used for configuration, logs, models, and outputs.
    """
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parents[2]


def run_app() -> None:
    """Initialize application services and run the Qt event loop."""
    app = QApplication(sys.argv)
    app.setApplicationName("Semi-Auto Annotator")
    app.setOrganizationName("annotation")

    base_dir = application_base_dir()
    logger = ApplicationLogger(base_dir)
    app.aboutToQuit.connect(logger.stop)
    logger.info("Application started")
    window = MainWindow(base_dir, logger)
    window.show()
    sys.exit(app.exec())
