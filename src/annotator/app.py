import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from annotator.app_logging import ApplicationLogger
from annotator.ui.main_window import MainWindow


def run_app() -> None:
    """Initialize application services and run the Qt event loop."""
    app = QApplication(sys.argv)
    app.setApplicationName("Semi-Auto Annotator")
    app.setOrganizationName("annotation")

    base_dir = Path(__file__).resolve().parents[2]
    logger = ApplicationLogger(base_dir)
    app.aboutToQuit.connect(logger.stop)
    logger.info("Application started")
    window = MainWindow(base_dir, logger)
    window.show()
    sys.exit(app.exec())
