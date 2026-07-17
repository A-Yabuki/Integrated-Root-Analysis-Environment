import sys
from pathlib import Path

from PySide6.QtWidgets import QApplication

from annotator.ui.main_window import MainWindow


def run_app() -> None:
    app = QApplication(sys.argv)
    app.setApplicationName("Semi-Auto Annotator")
    app.setOrganizationName("annotation")

    base_dir = Path(__file__).resolve().parents[2]
    window = MainWindow(base_dir)
    window.show()
    sys.exit(app.exec())
