import sys

from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication

from rootstats.ui.widgets.splash import AnimatedSplash

if __name__ == "__main__":
    app = QApplication(sys.argv)

    # Create and show the splash screen
    splash = AnimatedSplash(r"./demo/TestImage/Sempervivum.png", duration=5000)
    splash.show()

    # Simulate some startup tasks
    QTimer.singleShot(5000, app.quit)  # Close the app after 5 seconds

    sys.exit(app.exec())
