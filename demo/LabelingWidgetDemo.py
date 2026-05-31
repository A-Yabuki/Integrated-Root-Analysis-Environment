"""
LabelingWidgetDemo.py

This is a demo script for LabelingWidget.
"""

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from rootstats.ui.widgets.labeling_widget import LabelingWidget

if __name__ == "__main__":
    app = QApplication([])
    viewer = LabelingWidget()
    viewer.setImage("./demo/TestImage/R.png")
    viewer.setMode(LabelingWidget.Mode.LABELING)
    viewer.setPenColor(Qt.red)
    viewer.setPenWidth(20)
    viewer.show()
    app.exec()
