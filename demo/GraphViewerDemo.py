from datetime import datetime, timedelta

import numpy as np
import pandas as pd
from PySide6.QtCore import QTimer
from PySide6.QtWidgets import QApplication, QVBoxLayout, QWidget

from lib.ui.widgets.graph_viewer import GraphData, GraphViewer


class RealTimeGraphDemo(QWidget):
    """
    Demo widget showing real-time graph updates.

    This widget demonstrates the real-time update capabilities of the GraphViewer
    by displaying a continuously updating sine wave.

    Attributes
    ----------
    viewer : GraphViewer
        The graph viewer instance.
    timer : QTimer
        Timer for triggering data updates.
    start_time : datetime
        Reference time for calculating sine wave values.
    data_points : int
        Number of data points to display.
    update_interval : int
        Update interval in milliseconds.
    graph_data : GraphData
        The data model for the sine wave.
    """

    def __init__(self):
        """Initialize the demo widget with a real-time updating sine wave."""
        super().__init__()
        self.viewer = GraphViewer(self)
        self.timer = QTimer()
        self.start_time = datetime.now()

        # Initialize data
        self.data_points = 100
        self.update_interval = 50  # milliseconds
        times = [self.start_time + timedelta(seconds=i / 10) for i in range(self.data_points)]
        values = [0] * self.data_points
        self.graph_data = GraphData(pd.DataFrame({"sin(t)": values}, index=times))

        # Setup UI
        layout = QVBoxLayout(self)
        layout.addWidget(self.viewer)
        self.setMinimumSize(800, 600)

        # Setup timer for updates
        self.timer.timeout.connect(self._update_data)
        self.timer.start(self.update_interval)

        # Initialize graph with GraphData instance
        self.viewer.set_data(self.graph_data)

    def _update_data(self):
        """
        Update data with new values.

        Calculates new sine wave values based on elapsed time and
        updates the graph data. This method is called automatically
        by the timer at regular intervals.
        """
        current_time = datetime.now()
        new_times = [current_time - timedelta(seconds=(self.data_points - i - 1) / 10) for i in range(self.data_points)]

        # Calculate sin values based on elapsed time
        elapsed_seconds = [(t - self.start_time).total_seconds() for t in new_times]
        new_values = np.sin(np.array(elapsed_seconds))

        # Update data through GraphData
        self.graph_data.update_data(pd.DataFrame({"sin(t)": new_values}, index=new_times))


if __name__ == "__main__":
    app = QApplication([])
    demo = RealTimeGraphDemo()
    demo.show()
    app.exec()
