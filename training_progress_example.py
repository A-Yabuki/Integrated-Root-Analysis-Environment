"""
Example usage of the training progress management system.

This example demonstrates how to use the TrainingProgressManager with various
output methods and GUI integration, including real-time updates to multiple outputs.
"""

from pathlib import Path
import sys
import time

import numpy as np
from PySide6.QtWidgets import QApplication, QMainWindow
from PySide6.QtCore import Slot

from lib.ml.trainer.progress import (
    TrainingProgressManager,
    ConsoleProgressVisitor,
    CSVProgressVisitor,
    TSVProgressVisitor,
    ExcelProgressVisitor,
    GUIProgressObserver,
)
from lib.ui.widgets.graph_viewer import GraphViewer


class TrainingMonitorWindow(QMainWindow):
    """
    Main window for displaying training progress.

    This class demonstrates how to integrate the training progress management
    system with a GUI using the GraphViewer widget.
    """

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Training Progress Monitor")
        
        # Setup graph viewer
        self.graph_viewer = GraphViewer(self)
        self.setCentralWidget(self.graph_viewer)
        
        # Setup progress observer
        self.progress_observer = GUIProgressObserver()
        self.progress_observer.progress_updated.connect(self._update_graph)
        
        self.resize(800, 600)

    @Slot(object)
    def _update_graph(self, data):
        """Update the graph with new progress data."""
        self.graph_viewer.set_data(data)


def simulate_training(progress_manager: TrainingProgressManager, epochs: int = 10):
    """
    Simulate a training process and record progress.

    Parameters
    ----------
    progress_manager : TrainingProgressManager
        Manager to record the progress.
    epochs : int, optional
        Number of epochs to simulate, by default 10.
    """
    for epoch in range(epochs):
        # Simulate training for one epoch
        train_loss = np.random.rand() * 0.5
        val_loss = train_loss + np.random.rand() * 0.1
        accuracy = 0.7 + np.random.rand() * 0.2

        # Record progress
        progress_manager.add_progress({
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'accuracy': accuracy,
            'timestamp': time.time()
        })

        # Simulate training time
        time.sleep(0.5)


def main():
    # Initialize Qt application
    app = QApplication(sys.argv)
    window = TrainingMonitorWindow()
    window.show()

    # Setup progress manager
    columns = ['epoch', 'train_loss', 'val_loss', 'accuracy', 'timestamp']
    progress_manager = TrainingProgressManager(columns)

    # Create output paths
    output_dir = Path("training_outputs")
    output_dir.mkdir(exist_ok=True)

    # Setup real-time visitors
    console_visitor = ConsoleProgressVisitor(show_last_n=5)  # Show last 5 rows
    csv_visitor = CSVProgressVisitor(output_dir / "training_progress.csv")
    tsv_visitor = TSVProgressVisitor(output_dir / "training_progress.tsv")
    excel_visitor = ExcelProgressVisitor(output_dir / "training_progress.xlsx")

    # Add observers and real-time visitors
    progress_manager.add_observer(window.progress_observer)
    progress_manager.add_realtime_visitor(console_visitor)
    progress_manager.add_realtime_visitor(csv_visitor)
    progress_manager.add_realtime_visitor(tsv_visitor)
    progress_manager.add_realtime_visitor(excel_visitor)

    # Start training simulation in a separate thread
    from threading import Thread
    training_thread = Thread(
        target=simulate_training,
        args=(progress_manager,),
        daemon=True
    )
    training_thread.start()

    # Start Qt event loop
    return app.exec()


if __name__ == "__main__":
    sys.exit(main()) 