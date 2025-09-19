import time
import numpy as np
import pandas as pd
from PySide6.QtWidgets import QWidget, QApplication

from lib.logic.timeseries import l1_trend
from lib.ui.widgets.graph_viewer import OnlineLineChart, GraphViewer
from lib.utils.linkage import DataPublisher, Packet, ConsoleWriter, QtUpdateNotifier


def simulate(progress_manager: DataPublisher, chart: OnlineLineChart, epochs: int = 1000):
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

        d = {
            'epoch': epoch + 1,
            'train_loss': train_loss,
            'val_loss': val_loss,
            'l1_trend_loss': train_loss
            #'accuracy': accuracy,
            #'timestamp': time.time()
        }



        data = chart.data

        if data is not None and len(data) > 10:
            loss = chart.data["train_loss"]

            l1_trend_loss = l1_trend(np.array(loss), vlambda=0.05, debug=False)
            data['l1_trend_loss'] = l1_trend_loss
            data.loc[len(data)] = d

            # Record progress
            progress_manager.publish(Packet(data, False, epoch))
        
        else:
            df = pd.DataFrame(columns=list(d.keys()))
            df.loc[len(df)] = d

            # Record progress
            progress_manager.publish(Packet(df, True, epoch))

        # Simulate training time
        time.sleep(0.5)
    
if __name__ == "__main__":
    import sys
    from PySide6.QtWidgets import QApplication

    publisher = DataPublisher()
    notifier = QtUpdateNotifier()
    cliwriter = ConsoleWriter(10)
    publisher.subscribe(notifier)
    publisher.subscribe(cliwriter)
    
    from threading import Thread
    app = QApplication(sys.argv)
    chart = OnlineLineChart(
            xLabel="Epoch", yLabel="Loss", title="Training Progress")

    training_thread = Thread(
        target=simulate,
        args=(publisher, chart, 100),
        daemon=True
    )

    training_thread.start()
    window = GraphViewer(notifier, chart)
    window.show()
    sys.exit(app.exec())