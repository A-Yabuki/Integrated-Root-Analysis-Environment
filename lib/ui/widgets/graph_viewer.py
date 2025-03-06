"""
Graph viewer widget module for data visualization.

This module provides a Qt widget for displaying various types of graphs using Matplotlib.
It implements the Observer pattern for real-time data updates and supports multiple graph types.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from datetime import datetime, timedelta
from typing import Optional, Dict

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg, NavigationToolbar2QT
import numpy as np
import pandas as pd
from PySide6.QtWidgets import QWidget, QVBoxLayout, QToolBar, QApplication
from PySide6.QtCore import Signal, Slot, QTimer


class GraphData:
    """
    Data model class that manages graph data using the Observer pattern.

    This class maintains the data to be displayed and notifies registered GraphViewer
    instances when the data is updated. It implements the Subject role in the Observer pattern.

    Parameters
    ----------
    data : pd.DataFrame
        Initial data to be displayed in the graph.

    Attributes
    ----------
    data : pd.DataFrame
        The data to be displayed in the graph.
    observers : list[GraphViewer]
        List of GraphViewer instances observing this data.
    """
    def __init__(self, data: Optional[pd.DataFrame] = None, observers : Optional[list[GraphViewer]] = None)->None:
        self.data = pd.DataFrame([]) if data is None else data
        self.observers = [] if observers is None else observers


    def add_observer(self, observer: GraphViewer) -> None:
        """
        Register a GraphViewer as an observer.

        Parameters
        ----------
        observer : GraphViewer
            The GraphViewer instance to register.
        """
        self.observers.append(observer)

    def remove_observer(self, observer: GraphViewer) -> None:
        """
        Unregister a GraphViewer from observers.

        Parameters
        ----------
        observer : GraphViewer
            The GraphViewer instance to unregister.
        """
        self.observers.remove(observer)

    def update_data(self, new_data: pd.DataFrame) -> None:
        """
        Update the data and notify all registered observers.

        Parameters
        ----------
        new_data : pd.DataFrame
            New data to be displayed.
        """
        self.data = new_data
        self._notify_observers()

    def _notify_observers(self) -> None:
        """
        Notify all registered observers about the data update.

        This method emits the data_updated signal of each observer.
        """
        for observer in self.observers:
            observer.data_updated.emit()


class AbstractGraphRenderer(ABC):
    """
    Abstract base class for graph renderers.

    This class defines the interface for different types of graph renderers.
    Each concrete renderer implementation should inherit from this class.
    """
    @abstractmethod
    def render(self, ax: plt.Axes, data: pd.DataFrame, **kwargs):
        """
        Render the graph on the given axes.

        Parameters
        ----------
        ax : plt.Axes
            Matplotlib axes to render the graph on.
        data : pd.DataFrame
            Data to be rendered.
        **kwargs
            Additional keyword arguments for customizing the rendering.
        """
        pass


class LineGraphRenderer(AbstractGraphRenderer):
    """
    Renderer for line graphs.

    Renders data as a line graph using Matplotlib's plot function.
    """
    def render(self, ax: plt.Axes, data: pd.DataFrame, **kwargs):
        """
        Render a line graph.

        Parameters
        ----------
        ax : plt.Axes
            Matplotlib axes to render the graph on.
        data : pd.DataFrame
            Data to be rendered as a line graph.
        **kwargs
            Additional keyword arguments passed to ax.plot().
        """
        ax.plot(data.index, data.values, **kwargs)


class HistogramRenderer(AbstractGraphRenderer):
    """
    Renderer for histograms.

    Renders data as a histogram using Matplotlib's hist function.
    """
    def render(self, ax: plt.Axes, data: pd.DataFrame, **kwargs):
        """
        Render a histogram.

        Parameters
        ----------
        ax : plt.Axes
            Matplotlib axes to render the graph on.
        data : pd.DataFrame
            Data to be rendered as a histogram.
        **kwargs
            Additional keyword arguments passed to ax.hist().
        """
        ax.hist(data.values, **kwargs)


class GraphViewer(QWidget):
    """
    Main graph viewer widget that displays data using Matplotlib.

    This widget integrates Matplotlib with Qt and supports multiple graph types.
    It implements the Observer role in the Observer pattern to receive data updates.

    Parameters
    ----------
    parent : Optional[QWidget], optional
        Parent widget, by default None.

    Attributes
    ----------
    data_updated : Signal
        Signal emitted when the graph data is updated.
    graph_data : GraphData
        The data model being displayed.
    current_graph_type : str
        The type of graph currently being displayed.
    renderers : Dict[str, AbstractGraphRenderer]
        Available graph renderers.
    """
    data_updated = Signal()

    def __init__(self, parent: Optional[QWidget] = None):
        super().__init__(parent)
        self.graph_data = None
        self.current_graph_type = 'line'  # Set default graph type
        self.renderers: Dict[str, AbstractGraphRenderer] = {
            'line': LineGraphRenderer(),
            'histogram': HistogramRenderer()
        }
        self._setup_ui()
        self._setup_mouse_events()
        self.data_updated.connect(self.update_graph)

    def _setup_ui(self):
        """
        Initialize UI components.

        Creates and arranges the Matplotlib figure, canvas, and toolbar
        within the widget's layout.
        """
        layout = QVBoxLayout(self)
        
        # Create Matplotlib figure
        self.figure = Figure()
        self.canvas = FigureCanvasQTAgg(self.figure)
        self.toolbar = NavigationToolbar2QT(self.canvas, self)

        layout.addWidget(self.toolbar)
        layout.addWidget(self.canvas)

    def _setup_mouse_events(self):
        """
        Setup mouse wheel zoom event.

        Connects the mouse wheel event to the zoom handler for interactive
        zooming functionality.
        """
        self.canvas.mpl_connect('scroll_event', self._on_mouse_wheel)

    def _on_mouse_wheel(self, event):
        """
        Handle mouse wheel events for zooming.

        Implements smooth zooming centered on the mouse cursor position.

        Parameters
        ----------
        event : matplotlib.backend_bases.MouseEvent
            Matplotlib event object containing scroll information and cursor position.
        """
        if event.inaxes:
            ax = event.inaxes
            # Get the current x and y limits
            x_min, x_max = ax.get_xlim()
            y_min, y_max = ax.get_ylim()
            
            # Calculate zoom factor (larger number = slower zoom)
            zoom_factor = 1.1
            
            # Calculate the new limits based on scroll direction
            if event.button == 'up':  # Zoom in
                x_min = event.xdata - (event.xdata - x_min) / zoom_factor
                x_max = event.xdata + (x_max - event.xdata) / zoom_factor
                y_min = event.ydata - (event.ydata - y_min) / zoom_factor
                y_max = event.ydata + (y_max - event.ydata) / zoom_factor
            elif event.button == 'down':  # Zoom out
                x_min = event.xdata - (event.xdata - x_min) * zoom_factor
                x_max = event.xdata + (x_max - event.xdata) * zoom_factor
                y_min = event.ydata - (event.ydata - y_min) * zoom_factor
                y_max = event.ydata + (y_max - event.ydata) * zoom_factor
            
            # Set new limits
            ax.set_xlim(x_min, x_max)
            ax.set_ylim(y_min, y_max)
            
            # Redraw the canvas
            self.canvas.draw()

    @Slot()
    def update_graph(self):
        """
        Update graph display.

        Clears the current figure and redraws the graph using the current
        renderer and data. This method is called automatically when the
        data_updated signal is emitted.
        """
        if not self.graph_data:
            return

        self.figure.clear()
        ax = self.figure.add_subplot(111)

        # Use appropriate renderer based on data type
        renderer = self.renderers.get(self.current_graph_type, 'line')
        renderer.render(ax, self.graph_data.data)

        ax.grid(True)
        ax.legend()
        self.canvas.draw()

    def set_data(self, data: pd.DataFrame | GraphData):
        """
        Set graph data.

        Parameters
        ----------
        data : Union[pd.DataFrame, GraphData]
            Either a DataFrame or a GraphData instance to be displayed.
        """
        if isinstance(data, GraphData):
            if self.graph_data is not None:
                self.graph_data.remove_observer(self)
            self.graph_data = data
            self.graph_data.add_observer(self)
        else:
            if self.graph_data is None:
                self.graph_data = GraphData(data)
                self.graph_data.add_observer(self)
            else:
                self.graph_data.update_data(data)
        self.update_graph()

    def export_graph(self, filename: str, format: str = 'png'):
        """
        Export graph as image file.

        Parameters
        ----------
        filename : str
            Path where the image will be saved.
        format : str, optional
            Image format ('png', 'pdf', 'svg', etc.), by default 'png'.
        """
        self.figure.savefig(filename, format=format)

    def add_renderer(self, name: str, renderer: AbstractGraphRenderer):
        """
        Add new renderer type.

        Parameters
        ----------
        name : str
            Name to identify the renderer.
        renderer : AbstractGraphRenderer
            Renderer instance to add.
        """
        self.renderers[name] = renderer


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
        times = [self.start_time + timedelta(seconds=i/10) for i in range(self.data_points)]
        values = [0] * self.data_points
        self.graph_data = GraphData(pd.DataFrame({'sin(t)': values}, index=times))
        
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
        new_times = [current_time - timedelta(seconds=(self.data_points-i-1)/10) for i in range(self.data_points)]
        
        # Calculate sin values based on elapsed time
        elapsed_seconds = [(t - self.start_time).total_seconds() for t in new_times]
        new_values = np.sin(np.array(elapsed_seconds))
        
        # Update data through GraphData
        self.graph_data.update_data(pd.DataFrame({'sin(t)': new_values}, index=new_times))


if __name__ == "__main__":
    app = QApplication([])
    demo = RealTimeGraphDemo()
    demo.show()
    app.exec()

