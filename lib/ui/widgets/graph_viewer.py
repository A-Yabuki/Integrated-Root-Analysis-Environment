"""
Graph viewer widget module for data visualization.

This module provides a Qt widget for displaying various types of graphs using Matplotlib.
It implements the Observer pattern for real-time data updates and supports multiple graph types.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from typing import Optional, Dict

from PySide6.QtWidgets import QWidget, QVBoxLayout
from PySide6.QtCore import Signal, Slot, Qt
from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis, QBarSeries, QBarSet
from PySide6.QtGui import QPainter

import pandas as pd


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

    def append_data(self, new_data: pd.DataFrame) -> None:
        """
        Append new data and notify all registered observers.

        Parameters
        ----------
        new_data : pd.DataFrame
            New data to be displayed.
        """
        pd.concat([self.data, new_data], ignore_index=True)
        self._notify_observers()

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
            observer.data_updated.emit(self.data)


class AbstractGraphRenderer(ABC):
    """
    Abstract base class for graph renderers using QtCharts.

    This class defines the interface for different types of graph renderers.
    Each concrete renderer implementation should inherit from this class.
    """
    @abstractmethod
    def render(self, chart: QChart, data: pd.DataFrame, **kwargs):
        """
        Render the graph on the given chart.

        Parameters
        ----------
        chart : QChart
            QtCharts chart to render the graph on.
        data : pd.DataFrame
            Data to be rendered.
        **kwargs
            Additional keyword arguments for customizing the rendering.
        """
        pass


class LineGraphRenderer(AbstractGraphRenderer):
    """
    Renderer for line graphs using QtCharts.

    Renders data as a line graph using QLineSeries.
    """
    def render(self, chart: QChart, data: pd.DataFrame, **kwargs):
        """
        Render a line graph.

        Parameters
        ----------
        chart : QChart
            QtCharts chart to render the graph on.
        data : pd.DataFrame
            Data to be rendered as a line graph.
            Index will be used as x-axis labels.
            Each column will be rendered as a separate line.
        **kwargs
            Additional keyword arguments for customizing the series.
        """
        # Create a series for each column
        for col in data.columns:
            series = QLineSeries()
            series.setName(col)
            
            # Add points using index as x and column values as y
            for i, (index, value) in enumerate(data[col].items()):
                series.append(i, value)
            
            chart.addSeries(series)
        
        # Set up axes
        axis_x = QValueAxis()
        axis_y = QValueAxis()
        
        # Set x-axis labels using index values
        axis_x.setLabelFormat("%.1f")
        axis_x.setTitleText("Index")
        
        # Set y-axis title
        axis_y.setTitleText("Value")
        
        chart.addAxis(axis_x, Qt.AlignBottom)
        chart.addAxis(axis_y, Qt.AlignLeft)
        
        # Attach axes to all series
        for series in chart.series():
            series.attachAxis(axis_x)
            series.attachAxis(axis_y)


class HistogramRenderer(AbstractGraphRenderer):
    """
    Renderer for histograms using QtCharts.

    Renders data as a histogram using QBarSeries.
    """
    def render(self, chart: QChart, data: pd.DataFrame, **kwargs):
        """
        Render a histogram.

        Parameters
        ----------
        chart : QChart
            QtCharts chart to render the graph on.
        data : pd.DataFrame
            Data to be rendered as a histogram.
            Index will be used as x-axis labels.
            Each column will be rendered as a separate bar set.
        **kwargs
            Additional keyword arguments for customizing the series.
        """
        series = QBarSeries()
        
        # Create a bar set for each column
        for col in data.columns:
            bar_set = QBarSet(col)
            for value in data[col]:
                bar_set.append(value)
            series.append(bar_set)
        
        chart.addSeries(series)
        
        # Set up axes
        axis_x = QValueAxis()
        axis_y = QValueAxis()
        
        # Set x-axis labels using index values
        axis_x.setLabelFormat("%.1f")
        axis_x.setTitleText("Index")
        
        # Set y-axis title
        axis_y.setTitleText("Value")
        
        chart.addAxis(axis_x, Qt.AlignBottom)
        chart.addAxis(axis_y, Qt.AlignLeft)
        series.attachAxis(axis_x)
        series.attachAxis(axis_y)


class GraphViewer(QWidget):
    """
    Main graph viewer widget that displays data using QtCharts.

    This widget integrates QtCharts with Qt and supports multiple graph types.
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
    data_updated = Signal(pd.DataFrame)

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
        self.data_updated.connect(self._update_graph)

    def _setup_ui(self):
        """
        Initialize UI components.

        Creates and arranges the QtCharts chart and view within the widget's layout.
        """
        layout = QVBoxLayout(self)
        
        # Create QtCharts chart
        self.chart = QChart()
        self.chart.setAnimationOptions(QChart.AnimationOption.NoAnimation)
        self.chart_view = QChartView(self.chart)
        self.chart_view.setRenderHint(QPainter.Antialiasing)

        layout.addWidget(self.chart_view)

    def _setup_mouse_events(self):
        """
        Setup mouse wheel zoom event.

        Connects the mouse wheel event to the zoom handler for interactive
        zooming functionality.
        """
        self.chart_view.setRubberBand(QChartView.RectangleRubberBand)
        self.chart_view.setInteractive(True)

    @Slot(pd.DataFrame)
    def _update_graph(self, data: pd.DataFrame):
        """
        Update graph display.

        Clears the current chart and redraws the graph using the current
        renderer and data. This method is called automatically when the
        data_updated signal is emitted.

        Parameters
        ----------
        data : pd.DataFrame
            Updated progress data.
        """
        if data is None or data.empty:
            return

        self.chart.removeAllSeries()

        # Use appropriate renderer based on data type
        renderer = self.renderers.get(self.current_graph_type, 'line')
        renderer.render(self.chart, data)

        self.chart.createDefaultAxes()
        self.chart.legend().setVisible(True)
        self.chart_view.update()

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
        self._update_graph(self.graph_data.data)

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
        self.chart_view.grab().save(filename, format)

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
