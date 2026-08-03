"""
Real-time line chart visualization components.

This module provides classes for creating and managing interactive line charts
that can be updated in real-time with streaming data.

Classes
-------
OnlineLineChart
    A real-time line chart that can be updated dynamically
GraphViewer
    A Qt widget that displays the OnlineLineChart with interactive features
"""

import numpy as np
import pandas as pd
from PySide6.QtCharts import QChart, QChartView, QLineSeries, QValueAxis
from PySide6.QtCore import Qt
from PySide6.QtGui import QPainter
from PySide6.QtWidgets import QVBoxLayout, QWidget

from rootstats.ui.components.notif import QtUpdateNotifier
from rootstats.utils.transfer import Packet


class OnlineLineChart:
    """
    A real-time line chart that can be updated dynamically.

    This class manages a Qt chart that can display multiple line series
    and be updated with new data points in real-time.

    Parameters
    ----------
    xLabel : str
        Label for the x-axis
    yLabel : str
        Label for the y-axis
    title : str
        Title of the chart

    Attributes
    ----------
    initialized : bool
        Whether the chart has been initialized with data
    data : pd.DataFrame
        The current data displayed in the chart
    chart : QChart
        The underlying Qt chart object
    """

    def __init__(
        self,
        xLabel: str,
        yLabel: str,
        title: str,
        *,
        y_range: tuple[float, float] | None = None,
        value_scale: float = 1.0,
    ):
        """
        Initialize the chart with axis labels and title.

        Parameters
        ----------
        xLabel : str
            Label for the x-axis
        yLabel : str
            Label for the y-axis
        title : str
            Title of the chart
        y_range:
            Optional fixed y-axis range. When omitted, values determine it.
        value_scale:
            Multiplier applied to displayed y values, for example ``100`` to
            render ratios as percentages.
        """
        self._xLabel = xLabel
        self._yLabel = yLabel
        self._title = title
        self._yRange = y_range
        self._valueScale = float(value_scale)

        self._data = None
        self._xName = None
        self._initialized = False
        self._seriesDict = {}

        self._chart = None
        self._axisX = None
        self._axisY = None
        self._setupChart()

    @property
    def initialized(self) -> bool:
        return self._initialized

    @property
    def data(self) -> pd.DataFrame:
        if self._data is None:
            return None
        return self._data.copy(True)

    @property
    def chart(self) -> QChart:
        return self._chart

    def _setupChart(self):
        """
        Set up the initial chart configuration.

        Creates and configures the chart axes, title, and display options.
        """
        self._axisX = QValueAxis()
        self._axisY = QValueAxis()
        self._data: pd.DataFrame | None = None

        self._chart = QChart()
        self._chart.removeAllSeries()
        self._chart.setTitle(self._title)
        self._chart.legend().setVisible(True)
        self._chart.legend().setAlignment(Qt.AlignmentFlag.AlignRight)
        self._chart.setAnimationOptions(QChart.AnimationOption.NoAnimation)

        self._axisX.setTitleText(self._xLabel)
        self._axisY.setTitleText(self._yLabel)
        self._chart.addAxis(self._axisX, Qt.AlignBottom)
        self._chart.addAxis(self._axisY, Qt.AlignLeft)
        if self._yRange is not None:
            self._axisY.setRange(*self._yRange)

    def initialize(self, df: pd.DataFrame):
        """
        Initialize the chart with the given DataFrame.

        Parameters
        ----------
        df: pd.DataFrame
            DataFrame containing the data to be displayed.
        """
        self._setupChart()

        self._seriesDict.clear()
        self._data = None
        self._xName = df.columns[0]

        yNames = df.columns[1:]
        for yName in yNames:
            series = QLineSeries()
            series.setName(yName)
            self._chart.addSeries(series)
            series.attachAxis(self._axisX)
            series.attachAxis(self._axisY)
            self._seriesDict[yName] = series

        self.append(df)
        self._initialized = True

    def append(self, df: pd.DataFrame):
        """
        Append new data to the chart.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame containing new data to be appended.
        """
        if self._xName is None:
            raise RuntimeError("initialize() must be called before append().")

        df = df.copy()
        if self._valueScale != 1.0:
            df.loc[:, df.columns[1:]] = df.loc[:, df.columns[1:]] * self._valueScale

        x_values = df[self._xName].values
        if len(x_values) == 0:
            return

        for y_name, series in self._seriesDict.items():
            y_values = df[y_name].values
            for x, y in zip(x_values, y_values):
                if np.isfinite(x) and np.isfinite(y):
                    series.append(x, y)

        if self._data is None or self._data.empty or list(self._data.columns) != list(df.columns):
            self._data = df
        else:
            self._data = pd.concat([self._data, df])

        # Update x-axis range
        if self._xName in self._data.columns:
            all_x = self._data[self._xName].values
            if len(all_x) > 0:
                self._axisX.setRange(min(all_x), max(all_x))
        if self._yRange is None:
            values = self._data.iloc[:, 1:].to_numpy(dtype=float, copy=False)
            finite_values = values[np.isfinite(values)]
            if finite_values.size:
                low, high = float(finite_values.min()), float(finite_values.max())
                if low == high:
                    padding = abs(low) * 0.1 or 1.0
                    low, high = low - padding, high + padding
                self._axisY.setRange(low, high)

    def clear(self) -> None:
        """
        Clear all data and series from the chart.
        """
        self._chart.removeAllSeries()
        self._seriesDict.clear()
        self._axisX = None
        self._axisY = None
        self._data = None
        self._xName = None
        self._initialized = False


class GraphViewer(QWidget):
    """
    A Qt widget that displays an interactive line chart.

    This widget provides a view for the OnlineLineChart with support for
    mouse interactions and real-time updates.

    Parameters
    ----------
    notifier : QtUpdateNotifier
        The notifier that provides data updates
    chart : OnlineLineChart
        The chart to be displayed
    parent : QWidget | None
        The parent widget, by default None

    Attributes
    ----------
    chartView : QChartView
        The Qt view widget displaying the chart
    chart : OnlineLineChart
        The chart being displayed
    """

    def __init__(
        self,
        notifier: QtUpdateNotifier,
        chart: OnlineLineChart,
        parent: QWidget | None = None,
        columns: tuple[str, ...] | None = None,
    ):
        super().__init__(parent)
        self.notifier = notifier
        self._columns = columns
        self._history = pd.DataFrame()
        self._setupUi(chart)
        self._setupMouseEvents()
        self.notifier.updated.connect(self._updateGraph)

    def _setupUi(self, chart: OnlineLineChart):
        """
        Initialize the graph viewer widget.

        Parameters
        ----------
        chart : OnlineLineChart
            The chart to be displayed
        """
        layout = QVBoxLayout(self)

        self.chart = chart
        self.chartView = QChartView(self.chart.chart)
        self.chartView.setRenderHint(QPainter.Antialiasing)
        self.chartView.setMinimumSize(480, 320)

        layout.addWidget(self.chartView)

    def _setupMouseEvents(self):
        """
        Setup mouse wheel zoom event.

        Connects the mouse wheel event to the zoom handler for interactive
        zooming functionality.
        """
        self.chartView.setRubberBand(QChartView.RectangleRubberBand)
        self.chartView.setInteractive(True)

    def _updateGraph(self, packet: Packet):
        """
        Update the graph with new data.

        Parameters
        ----------
        packet : Packet
            The data packet containing the DataFrame and metadata.
        """

        data = packet.data.data
        if isinstance(data, dict):
            data = pd.DataFrame([data])
        if not isinstance(data, pd.DataFrame):
            return
        reset = not self._history.empty and packet.header.seq_no <= 1
        if reset:
            self._history = pd.DataFrame()
        self._history = pd.concat([self._history, data], ignore_index=True)
        self._render(data, initialize=not self.chart.initialized or reset)

    def _render(self, data: pd.DataFrame, *, initialize: bool) -> None:
        """Render selected columns from a progress frame.

        Parameters
        ----------
        data:
            Raw progress rows containing all available series.
        initialize:
            Whether the chart series must be rebuilt.
        """
        if self._columns is not None:
            available = [column for column in self._columns if column in data.columns]
            if len(available) < 2:
                return
            data = data.loc[:, available]

        if initialize:
            self.chart.initialize(data)
            self.setChart(self.chart.chart)

        else:
            self.chart.append(data)

    def set_columns(self, columns: tuple[str, ...]) -> None:
        """Select series and redraw all buffered progress rows.

        Parameters
        ----------
        columns:
            X-axis key followed by one or more y-series keys.
        """
        self._columns = columns
        if not self._history.empty:
            self._render(self._history, initialize=True)

    def clear(self) -> None:
        """Clear buffered rows and reset the underlying chart."""
        self._history = pd.DataFrame()
        self.chart.clear()

    def setChart(self, chart: OnlineLineChart):
        """
        Set the chart to be displayed in the chart view.
        Parameters
        ----------
        chart: OnlineLineChart
            The chart object to be diisplayed in the chart view.
        """
        self.chartView.setChart(chart)
