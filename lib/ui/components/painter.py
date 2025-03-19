"""
Painter components for drawing on layers.

This module provides abstract and concrete painter classes for different drawing operations:
- Abstract base class for painters
- Rectangle painter for drawing rectangles
- Path painter for freehand drawing
"""

from __future__ import annotations
import abc
from enum import IntEnum
from PySide6 import QtCore as Qtc, QtGui as Qtg, QtWidgets as Qtw
from .layer import Layer


class AbstractPainter(abc.ABC):
    """
    Abstract base class for painters.
    
    This class defines the interface for all painter implementations with:
    - Pen management
    - Drawing state tracking
    - Abstract drawing methods
    
    Parameters
    ----------
    pen : QPen
        The pen to use for drawing
    """

    def __init__(self, pen: Qtg.QPen):
        """
        Initialize the painter with a pen.
        
        Parameters
        ----------
        pen : QPen
            The pen to use for drawing
        """
        self._pen: Qtg.QPen = pen
        self._drawing: bool = False
        self._layer: Layer = None

    @abc.abstractmethod
    def draw_start(self, layer: Layer, pos: Qtc.QPointF) -> None:
        """
        Start drawing at the specified position.
        
        Parameters
        ----------
        layer : Layer
            The layer to draw on
        pos : QPointF
            The starting position
        """
        pass

    @abc.abstractmethod
    def draw(self, pos: Qtc.QPointF) -> None:
        """
        Continue drawing to the specified position.
        
        Parameters
        ----------
        pos : QPointF
            The current position
        """
        pass

    @abc.abstractmethod
    def draw_end(self, pos: Qtc.QPointF) -> None:
        """
        End drawing at the specified position.
        
        Parameters
        ----------
        pos : QPointF
            The ending position
        """
        pass

    @property
    def pen(self) -> Qtg.QPen:
        """
        Get the current pen settings.
        
        Returns
        -------
        QPen
            The current pen
        """
        return self._pen

    @pen.setter
    def pen(self, pen: Qtg.QPen) -> None:
        """
        Set the pen settings.
        
        Parameters
        ----------
        pen : QPen
            The new pen settings
        """
        self._pen = pen


class RectPainter(AbstractPainter):
    """
    Painter for drawing rectangles.
    
    This painter supports two modes:
    - Select: Draws unfilled rectangles
    - Paint: Draws filled rectangles
    
    Parameters
    ----------
    pen : QPen
        The pen to use for drawing
    mode : PaintMode
        The drawing mode to use
    """

    class PaintMode(IntEnum):
        """
        Enumeration of rectangle painting modes.
        
        Attributes
        ----------
        Select : int
            Draw unfilled rectangles
        Paint : int
            Draw filled rectangles
        """
        Select = 0
        Paint = 1

    def __init__(self, pen: Qtg.QPen, mode: PaintMode):
        """
        Initialize the rectangle painter.
        
        Parameters
        ----------
        pen : QPen
            The pen to use for drawing
        mode : PaintMode
            The drawing mode to use
        """
        super().__init__(pen)
        self._current_path: Qtw.QGraphicsRectItem = None
        self._start_pos: Qtc.QPointF = None
        self._mode: RectPainter.PaintMode = mode

    def draw_start(self, layer: Layer, pos: Qtc.QPointF) -> None:
        """
        Start drawing a rectangle.
        
        Parameters
        ----------
        layer : Layer
            The layer to draw on
        pos : QPointF
            The starting position
        """
        if layer.contains(pos):
            # Initialize drawing state
            self._drawing = True
            self._layer = layer
            self._start_pos = pos

            # Create and configure rectangle item
            self._current_path = Qtw.QGraphicsRectItem()
            self._current_path.setPen(self._pen)

            # Set fill color if in Paint mode
            if self._mode == RectPainter.PaintMode.Paint:
                self._current_path.setBrush(self._pen.color())

            # Add rectangle to layer
            layer.draw(self._current_path)

    def draw(self, pos: Qtc.QPointF) -> None:
        """
        Update rectangle size during drawing.
        
        Parameters
        ----------
        pos : QPointF
            The current position
        """
        if self._drawing and self._layer.contains(pos):
            # Update rectangle size
            rect = Qtc.QRectF(self._start_pos, pos).normalized()
            self._current_path.setRect(rect)

    def draw_end(self, pos: Qtc.QPointF) -> None:
        """
        Finish drawing the rectangle.
        
        Parameters
        ----------
        pos : QPointF
            The ending position
        """
        if self._drawing:
            if self._layer.contains(pos):
                # Update rectangle size
                rect = Qtc.QRectF(self._start_pos, pos).normalized()
                self._current_path.setRect(rect)

            # Reset drawing state
            self._drawing = False
            self._start_pos = None
            self._current_path.setBrush(self._pen.color())


class PathPainter(AbstractPainter):
    """
    Painter for freehand drawing.
    
    This painter creates continuous paths by connecting points
    as the mouse moves.
    
    Parameters
    ----------
    pen : QPen
        The pen to use for drawing
    """

    def __init__(self, pen: Qtg.QPen):
        """
        Initialize the path painter.
        
        Parameters
        ----------
        pen : QPen
            The pen to use for drawing
        """
        super().__init__(pen)
        self._current_path: Qtw.QGraphicsPathItem = None
        self._pen: Qtg.QPen = pen

    def draw_start(self, layer: Layer, pos: Qtc.QPointF) -> None:
        """
        Start drawing a path.
        
        Parameters
        ----------
        layer : Layer
            The layer to draw on
        pos : QPointF
            The starting position
        """
        if layer.contains(pos):
            # Initialize drawing state
            self._drawing = True
            self._layer = layer
            
            # Create and configure path item
            self._current_path = Qtw.QGraphicsPathItem()
            self._current_path.setPen(self._pen)
            
            # Start path at initial position
            path = Qtg.QPainterPath()
            path.moveTo(pos)
            self._current_path.setPath(path)
            
            # Add path to layer
            layer.draw(self._current_path)

    def draw(self, pos: Qtc.QPointF) -> None:
        """
        Continue drawing the path.
        
        Parameters
        ----------
        pos : QPointF
            The current position
        """
        if self._drawing and self._current_path is not None and self._layer.contains(pos):
            # Add line to current position
            path = self._current_path.path()
            path.lineTo(pos)
            self._current_path.setPath(path)

    def draw_end(self, pos: Qtc.QPointF) -> None:
        """
        Finish drawing the path.
        
        Parameters
        ----------
        pos : QPointF
            The ending position
        """
        if self._drawing:
            if self._layer.contains(pos):
                path = self._current_path.path()
                path.lineTo(pos)
                self._current_path.setPath(path)

            # Reset drawing state
            self._drawing = False
            self._current_path = None
            self._layer = None
