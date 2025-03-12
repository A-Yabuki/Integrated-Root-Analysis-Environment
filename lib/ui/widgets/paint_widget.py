"""
Paint widget with drawing capabilities and undo/redo support.

This module provides a widget for drawing on images with features like:
- Freehand drawing with customizable pen settings
- Undo/redo functionality
- Layer-based drawing
- Rectangle drawing mode
"""

from typing import Optional
from PySide6 import QtGui as Qtg, QtWidgets as Qtw
from PySide6.QtCore import Qt
from .image_viewer import ImageViewer
from ..components.painter import PainterType, RectPainter, PathPainter


class PaintWidget(ImageViewer):
    """
    A widget for drawing on images with undo/redo support.
    
    This class extends ImageViewer to provide drawing capabilities with:
    - Mouse-based drawing
    - Customizable pen settings
    - Undo/redo functionality
    - Rectangle drawing mode
    
    Parameters
    ----------
    scene : QGraphicsScene, optional
        The scene to display. If None, a new scene is created.
    parent : QWidget, optional
        The parent widget.
    """

    def __init__(self, scene: Optional[Qtw.QGraphicsScene]=None, parent: Optional[Qtw.QWidget]=None) -> None:
        super().__init__(scene, parent)
        
        # Initialize drawing state
        self._drawing: bool = False
        self._current_path: Qtw.QGraphicsPathItem = None
        
        # Set up default pen and painter
        pen = Qtg.QPen(Qt.GlobalColor.black, 3)
        self._painter = RectPainter(pen, RectPainter.PaintMode.Paint)

    def mousePressEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse press events for starting drawing.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse press event
        """
        if event.button() == Qt.LeftButton and self._layer_manager.count_layers() > 0:
            # Start drawing at the mouse position
            self._painter.draw_start(self.active_layer(), self.mapToScene(event.pos()))

    def mouseMoveEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse move events for continuous drawing.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse move event
        """
        if self._layer_manager.count_layers() > 0:
            # Continue drawing at the current mouse position
            self._painter.draw(self.mapToScene(event.pos()))

    def mouseReleaseEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse release events for finishing drawing.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse release event
        """
        if event.button() == Qt.LeftButton and self._layer_manager.count_layers() > 0:
            # End drawing at the current mouse position
            self._painter.draw_end(self.mapToScene(event.pos()))

    def undo(self) -> None:
        """
        Undo the last drawing operation on the active layer.
        """
        layer = self.active_layer()
        layer.undo()

    def redo(self) -> None:
        """
        Redo the last undone drawing operation on the active layer.
        """
        layer = self.active_layer()
        layer.redo()


    def set_painter(self, painter: PainterType) -> None:
        """
        Set the painter for drawing.

        Parameters
        ----------
        painter : PainterType
            The painter to use for drawing
        """
        match painter:
            case PainterType.Rect:
                self._painter = RectPainter(self.pen, RectPainter.PaintMode.Paint)
            case PainterType.Path:
                self._painter = PathPainter(self.pen)

    @property
    def pen(self) -> Qtg.QPen:
        """
        Get the current pen settings.
        
        Returns
        -------
        QPen
            The current pen settings
        """
        return self._painter.pen

    @pen.setter
    def pen(self, pen: Qtg.QPen) -> None:
        """
        Set the pen settings for drawing.
        
        Parameters
        ----------
        pen : QPen
            The new pen settings to use for drawing
        """
        self._painter.pen = pen
