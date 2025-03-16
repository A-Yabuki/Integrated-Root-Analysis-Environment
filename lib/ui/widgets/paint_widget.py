"""
Paint widget with drawing capabilities and undo/redo support.

This module provides a widget for drawing on images with features like:
- Freehand drawing with customizable pen settings
- Undo/redo functionality
- Layer-based drawing
- Rectangle drawing mode
- Enable/disable paint mode
"""

from typing import Optional
from enum import IntEnum
from PySide6 import QtGui as Qtg, QtWidgets as Qtw, QtCore as Qtc
from PySide6.QtCore import Qt
from .image_viewer import ImageViewer
from ..components.painter import PainterType, RectPainter, PathPainter
from ..components.layer import Layer

class PaintWidget(ImageViewer):
    """
    A widget for drawing on images with undo/redo support.
    
    This class extends ImageViewer to provide drawing capabilities with:
    - Mouse-based drawing
    - Customizable pen settings
    - Undo/redo functionality
    - Rectangle drawing mode
    - Paint mode toggle
    
    Parameters
    ----------
    scene : QGraphicsScene, optional
        The scene to display. If None, a new scene is created.
    parent : QWidget, optional
        The parent widget.
    """
    class Operation(IntEnum):
        """
        Enumeration of drawing operations.
        """
        Draw = 0
        Erase = 1
        Pan = 2

    def __init__(self, scene: Optional[Qtw.QGraphicsScene]=None, parent: Optional[Qtw.QWidget]=None) -> None:
        super().__init__(scene, parent)

        self._current_path: Qtw.QGraphicsPathItem = None
        self._paint_enabled: bool = True
        
        # Set up default pen and painter
        self._painter = None
        self.set_operation(self.Operation.Pan)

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

    def set_operation(self, operation: Operation) -> None:
        """
        Set the operation.
        """
        match operation:
            case self.Operation.Draw:
                self.setCursor(Qt.CursorShape.CrossCursor)
            case self.Operation.Erase:
                self.pen = Qtg.QPen(Qt.GlobalColor.transparent, self.pen.width(), Qt.PenStyle.SolidLine)
                self.setCursor(Qt.CursorShape.ArrowCursor)
            case self.Operation.Pan:
                self.setCursor(Qt.CursorShape.OpenHandCursor)
            case _:
                raise ValueError(f"Invalid operation: {operation}")

        self._operation = operation


    def toggle_paint(self) -> None:
        """Toggle paint mode on/off."""
        if self._paint_enabled:
            self.disable_paint()
        else:
            self.enable_paint()

    def is_paint_enabled(self) -> bool:
        """
        Check if paint mode is enabled.
        
        Returns
        -------
        bool
            True if paint mode is enabled, False otherwise
        """
        return self._paint_enabled

    def mousePressEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse press events for starting drawing.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse press event
        """
        if not self._paint_enabled or len(self._layerlist) == 0:
            super().mousePressEvent(event)
            return

        if event.button() == Qt.LeftButton:
            if self._operation == self.Operation.Pan:
                # Start panning at the mouse position
                super().mousePressEvent(event)
            else:
                # Start drawing at the mouse position
                if self._painter is not None:
                    self._painter.draw_start(self.active_layer(), self.mapToScene(event.pos()))
                event.accept()

    def mouseMoveEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse move events for continuous drawing.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse move event
        """
        if not self._paint_enabled or len(self._layerlist) == 0:
            super().mouseMoveEvent(event)
            return

        if self._operation == self.Operation.Pan:
            # Pan the view
            super().mouseMoveEvent(event)
        else:
            # Continue drawing at the current mouse position
            if self._painter is not None:
                self._painter.draw(self.mapToScene(event.pos()))
            event.accept()

    def mouseReleaseEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse release events for finishing drawing.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse release event
        """
        if not self._paint_enabled or len(self._layerlist) == 0:
            super().mouseReleaseEvent(event)
            return

        if event.button() == Qt.LeftButton:
            if self._operation == self.Operation.Pan:
                # End panning at the current mouse position
                super().mouseReleaseEvent(event)
            else:
                # End drawing at the current mouse position
                if self._painter is not None:
                    self._painter.draw_end(self.mapToScene(event.pos()))
                event.accept()

    def undo(self) -> None:
        """
        Undo the last drawing operation on the active layer.
        """
        layer = self._layerlist.active_layer
        layer.undo()

    def redo(self) -> None:
        """
        Redo the last undone drawing operation on the active layer.
        """
        layer = self._layerlist.active_layer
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

    def create_layer(self, size: Optional[Qtc.QSize] = None) -> Layer:
        """
        Create a new layer with the given size.

        Parameters
        ----------
        size : QSize, optional
            The size of the new layer. If None, uses the scene size.
        """
        if size is None:
            size = self.scene().sceneRect().size().toSize()

        return self._layerlist.create_layer(self.scene(), size)
