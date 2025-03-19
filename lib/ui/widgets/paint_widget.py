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
from ..components.painter import AbstractPainter, RectPainter, PathPainter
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
    def __init__(self, scene: Optional[Qtw.QGraphicsScene]=None, parent: Optional[Qtw.QWidget]=None) -> None:
        super().__init__(scene, parent)

        # Set up default pen and painter
        self._painter: AbstractPainter | None = None

    def set_painter(self, painter: AbstractPainter) -> None:
        """
        Set the painter for drawing.
        
        Parameters
        ----------
        painter : Painter
            The painter to use for drawing
        """
        self._painter = painter

    def get_painter(self) -> AbstractPainter | None:
        """
        Get the painter for drawing.
        """
        return self._painter

    def remove_painter(self) -> None:
        """
        Remove the painter.
        """
        self._painter = None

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

    def mousePressEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse press events for starting drawing.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse press event
        """
        if len(self._layerlist) == 0:
            super().mousePressEvent(event)
            return

        if event.button() == Qt.LeftButton:
            if self._painter is None:
                # Start panning at the mouse position
                super().mousePressEvent(event)
            else:
                # Start drawing at the mouse position
                self._painter.draw_start(self._layerlist.active_layer, self.mapToScene(event.pos()))
                event.accept()

    def mouseMoveEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse move events for continuous drawing.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse move event
        """
        if len(self._layerlist) == 0:
            super().mouseMoveEvent(event)
            return

        if self._painter is None:
            # Pan the view
            super().mouseMoveEvent(event)
        else:
            # Continue drawing at the current mouse position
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
        if len(self._layerlist) == 0:
            super().mouseReleaseEvent(event)
            return

        if event.button() == Qt.LeftButton:
            if self._painter is None:
                # End panning at the current mouse position
                super().mouseReleaseEvent(event)
            else:
                # End drawing at the current mouse position
                self._painter.draw_end(self.mapToScene(event.pos()))
                event.accept()

    def keyPressEvent(self, event: Qtg.QKeyEvent) -> None:
        """
        Handle key press events.
        
        Parameters
        ----------
        event : QKeyEvent
            The key press event
        """
        if len(self._layerlist) == 0:
            super().keyPressEvent(event)
            return

        if event.key() == Qt.Key.Key_Z and event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.undo()
        elif event.key() == Qt.Key.Key_Y and event.modifiers() == Qt.KeyboardModifier.ControlModifier:
            self.redo()
