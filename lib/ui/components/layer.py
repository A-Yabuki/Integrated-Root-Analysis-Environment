"""
Layer management components for image editing.

This module provides classes for managing multiple layers in a graphics scene:
- Layer class for individual drawing layers with undo/redo support
- LayerManager class for managing multiple layers
"""

from __future__ import annotations
from typing import Optional
from PySide6 import QtCore as Qtc, QtGui as Qtg, QtWidgets as Qtw
from PySide6.QtCore import Qt


class Layer:
    """
    A single layer in the graphics scene with undo/redo support.
    
    This class manages:
    - A canvas for drawing
    - Undo/redo stacks for drawing operations
    - Layer position and bounds
    - Image conversion and rendering
    
    Parameters
    ----------
    scene : QGraphicsScene
        The scene to add the layer to
    canvas : QGraphicsPixmapItem, optional
        The canvas to use. If None, creates a transparent canvas.
    """

    def __init__(self, scene: Qtw.QGraphicScene, canvas: Optional[Qtw.QGraphicsPixmapItem]) -> None:
        """
        Initialize a new layer.
        
        Parameters
        ----------
        scene : QGraphicsScene
            The scene to add the layer to
        canvas : QGraphicsPixmapItem, optional
            The canvas to use. If None, creates a transparent canvas.
        """
        self._scene: Qtw.QGraphicScene = scene

        # Create transparent canvas if none provided
        if canvas is None:
            pixmap = Qtg.QPixmap(int(scene.width()), int(scene.height()))
            pixmap.fill(Qt.GlobalColor.transparent)
            canvas = Qtw.QGraphicsPixmapItem(pixmap)

        # Configure canvas
        canvas.setZValue(0)  # Place canvas at the back
        self._scene.addItem(canvas)
        self._canvas: Qtw.QGraphicsPixmapItem = canvas
        
        # Initialize undo/redo stacks
        self._undo_stack: list[Qtw.QGraphicsItem] = list()
        self._redo_stack: list[list[Qtw.QGraphicsItem]] = list()

    def draw(self, item: Qtw.QGraphicsItem) -> None:
        """
        Add a graphics item to the layer.
        
        Parameters
        ----------
        item : QGraphicsItem
            The item to add to the layer
        """
        self._scene.addItem(item)
        self._undo_stack.append(item)
        self._redo_stack.clear()

    def undo(self) -> None:
        """
        Undo the last drawing operation.
        Moves the last item from undo stack to redo stack.
        """
        if self.can_undo():
            item = self._undo_stack.pop()
            self._scene.removeItem(item)
            self._redo_stack.append([item])

    def redo(self) -> None:
        """
        Redo the last undone operation.
        Moves items from redo stack back to undo stack.
        """
        if self.can_redo():
            items = self._redo_stack.pop()
            for item in items:
                self._scene.addItem(item)
                self._undo_stack.append(item)

    def clear(self) -> None:
        """
        Clear all items from the layer.
        Moves all items to redo stack for potential restoration.
        """
        num_of_undo_items = len(self._undo_stack)
        redo_item = []
        for _ in range(num_of_undo_items):
            item = self._undo_stack.pop()
            self._scene.removeItem(item)
            redo_item.append(item)

        self._redo_stack.append(redo_item)

    def can_undo(self) -> bool:
        """
        Check if there are operations to undo.
        
        Returns
        -------
        bool
            True if there are operations to undo
        """
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        """
        Check if there are operations to redo.
        
        Returns
        -------
        bool
            True if there are operations to redo
        """
        return len(self._redo_stack) > 0

    def scene_pos(self) -> Qtc.QPointF:
        """
        Get the position of the layer in scene coordinates.
        
        Returns
        -------
        QPointF
            The position of the layer's upper left corner
        """
        return self._canvas.scenePos()

    def scene_bounding_rect(self) -> Qtc.QRectF:
        """
        Get the bounding rectangle of the layer in scene coordinates.
        
        Returns
        -------
        QRectF
            The bounding rectangle of the layer
        """
        return self._canvas.sceneBoundingRect()

    def contains(self, pos: Qtc.QPointF) -> bool:
        """
        Check if a point is within the layer's bounds.
        
        Parameters
        ----------
        pos : QPointF
            The point to check
            
        Returns
        -------
        bool
            True if the point is within the layer's bounds
        """
        rect = self.scene_bounding_rect()
        return rect.contains(pos)

    def to_pixmap(self) -> Qtg.QPixmap:
        """
        Convert the layer to a QPixmap.
        
        Returns
        -------
        QPixmap
            The layer's content as a pixmap
        """
        # Create a copy of the canvas
        canvas = self._canvas.pixmap().copy()
        painter = Qtg.QPainter(canvas)
        painter.setRenderHint(Qtg.QPainter.Antialiasing)

        # Draw all items on the canvas
        for item in self._undo_stack:
            if isinstance(item, Qtw.QGraphicsPathItem):
                # Draw path items
                painter.setPen(item.pen())
                painter.drawPath(item.path())
            elif isinstance(item, Qtw.QGraphicsPixmapItem):
                # Draw pixmap items
                painter.drawPixmap(item.pixmap())

        painter.end()
        return canvas

    def to_image(self) -> Qtg.QImage:
        """
        Convert the layer to a QImage.
        
        Returns
        -------
        QImage
            The layer's content as an image
        """
        pixmap = self.to_pixmap()
        return pixmap.toImage()

    def render_scene(self, image_format: int) -> Qtg.QImage:
        """
        Render the entire scene to a QImage.
        
        Parameters
        ----------
        image_format : int
            The format to use for the output image
            
        Returns
        -------
        QImage
            The rendered scene as an image
        """
        # Create output image
        image = Qtg.QImage(int(self._scene.width()), int(self._scene.height()), image_format)
        painter = Qtg.QPainter(image)

        # Render scene to image
        self._scene.render(painter, self._scene.sceneRect(), Qtc.QRectF(image.rect()), Qt.KeepAspectRatio)
        painter.end()

        return image


class LayerManager:
    """
    Manager class for handling multiple layers.
    
    This class provides functionality for:
    - Adding and removing layers
    - Selecting active layer
    - Managing layer stack
    """

    def __init__(self) -> None:
        """Initialize an empty layer manager."""
        self._layers: list[Layer] = []
        self._active_layer_index: int = -1

    def add_layer(self, scene: Qtw.QGraphicsScene, canvas: Qtg.QPixmap) -> None:
        """
        Add a new layer to the manager.
        
        Parameters
        ----------
        scene : QGraphicsScene
            The scene to add the layer to
        canvas : QPixmap
            The canvas to use for the new layer
        """
        background = Qtw.QGraphicsPixmapItem(canvas)
        layer = Layer(scene, background)
        self._layers.append(layer)
        self._active_layer_index = self.count_layers() - 1

    def active_layer(self) -> Layer:
        """
        Get the currently active layer.
        
        Returns
        -------
        Layer
            The active layer
        """
        return self._layers[self._active_layer_index]

    def delete_layer(self) -> None:
        """Delete the currently active layer."""
        del self._layers[self._active_layer_index]
        self._active_layer_index = max(0, self._active_layer_index - 1)

    def select_layer(self, index: int) -> Layer:
        """
        Select a layer by index.
        
        Parameters
        ----------
        index : int
            The index of the layer to select
            
        Returns
        -------
        Layer
            The selected layer
        """
        layer = self._layers[index]
        self._active_layer_index = index
        return layer

    def drop_layers(self) -> None:
        """Remove all layers from the manager."""
        self._layers.clear()
        self._active_layer_index = -1

    def count_layers(self) -> int:
        """
        Get the number of layers.
        
        Returns
        -------
        int
            The number of layers
        """
        return len(self._layers)

    def layer_at(self, index: int) -> Layer:
        """
        Get a layer by index.
        
        Parameters
        ----------
        index : int
            The index of the layer to get
            
        Returns
        -------
        Layer
            The layer at the specified index
        """
        return self._layers[index]
