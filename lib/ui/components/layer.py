"""
Layer management components for image editing.

This module provides classes for managing multiple layers in a graphics scene:
- Layer class for individual drawing layers with undo/redo support
- LayerManager class for managing multiple layers
"""

from __future__ import annotations
from typing import Optional, Sequence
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

    def __init__(self, scene: Qtw.QGraphicsScene, canvas: Optional[Qtw.QGraphicsPixmapItem]) -> None:
        """
        Initialize a new layer.
        
        Parameters
        ----------
        scene : QGraphicsScene
            The scene to add the layer to
        canvas : QGraphicsPixmapItem, optional
            The canvas to use. If None, creates a transparent canvas.
        """
        self._scene: Qtw.QGraphicsScene = scene

        # Create transparent canvas if none provided
        if canvas is None:
            pixmap = Qtg.QPixmap(int(scene.width()), int(scene.height()))
            pixmap.fill(Qt.GlobalColor.transparent)
            canvas = Qtw.QGraphicsPixmapItem(pixmap)

        # Configure canvas
        canvas.setZValue(-1)  # Place canvas at the back
        self._scene.addItem(canvas)
        self._canvas: Qtw.QGraphicsPixmapItem = canvas
        
        # Initialize undo/redo stacks
        self._undo_stack: list[Qtw.QGraphicsItem] = list()
        self._redo_stack: list[list[Qtw.QGraphicsItem]] = list()

    def draw_canvas(self, canvas: Qtw.QGraphicsPixmapItem) -> None:
        """
        Draw a new canvas on the layer.
        
        Parameters
        ----------
        canvas : QGraphicsPixmapItem
            The canvas to draw
        """
        self._scene.removeItem(self._canvas)
        canvas.setZValue(-1)
        self._scene.addItem(canvas)
        self._canvas = canvas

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
    
    def center(self) -> Qtc.QPointF:
        """
        Get the center of the layer.

        Returns
        -------
        QPointF
            The center of the layer
        """
        return self._canvas.sceneBoundingRect().center()
    

    def size(self) -> Qtc.QSizeF:
        """
        Get the size of the layer.
        
        Returns
        -------
        QSizeF
            The size of the layer
        """
        return self._canvas.pixmap().size()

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


class LayerList(Sequence[Layer]):
    """
    Manager class for handling multiple layers.
    
    This class provides functionality for:
    - Adding and removing layers
    - Layer visibility control
    - Layer order management
    - Layer selection
    
    The class supports both layer-based and index-based operations for flexibility.
    Layer-based operations are preferred when you have a layer reference,
    while index-based operations are useful for UI interactions.
    
    Attributes
    ----------
    active_layer_changed : Signal
        Emitted when the active layer changes
    layer_added : Signal
        Emitted when a new layer is added
    layer_removed : Signal
        Emitted when a layer is removed
    """

    def __init__(self) -> None:
        """Initialize an empty layer manager."""
        self._layers: list[Layer] = []
        self._active_layer_index: int = -1
        
    def __iter__(self):
        """Iterate over layers from bottom to top."""
        return iter(self._layers)
        
    def __len__(self) -> int:
        """Get the number of layers."""
        return len(self._layers)
        
    def __getitem__(self, index: int) -> Layer:
        """Get a layer by index."""
        return self._layers[index]

    @property
    def active_layer(self) -> Optional[Layer]:
        """
        Currently active layer.
        
        Returns
        -------
        Optional[Layer]
            The active layer, or None if no layers exist
        """
        if not self._layers or self._active_layer_index < 0:
            return None
        return self._layers[self._active_layer_index]
    
    @property
    def active_layer_index(self) -> int:
        """
        Index of the currently active layer.
        
        Returns
        -------
        int
        Index of the currently active layer or -1 if no layers exist.
        """
        return self._active_layer_index

    @property
    def layers(self) -> list[Layer]:
        """
        List of all layers.
        
        Returns
        -------
        list[Layer]
            List of all layers in order from bottom to top
        """
        return self._layers.copy()

    def create_layer(self, scene: Qtw.QGraphicsScene, size: Optional[Qtc.QSize] = None) -> Layer:
        """
        Create and add a new transparent layer.
        
        Parameters
        ----------
        scene : QGraphicsScene
            The scene to add the layer to
        size : QSize, optional
            Size of the new layer. If None, uses scene size.
            
        Returns
        -------
        Layer
            The newly created layer
        """
        if size is None:
            size = Qtc.QSize(int(scene.width()), int(scene.height()))
            
        canvas = Qtg.QPixmap(size)
        canvas.fill(Qt.GlobalColor.transparent)
        return self.add_layer(scene, canvas)

    def add_layer(self, scene: Qtw.QGraphicsScene, canvas: Qtg.QPixmap) -> Layer:
        """
        Add a new layer with the given canvas.
        
        Parameters
        ----------
        scene : QGraphicsScene
            The scene to add the layer to
        canvas : QPixmap
            The canvas to use for the new layer
            
        Returns
        -------
        Layer
            The newly added layer
        """
        background = Qtw.QGraphicsPixmapItem(canvas)
        layer = Layer(scene, background)
        self._layers.append(layer)
        
        if self._active_layer_index < 0:
            self._active_layer_index = 0
            
        return layer

    def remove_layer(self, layer: Layer) -> None:
        """Remove the specified layer."""
        try:
            index = self._layers.index(layer)
            self.remove_layer_at(index)
        except ValueError:
            raise ValueError("Layer not found in manager")

    def remove_layer_at(self, index: int) -> None:
        """
        Remove the layer at the specified index.
        
        Parameters
        ----------
        index : int
            Index of the layer to remove
            
        Raises
        ------
        IndexError
            If the index is out of range
        """
        if not 0 <= index < len(self._layers):
            raise IndexError("Layer index out of range")
            
        self._layers.pop(index)
        if self._active_layer_index >= len(self._layers):
            self._active_layer_index = max(0, len(self._layers) - 1)

    def set_active_layer(self, layer: Layer) -> None:
        """
        Set the specified layer as active.
        
        Parameters
        ----------
        layer : Layer
            The layer to make active
        """
        try:
            self._active_layer_index = self._layers.index(layer)
        except ValueError:
            raise ValueError("Layer not found in manager")

    def set_active_layer_index(self, index: int) -> None:
        """
        Set the layer at the specified index as active.
        
        Parameters
        ----------
        index : int
            Index of the layer to make active
            
        Raises
        ------
        IndexError
            If the index is out of range
        """
        if not 0 <= index < len(self._layers):
            raise IndexError("Layer index out of range")
            
        self._active_layer_index = index

    def move_layer(self, layer: Layer, new_index: int) -> None:
        """Move a layer to a new position in the stack."""
        try:
            current_index = self._layers.index(layer)
            self.move_layer_at(current_index, new_index)
        except ValueError:
            raise ValueError("Layer not found in manager")

    def move_layer_at(self, current_index: int, new_index: int) -> None:
        """
        Move the layer at current_index to new_index.
        
        Parameters
        ----------
        current_index : int
            Current index of the layer
        new_index : int
            New index for the layer
            
        Raises
        ------
        IndexError
            If either index is out of range
        """
        if not (0 <= current_index < len(self._layers) and 0 <= new_index < len(self._layers)):
            raise IndexError("Layer index out of range")
            
        layer = self._layers.pop(current_index)
        self._layers.insert(new_index, layer)
        
        # Update z-order
        for i, layer in enumerate(self._layers):
            layer._canvas.setZValue(i)

    def swap_layers(self, index1: int, index2: int) -> None:
        """
        Swap the positions of two layers.
        
        Parameters
        ----------
        index1 : int
            Index of first layer
        index2 : int
            Index of second layer
            
        Raises
        ------
        IndexError
            If either index is out of range
        """
        if not (0 <= index1 < len(self._layers) and 0 <= index2 < len(self._layers)):
            raise IndexError("Layer index out of range")
            
        self._layers[index1], self._layers[index2] = self._layers[index2], self._layers[index1]
        
        # Update z-order
        for i, layer in enumerate(self._layers):
            layer._canvas.setZValue(i)

    def clear(self) -> None:
        """Remove all layers from the manager."""
        self._layers.clear()
        self._active_layer_index = -1
