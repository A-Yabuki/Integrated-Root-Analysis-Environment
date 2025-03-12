"""
Image viewer widget with layer management and zoom capabilities.

This module provides a QGraphicsView-based widget for displaying and manipulating images
with multiple layers. It supports features like:
- Layer management (add, select, delete, clear)
- Image zooming with mouse wheel
- Image loading and saving
- Transparent background
"""

from __future__ import annotations
from typing import Optional
from PySide6 import QtCore as Qtc, QtGui as Qtg, QtWidgets as Qtw
from PySide6.QtCore import Qt

from ..components.layer import Layer, LayerManager


class ImageViewer(Qtw.QGraphicsView):
    """
    A graphics view widget for displaying and manipulating images with multiple layers.
    
    This class extends QGraphicsView to provide image viewing capabilities with:
    - Multiple layer support
    - Mouse wheel zooming
    - Layer management
    - Image loading/saving
    
    Parameters
    ----------
    scene : QGraphicsScene, optional
        The scene to display. If None, a new transparent scene is created.
    parent : QWidget, optional
        The parent widget.
    """

    def __init__(self, scene: Optional[Qtw.QGraphicsScene]=None, parent: Optional[Qtw.QWidget]=None):
        super().__init__(scene, parent)

        # Create a new scene if none provided
        if scene is None:
            scene = Qtw.QGraphicsScene(self)
            scene.setBackgroundBrush(Qt.GlobalColor.transparent)
            scene.setSceneRect(Qtc.QRectF(self.rect()))
            self.setScene(scene)

        # Initialize zoom factor and layer manager
        self._scale_factor: float = 1.15  # Zoom factor for mouse wheel
        self._layer_manager = LayerManager()
        
        # Configure scroll bars
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        # Set mouse position as reference point for transformations
        self.setTransformationAnchor(Qtw.QGraphicsView.AnchorUnderMouse)

    def wheelEvent(self, event: Qtg.QWheelEvent) -> None:
        """
        Handle mouse wheel events for zooming in/out.
        
        Parameters
        ----------
        event : QWheelEvent
            The wheel event containing delta information
        """
        if event.angleDelta().y() > 0:
            # Zoom in
            self.scale(self._scale_factor, self._scale_factor)
        else:
            # Zoom out
            self.scale(1 / self._scale_factor, 1 / self._scale_factor)

        # Update scene rectangle to fit content
        self.update_scene_rect()

    def update_scene_rect(self) -> None:
        """
        Update the scene rectangle to fit the active layer's content.
        """
        layer = self.active_layer()
        current_rect = layer.scene_bounding_rect()
        self.scene().setSceneRect(current_rect)

    def add_layer(self, canvas: Qtg.QPixmap) -> None:
        """
        Add a new layer with the given pixmap.
        
        Parameters
        ----------
        canvas : QPixmap
            The image to add as a new layer
        """
        self._layer_manager.add_layer(self.scene(), canvas)

    def select_layer(self, index: int) -> None:
        """
        Select the layer at the specified index.
        
        Parameters
        ----------
        index : int
            The index of the layer to select
        """
        self._layer_manager.select_layer(index)

    def clear_active_layer(self) -> None:
        """
        Clear all content from the active layer.
        """
        layer = self.active_layer()
        layer.clear()

    def delete_active_layer(self) -> None:
        """
        Delete the currently active layer.
        """
        self._layer_manager.delete_layer()

    def drop_layers(self) -> None:
        """
        Remove all layers from the viewer.
        """
        self._layer_manager.drop_layers()

    def active_layer(self) -> Layer:
        """
        Get the currently active layer.
        
        Returns
        -------
        Layer
            The active layer
        """
        return self._layer_manager.active_layer()

    def load_image(self, file_path: str, layer_index: Optional[int]=None) -> None:
        """
        Load an image from file into a layer.
        
        Parameters
        ----------
        file_path : str
            Path to the image file to load
        layer_index : int, optional
            Index of the layer to load the image into. If None, uses active layer.
        """
        if layer_index is not None:
            layer = self._layer_manager.layer_at(layer_index)
        else:
            layer = self.active_layer()

        # Create pixmap item and add to layer
        pixmap = Qtw.QGraphicsPixmapItem(Qtg.QPixmap(file_path))
        layer.add_item(pixmap)

    def save_image(self, file_path: str, layer_index: Optional[int]=None) -> None:
        """
        Save the content of a layer to an image file.
        
        Parameters
        ----------
        file_path : str
            Path where to save the image
        layer_index : int, optional
            Index of the layer to save. If None, saves active layer.
        """
        if layer_index is not None:
            layer = self._layer_manager.layer_at(layer_index)
        else:
            layer = self.active_layer()

        # Convert layer to pixmap and save
        image = layer.to_pixmap()
        image.save(file_path)
