"""
Image viewer widget with layer management and zoom capabilities.

This module provides a QGraphicsView-based widget for displaying and manipulating images
with multiple layers. It supports features like:
- Layer management (add, select, delete, clear)
- Image zooming with mouse wheel
- Panning with middle mouse button or Alt + Left button
- Image loading and saving
- Transparent background
"""

from __future__ import annotations
from typing import Optional
from PySide6 import QtCore as Qtc, QtGui as Qtg, QtWidgets as Qtw
from PySide6.QtCore import Qt

from ..components.layer import LayerList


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
        self._layerlist = LayerList()
        
        # Initialize panning state
        self._is_panning: bool = False
        self._last_mouse_pos: Optional[Qtc.QPoint] = None
        
        # Configure scroll bars and viewport
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setViewportUpdateMode(Qtw.QGraphicsView.FullViewportUpdate)
        self.setRenderHint(Qtg.QPainter.Antialiasing)
        self.setRenderHint(Qtg.QPainter.SmoothPixmapTransform)

        # Use custom transformation anchor point
        self.setTransformationAnchor(Qtw.QGraphicsView.NoAnchor)
        self.setResizeAnchor(Qtw.QGraphicsView.AnchorViewCenter)
        self.setDragMode(Qtw.QGraphicsView.NoDrag)

    @property
    def layerlist(self) -> LayerList:
        """
        Get the layer list.
        """
        return self._layerlist

    def update_scene_rect(self) -> None:
        """
        Update the scene rectangle to fit the active layer's content.
        """
        layer = self.layerlist.active_layer
        if layer is not None:
            current_rect = layer.scene_bounding_rect()
            self.scene().setSceneRect(current_rect)

    def load_image(self, file_path: str, layer_index: Optional[int]=None) -> None:
        """
        Load an image from file into a layer and center it in the view.
        
        Parameters
        ----------
        file_path : str
            Path to the image file to load
        layer_index : int, optional
            Index of the layer to load the image into. If None, uses active layer.
        """
        if layer_index is not None:
            if 0 <= layer_index < len(self._layerlist):
                # Load image into existing layer
                layer = self._layerlist[layer_index]
            else:
                # Value error if layer index is out of range
                raise ValueError("Layer index out of range")
        else:
            # Load image into active layer
            layer = self._layerlist.active_layer
            if layer is None:
                # Create a new layer if none exists
                layer = self._layerlist.create_layer(self.scene())

        # Create pixmap item
        pixmap = Qtw.QGraphicsPixmapItem(Qtg.QPixmap(file_path))
        
        # Calculate center position
        layer_center = layer.center()
        pixmap_width = pixmap.pixmap().width()
        pixmap_height = pixmap.pixmap().height()
        
        # Set position to center the pixmap on the layer
        pixmap.setPos(
            layer_center.x() - pixmap_width / 2,
            layer_center.y() - pixmap_height / 2
        )
        
        # Add to layer
        layer.draw_canvas(pixmap)

        # Fit the view to the layer
        self.fitInView(layer.scene_bounding_rect(), Qt.AspectRatioMode.KeepAspectRatio)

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
            if 0 <= layer_index < len(self._layerlist):
                layer = self._layerlist[layer_index]
            else:
                # Value error if layer index is out of range
                raise ValueError("Layer index out of range")
        else:
            layer = self._layerlist.active_layer

        # Convert layer to pixmap and save
        image = layer.to_pixmap()
        image.save(file_path)

    def mousePressEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse press events for panning.
        Middle button or Alt + Left button initiates panning.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse event containing button and position information
        """
        if event.button() == Qt.MiddleButton or \
           (event.button() == Qt.LeftButton and event.modifiers() == Qt.AltModifier):
            self._is_panning = True
            self._last_mouse_pos = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse release events for panning.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse event containing button information
        """
        if event.button() == Qt.MiddleButton or \
           (event.button() == Qt.LeftButton and event.modifiers() == Qt.AltModifier):
            self._is_panning = False
            self._last_mouse_pos = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event: Qtg.QMouseEvent) -> None:
        """
        Handle mouse move events for panning.
        Updates the view position when panning is active.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse event containing position information
        """
        if self._is_panning and self._last_mouse_pos is not None:
            # Calculate the difference in position
            delta = event.pos() - self._last_mouse_pos
            self._last_mouse_pos = event.pos()

            # Update the scrollbars
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y())

            event.accept()
        else:
            super().mouseMoveEvent(event)

    def wheelEvent(self, event: Qtg.QWheelEvent) -> None:
        """
        Handle mouse wheel events for zooming in/out around the cursor position.
        Maintains the scene coordinates under the cursor while zooming.
        
        Parameters
        ----------
        event : QWheelEvent
            The wheel event containing delta information
        """
        # Get cursor position in both view and scene coordinates
        view_pos = event.position()
        scene_pos = self.mapToScene(view_pos.toPoint())
        
        # Check if cursor is within view bounds
        view_rect = self.rect()
        if not view_rect.contains(view_pos.toPoint()):
            event.ignore()
            return

        # Calculate zoom factor
        zoom_in = event.angleDelta().y() > 0
        factor = self._scale_factor if zoom_in else 1.0 / self._scale_factor
        
        # Apply zoom
        self.scale(factor, factor)
        
        # Get new cursor position after zoom
        new_pos = self.mapToScene(view_pos.toPoint())
        
        # Calculate and apply the adjustment to maintain cursor position
        cursor_delta = new_pos - scene_pos
        self.translate(cursor_delta.x(), cursor_delta.y())
        
        # Update scene rectangle to fit content
        self.update_scene_rect()
        
        event.accept()

    def resizeEvent(self, event: Qtg.QResizeEvent) -> None:
        """
        Handle resize events to update the scene rectangle.

        Parameters
        ----------
        event : QResizeEvent
            The resize event containing the new size
        """
        super().resizeEvent(event)
        self.update_scene_rect()
