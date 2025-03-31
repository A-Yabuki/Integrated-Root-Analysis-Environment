"""
Image viewer widget with layer management and zoom capabilities.

This module provides a QGraphicsView-based widget for displaying an image.
It supports features like:
- Image zooming with mouse wheel
- Panning with middle mouse button or Alt + Left button
- Image loading and saving
"""

from typing import Optional, overload
from pathlib import Path
from PySide6.QtWidgets import QWidget, QGraphicsView, QGraphicsScene, QGraphicsPixmapItem
from PySide6.QtGui import QMouseEvent, QWheelEvent, QResizeEvent, QPainter, QPixmap
from PySide6.QtCore import QPoint, QRectF, Qt

class ImageViewer(QGraphicsView):
    """
    A graphics view widget for displaying images.
    
    This class extends QGraphicsView to provide image viewing capabilities with:
    - Image showing
    - Mouse wheel zooming
    
    Parameters
    ----------
    scene : QGraphicsScene, optional
        The scene to display. If None, a new transparent scene is created.
    parent : QWidget, optional
        The parent widget.
    """
    def __init__(self, /, scene: Optional[QGraphicsScene]=None, parent: Optional[QWidget]=None):
        super().__init__(scene, parent)

        # Create a new scene if none provided
        if scene is None:
            scene = QGraphicsScene(self)
            scene.setBackgroundBrush(Qt.GlobalColor.transparent)
            scene.setSceneRect(QRectF(self.rect()))
            self.setScene(scene)

        # Initialize zoom factor and layer manager
        self._scaleFactor: float = 1.15  # Zoom factor for mouse wheel
        self._zoomThreshAngle: int = 0
        self._imageItem: QGraphicsPixmapItem = None
        
        # Initialize panning state
        self._isPanning: bool = False
        self._lastMousePos: Optional[QPoint] = None
        
        # Configure scroll bars and viewport
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setViewportUpdateMode(QGraphicsView.ViewportUpdateMode.FullViewportUpdate)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setRenderHint(QPainter.RenderHint.SmoothPixmapTransform)

        # Use custom transformation anchor point
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.NoAnchor)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)

    @overload
    def setImage(self, image: str | Path) -> None:
        """
        Sets the image item to be displayed in the scene.

        Parameters
        ----------
        image : str | Path
            The image filepath to be shown.
        """
        pass

    @overload
    def setImage(self, image: QGraphicsPixmapItem) -> None:
        """
        Sets the image item to be displayed in the scene.

        Parameters
        ----------
        image : QGraphicsPixmapItem
            The graphics item to be added to the scene.
        """
        pass

    def setImage(self, image: str | Path | QGraphicsPixmapItem) -> None:
        """
        Sets the image item to be displayed in the scene.

        Parameters
        ----------
        image : str | Path | QGraphicsPixmapItem
            The graphics item to be added to the scene.
        """
        if not isinstance(image, QGraphicsPixmapItem):
            # Create pixmap item
            image = QGraphicsPixmapItem(QPixmap(image))

            # Calculate center position
            center = self.scene().sceneRect().center()
            imageWidth = image.pixmap().width()
            imageHeight = image.pixmap().height()

            # Set position to center the pixmap on the layer
            image.setPos(
                center.x() - imageWidth / 2,
                center.y() - imageHeight / 2
            )

        if self._imageItem is not None:
            self.scene().removeItem(self._imageItem)

        self._imageItem = image
        self.scene().addItem(image)

        # Fit the view to the layer
        self.fitInView(image.sceneBoundingRect(), Qt.AspectRatioMode.KeepAspectRatio)
        self.updateSceneRect()

    def updateSceneRect(self) -> None:
        """
        Update the scene rectangle to fit the active layer's content.

        Ensures the scene perfectly fits the image data,
        crucial for accurate rendering of image boundaries.
        """
        if self._imageItem is None:
            return

        currentRect = self._imageItem.sceneBoundingRect()
        self.scene().setSceneRect(currentRect)

    def mousePressEvent(self, event: QMouseEvent) -> None:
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
            self._isPanning = True
            self._lastMousePos = event.pos()
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
            event.accept()
        else:
            super().mousePressEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """
        Handle mouse release events for panning.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse event containing button information
        """
        if event.button() == Qt.MiddleButton or \
           (event.button() == Qt.LeftButton and event.modifiers() == Qt.AltModifier):
            self._isPanning = False
            self._lastMousePos = None
            self.setCursor(Qt.CursorShape.ArrowCursor)
            event.accept()
        else:
            super().mouseReleaseEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """
        Handle mouse move events for panning.
        Updates the view position when panning is active.
        
        Parameters
        ----------
        event : QMouseEvent
            The mouse event containing position information
        """
        if self._isPanning and self._lastMousePos is not None:
            # Calculate the difference in position
            delta = event.pos() - self._lastMousePos
            self._lastMousePos = event.pos()

            # Update the scrollbars
            self.horizontalScrollBar().setValue(
                self.horizontalScrollBar().value() - delta.x())
            self.verticalScrollBar().setValue(
                self.verticalScrollBar().value() - delta.y())

            event.accept()
        else:
            super().mouseMoveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """
        Handle mouse wheel events for zooming in/out around the cursor position.
        Maintains the scene coordinates under the cursor while zooming.
        
        Parameters
        ----------
        event : QWheelEvent
            The wheel event containing delta information
        """
        # Get cursor position in both view and scene coordinates
        viewPos = event.position()
        scenePos = self.mapToScene(viewPos.toPoint())
        
        # Check if cursor is within view bounds
        viewRect = self.rect()
        if not viewRect.contains(viewPos.toPoint()):
            event.ignore()
            return

        # Calculate zoom factor
        angle = event.angleDelta().y()
        if angle > self._zoomThreshAngle:
            # zoom in
            factor = self._scaleFactor
        elif angle < -self._zoomThreshAngle:
            # zoom out
            factor = 1.0 / self._scaleFactor
        else:
            # ignore
            return
        
        # Apply zoom
        self.scale(factor, factor)
        
        # Get new cursor position after zoom
        new_pos = self.mapToScene(viewPos.toPoint())
        
        # Calculate and apply the adjustment to maintain cursor position
        cursor_delta = new_pos - scenePos
        self.translate(cursor_delta.x(), cursor_delta.y())
        
        # Update scene rectangle to fit content
        self.updateSceneRect()
        event.accept()

    def resizeEvent(self, event: QResizeEvent) -> None:
        """
        Handle resize events to update the scene rectangle.

        Parameters
        ----------
        event : QResizeEvent
            The resize event containing the new size
        """
        super().resizeEvent(event)
        self.updateSceneRect()
        event.accept()
