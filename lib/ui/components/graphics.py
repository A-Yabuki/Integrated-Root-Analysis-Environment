"""
Graphics components for image processing.

This module provides custom graphics components for image processing.
"""
from PySide6.QtGui import QPainter, QPixmap, QImage
from PySide6.QtWidgets import (
        QGraphicsItem, QGraphicsItemGroup,
        QGraphicsPathItem, QGraphicsPixmapItem,
        QGraphicsScene
    )
from PySide6.QtCore import Qt, QRectF, QPoint, QPointF

def renderScene(scene: QGraphicsScene, imageFormat: int) -> QImage:
    """
    Render the entire scene to a QImage.
    
    Parameters
    ----------
    imageFormat : int
        The format to use for the output image
        
    Returns
    -------
    QImage
        The rendered scene as an image
    """
    # Create output image
    image = QImage(scene.sceneRect().size(), imageFormat)
    painter = QPainter(image)

    # Render scene to image
    scene.render(painter, scene.sceneRect(), QRectF(image.rect()), Qt.KeepAspectRatio)
    painter.end()

    return image


class CustomGraphicsItemGroup(QGraphicsItemGroup):
    """
    A custom graphics item group for managing layers.
    
    This class extends QGraphicsItemGroup to provide additional functionality for managing layers.

    Parameters
    ----------
    parent : QGraphicsItem, optional
        The parent item.
    """
    def __init__(self, /, parent: QGraphicsItem | None=None) -> None:
        super().__init__(parent=parent)
    
    def sceneCenter(self) -> QPointF:
        """
        Get the center of the layer.

        Returns
        -------
        QPointF
            The center of the layer
        """
        return self.sceneBoundingRect().center()
    
    def center(self) -> QPointF:
        """
        Get the center of the layer.

        Returns
        -------
        QPointF
            The center of the layer
        """
        return self.boundingRect().center()

    def sceneBoundingRect(self) -> QRectF:
        """
        Get the bounding rectangle of the layer.
        
        Returns
        -------
        QRectF
            The bounding rectangle of the layer
        """
        # Initialize the bounding rectangle of the layer
        topLeftX = float('inf')
        topLeftY = float('inf')
        bottomRightX = float('-inf')
        bottomRightY = float('-inf')

        for item in self.childItems():
            # Get the bounding rectangle of the item
            rect = item.sceneBoundingRect()
            lx = rect.topLeft().x()
            ty = rect.topLeft().y()
            rx = rect.bottomRight().x()
            by = rect.bottomRight().y()

            # Update the bounding rectangle of the layer
            if topLeftX > lx:
                topLeftX = lx
            if topLeftY > ty:
                topLeftY = ty
            if bottomRightX < rx:
                bottomRightX = rx
            if bottomRightY < by:
                bottomRightY = by

        return QRectF(QPointF(topLeftX, topLeftY), QPointF(bottomRightX, bottomRightY))

    def boundingRect(self) -> QRectF:
        """
        Get the bounding rectangle of the layer.
        
        Returns
        -------
        QRectF
            The bounding rectangle of the layer
        """
        # Initialize the bounding rectangle of the layer
        topLeftX = float('inf')
        topLeftY = float('inf')
        bottomRightX = float('-inf')
        bottomRightY = float('-inf')

        for item in self.childItems():
            # Get the bounding rectangle of the item
            rect = item.boundingRect()
            lx = rect.topLeft().x()
            ty = rect.topLeft().y()
            rx = rect.bottomRight().x()
            by = rect.bottomRight().y()

            # Update the bounding rectangle of the layer
            if topLeftX > lx:
                topLeftX = lx
            if topLeftY > ty:
                topLeftY = ty
            if bottomRightX < rx:
                bottomRightX = rx
            if bottomRightY < by:
                bottomRightY = by

        return QRectF(QPointF(topLeftX, topLeftY), QPointF(bottomRightX, bottomRightY))

    def addToGroupTop(self, item: QGraphicsItem):
        """
        Add an item to the layer at the top.
        
        Parameters
        ----------
        item : QGraphicsItem
            The item to add to the layer
        """
        zmax = self._zmax()
        item.setZValue(zmax + 1)
        self.addToGroup(item)

    def removeFromGroupAndScene(self, item: QGraphicsItem):
        """
        Remove an item from the layer and the scene.
        
        Parameters
        ----------
        item : QGraphicsItem
            The item to remove from the layer
        """
        self.removeFromGroup(item)
        scene = self.scene()
        if scene is not None:
            scene.removeItem(item)

    def dropAllFromGroupAndScene(self):
        """
        Drop all items from the layer and the scene.
        """
        for item in self.childItems():
            self.removeFromGroupAndScene(item)
    
    def contains(self, point: QPoint | QPointF) -> bool:
        """
        Check if the layer contains a point.
        
        Parameters
        ----------
        point : QPoint or QPointF
            The point to check
        
        Returns
        -------
        bool
            True if the layer contains the point, False otherwise
        """
        return any(item.contains(point) for item in self.childItems())

    def toPixmap(self) -> QPixmap:
        """
        Convert the layer to a QPixmap.
        
        Returns
        -------
        QPixmap
            The layer's content as a pixmap
        """
        # Create a copy of the canvas
        size = self.boundingRect().size()
        canvas = QPixmap(size.width(), size.height())
        painter = QPainter(canvas)
        painter.setRenderHint(QPainter.Antialiasing)

        # Draw all items on the canvas
        for item in self.childItems():
            if isinstance(item, QGraphicsPathItem):
                # Draw path items
                painter.setPen(item.pen())
                painter.drawPath(item.path())
            elif isinstance(item, QGraphicsPixmapItem):
                # Draw pixmap items
                painter.drawPixmap(item.pixmap())

        painter.end()
        return canvas
    
    def toImage(self) -> QImage:
        """
        Convert the layer to a QImage.
        
        Returns
        -------
        QImage
            The layer's content as an image
        """
        pixmap = self.toPixmap()
        return pixmap.toImage()

    def toTop(self, index: int) -> None:
        """
        Move an item to the top of the layer.
        
        Parameters
        ----------
        index : int
            The index of the item to move
        """
        item = self.childItems()[index]
        zmax = self._zmax()
        self._zmove(-1)
        item.setZValue(zmax)

    def toBottom(self, index: int) -> None:
        """
        Move an item to the bottom of the layer.
        
        Parameters
        ----------
        index : int
            The index of the item to move
        """
        item = self.childItems()[index]
        zmin = self._zmin()
        self._zmove(1)
        item.setZValue(zmin)

    def swap(self, index1: int, index2: int) -> None:
        """
        Swap the positions of two items in the layer.
        
        Parameters
        ----------
        index1 : int
            The index of the first item to swap
        index2 : int
            The index of the second item to swap
        """
        item1 = self.childItems()[index1]
        item2 = self.childItems()[index2]
        
        z1 = item1.zValue()
        z2 = item2.zValue()
        item1.setZValue(z2)
        item2.setZValue(z1)

    def _zmove(self, shift_z: float) -> None:
        """
        Shift the z-value of all items in the layer.
        
        Parameters
        ----------
        shift_z : float
            The amount to shift the z-value of all items
        """
        for item in self.childItems():
            z = item.zValue()
            item.setZValue(z + shift_z)

    def _zmin(self) -> float:
        """
        Get the minimum z-value of all items in the layer.
        
        Returns
        -------
        float
            The minimum z-value of all items in the layer
        """
        childItems = self.childItems()
        if len(childItems) == 0:
            return 0
        else:
            return min([item.zValue() for item in self.childItems()])

    def _zmax(self) -> float:
        """
        Get the maximum z-value of all items in the layer.
        
        Returns
        -------
        float
            The maximum z-value of all items in the layer
        """
        childItems = self.childItems()
        if len(childItems) == 0:
            return 0
        else:
            return max([item.zValue() for item in self.childItems()])
