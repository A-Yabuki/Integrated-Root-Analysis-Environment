"""
This module contains the LabelingWidget class, which is a widget that allows the user to draw on top of an image.

The LabelingWidget class adds the ability to draw on top of the image using a pen tool.
"""

from __future__ import annotations

from enum import IntEnum
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor, QMouseEvent, QPainterPath, QPen
from PySide6.QtWidgets import QGraphicsPathItem, QGraphicsPixmapItem, QGraphicsScene, QWidget

from rootstats.ui.components.graphics import CustomGraphicsItemGroup
from rootstats.ui.components.shortcut import ShortcutManager
from rootstats.ui.widgets.image_viewer import ImageViewer


class LabelingWidget(ImageViewer):
    """
    A graphics view widget for labeling images.

    Parameters
    ----------
    scene : QGraphicsScene | None, optional
        The scene to display. If None, a new transparent scene is created.
    parent : QWidget | None, optional
        The parent widget.
    """

    class Mode(IntEnum):
        SELECT = 0
        LABELING = 1

    def __init__(self, /, scene: QGraphicsScene | None = None, parent: QWidget | None = None):
        super().__init__(scene, parent)

        self._mode = LabelingWidget.Mode.SELECT
        self._drawItemGroup: CustomGraphicsItemGroup = CustomGraphicsItemGroup()
        self._drawItemGroup.setZValue(1)
        self.scene().addItem(self._drawItemGroup)
        self._isDrawing: bool = False
        self._currentPath: QGraphicsPathItem = None
        self._color = Qt.white
        self._width = 3
        self._pen = QPen(
            self._color,
            self._width,
            Qt.PenStyle.SolidLine,
            Qt.PenCapStyle.RoundCap,
            Qt.PenJoinStyle.RoundJoin,
        )
        self._redoStack = CustomGraphicsItemGroup()

        self._shortcutManager = ShortcutManager(self)
        self._shortcutManager.register("Ctrl+Z", self.undo)
        self._shortcutManager.register("Ctrl+Y", self.redo)

        self.dragging = False

    def setMode(self, mode: LabelingWidget.Mode) -> None:
        """
        Set the mode of the labeling widget.

        Parameters
        ----------
        mode : LabelingWidget.Mode
            The mode to set.
        """
        self._mode = mode

    def setPenColor(self, color: QColor) -> None:
        """
        Set the color of the pen tool.

        Parameters
        ----------
        color : QColor
            The color to set.
        """
        self._pen.setColor(color)

    def setPenWidth(self, width: int) -> None:
        """
        Set the width of the pen tool.

        Parameters
        ----------
        width : int
            The width to set.
        """
        self._pen.setWidth(width)

    def setImage(self, image: str | Path | QGraphicsPixmapItem) -> None:
        """
        Sets the image item to be displayed in the scene.

        Parameters
        ----------
        image : str | Path | QGraphicsPixmapItem
            The graphics item to be added to the scene.
        """
        super().setImage(image)
        self._imageItem.setZValue(0)

    def clearLabel(self) -> None:
        """
        Clear the content of the layer.
        """
        self._drawItemGroup.dropAllFromGroupAndScene()
        self._redoStack.dropAllFromGroupAndScene()

    def saveLabel(self, filePath: str) -> None:
        """
        Save the content of a layer to an image file.

        Parameters
        ----------
        filePath : str
            Path where to save the image
        """

        # Convert layer to pixmap and save
        image = self._drawItemGroup.toPixmap()
        image.save(filePath)

    def canUndo(self) -> bool:
        """
        Check if there are operations to undo.

        Returns
        -------
        bool
            True if there are operations to undo
        """
        return len(self._drawItemGroup.childItems()) > 0

    def canRedo(self) -> bool:
        """
        Check if there are operations to redo.

        Returns
        -------
        bool
            True if there are operations to redo
        """
        return len(self._redoStack.childItems()) > 0

    def undo(self) -> None:
        """
        Undo the last drawing operation.
        Moves the last item from undo stack to redo stack.
        """
        if self.canUndo():
            items = self._drawItemGroup.childItems()[-1]
            self._drawItemGroup.removeFromGroupAndScene(items)
            self._redoStack.addToGroup(items)

    def redo(self) -> None:
        """
        Redo the last undone operation.
        Moves items from redo stack back to undo stack.
        """
        if self.canRedo():
            items = self._redoStack.childItems()[0]
            self._redoStack.removeFromGroupAndScene(items)
            self._drawItemGroup.addToGroup(items)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """
        Handle mouse press events.

        Parameters
        ----------
        event : QMouseEvent
            The mouse event.
        """
        if self._mode == LabelingWidget.Mode.SELECT:
            super().mousePressEvent(event)
            return

        if self._mode == LabelingWidget.Mode.LABELING:
            if event.button() == Qt.LeftButton:
                self._isDrawing = True
                self._currentPath = QGraphicsPathItem()
                self._currentPath.setPen(self._pen)

                scenePos = self.mapToScene(event.pos())
                path = QPainterPath()
                path.moveTo(scenePos)
                self._currentPath.setPath(path)
                self._drawItemGroup.addToGroupTop(self._currentPath)
                self._redoStack.dropAllFromGroupAndScene()
                event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """
        Handle mouse move events.

        Parameters
        ----------
        event : QMouseEvent
            The mouse event.
        """
        if self._mode == LabelingWidget.Mode.SELECT:
            super().mouseMoveEvent(event)
            return

        if self._mode == LabelingWidget.Mode.LABELING:
            if self._isDrawing:
                scenePos = self.mapToScene(event.pos())
                itemPos = self._imageItem.mapFromScene(scenePos)
                if self._imageItem.contains(itemPos):
                    path = self._currentPath.path()
                    path.lineTo(scenePos)
                    self._currentPath.setPath(path)
                else:
                    self._isDrawing = False
                    self._currentPath = None
                event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """
        Handle mouse release events.

        Parameters
        ----------
        event : QMouseEvent
            The mouse event.
        """
        if self._mode == LabelingWidget.Mode.SELECT:
            super().mouseReleaseEvent(event)
            return

        if self._mode == LabelingWidget.Mode.LABELING:
            if self._isDrawing:
                scenePos = self.mapToScene(event.pos())
                itemPos = self._imageItem.mapFromScene(scenePos)
                if self._imageItem.contains(itemPos):
                    path = self._currentPath.path()
                    path.lineTo(scenePos)
                    self._currentPath.setPath(path)

                self._isDrawing = False
                self._currentPath = None
                event.accept()
