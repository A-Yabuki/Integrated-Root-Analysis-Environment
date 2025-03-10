from __future__ import annotations
from typing import Optional
from PySide6 import QtCore as Qtc, QtGui as Qtg, QtWidgets as Qtw
from PySide6.QtCore import Qt


class Layer:
    def __init__(self, scene: Qtw.QGraphicScene, canvas: Optional[Qtw.QGraphicsPixmapItem]) -> None:
        self._scene: Qtw.QGraphicScene = scene

        if canvas is None:
            pixmap = Qtg.QPixmap(int(scene.width()), int(scene.height()))
            pixmap.fill(Qt.GlobalColor.transparent)
            canvas = Qtw.QGraphicsPixmapItem(pixmap)

        # put the canvas on the backmost side
        canvas.setZValue(0)
        self._scene.addItem(canvas)
        self._canvas: Qtw.QGraphicsPixmapItem = canvas
        self._undo_stack: list[Qtw.QGraphicsItem] = list()
        self._redo_stack: list[list[Qtw.QGraphicsItem]] = list()

    def draw(self, item: Qtw.QGraphicsItem) -> None:
        """
        Add given item to the scene.
        """
        self._scene.addItem(item)
        self._undo_stack.append(item)
        self._redo_stack.clear()

    def undo(self) -> None:
        """
        Undo the previous operation.
        """
        if self.can_undo():
            item = self._undo_stack.pop()
            self._scene.removeItem(item)
            self._redo_stack.append([item])

    def redo(self) -> None:
        """
        Redo the previous undo operation
        """
        if self.can_redo():
            items = self._redo_stack.pop()
            for item in items:
                self._scene.addItem(item)
                self._undo_stack.append(item)

    def clear(self) -> None:
        """
        Clear all objects on the scene
        """
        num_of_undo_items = len(self._undo_stack)
        redo_item = []
        for _ in range(num_of_undo_items):
            item = self._undo_stack.pop()
            self._scene.removeItem(item)
            redo_item.append(item)

        self._redo_stack.append(redo_item)

    def can_undo(self) -> bool:
        return len(self._undo_stack) > 0

    def can_redo(self) -> bool:
        return len(self._redo_stack) > 0

    def scene_pos(self) -> Qtc.QPointF:
        """
        Returns the upper left corner coordinates of the canvas on the scene
        """
        return self._canvas.scenePos()

    def scene_bounding_rect(self) -> Qtc.QRectF:
        """
        Returns bounding rectangle in scene coordinate system.
        """
        return self._canvas.sceneBoundingRect()

    def contains(self, pos: Qtc.QPointF) -> bool:
        rect = self.scene_bounding_rect()
        return rect.contains(pos)

    def to_pixmap(self) -> Qtg.QPixmap:
        canvas = self._canvas.pixmap().copy()
        painter = Qtg.QPainter(canvas)
        painter.setRenderHint(Qtg.QPainter.Antialiasing)

        for item in self._undo_stack:
            if isinstance(item, Qtw.QGraphicsPathItem):
                # draw path
                painter.setPen(item.pen())
                painter.drawPath(item.path())

            elif isinstance(item, Qtw.QGraphicsPixmapItem):
                # draw pixmap
                painter.drawPixmap(item.pixmap())

        painter.end()
        return canvas

    def to_image(self) -> Qtg.QImage:
        pixmap = self.to_pixmap()
        return pixmap.toImage()

    def render_scene(self, image_format: int) -> Qtg.QImage:
        # Create QImage object
        image = Qtg.QImage(int(self._scene.width()), int(self._scene.height()), image_format)
        painter = Qtg.QPainter(image)

        # draw contents of QGraphicsScene on QImage
        self._scene.render(painter, self._scene.sceneRect(), Qtc.QRectF(image.rect()), Qt.KeepAspectRatio)
        painter.end()

        return image


class LayerManager:
    def __init__(self) -> None:
        self._layers: list[Layer] = []
        self._active_layer_index: int = -1

    def add_layer(self, scene: Qtw.QGraphicsScene, canvas: Qtg.QPixmap):
        background = Qtw.QGraphicsPixmapItem(canvas)
        layer = Layer(scene, background)
        self._layers.append(layer)
        self._active_layer_index = self.count_layers() - 1

    def active_layer(self) -> Layer:
        return self._layers[self._active_layer_index]

    def delete_layer(self):
        del self._layers[self._active_layer_index]
        self._active_layer_index = max(0, self._active_layer_index - 1)

    def select_layer(self, index: int) -> Layer:
        layer = self._layers[index]
        self._active_layer_index = index
        return layer

    def drop_layers(self):
        self._layers.clear()
        self._active_layer_index = -1

    def count_layers(self) -> int:
        return len(self._layers)

    def layer_at(self, index: int) -> Layer:
        return self._layers[index]