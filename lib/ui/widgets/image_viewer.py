from __future__ import annotations
from typing import Optional
from PySide6 import QtCore as Qtc, QtGui as Qtg, QtWidgets as Qtw
from PySide6.QtCore import Qt

from ..components.layer import Layer, LayerManager

class ImageViewer(Qtw.QGraphicsView):
    def __init__(self, scene: Optional[Qtw.QGraphicsScene]=None, parent: Optional[Qtw.QWidget]=None):
        super().__init__(scene, parent)

        if scene is None:
            scene = Qtw.QGraphicsScene(self)
            scene.setBackgroundBrush(Qt.GlobalColor.transparent)
            scene.setSceneRect(Qtc.QRectF(self.rect()))
            self.setScene(scene)

        self._scale_factor: float = 1.15
        self._layer_manager = LayerManager()
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)
        self.setVerticalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAsNeeded)

        # Sets the position the mouse cursor is currently pointing at
        # as the reference point when zooming in/out or rotating.
        self.setTransformationAnchor(Qtw.QGraphicsView.AnchorUnderMouse)

    def wheelEvent(self, event: Qtg.QWheelEvent) -> None:
        if event.angleDelta().y() > 0:
            # expand
            self.scale(self._scale_factor, self._scale_factor)

        else:
            # shrink
            self.scale(1 / self._scale_factor, 1 / self._scale_factor)

        # update scene rect
        self.update_scene_rect()

    def update_scene_rect(self):
        # fit scene rect to its canvas.
        layer = self.active_layer()
        current_rect = layer.scene_bounding_rect()
        self.scene().setSceneRect(current_rect)

    def add_layer(self, canvas: Qtg.QPixmap) -> None:
        self._layer_manager.add_layer(self.scene(), canvas)

    def select_layer(self, index: int) -> None:
        self._layer_manager.select_layer(index)

    def clear_active_layer(self) -> None:
        layer = self.active_layer()
        layer.clear()

    def delete_active_layer(self) -> None:
        self._layer_manager.delete_layer()

    def drop_layers(self) -> None:
        self._layer_manager.drop_layers()

    def active_layer(self) -> Layer:
        return self._layer_manager.active_layer()

    def load_image(self, file_path: str, layer_index: Optional[int]=None) -> None:
        if layer_index is not None:
            layer = self._layer_manager.layer_at(layer_index)
        else:
            layer = self.active_layer()

        pixmap = Qtw.QGraphicsPixmapItem(Qtg.QPixmap(file_path))
        layer.add_item(pixmap)

    def save_image(self, file_path: str, layer_index: Optional[int]=None) -> None:
        if layer_index is not None:
            layer = self._layer_manager.layer_at(layer_index)
        else:
            layer = self.active_layer()

        image = layer.to_pixmap()
        image.save(file_path)