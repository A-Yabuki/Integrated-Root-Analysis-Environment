from typing import Optional
from PySide6 import QtGui as Qtg, QtWidgets as Qtw
from PySide6.QtCore import Qt
from .image_viewer import ImageViewer
from ..components.painter import RectPainter


class PaintWidget(ImageViewer):
    def __init__(self, scene: Optional[Qtw.QGraphicsScene]=None, parent: Optional[Qtw.QWidget]=None) -> None:
        super().__init__(scene, parent)
        self._drawing: bool = False
        self._current_path: Qtw.QGraphicsPathItem = None
        pen = Qtg.QPen(Qt.GlobalColor.black, 3)
        self._painter = RectPainter(pen, RectPainter.PaintMode.Paint)#Painter(pen)

    def mousePressEvent(self, event: Qtg.QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self._layer_manager.count_layers() > 0:
            self._painter.draw_start(self.active_layer(), self.mapToScene(event.pos()))

    def mouseMoveEvent(self, event: Qtg.QMouseEvent) -> None:
        if self._layer_manager.count_layers() > 0:
            self._painter.draw(self.mapToScene(event.pos()))

    def mouseReleaseEvent(self, event: Qtg.QMouseEvent) -> None:
        if event.button() == Qt.LeftButton and self._layer_manager.count_layers() > 0:
            self._painter.draw_end(self.mapToScene(event.pos()))

    def undo(self) -> None:
        layer = self.active_layer()
        layer.undo()

    def redo(self) -> None:
        layer = self.active_layer()
        layer.redo()

    @property
    def pen(self) -> Qtg.QPen:
        return self._painter.pen

    @pen.setter
    def pen(self, pen: Qtg.QPen) -> None:
        self._painter.pen = pen