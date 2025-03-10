from __future__ import annotations
import abc
from enum import IntEnum
from PySide6 import QtCore as Qtc, QtGui as Qtg, QtWidgets as Qtw
from .layer import Layer

class AbstractPainter(abc.ABC):
    def __init__(self, pen: Qtg.QPen):
        """
        Parameters
        ----------
        pen: QPen
            pen
        """
        self._pen: Qtg.QPen = pen
        self._drawing: bool = False
        self._layer: Layer = None

    @abc.abstractmethod
    def draw_start(self, layer: Layer, pos: Qtc.QPointF) -> None:
        """
        Parameters
        ----------
        layer: Layer
            layer to draw

        pos: QPointF
            current position
        """
        pass

    @abc.abstractmethod
    def draw(self, pos: Qtc.QPointF) -> None:
        """
        Parameters
        ----------
        pos: QPointF
            current position
        """
        pass

    @abc.abstractmethod
    def draw_end(self, pos: Qtc.QPointF) -> None:
        """
        Parameters
        ----------
        pos: QPointF
            current position
        """
        pass

    @property
    def pen(self) -> Qtg.QPen:
        return self._pen

    @pen.setter
    def pen(self, pen: Qtg.QPen) -> None:
        self._pen = pen


class RectPainter(AbstractPainter):
    class PaintMode(IntEnum):
        Select = 0
        Paint = 1

    def __init__(self, pen: Qtg.QPen, mode: PaintMode):
        """
        Parameters
        ----------
        pen: QPen
            pen
        mode: PaintMode
            paint mode
        """
        super().__init__(pen)
        self._current_path: Qtw.QGraphicsPathItem = None
        self._start_pos: Qtc.QPointF = None
        self._mode: RectPainter.PaintMode = mode

    def draw_start(self, layer: Layer, pos: Qtc.QPointF) -> None:
        if layer.contains(pos):
            self._drawing = True
            self._layer = layer
            self._start_pos = pos

            self._current_path = Qtw.QGraphicsRectItem()
            self._current_path.setPen(self._pen)

            if self._mode == RectPainter.PaintMode.Paint:
                # if mode is Paint, fill drawing rect with the color of pen
                self._current_path.setBrush(self._pen.color())

            layer.draw(self._current_path)

    def draw(self, pos: Qtc.QPointF) -> None:
        if self._drawing:
            rect = Qtc.QRectF(self._start_pos, pos).normalized()
            self._current_path.setRect(rect)

    def draw_end(self, pos: Qtc.QPointF) -> None:
        if self._drawing:
            self._drawing = False
            self._start_pos = None
            self._current_path.setBrush(self._pen.color())


class PathPainter(AbstractPainter):
    def __init__(self, pen: Qtg.QPen):
        super().__init__(pen)
        self._current_path: Qtw.QGraphicsPathItem = None
        self._pen: Qtg.QPen = pen

    def draw_start(self, layer: Layer, pos: Qtc.QPointF) -> None:
        if layer.contains(pos):
            self._drawing = True
            self._layer = layer
            self._current_path = Qtw.QGraphicsPathItem()
            self._current_path.setPen(self._pen)
            path = Qtg.QPainterPath()
            path.moveTo(pos)
            self._current_path.setPath(path)
            layer.draw(self._current_path)

    def draw(self, pos: Qtc.QPointF) -> None:
        if self._drawing and self._current_path is not None:
            if not self._layer.contains(pos):
                self.draw_end()
                return

            path = self._current_path.path()
            path.lineTo(pos)
            self._current_path.setPath(path)

    def draw_end(self, pos: Qtc.QPointF):
        if self._drawing:
            self._drawing = False
            self._current_path = None
            self._layer = None


class Drag:
    def __init__(self, parent: Qtw.QWidget):
        self._parent = parent
        self._parent.setDragMode(Qtw.QGraphicsView.NoDrag)  # ドラッグモードをカスタム実装にする
        self._is_dragging = False  # ドラッグ中かどうかのフラグ
        self._last_mouse_position = None  # 前回のマウス位置を保存

    def press(self, pos):
        self._is_dragging = True
        self._last_mouse_position = pos

    def drag(self, pos):
        if self._is_dragging:  # ドラッグ中の場合
            delta = pos - self._last_mouse_position  # マウスの移動量を計算
            self._last_mouse_position = pos

            # ビューのスクロールを更新
            self._parent.horizontalScrollBar().setValue(self._parent.horizontalScrollBar().value() - delta.x())
            self._parent.verticalScrollBar().setValue(self._parent.verticalScrollBar().value() - delta.y())

    def release(self):
        self._is_dragging = False
