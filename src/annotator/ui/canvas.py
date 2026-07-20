from __future__ import annotations

from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
from PySide6.QtCore import QPoint, QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPainter, QPen, QPixmap, QWheelEvent
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsRectItem, QGraphicsScene, QGraphicsView

from annotator.i18n import tr
from annotator.mask_history import MaskHistory
from annotator.mask_ops import ToolKind, flood_fill_mask, overlay_mask, paint_disk, paint_line, run_grabcut, smart_select_region


class InteractionMode(Enum):
    IDLE = auto()
    DRAWING = auto()
    GRABCUT_RECT = auto()


@dataclass
class ViewState:
    image_bgr: np.ndarray | None = None
    mask: np.ndarray | None = None
    color_lut: np.ndarray | None = None
    current_tool: ToolKind = ToolKind.BRUSH
    current_value: int = 0
    background_value: int = 0
    brush_radius: int = 8
    tolerance: int = 20
    show_overlay: bool = True
    overlay_alpha: float = 0.45


class AnnotationCanvas(QGraphicsView):
    mask_changed = Signal()
    history_changed = Signal(bool, bool)
    status_message = Signal(str)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setRenderHint(QPainter.RenderHint.Antialiasing)
        self.setDragMode(QGraphicsView.DragMode.NoDrag)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)

        self._state = ViewState()
        self._history = MaskHistory()
        self._mode = InteractionMode.IDLE
        self._last_point: QPoint | None = None
        self._pixmap_item = QGraphicsPixmapItem()
        self._grabcut_rect_item = QGraphicsRectItem()
        self._grabcut_rect_item.setPen(QPen(Qt.GlobalColor.yellow, 2, Qt.PenStyle.DashLine))
        self._grabcut_rect_item.setZValue(10)
        self._grabcut_start: QPointF | None = None
        self._scene.addItem(self._pixmap_item)
        self._scene.addItem(self._grabcut_rect_item)
        self._grabcut_rect_item.setVisible(False)

    @property
    def mask(self) -> np.ndarray | None:
        return self._state.mask

    def set_content(self, image_bgr: np.ndarray, mask: np.ndarray, color_lut: np.ndarray) -> None:
        self._state.image_bgr = image_bgr
        self._state.mask = mask
        self._state.color_lut = color_lut
        self._history.reset()
        self._emit_history_changed()
        self._refresh_pixmap()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def set_tool(self, tool: ToolKind) -> None:
        self._finish_mask_edit()
        self._state.current_tool = tool
        self._cancel_grabcut()

    def set_class_value(self, value: int) -> None:
        self._state.current_value = value

    def set_background_value(self, value: int) -> None:
        self._state.background_value = value

    def set_brush_radius(self, radius: int) -> None:
        self._state.brush_radius = max(1, radius)

    def set_tolerance(self, tolerance: int) -> None:
        self._state.tolerance = max(0, tolerance)

    def set_overlay_visible(self, visible: bool) -> None:
        self._state.show_overlay = visible
        self._refresh_pixmap()

    def set_overlay_alpha(self, alpha: float) -> None:
        self._state.overlay_alpha = max(0.05, min(0.9, alpha))
        if self._state.show_overlay:
            self._refresh_pixmap()

    def replace_mask(self, mask: np.ndarray) -> None:
        current = self._state.mask
        if current is not None and current.shape != mask.shape:
            raise ValueError(f"Replacement mask shape {mask.shape} does not match current mask shape {current.shape}.")
        if current is not None:
            self._history.begin(current)
        self._state.mask = mask.copy()
        self._refresh_pixmap()
        self._finish_mask_edit()

    def undo(self) -> None:
        """Restore the previous mask state for the current image."""
        if self._state.mask is None:
            return
        previous = self._history.undo(self._state.mask)
        if previous is None:
            return
        self._state.mask = previous
        self._refresh_pixmap()
        self.mask_changed.emit()
        self._emit_history_changed()

    def redo(self) -> None:
        """Restore the next mask state for the current image."""
        if self._state.mask is None:
            return
        next_mask = self._history.redo(self._state.mask)
        if next_mask is None:
            return
        self._state.mask = next_mask
        self._refresh_pixmap()
        self.mask_changed.emit()
        self._emit_history_changed()

    def _refresh_pixmap(self) -> None:
        image = self._state.image_bgr
        if image is None:
            return
        display = image
        if self._state.show_overlay and self._state.mask is not None and self._state.color_lut is not None:
            display = overlay_mask(image, self._state.mask, self._state.color_lut, self._state.overlay_alpha)
        height, width, channels = display.shape
        bytes_per_line = channels * width
        qimage = QImage(display.data, width, height, bytes_per_line, QImage.Format.Format_BGR888).copy()
        self._pixmap_item.setPixmap(QPixmap.fromImage(qimage))
        self._scene.setSceneRect(QRectF(self._pixmap_item.boundingRect()))

    def _map_pos(self, event: QMouseEvent) -> tuple[int, int] | None:
        scene_pos = self.mapToScene(event.position().toPoint())
        x = int(scene_pos.x())
        y = int(scene_pos.y())
        if self._state.mask is None:
            return None
        h, w = self._state.mask.shape
        if 0 <= x < w and 0 <= y < h:
            return x, y
        return None

    def wheelEvent(self, event: QWheelEvent) -> None:
        if event.angleDelta().y() > 0:
            factor = 1.15
        else:
            factor = 1 / 1.15
        self.scale(factor, factor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        if event.button() != Qt.MouseButton.LeftButton:
            super().mousePressEvent(event)
            return

        pos = self._map_pos(event)
        if pos is None:
            return

        tool = self._state.current_tool
        if tool == ToolKind.GRABCUT:
            self._mode = InteractionMode.GRABCUT_RECT
            self._grabcut_start = self.mapToScene(event.position().toPoint())
            self._grabcut_rect_item.setRect(QRectF(self._grabcut_start, self._grabcut_start))
            self._grabcut_rect_item.setVisible(True)
            return

        if tool in (ToolKind.BRUSH, ToolKind.ERASER):
            self._mode = InteractionMode.DRAWING
            self._last_point = QPoint(*pos)
            self._history.begin(self._state.mask)
            value = self._eraser_value() if tool == ToolKind.ERASER else self._state.current_value
            paint_disk(self._state.mask, pos, self._state.brush_radius, value)
            self._refresh_pixmap()
            return

        if tool == ToolKind.FLOOD_FILL:
            self._history.begin(self._state.mask)
            flood_fill_mask(
                self._state.image_bgr,
                self._state.mask,
                pos,
                self._state.current_value,
                self._state.tolerance,
            )
            self._refresh_pixmap()
            self._finish_mask_edit()
            self.status_message.emit(tr("applied_flood_fill"))
            return

        if tool == ToolKind.SMART_SELECT:
            self._history.begin(self._state.mask)
            region = smart_select_region(self._state.image_bgr, pos, self._state.tolerance)
            self._state.mask[region] = self._state.current_value
            self._refresh_pixmap()
            self._finish_mask_edit()
            self.status_message.emit(tr("applied_smart_select"))
            return

        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._mode == InteractionMode.GRABCUT_RECT and self._grabcut_start is not None:
            current = self.mapToScene(event.position().toPoint())
            rect = QRectF(self._grabcut_start, current).normalized()
            self._grabcut_rect_item.setRect(rect)
            return

        if self._mode == InteractionMode.DRAWING and self._last_point is not None:
            pos = self._map_pos(event)
            if pos is None:
                return
            value = self._eraser_value() if self._state.current_tool == ToolKind.ERASER else self._state.current_value
            paint_line(
                self._state.mask,
                (self._last_point.x(), self._last_point.y()),
                pos,
                self._state.brush_radius,
                value,
            )
            self._last_point = QPoint(*pos)
            self._refresh_pixmap()
            return

        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if self._mode == InteractionMode.GRABCUT_RECT and event.button() == Qt.MouseButton.LeftButton:
            rect = self._grabcut_rect_item.rect().normalized()
            self._apply_grabcut(rect)
            self._cancel_grabcut()
            return

        if self._mode == InteractionMode.DRAWING:
            self._finish_mask_edit()
        self._mode = InteractionMode.IDLE
        self._last_point = None
        super().mouseReleaseEvent(event)

    def _eraser_value(self) -> int:
        return self._state.background_value

    def _apply_grabcut(self, rect: QRectF) -> None:
        if self._state.image_bgr is None or self._state.mask is None:
            return
        x = int(rect.x())
        y = int(rect.y())
        w = int(rect.width())
        h = int(rect.height())
        self._history.begin(self._state.mask)
        region = run_grabcut(self._state.image_bgr, (x, y, w, h))
        self._state.mask[region] = self._state.current_value
        self._refresh_pixmap()
        self._finish_mask_edit()
        self.status_message.emit(tr("applied_grabcut"))

    def _finish_mask_edit(self) -> None:
        if self._state.mask is None:
            self._history.cancel()
            return
        if self._history.commit(self._state.mask):
            self.mask_changed.emit()
        self._emit_history_changed()

    def _emit_history_changed(self) -> None:
        self.history_changed.emit(self._history.can_undo, self._history.can_redo)

    def _cancel_grabcut(self) -> None:
        self._mode = InteractionMode.IDLE
        self._grabcut_start = None
        self._grabcut_rect_item.setVisible(False)
