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
    """Active pointer-interaction state for the annotation canvas."""

    IDLE = auto()
    DRAWING = auto()
    GRABCUT_RECT = auto()


@dataclass
class ViewState:
    """Mutable image, mask, and drawing configuration for a canvas.

    Parameters
    ----------
    image_bgr:
        Current BGR source image.
    mask:
        Current two-dimensional class-value mask.
    color_lut:
        Class-value-to-BGR lookup table used by the overlay.
    current_value, background_value:
        Active drawing and eraser class values.
    current_tool:
        Selected annotation tool.
    brush_radius:
        Brush radius in image pixels.
    tolerance:
        Color tolerance used by region-selection tools.
    show_overlay:
        Whether to display the mask overlay.
    overlay_alpha:
        Overlay opacity in the range ``[0, 1]``.
    """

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
    """Interactive image and semantic-mask editor.

    Parameters
    ----------
    parent:
        Optional owning Qt widget.

    Notes
    -----
    ``mask_changed`` is emitted once per logical edit rather than once per
    pointer-move event. ``history_changed`` reports undo and redo availability.
    """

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
        """Return the editable mask for the current image.

        Returns
        -------
        numpy.ndarray or None
            Current class-value mask, or ``None`` before content is loaded.
        """
        return self._state.mask

    def set_content(self, image_bgr: np.ndarray, mask: np.ndarray, color_lut: np.ndarray) -> None:
        """Load a new image and mask and reset edit history.

        Parameters
        ----------
        image_bgr:
            Source image in OpenCV BGR channel order.
        mask:
            Two-dimensional class-value mask.
        color_lut:
            BGR lookup table indexed by class value.
        """
        self._state.image_bgr = image_bgr
        self._state.mask = mask
        self._state.color_lut = color_lut
        self._history.reset()
        self._emit_history_changed()
        self._refresh_pixmap()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def set_tool(self, tool: ToolKind) -> None:
        """Select the active annotation tool.

        Parameters
        ----------
        tool:
            Tool used for subsequent pointer interaction.
        """
        self._finish_mask_edit()
        self._state.current_tool = tool
        self._cancel_grabcut()

    def set_class_value(self, value: int) -> None:
        """Set the class value painted by selection tools.

        Parameters
        ----------
        value:
            Integer class value.
        """
        self._state.current_value = value

    def set_background_value(self, value: int) -> None:
        """Set the class value used by the eraser.

        Parameters
        ----------
        value:
            Background class value.
        """
        self._state.background_value = value

    def set_brush_radius(self, radius: int) -> None:
        """Set the brush radius in image pixels.

        Parameters
        ----------
        radius:
            Requested radius; values below one are clamped.
        """
        self._state.brush_radius = max(1, radius)

    def set_tolerance(self, tolerance: int) -> None:
        """Set the color-selection tolerance.

        Parameters
        ----------
        tolerance:
            Non-negative per-channel color difference.
        """
        self._state.tolerance = max(0, tolerance)

    def set_overlay_visible(self, visible: bool) -> None:
        """Show or hide the colorized mask overlay.

        Parameters
        ----------
        visible:
            ``True`` to show the overlay.
        """
        self._state.show_overlay = visible
        self._refresh_pixmap()

    def set_overlay_alpha(self, alpha: float) -> None:
        """Set mask-overlay opacity.

        Parameters
        ----------
        alpha:
            Requested opacity, clamped to 0.05 through 0.9.
        """
        self._state.overlay_alpha = max(0.05, min(0.9, alpha))
        if self._state.show_overlay:
            self._refresh_pixmap()

    def replace_mask(self, mask: np.ndarray) -> None:
        """Replace the current mask as one undoable edit.

        Parameters
        ----------
        mask:
            Replacement class-value mask.

        Raises
        ------
        ValueError
            If the replacement shape differs from the current mask.
        """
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
        """Rebuild the displayed pixmap from the image and mask state."""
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
        """Map a mouse event to an in-bounds image coordinate.

        Parameters
        ----------
        event:
            Mouse event in viewport coordinates.

        Returns
        -------
        tuple[int, int] or None
            Integer ``(x, y)`` image coordinate, or ``None`` outside the mask.
        """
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
        """Zoom the canvas around the pointer position.

        Parameters
        ----------
        event:
            Qt wheel event containing zoom direction.
        """
        if event.angleDelta().y() > 0:
            factor = 1.15
        else:
            factor = 1 / 1.15
        self.scale(factor, factor)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Start a drawing gesture or apply a point-based tool.

        Parameters
        ----------
        event:
            Qt mouse-press event.
        """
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
        """Continue a brush stroke or update a GrabCut rectangle.

        Parameters
        ----------
        event:
            Qt mouse-move event.
        """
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
        """Commit the current drawing gesture.

        Parameters
        ----------
        event:
            Qt mouse-release event.
        """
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
        """Return the class value painted by the eraser.

        Returns
        -------
        int
            Active project background value.
        """
        return self._state.background_value

    def _apply_grabcut(self, rect: QRectF) -> None:
        """Apply GrabCut selection inside a scene rectangle.

        Parameters
        ----------
        rect:
            Selected rectangle in image-scene coordinates.
        """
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
        """Commit a pending edit and notify observers when it changed the mask."""
        if self._state.mask is None:
            self._history.cancel()
            return
        if self._history.commit(self._state.mask):
            self.mask_changed.emit()
        self._emit_history_changed()

    def _emit_history_changed(self) -> None:
        """Publish the current undo and redo availability."""
        self.history_changed.emit(self._history.can_undo, self._history.can_redo)

    def _cancel_grabcut(self) -> None:
        """Reset GrabCut interaction state and hide its selection rectangle."""
        self._mode = InteractionMode.IDLE
        self._grabcut_start = None
        self._grabcut_rect_item.setVisible(False)
