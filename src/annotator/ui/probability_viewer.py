"""Read-only semantic-segmentation probability-map viewer."""

from __future__ import annotations

import cv2
import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QImage, QMouseEvent, QPixmap, QWheelEvent
from PySide6.QtWidgets import QGraphicsPixmapItem, QGraphicsScene, QGraphicsView


def viridis_legend_pixmap(width: int = 256, height: int = 18) -> QPixmap:
    """Create a horizontal Viridis probability legend.

    Parameters
    ----------
    width, height:
        Requested legend dimensions in device pixels.

    Returns
    -------
    QPixmap
        Gradient pixmap from probability zero to one.
    """
    width = max(2, int(width))
    height = max(1, int(height))
    gradient = np.linspace(0, 255, width, dtype=np.uint8)[None, :]
    gradient = np.repeat(gradient, height, axis=0)
    color = cv2.applyColorMap(gradient, cv2.COLORMAP_VIRIDIS)
    image = QImage(color.data, width, height, int(color.strides[0]), QImage.Format.Format_BGR888).copy()
    return QPixmap.fromImage(image)


class ProbabilityMapViewer(QGraphicsView):
    """Display a zoomable probability heatmap with an optional source overlay.

    Signals
    -------
    cursor_changed:
        Emits ``x``, ``y``, selected-class probability, and predicted class
        value while the pointer is over the image.
    cursor_left:
        Emitted when the pointer leaves the image or viewer.
    """

    cursor_changed = Signal(int, int, float, int)
    cursor_left = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._scene = QGraphicsScene(self)
        self.setScene(self._scene)
        self.setTransformationAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setResizeAnchor(QGraphicsView.ViewportAnchor.AnchorUnderMouse)
        self.setDragMode(QGraphicsView.DragMode.ScrollHandDrag)
        self.setMouseTracking(True)
        self.viewport().setMouseTracking(True)
        self._pixmap_item = QGraphicsPixmapItem()
        self._scene.addItem(self._pixmap_item)
        self._source: np.ndarray | None = None
        self._probability: np.ndarray | None = None
        self._scalar_map: np.ndarray | None = None
        self._scalar_range = (0.0, 1.0)
        self._prediction: np.ndarray | None = None
        self._region_overlay: np.ndarray | None = None
        self._region_color_bgr = (0, 255, 255)
        self._overlay_enabled = True
        self._heatmap_alpha = 0.55

    def set_content(
        self,
        source_bgr: np.ndarray,
        probability: np.ndarray,
        prediction: np.ndarray,
        *,
        region_overlay: np.ndarray | None = None,
        region_color_bgr: tuple[int, int, int] = (0, 255, 255),
        scalar_map: np.ndarray | None = None,
        scalar_range: tuple[float, float] = (0.0, 1.0),
    ) -> None:
        """Display source-aligned probability and prediction arrays.

        Parameters
        ----------
        source_bgr:
            Three-channel uint8 source image in BGR order.
        probability:
            Two-dimensional float probability map in ``[0, 1]``.
        prediction:
            Two-dimensional predicted class-value mask.
        region_overlay:
            Optional boolean region shown instead of the Viridis heatmap.
        region_color_bgr:
            Display color for ``region_overlay``.
        scalar_map, scalar_range:
            Optional diagnostic heatmap and display limits. Cursor probability
            continues to use the original ``probability`` argument.

        Raises
        ------
        ValueError
            If image, probability, and prediction dimensions do not match.
        """
        source = np.asarray(source_bgr)
        probability_array = np.asarray(probability, dtype=np.float32)
        prediction_array = np.asarray(prediction)
        if source.ndim != 3 or source.shape[2] != 3:
            raise ValueError("Probability source images must have three BGR channels.")
        if probability_array.shape != source.shape[:2] or prediction_array.shape != source.shape[:2]:
            raise ValueError("Probability and prediction arrays must match the source image dimensions.")
        region = None if region_overlay is None else np.asarray(region_overlay, dtype=bool)
        if region is not None and region.shape != source.shape[:2]:
            raise ValueError("A probability region overlay must match the source image dimensions.")
        scalar = None if scalar_map is None else np.asarray(scalar_map, dtype=np.float32)
        if scalar is not None and (scalar.shape != probability_array.shape or not np.isfinite(scalar).all()):
            raise ValueError("A scalar map must be finite and source aligned.")
        if not np.isfinite(scalar_range).all() or scalar_range[0] >= scalar_range[1]:
            raise ValueError("Scalar display limits must be finite and increasing.")
        self._source = np.ascontiguousarray(source.astype(np.uint8, copy=False))
        self._probability = np.clip(probability_array, 0.0, 1.0)
        self._scalar_map = scalar
        self._scalar_range = scalar_range
        self._prediction = prediction_array
        self._region_overlay = region
        self._region_color_bgr = tuple(int(np.clip(value, 0, 255)) for value in region_color_bgr)
        self._refresh_pixmap()
        self.fitInView(self._pixmap_item, Qt.AspectRatioMode.KeepAspectRatio)

    def scalar_value_at(self, x: int, y: int) -> float | None:
        """Return an unclipped diagnostic value while keeping probability separate."""
        if self._scalar_map is None or not (0 <= y < self._scalar_map.shape[0] and 0 <= x < self._scalar_map.shape[1]):
            return None
        return float(self._scalar_map[y, x])

    def clear(self) -> None:
        """Remove the current image and probability state."""
        self._source = None
        self._probability = None
        self._scalar_map = None
        self._prediction = None
        self._region_overlay = None
        self._pixmap_item.setPixmap(QPixmap())
        self._scene.setSceneRect(QRectF())
        self.cursor_left.emit()

    def set_overlay_enabled(self, enabled: bool) -> None:
        """Enable or disable blending the heatmap over the source image.

        Parameters
        ----------
        enabled:
            ``True`` to blend the heatmap over the source image.
        """
        self._overlay_enabled = bool(enabled)
        self._refresh_pixmap()

    def set_heatmap_alpha(self, alpha: float) -> None:
        """Set heatmap opacity for source-image blending.

        Parameters
        ----------
        alpha:
            Heatmap opacity, clamped to ``[0, 1]``.
        """
        self._heatmap_alpha = max(0.0, min(1.0, float(alpha)))
        self._refresh_pixmap()

    def _refresh_pixmap(self) -> None:
        """Rebuild the displayed pixmap from the current state."""
        if self._source is None or self._probability is None:
            return
        if self._region_overlay is not None:
            display = self._source.copy() if self._overlay_enabled else np.zeros_like(self._source)
            color = np.asarray(self._region_color_bgr, dtype=np.float32)
            selected = self._region_overlay
            if self._overlay_enabled:
                blended = (
                    display[selected].astype(np.float32) * (1.0 - self._heatmap_alpha)
                    + color * self._heatmap_alpha
                )
                display[selected] = np.rint(blended).astype(np.uint8)
            else:
                display[selected] = color.astype(np.uint8)
        else:
            values = self._probability
            if self._scalar_map is not None:
                low, high = self._scalar_range
                values = np.clip((self._scalar_map - low) / (high - low), 0, 1)
            probability_u8 = np.rint(values * 255.0).astype(np.uint8)
            heatmap = cv2.applyColorMap(probability_u8, cv2.COLORMAP_VIRIDIS)
            if self._overlay_enabled:
                display = cv2.addWeighted(
                    self._source,
                    1.0 - self._heatmap_alpha,
                    heatmap,
                    self._heatmap_alpha,
                    0.0,
                )
            else:
                display = heatmap
        display = np.ascontiguousarray(display)
        height, width = display.shape[:2]
        image = QImage(display.data, width, height, int(display.strides[0]), QImage.Format.Format_BGR888).copy()
        self._pixmap_item.setPixmap(QPixmap.fromImage(image))
        self._scene.setSceneRect(QRectF(self._pixmap_item.boundingRect()))

    def _image_position(self, viewport_position: QPointF) -> tuple[int, int] | None:
        """Map a viewport position to an in-bounds image coordinate."""
        if self._probability is None:
            return None
        scene_position = self.mapToScene(viewport_position.toPoint())
        x, y = int(scene_position.x()), int(scene_position.y())
        height, width = self._probability.shape
        return (x, y) if 0 <= x < width and 0 <= y < height else None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Publish probability and prediction values under the pointer."""
        position = self._image_position(event.position())
        if position is None or self._probability is None or self._prediction is None:
            self.cursor_left.emit()
        else:
            x, y = position
            self.cursor_changed.emit(x, y, float(self._probability[y, x]), int(self._prediction[y, x]))
        super().mouseMoveEvent(event)

    def leaveEvent(self, event) -> None:
        """Clear the cursor readout when the pointer leaves the viewer."""
        self.cursor_left.emit()
        super().leaveEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        """Zoom around the pointer using the mouse wheel."""
        factor = 1.15 if event.angleDelta().y() > 0 else 1 / 1.15
        self.scale(factor, factor)
