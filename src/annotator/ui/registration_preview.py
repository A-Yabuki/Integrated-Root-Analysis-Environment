"""Visual inspection dialog for time-series image registration."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from pathlib import Path

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import QComboBox, QDialog, QFormLayout, QHBoxLayout, QLabel, QVBoxLayout

from annotator.i18n import tr
from annotator.ui.screen_geometry import fit_window_to_available_screen
from rootstats.img import cv2ext
from rootstats.img.registration import TimeSeriesRegistrationResult


class RegistrationPreviewDialog(QDialog):
    """Show reference, aligned, and overlap views for registration results.

    Parameters
    ----------
    series:
        Mapping from series name to ordered image paths and registration
        result.
    parent:
        Optional owner widget.
    """

    def __init__(
        self,
        series: Mapping[str, tuple[Sequence[Path], TimeSeriesRegistrationResult]],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self._series = dict(series)
        self.setWindowTitle(tr("registration_preview"))
        fit_window_to_available_screen(self, 1280, 520, minimum_width=560, minimum_height=360, screen_fraction=0.9)

        self._group_combo = QComboBox()
        self._group_combo.addItems(self._series)
        self._group_combo.currentTextChanged.connect(self._populate_frames)
        self._frame_combo = QComboBox()
        self._frame_combo.currentIndexChanged.connect(self._render)
        form = QFormLayout()
        form.addRow(tr("series_group"), self._group_combo)
        form.addRow(tr("image"), self._frame_combo)

        self._reference_label = self._image_label()
        self._aligned_label = self._image_label()
        self._overlay_label = self._image_label()
        previews = QHBoxLayout()
        for title_key, label in (
            ("registration_reference_view", self._reference_label),
            ("registration_aligned_view", self._aligned_label),
            ("registration_overlay_view", self._overlay_label),
        ):
            column = QVBoxLayout()
            caption = QLabel(tr(title_key))
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            column.addWidget(caption)
            column.addWidget(label, stretch=1)
            previews.addLayout(column, stretch=1)

        layout = QVBoxLayout(self)
        layout.addLayout(form)
        layout.addLayout(previews, stretch=1)
        self._populate_frames(self._group_combo.currentText())

    @staticmethod
    def _image_label() -> QLabel:
        """Create a reusable preview label.

        Returns
        -------
        QLabel
            Centered label with a minimum preview size.
        """
        label = QLabel()
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setMinimumSize(160, 180)
        label.setStyleSheet("QLabel { background: #202020; color: #dddddd; }")
        return label

    def _populate_frames(self, group: str) -> None:
        """Populate frame choices for one series.

        Parameters
        ----------
        group:
            Selected series identifier.
        """
        self._frame_combo.blockSignals(True)
        self._frame_combo.clear()
        item = self._series.get(group)
        if item is not None:
            paths, result = item
            for frame, path in zip(result.frames, paths, strict=True):
                status = tr("registration_status_included") if frame.included else tr("registration_status_excluded")
                self._frame_combo.addItem(f"{path.name} — {status}", frame.index)
        self._frame_combo.blockSignals(False)
        self._render()

    def _render(self) -> None:
        """Render the selected frame and common-region overlay."""
        item = self._series.get(self._group_combo.currentText())
        if item is None or self._frame_combo.currentIndex() < 0:
            return
        paths, result = item
        index = int(self._frame_combo.currentData())
        reference = cv2ext.imread(str(paths[0]), cv2.IMREAD_COLOR)
        source = cv2ext.imread(str(paths[index]), cv2.IMREAD_COLOR)
        if reference is None or source is None:
            return
        aligned = result.warp_image(source, index)
        overlay = cv2.addWeighted(reference, 0.5, aligned, 0.5, 0.0)
        invalid = ~result.common_valid_mask
        overlay[invalid] = (0.35 * overlay[invalid] + np.asarray((0, 0, 180)) * 0.65).astype(np.uint8)
        self._set_image(self._reference_label, reference)
        self._set_image(self._aligned_label, aligned)
        self._set_image(self._overlay_label, overlay)

    @staticmethod
    def _set_image(label: QLabel, image: np.ndarray) -> None:
        """Display a BGR image scaled to a label.

        Parameters
        ----------
        label:
            Destination label.
        image:
            Three-channel BGR image.
        """
        height, width = image.shape[:2]
        qimage = QImage(image.data, width, height, int(image.strides[0]), QImage.Format.Format_BGR888).copy()
        pixmap = QPixmap.fromImage(qimage).scaled(
            label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        label.setPixmap(pixmap)
