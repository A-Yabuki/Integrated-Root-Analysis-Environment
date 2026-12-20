"""Ordered deterministic preprocessing editor for model training."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtGui import QImage, QPixmap
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from annotator.i18n import tr
from annotator.ui.screen_geometry import fit_window_to_available_screen
from rootstats.img import cv2ext
from rootstats.img.preprocessing import (
    ImagePreprocessingPipeline,
    PreprocessingDescriptor,
    available_preprocessing,
    default_step_config,
    recommended_preprocessing_config,
)


class PreprocessingSettingsDialog(QDialog):
    """Edit and preview an ordered deterministic preprocessing pipeline.

    Parameters
    ----------
    config:
        Initial serialized pipeline.
    sample_image_path:
        Optional image used for before/after preview.
    parent:
        Optional owning widget.
    """

    def __init__(
        self,
        config: Sequence[Mapping[str, Any]] | None,
        sample_image_path: Path | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._steps = ImagePreprocessingPipeline(config).config
        self._sample_image_path = sample_image_path
        self._descriptors = {descriptor.name: descriptor for descriptor in available_preprocessing()}
        self._option_widgets: dict[str, QSpinBox | QDoubleSpinBox] = {}
        self._setup_ui()
        self._rebuild_step_list()
        self._render_preview()

    def _setup_ui(self) -> None:
        """Construct pipeline ordering, option editing, and preview controls."""
        self.setWindowTitle(tr("preprocessing_settings"))
        fit_window_to_available_screen(self, 1000, 720, minimum_width=560, minimum_height=400)
        layout = QVBoxLayout(self)
        description = QLabel(tr("preprocessing_description"))
        description.setWordWrap(True)
        layout.addWidget(description)

        editor_row = QHBoxLayout()
        pipeline_column = QVBoxLayout()
        add_row = QHBoxLayout()
        self._available_combo = QComboBox()
        for descriptor in available_preprocessing():
            self._available_combo.addItem(tr(f"preprocessing_{descriptor.name}"), descriptor.name)
        self._available_combo.currentIndexChanged.connect(self._update_operation_tooltip)
        self._update_operation_tooltip()
        self._add_button = QPushButton(tr("add_preprocessing"))
        self._add_button.clicked.connect(self._add_step)
        add_row.addWidget(self._available_combo, stretch=1)
        add_row.addWidget(self._add_button)
        pipeline_column.addLayout(add_row)

        self._step_list = QListWidget()
        self._step_list.currentRowChanged.connect(self._rebuild_options)
        self._step_list.itemChanged.connect(self._on_item_changed)
        pipeline_column.addWidget(self._step_list, stretch=1)
        order_row = QHBoxLayout()
        self._up_button = QPushButton(tr("move_up"))
        self._up_button.clicked.connect(lambda: self._move_step(-1))
        self._down_button = QPushButton(tr("move_down"))
        self._down_button.clicked.connect(lambda: self._move_step(1))
        self._remove_button = QPushButton(tr("remove_preprocessing"))
        self._remove_button.clicked.connect(self._remove_step)
        order_row.addWidget(self._up_button)
        order_row.addWidget(self._down_button)
        order_row.addWidget(self._remove_button)
        pipeline_column.addLayout(order_row)
        self._recommended_button = QPushButton(tr("restore_recommended_preprocessing"))
        self._recommended_button.clicked.connect(self._restore_recommended)
        pipeline_column.addWidget(self._recommended_button)

        options_widget = QWidget()
        options_layout = QVBoxLayout(options_widget)
        self._options_caption = QLabel(tr("preprocessing_options"))
        options_layout.addWidget(self._options_caption)
        self._options_form = QFormLayout()
        options_layout.addLayout(self._options_form)
        options_layout.addStretch(1)
        editor_row.addLayout(pipeline_column, stretch=2)
        editor_row.addWidget(options_widget, stretch=1)
        layout.addLayout(editor_row, stretch=1)

        preview_row = QHBoxLayout()
        self._original_preview = self._preview_label()
        self._processed_preview = self._preview_label()
        for caption_key, preview in (
            ("preprocessing_original", self._original_preview),
            ("preprocessing_result", self._processed_preview),
        ):
            column = QVBoxLayout()
            caption = QLabel(tr(caption_key))
            caption.setAlignment(Qt.AlignmentFlag.AlignCenter)
            column.addWidget(caption)
            column.addWidget(preview, stretch=1)
            preview_row.addLayout(column, stretch=1)
        layout.addLayout(preview_row, stretch=1)
        normalization_note = QLabel(tr("preprocessing_normalization_note"))
        normalization_note.setWordWrap(True)
        layout.addWidget(normalization_note)

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    @staticmethod
    def _preview_label() -> QLabel:
        """Create a reusable image preview label.

        Returns
        -------
        QLabel
            Centered dark-background preview.
        """
        label = QLabel()
        label.setMinimumSize(160, 120)
        label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        label.setStyleSheet("QLabel { background: #202020; color: #dddddd; }")
        return label

    def settings(self) -> list[dict[str, Any]]:
        """Return the validated serialized pipeline.

        Returns
        -------
        list[dict[str, Any]]
            Ordered preprocessing configuration.
        """
        return ImagePreprocessingPipeline(self._steps).config

    def _rebuild_step_list(self, selected_row: int | None = None) -> None:
        """Refresh operation names, enabled states, and selection.

        Parameters
        ----------
        selected_row:
            Row to select after rebuilding.
        """
        if selected_row is None:
            selected_row = self._step_list.currentRow()
        self._step_list.blockSignals(True)
        self._step_list.clear()
        for index, step in enumerate(self._steps, start=1):
            name = str(step["name"])
            item = QListWidgetItem(f"{index}. {tr(f'preprocessing_{name}')}")
            item.setToolTip(tr(f"tooltip_preprocessing_{name}"))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if step["enabled"] else Qt.CheckState.Unchecked)
            self._step_list.addItem(item)
        self._step_list.blockSignals(False)
        if self._steps:
            self._step_list.setCurrentRow(max(0, min(selected_row, len(self._steps) - 1)))
        else:
            self._rebuild_options(-1)
        self._render_preview()

    def _add_step(self) -> None:
        """Append the selected operation with recommended options."""
        self._steps.append(default_step_config(str(self._available_combo.currentData())))
        self._rebuild_step_list(len(self._steps) - 1)

    def _remove_step(self) -> None:
        """Remove the selected operation from the pipeline."""
        row = self._step_list.currentRow()
        if row < 0:
            return
        self._steps.pop(row)
        self._rebuild_step_list(min(row, len(self._steps) - 1))

    def _move_step(self, offset: int) -> None:
        """Move the selected operation one position.

        Parameters
        ----------
        offset:
            ``-1`` to move upward or ``1`` to move downward.
        """
        row = self._step_list.currentRow()
        target = row + offset
        if row < 0 or target < 0 or target >= len(self._steps):
            return
        self._steps[row], self._steps[target] = self._steps[target], self._steps[row]
        self._rebuild_step_list(target)

    def _on_item_changed(self, item: QListWidgetItem) -> None:
        """Synchronize an operation's enabled state.

        Parameters
        ----------
        item:
            Changed pipeline-list item.
        """
        row = self._step_list.row(item)
        if 0 <= row < len(self._steps):
            self._steps[row]["enabled"] = item.checkState() == Qt.CheckState.Checked
            self._render_preview()

    def _rebuild_options(self, row: int) -> None:
        """Build numeric controls for the selected operation.

        Parameters
        ----------
        row:
            Selected pipeline row.
        """
        while self._options_form.rowCount():
            self._options_form.removeRow(0)
        self._option_widgets.clear()
        if row < 0 or row >= len(self._steps):
            return
        step = self._steps[row]
        descriptor: PreprocessingDescriptor = self._descriptors[str(step["name"])]
        for option in descriptor.options:
            if option.kind == "int":
                widget = QSpinBox()
                widget.setRange(int(option.minimum), int(option.maximum))
                widget.setSingleStep(int(option.step))
                widget.setValue(int(step["options"][option.name]))
            else:
                widget = QDoubleSpinBox()
                widget.setRange(float(option.minimum), float(option.maximum))
                widget.setSingleStep(float(option.step))
                widget.setDecimals(3)
                widget.setValue(float(step["options"][option.name]))
            widget.valueChanged.connect(lambda value, key=option.name: self._set_option(key, value))
            widget.setToolTip(tr(f"tooltip_preprocessing_option_{option.name}"))
            self._option_widgets[option.name] = widget
            caption = QLabel(tr(f"preprocessing_option_{option.name}"))
            caption.setToolTip(widget.toolTip())
            self._options_form.addRow(caption, widget)

    def _update_operation_tooltip(self) -> None:
        """Show guidance for the operation selected in the add control."""
        name = self._available_combo.currentData()
        if name is not None:
            self._available_combo.setToolTip(tr(f"tooltip_preprocessing_{name}"))

    def _set_option(self, name: str, value: int | float) -> None:
        """Update one option on the selected pipeline step.

        Parameters
        ----------
        name:
            Stable option key.
        value:
            Numeric option value.
        """
        row = self._step_list.currentRow()
        if 0 <= row < len(self._steps):
            self._steps[row]["options"][name] = value
            self._render_preview()

    def _restore_recommended(self) -> None:
        """Restore the recommended luminance-only CLAHE pipeline."""
        self._steps = recommended_preprocessing_config()
        self._rebuild_step_list(0)

    def _render_preview(self) -> None:
        """Render the source image before and after the current pipeline."""
        if self._sample_image_path is None:
            self._original_preview.setText(tr("preprocessing_preview_unavailable"))
            self._processed_preview.setText(tr("preprocessing_preview_unavailable"))
            return
        source = cv2ext.imread(str(self._sample_image_path), cv2.IMREAD_COLOR)
        if source is None:
            self._original_preview.setText(tr("preprocessing_preview_unavailable"))
            self._processed_preview.setText(tr("preprocessing_preview_unavailable"))
            return
        try:
            processed = ImagePreprocessingPipeline(self._steps).apply(source)
        except Exception as exc:
            self._processed_preview.setText(str(exc))
            return
        self._set_preview_image(self._original_preview, source)
        self._set_preview_image(self._processed_preview, processed)

    @staticmethod
    def _set_preview_image(label: QLabel, image: np.ndarray) -> None:
        """Display a BGR image in a preview label.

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
