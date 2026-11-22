"""Project-level settings dialog for generic and fine-root analysis profiles."""

from __future__ import annotations

import re
from dataclasses import replace
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from annotator.classes import ClassDefinition
from annotator.i18n import tr
from annotator.project_registry import ProjectAnalysisSettings
from annotator.ui.screen_geometry import fit_window_to_available_screen


class AnalysisSettingsDialog(QDialog):
    """Edit project analysis profile, calibration, and series defaults.

    Parameters
    ----------
    classes:
        Current project class definitions.
    settings:
        Initial analysis settings.
    parent:
        Optional owning Qt widget.
    sample_image_path:
        Optional project image used to read DPI metadata.
    """

    def __init__(
        self,
        classes: list[ClassDefinition],
        settings: ProjectAnalysisSettings,
        parent: QWidget | None = None,
        *,
        sample_image_path: Path | None = None,
    ) -> None:
        super().__init__(parent)
        self._classes = list(classes)
        self._settings = settings
        self._sample_image_path = sample_image_path
        self._applying_metadata_calibration = False
        self.setModal(True)
        self.setWindowTitle(tr("analysis_settings"))
        fit_window_to_available_screen(self, 700, 720, minimum_width=520, minimum_height=400)
        outer_layout = QVBoxLayout(self)
        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QScrollArea.Shape.NoFrame)
        content = QWidget(scroll)
        layout = QVBoxLayout(content)
        form = QFormLayout()
        # Install the form before changing child visibility. Calling show-like
        # operations while controls are not attached can briefly paint them as
        # top-level windows on some Qt platform plugins.
        layout.addLayout(form)
        scroll.setWidget(content)
        outer_layout.addWidget(scroll, stretch=1)

        self._profile = QComboBox()
        self._profile.addItem(tr("analysis_profile_fine_root"), "fine_root")
        self._profile.addItem(tr("analysis_profile_generic"), "generic")
        self._profile.setCurrentIndex(max(0, self._profile.findData(settings.profile)))
        self._profile.currentIndexChanged.connect(self._update_profile_visibility)
        form.addRow(tr("analysis_profile"), self._profile)

        self._root_classes_label = QLabel(tr("root_classes"))
        self._root_classes = QListWidget()
        for class_definition in self._classes:
            item = QListWidgetItem(f"{class_definition.name} ({class_definition.value})")
            item.setData(Qt.ItemDataRole.UserRole, class_definition.value)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if class_definition.value in settings.root_class_values else Qt.CheckState.Unchecked)
            self._root_classes.addItem(item)
        form.addRow(self._root_classes_label, self._root_classes)

        self._pixel_x = self._measurement_spin(settings.pixel_size_x_mm)
        self._pixel_y = self._measurement_spin(settings.pixel_size_y_mm)
        self._calibration_source = QComboBox()
        self._calibration_source.addItem(tr("calibration_unset"), "unset")
        self._calibration_source.addItem(tr("calibration_manual"), "manual")
        self._calibration_source.addItem(tr("calibration_metadata"), "metadata")
        self._calibration_source.setCurrentIndex(
            max(0, self._calibration_source.findData(settings.calibration_source))
        )
        self._pixel_x.valueChanged.connect(self._mark_calibration_manual)
        self._pixel_y.valueChanged.connect(self._mark_calibration_manual)
        self._minimum_area = self._measurement_spin(settings.minimum_component_area_mm2, allow_zero=True)
        self._calibration_source_label = QLabel(tr("calibration_status"))
        self._pixel_x_label = QLabel(tr("pixel_size_x_mm"))
        self._pixel_y_label = QLabel(tr("pixel_size_y_mm"))
        self._minimum_area_label = QLabel(tr("minimum_component_area_mm2"))
        form.addRow(self._calibration_source_label, self._calibration_source)
        form.addRow(self._pixel_x_label, self._pixel_x)
        form.addRow(self._pixel_y_label, self._pixel_y)
        self._read_dpi_button = QPushButton(tr("calculate_pixel_size_from_dpi"))
        self._read_dpi_button.setEnabled(sample_image_path is not None)
        self._read_dpi_button.clicked.connect(self._apply_image_dpi)
        form.addRow(self._read_dpi_button)
        form.addRow(self._minimum_area_label, self._minimum_area)

        self._timestamp_pattern = QLineEdit(settings.timestamp_pattern)
        self._timestamp_format = QLineEdit(settings.timestamp_format)
        self._group_pattern = QLineEdit(settings.group_pattern)
        self._timestamp_pattern_label = QLabel(tr("timestamp_pattern"))
        self._timestamp_format_label = QLabel(tr("timestamp_format"))
        self._group_pattern_label = QLabel(tr("group_pattern"))
        form.addRow(self._timestamp_pattern_label, self._timestamp_pattern)
        form.addRow(self._timestamp_format_label, self._timestamp_format)
        form.addRow(self._group_pattern_label, self._group_pattern)

        self._trend_method = QComboBox()
        self._trend_method.addItem(tr("trend_moving_average"), "moving_average")
        self._trend_method.addItem(tr("trend_none"), "none")
        self._trend_method.setCurrentIndex(max(0, self._trend_method.findData(settings.trend_method)))
        self._trend_window = QSpinBox()
        self._trend_window.setRange(1, 99)
        self._trend_window.setSingleStep(2)
        self._trend_window.setValue(settings.trend_window)
        self._trend_method_label = QLabel(tr("trend_method"))
        self._trend_window_label = QLabel(tr("trend_window"))
        form.addRow(self._trend_method_label, self._trend_method)
        form.addRow(self._trend_window_label, self._trend_window)

        self._fine_root_widgets = (
            self._root_classes_label,
            self._root_classes,
            self._calibration_source_label,
            self._calibration_source,
            self._pixel_x_label,
            self._pixel_x,
            self._pixel_y_label,
            self._pixel_y,
            self._read_dpi_button,
            self._minimum_area_label,
            self._minimum_area,
            self._trend_method_label,
            self._trend_method,
            self._trend_window_label,
            self._trend_window,
        )
        self._apply_tooltips()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        outer_layout.addWidget(buttons)
        self._update_profile_visibility()

    @staticmethod
    def _measurement_spin(value: float, *, allow_zero: bool = False) -> QDoubleSpinBox:
        """Create a spin box for physical measurements.

        Parameters
        ----------
        value:
            Initial measurement.
        allow_zero:
            Whether zero is accepted.

        Returns
        -------
        QDoubleSpinBox
            Configured high-precision measurement control.
        """
        spin = QDoubleSpinBox()
        spin.setDecimals(8)
        spin.setRange(0.0 if allow_zero else 0.00000001, 1_000_000.0)
        spin.setValue(value)
        return spin

    def _apply_tooltips(self) -> None:
        """Attach localized explanations to specialist settings."""
        self._root_classes.setToolTip(tr("tooltip_root_classes"))
        self._calibration_source.setToolTip(tr("tooltip_calibration_status"))
        self._pixel_x.setToolTip(tr("tooltip_pixel_size"))
        self._pixel_y.setToolTip(tr("tooltip_pixel_size"))
        self._read_dpi_button.setToolTip(
            tr("tooltip_calculate_pixel_size_from_dpi") if self._sample_image_path is not None else tr("no_image_for_dpi")
        )
        self._minimum_area.setToolTip(tr("tooltip_minimum_component_area"))
        self._timestamp_pattern.setToolTip(tr("tooltip_timestamp_pattern"))
        self._timestamp_format.setToolTip(tr("tooltip_timestamp_format"))
        self._group_pattern.setToolTip(tr("tooltip_group_pattern"))
        self._trend_method.setToolTip(tr("tooltip_trend_method"))
        self._trend_window.setToolTip(tr("tooltip_trend_window"))

    def _update_profile_visibility(self) -> None:
        """Show specialist controls only for the fine-root profile."""
        visible = self._profile.currentData() == "fine_root"
        for widget in self._fine_root_widgets:
            widget.setHidden(not visible)
        if self.isVisible():
            self.updateGeometry()

    def _apply_image_dpi(self) -> None:
        """Populate physical pixel sizes from the selected image metadata."""
        if self._sample_image_path is None:
            QMessageBox.information(self, tr("analysis_settings"), tr("no_image_for_dpi"))
            return
        try:
            from rootstats.analysis import calibration_from_image_dpi

            detected = calibration_from_image_dpi(self._sample_image_path)
        except Exception as exc:
            QMessageBox.warning(self, tr("analysis_settings"), str(exc))
            return
        if detected is None:
            QMessageBox.information(
                self,
                tr("analysis_settings"),
                tr("dpi_not_available", name=self._sample_image_path.name),
            )
            return
        self._applying_metadata_calibration = True
        try:
            self._pixel_x.setValue(detected.calibration.pixel_size_x_mm)
            self._pixel_y.setValue(detected.calibration.pixel_size_y_mm)
            self._calibration_source.setCurrentIndex(self._calibration_source.findData("metadata"))
        finally:
            self._applying_metadata_calibration = False
        QMessageBox.information(
            self,
            tr("analysis_settings"),
            tr(
                "dpi_calibration_applied",
                name=detected.image_path.name,
                dpi_x=f"{detected.dpi_x:.4f}",
                dpi_y=f"{detected.dpi_y:.4f}",
                pixel_x=f"{detected.calibration.pixel_size_x_mm:.8f}",
                pixel_y=f"{detected.calibration.pixel_size_y_mm:.8f}",
            ),
        )

    def _mark_calibration_manual(self) -> None:
        """Mark edited pixel dimensions as a verified manual calibration."""
        if not self._applying_metadata_calibration and self._calibration_source.currentData() != "manual":
            self._calibration_source.setCurrentIndex(self._calibration_source.findData("manual"))

    def _accept_if_valid(self) -> None:
        """Require at least one root class for the fine-root profile."""
        if self._profile.currentData() == "fine_root" and not self._selected_root_values():
            QMessageBox.warning(self, tr("analysis_settings"), tr("root_class_required"))
            return
        try:
            if self._timestamp_pattern.text().strip():
                re.compile(self._timestamp_pattern.text().strip())
            if self._group_pattern.text().strip():
                re.compile(self._group_pattern.text().strip())
        except re.error as exc:
            QMessageBox.warning(self, tr("analysis_settings"), str(exc))
            return
        self.accept()

    def _selected_root_values(self) -> tuple[int, ...]:
        """Return checked class values.

        Returns
        -------
        tuple[int, ...]
            Selected root class values.
        """
        return tuple(
            int(self._root_classes.item(row).data(Qt.ItemDataRole.UserRole))
            for row in range(self._root_classes.count())
            if self._root_classes.item(row).checkState() == Qt.CheckState.Checked
        )

    def settings(self) -> ProjectAnalysisSettings:
        """Return validated project analysis settings.

        Returns
        -------
        ProjectAnalysisSettings
            Values represented by the dialog.
        """
        return replace(
            self._settings,
            profile=str(self._profile.currentData()),
            root_class_values=self._selected_root_values(),
            pixel_size_x_mm=self._pixel_x.value(),
            pixel_size_y_mm=self._pixel_y.value(),
            calibration_source=str(self._calibration_source.currentData()),
            minimum_component_area_mm2=self._minimum_area.value(),
            timestamp_pattern=self._timestamp_pattern.text().strip(),
            timestamp_format=self._timestamp_format.text().strip() or "%Y%m%d",
            group_pattern=self._group_pattern.text().strip(),
            trend_method=str(self._trend_method.currentData()),
            trend_window=self._trend_window.value(),
        )
