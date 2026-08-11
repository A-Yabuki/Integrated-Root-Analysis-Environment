"""Project-level probability-field refinement settings dialog."""

from __future__ import annotations

from dataclasses import replace

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from annotator.classes import ClassDefinition
from annotator.i18n import tr
from rootstats.ml.run.probability_refinement import (
    ProbabilityFieldRefinementSettings,
    reconcile_probability_refinement_settings,
)


class ProbabilityRefinementSettingsDialog(QDialog):
    """Edit probability-field refinement independently for each class.

    Parameters
    ----------
    classes:
        Current project class definitions.
    settings:
        Initial project refinement settings.
    calibrated:
        Whether verified physical pixel dimensions are available.
    parent:
        Optional owning widget.
    """

    def __init__(
        self,
        classes: list[ClassDefinition],
        settings: ProbabilityFieldRefinementSettings,
        calibrated: bool,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._classes = list(classes)
        values = tuple(item.value for item in self._classes)
        background = next((item.value for item in self._classes if item.value == 0), values[0])
        ignored = tuple(item.value for item in self._classes if item.ignore)
        reconciled = reconcile_probability_refinement_settings(settings, values, background, ignored)
        self._settings_by_value = {item.class_value: item for item in reconciled.classes}
        self._background_value = background
        self._ignore_values = ignored
        self._calibrated = calibrated
        self._current_class_value: int | None = None
        self._loading = False

        self.setModal(True)
        self.setWindowTitle(tr("probability_refinement_settings"))
        layout = QVBoxLayout(self)
        explanation = QLabel(tr("probability_refinement_description"))
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        form = QFormLayout()
        layout.addLayout(form)
        self._class_combo = QComboBox()
        for item in self._classes:
            suffix = tr("refinement_protected_class") if item.value == background or item.ignore else ""
            self._class_combo.addItem(f"{item.name} ({item.value}) {suffix}".strip(), item.value)
        self._class_combo.currentIndexChanged.connect(self._class_changed)
        form.addRow(tr("refinement_class"), self._class_combo)

        self._enabled = QCheckBox(tr("refinement_enabled"))
        form.addRow(self._enabled)
        self._high = self._probability_spin()
        self._grow = self._probability_spin()
        self._floor = self._probability_spin()
        self._local_k = self._float_spin(0.0, 10.0, 0.1, 3)
        self._competition = self._probability_spin()
        self._radius_px = QSpinBox()
        self._radius_px.setRange(1, 4096)
        self._radius_mm = self._float_spin(0.0, 1_000_000.0, 0.01, 6)
        self._minimum_pixels = QSpinBox()
        self._minimum_pixels.setRange(0, 2_147_483_647)
        self._minimum_area = self._float_spin(0.0, 1_000_000_000.0, 0.01, 8)

        form.addRow(tr("refinement_high_threshold"), self._high)
        form.addRow(tr("refinement_grow_threshold"), self._grow)
        form.addRow(tr("refinement_absolute_floor"), self._floor)
        form.addRow(tr("refinement_local_k"), self._local_k)
        form.addRow(tr("refinement_competition_tolerance"), self._competition)
        form.addRow(tr("refinement_local_radius_px"), self._radius_px)
        form.addRow(tr("refinement_local_radius_mm"), self._radius_mm)
        form.addRow(tr("refinement_minimum_pixels"), self._minimum_pixels)
        form.addRow(tr("refinement_minimum_area_mm2"), self._minimum_area)

        self._physical_status = QLabel(
            tr("refinement_physical_enabled") if calibrated else tr("refinement_physical_disabled")
        )
        self._physical_status.setWordWrap(True)
        layout.addWidget(self._physical_status)
        self._radius_mm.setEnabled(calibrated)
        self._minimum_area.setEnabled(calibrated)
        self._apply_tooltips()

        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)
        if self._class_combo.count():
            self._class_changed(0)

    @staticmethod
    def _probability_spin() -> QDoubleSpinBox:
        """Create a zero-to-one probability control.

        Returns
        -------
        QDoubleSpinBox
            Configured probability spin box.
        """
        return ProbabilityRefinementSettingsDialog._float_spin(0.0, 1.0, 0.01, 3)

    @staticmethod
    def _float_spin(minimum: float, maximum: float, step: float, decimals: int) -> QDoubleSpinBox:
        """Create a floating-point setting control.

        Parameters
        ----------
        minimum, maximum:
            Inclusive value range.
        step:
            Keyboard and button increment.
        decimals:
            Display precision.

        Returns
        -------
        QDoubleSpinBox
            Configured control.
        """
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setSingleStep(step)
        spin.setDecimals(decimals)
        return spin

    def _apply_tooltips(self) -> None:
        """Attach localized explanations to every algorithm parameter."""
        controls = {
            self._enabled: "tooltip_refinement_enabled",
            self._high: "tooltip_refinement_high_threshold",
            self._grow: "tooltip_refinement_grow_threshold",
            self._floor: "tooltip_refinement_absolute_floor",
            self._local_k: "tooltip_refinement_local_k",
            self._competition: "tooltip_refinement_competition_tolerance",
            self._radius_px: "tooltip_refinement_local_radius_px",
            self._radius_mm: "tooltip_refinement_local_radius_mm",
            self._minimum_pixels: "tooltip_refinement_minimum_pixels",
            self._minimum_area: "tooltip_refinement_minimum_area_mm2",
        }
        for control, key in controls.items():
            control.setToolTip(tr(key))

    def _class_changed(self, _index: int) -> None:
        """Store the old class and load controls for the selected class."""
        if self._current_class_value is not None:
            self._store_current()
        value = self._class_combo.currentData()
        if value is None:
            return
        self._current_class_value = int(value)
        self._load_current()

    def _load_current(self) -> None:
        """Load the selected class setting into editor controls."""
        if self._current_class_value is None:
            return
        setting = self._settings_by_value[self._current_class_value]
        self._loading = True
        self._enabled.setChecked(setting.enabled)
        self._high.setValue(setting.high_threshold)
        self._grow.setValue(setting.grow_threshold)
        self._floor.setValue(setting.absolute_floor)
        self._local_k.setValue(setting.local_k)
        self._competition.setValue(setting.competition_tolerance)
        self._radius_px.setValue(setting.local_radius_px)
        self._radius_mm.setValue(setting.local_radius_mm or 0.0)
        self._minimum_pixels.setValue(setting.minimum_component_pixels)
        self._minimum_area.setValue(setting.minimum_component_area_mm2 or 0.0)
        protected = self._current_class_value == self._background_value or self._current_class_value in self._ignore_values
        self._enabled.setEnabled(not protected)
        self._loading = False

    def _store_current(self) -> None:
        """Copy editor values into the selected immutable setting."""
        if self._loading or self._current_class_value is None:
            return
        current = self._settings_by_value[self._current_class_value]
        protected = self._current_class_value == self._background_value or self._current_class_value in self._ignore_values
        self._settings_by_value[self._current_class_value] = replace(
            current,
            enabled=self._enabled.isChecked() and not protected,
            high_threshold=self._high.value(),
            grow_threshold=self._grow.value(),
            absolute_floor=self._floor.value(),
            local_k=self._local_k.value(),
            competition_tolerance=self._competition.value(),
            local_radius_px=self._radius_px.value(),
            local_radius_mm=self._radius_mm.value() if self._calibrated and self._radius_mm.value() > 0 else None,
            minimum_component_pixels=self._minimum_pixels.value(),
            minimum_component_area_mm2=(
                self._minimum_area.value() if self._calibrated and self._minimum_area.value() > 0 else None
            ),
        )

    def _accept_if_valid(self) -> None:
        """Validate cross-field threshold ordering before accepting."""
        self._store_current()
        try:
            self.settings()
        except ValueError as exc:
            QMessageBox.warning(self, tr("probability_refinement_settings"), str(exc))
            return
        self.accept()

    def settings(self) -> ProbabilityFieldRefinementSettings:
        """Return validated settings represented by the dialog.

        Returns
        -------
        ProbabilityFieldRefinementSettings
            Class settings in current project class order.
        """
        self._store_current()
        ordered = tuple(self._settings_by_value[item.value] for item in self._classes)
        return ProbabilityFieldRefinementSettings(
            classes=ordered,
            background_value=self._background_value,
            ignore_values=self._ignore_values,
        )


class RefinementTuningImageDialog(QDialog):
    """Select labeled images reserved for refinement parameter tuning.

    Parameters
    ----------
    image_names:
        Available labeled image filenames.
    selected_names:
        Previously reserved filenames.
    parent:
        Optional owning widget.
    """

    def __init__(
        self,
        image_names: list[str],
        selected_names: tuple[str, ...] = (),
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self.setModal(True)
        self.setWindowTitle(tr("refinement_tuning_images"))
        layout = QVBoxLayout(self)
        explanation = QLabel(tr("refinement_tuning_description"))
        explanation.setWordWrap(True)
        layout.addWidget(explanation)
        self._list = QListWidget()
        selected = set(selected_names)
        for name in image_names:
            item = QListWidgetItem(name)
            item.setData(Qt.ItemDataRole.UserRole, name)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if name in selected else Qt.CheckState.Unchecked)
            self._list.addItem(item)
        layout.addWidget(self._list)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept_if_selected)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _accept_if_selected(self) -> None:
        """Require at least one tuning image."""
        if not self.selected_names():
            QMessageBox.information(self, tr("refinement_tuning_images"), tr("refinement_tuning_required"))
            return
        self.accept()

    def selected_names(self) -> tuple[str, ...]:
        """Return checked image filenames.

        Returns
        -------
        tuple[str, ...]
            Selected names in project order.
        """
        return tuple(
            str(self._list.item(row).data(Qt.ItemDataRole.UserRole))
            for row in range(self._list.count())
            if self._list.item(row).checkState() == Qt.CheckState.Checked
        )
