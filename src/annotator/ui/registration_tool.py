"""Standalone time-series image-registration utility window."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from PySide6 import QtWidgets as Qtw
from PySide6.QtCore import Qt

from annotator.app_logging import ApplicationLogger
from annotator.i18n import tr
from annotator.project import IMAGE_EXTENSIONS
from annotator.ui.registration_preview import RegistrationPreviewDialog
from annotator.ui.screen_geometry import fit_window_to_available_screen
from rootstats.img.registration import (
    RegistrationCancelled,
    TimeSeriesRegistrationResult,
    TimeSeriesRegistrationSettings,
    export_registration_result,
    group_time_series_paths,
    register_image_paths,
)


class RegistrationTool(Qtw.QWidget):
    """Window for registering and exporting arbitrary image series.

    Parameters
    ----------
    logger:
        Application logger receiving execution and error records.
    parent:
        Optional owning Qt widget.
    """

    def __init__(self, logger: ApplicationLogger, parent: Qtw.QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        self._logger = logger
        self._results: dict[str, TimeSeriesRegistrationResult] = {}
        self._paths: dict[str, tuple[Path, ...]] = {}
        self._setup_ui()
        self.retranslate_ui()

    def _setup_ui(self) -> None:
        """Construct input, series, quality, preview, and export controls."""
        layout = Qtw.QVBoxLayout(self)
        settings_scroll = Qtw.QScrollArea(self)
        settings_scroll.setWidgetResizable(True)
        settings_scroll.setFrameShape(Qtw.QScrollArea.Shape.NoFrame)
        settings_scroll.setMinimumHeight(120)
        settings_scroll.setMaximumHeight(430)
        settings_content = Qtw.QWidget(settings_scroll)
        settings_layout = Qtw.QVBoxLayout(settings_content)

        self._input_box = Qtw.QGroupBox()
        input_form = Qtw.QFormLayout(self._input_box)
        self._source_caption = Qtw.QLabel()
        self._source_edit = Qtw.QLineEdit()
        self._source_edit.textChanged.connect(self._invalidate_results)
        self._source_browse = Qtw.QPushButton("…")
        self._source_browse.clicked.connect(lambda: self._choose_directory(self._source_edit))
        source_row = Qtw.QHBoxLayout()
        source_row.addWidget(self._source_edit)
        source_row.addWidget(self._source_browse)
        input_form.addRow(self._source_caption, source_row)
        self._recursive_check = Qtw.QCheckBox()
        self._recursive_check.toggled.connect(self._invalidate_results)
        input_form.addRow(self._recursive_check)

        self._output_caption = Qtw.QLabel()
        self._output_edit = Qtw.QLineEdit()
        self._output_browse = Qtw.QPushButton("…")
        self._output_browse.clicked.connect(lambda: self._choose_directory(self._output_edit))
        output_row = Qtw.QHBoxLayout()
        output_row.addWidget(self._output_edit)
        output_row.addWidget(self._output_browse)
        input_form.addRow(self._output_caption, output_row)

        self._group_pattern_caption = Qtw.QLabel()
        self._group_pattern_edit = Qtw.QLineEdit()
        self._group_pattern_edit.textChanged.connect(self._invalidate_results)
        self._timestamp_pattern_caption = Qtw.QLabel()
        self._timestamp_pattern_edit = Qtw.QLineEdit()
        self._timestamp_pattern_edit.textChanged.connect(self._invalidate_results)
        self._timestamp_format_caption = Qtw.QLabel()
        self._timestamp_format_edit = Qtw.QLineEdit("%Y%m%d")
        self._timestamp_format_edit.textChanged.connect(self._invalidate_results)
        input_form.addRow(self._group_pattern_caption, self._group_pattern_edit)
        input_form.addRow(self._timestamp_pattern_caption, self._timestamp_pattern_edit)
        input_form.addRow(self._timestamp_format_caption, self._timestamp_format_edit)

        self._settings_box = Qtw.QGroupBox()
        settings_form = Qtw.QFormLayout(self._settings_box)
        self._strategy_caption = Qtw.QLabel()
        self._strategy_combo = Qtw.QComboBox()
        self._strategy_combo.addItem("", "sequential")
        self._strategy_combo.addItem("", "fixed")
        self._strategy_combo.currentIndexChanged.connect(self._invalidate_results)
        settings_form.addRow(self._strategy_caption, self._strategy_combo)
        self._bidirectional_check = Qtw.QCheckBox()
        self._bidirectional_check.setChecked(True)
        self._bidirectional_check.toggled.connect(self._on_bidirectional_changed)
        settings_form.addRow(self._bidirectional_check)
        self._failure_caption = Qtw.QLabel()
        self._failure_combo = Qtw.QComboBox()
        self._failure_combo.addItem("", "exclude")
        self._failure_combo.addItem("", "stop")
        self._failure_combo.currentIndexChanged.connect(self._invalidate_results)
        settings_form.addRow(self._failure_caption, self._failure_combo)
        self._advanced_check = Qtw.QCheckBox()
        self._advanced_check.toggled.connect(self._update_advanced_visibility)
        settings_form.addRow(self._advanced_check)

        self._ecc_caption = Qtw.QLabel()
        self._ecc_spin = Qtw.QDoubleSpinBox()
        self._ecc_spin.setRange(0.0, 1.0)
        self._ecc_spin.setDecimals(3)
        self._ecc_spin.setSingleStep(0.01)
        self._ecc_spin.setValue(0.8)
        self._ecc_spin.valueChanged.connect(self._invalidate_results)
        self._translation_caption = Qtw.QLabel()
        self._translation_spin = Qtw.QDoubleSpinBox()
        self._translation_spin.setRange(0.0, 10000.0)
        self._translation_spin.setDecimals(1)
        self._translation_spin.setValue(50.0)
        self._translation_spin.valueChanged.connect(self._invalidate_results)
        self._round_trip_caption = Qtw.QLabel()
        self._round_trip_spin = Qtw.QDoubleSpinBox()
        self._round_trip_spin.setRange(0.0, 1000.0)
        self._round_trip_spin.setDecimals(2)
        self._round_trip_spin.setValue(3.0)
        self._round_trip_spin.valueChanged.connect(self._invalidate_results)
        settings_form.addRow(self._ecc_caption, self._ecc_spin)
        settings_form.addRow(self._translation_caption, self._translation_spin)
        settings_form.addRow(self._round_trip_caption, self._round_trip_spin)

        buttons = Qtw.QHBoxLayout()
        self._run_button = Qtw.QPushButton()
        self._run_button.clicked.connect(self.run)
        self._preview_button = Qtw.QPushButton()
        self._preview_button.setEnabled(False)
        self._preview_button.clicked.connect(self._show_preview)
        self._export_button = Qtw.QPushButton()
        self._export_button.setEnabled(False)
        self._export_button.clicked.connect(self._export)
        buttons.addWidget(self._run_button)
        buttons.addWidget(self._preview_button)
        buttons.addWidget(self._export_button)

        self._summary = Qtw.QLabel()
        self._summary.setWordWrap(True)
        self._quality_table = Qtw.QTableWidget(0, 9)
        self._quality_table.setEditTriggers(Qtw.QAbstractItemView.EditTrigger.NoEditTriggers)
        self._quality_table.setAlternatingRowColors(True)

        settings_layout.addWidget(self._input_box)
        settings_layout.addWidget(self._settings_box)
        settings_scroll.setWidget(settings_content)
        layout.addWidget(settings_scroll)
        layout.addLayout(buttons)
        layout.addWidget(self._summary)
        layout.addWidget(self._quality_table, stretch=1)
        fit_window_to_available_screen(self, 1180, 720, minimum_width=560, minimum_height=400, screen_fraction=0.9)
        self._update_advanced_visibility()

    def retranslate_ui(self) -> None:
        """Apply the current application language to all visible controls."""
        self.setWindowTitle(tr("registration_tool_title"))
        self._input_box.setTitle(tr("registration_input_settings"))
        self._source_caption.setText(tr("registration_source_directory"))
        self._recursive_check.setText(tr("include_subdirectories"))
        self._output_caption.setText(tr("registration_output_directory"))
        self._group_pattern_caption.setText(tr("group_pattern"))
        self._timestamp_pattern_caption.setText(tr("timestamp_pattern"))
        self._timestamp_format_caption.setText(tr("timestamp_format"))
        self._settings_box.setTitle(tr("registration_quality_settings"))
        self._strategy_caption.setText(tr("registration_strategy"))
        self._strategy_combo.setItemText(0, tr("registration_strategy_sequential"))
        self._strategy_combo.setItemText(1, tr("registration_strategy_fixed"))
        self._bidirectional_check.setText(tr("bidirectional_quality_check"))
        self._failure_caption.setText(tr("registration_failure_policy"))
        self._failure_combo.setItemText(0, tr("registration_failure_exclude"))
        self._failure_combo.setItemText(1, tr("registration_failure_stop"))
        self._advanced_check.setText(tr("show_advanced_quality_settings"))
        self._ecc_caption.setText(tr("minimum_ecc_score"))
        self._translation_caption.setText(tr("maximum_translation_px"))
        self._round_trip_caption.setText(tr("maximum_round_trip_error_px"))
        self._run_button.setText(tr("prepare_registration"))
        self._preview_button.setText(tr("registration_preview"))
        self._export_button.setText(tr("export_registration_results"))
        self._quality_table.setHorizontalHeaderLabels(
            [
                tr("series_group"),
                tr("image"),
                tr("registration_reference"),
                tr("ecc_score"),
                tr("translation_px"),
                tr("rotation_degrees"),
                tr("scale"),
                tr("round_trip_error_px"),
                tr("status"),
            ]
        )
        self._group_pattern_edit.setToolTip(tr("tooltip_group_pattern"))
        self._timestamp_pattern_edit.setToolTip(tr("tooltip_timestamp_pattern"))
        self._timestamp_format_edit.setToolTip(tr("tooltip_timestamp_format"))
        self._strategy_combo.setToolTip(tr("tooltip_registration_strategy"))
        self._bidirectional_check.setToolTip(tr("tooltip_bidirectional_quality_check"))
        self._failure_combo.setToolTip(tr("tooltip_registration_failure_policy"))
        self._ecc_spin.setToolTip(tr("tooltip_minimum_ecc_score"))
        self._translation_spin.setToolTip(tr("tooltip_maximum_translation_px"))
        self._round_trip_spin.setToolTip(tr("tooltip_maximum_round_trip_error_px"))

    def set_source_directory(self, directory: str | Path) -> None:
        """Set the source directory when the field is currently empty.

        Parameters
        ----------
        directory:
            Suggested image directory, typically from the active project.
        """
        if not self._source_edit.text().strip():
            self._source_edit.setText(str(directory))

    def _choose_directory(self, target: Qtw.QLineEdit) -> None:
        """Select a directory and assign it to an input control.

        Parameters
        ----------
        target:
            Line edit receiving the selected directory.
        """
        start = target.text().strip() or str(Path.cwd())
        selected = Qtw.QFileDialog.getExistingDirectory(self, tr("select_directory"), start)
        if selected:
            target.setText(selected)

    def _discover_paths(self) -> tuple[Path, ...]:
        """Find supported image files below the selected source.

        Returns
        -------
        tuple[pathlib.Path, ...]
            Supported image files.

        Raises
        ------
        ValueError
            If the source directory is invalid or contains no images.
        """
        source = Path(self._source_edit.text().strip())
        if not source.is_dir():
            raise ValueError(tr("registration_invalid_source"))
        candidates = source.rglob("*") if self._recursive_check.isChecked() else source.glob("*")
        paths = tuple(path for path in candidates if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
        if not paths:
            raise ValueError(tr("registration_no_images"))
        return paths

    def _settings(self) -> TimeSeriesRegistrationSettings:
        """Build reusable registration settings from the form.

        Returns
        -------
        TimeSeriesRegistrationSettings
            Validated registration settings.
        """
        return TimeSeriesRegistrationSettings(
            strategy=str(self._strategy_combo.currentData()),
            failure_policy=str(self._failure_combo.currentData()),
            bidirectional_check=self._bidirectional_check.isChecked(),
            min_ecc_score=self._ecc_spin.value(),
            max_translation_px=self._translation_spin.value(),
            max_bidirectional_error_px=self._round_trip_spin.value(),
        )

    def run(self) -> None:
        """Register all discovered series and display quality diagnostics."""
        try:
            paths = self._discover_paths()
            grouped = group_time_series_paths(
                paths,
                group_pattern=self._group_pattern_edit.text().strip(),
                timestamp_pattern=self._timestamp_pattern_edit.text().strip(),
                timestamp_format=self._timestamp_format_edit.text().strip() or "%Y%m%d",
            )
            settings = self._settings()
            total = sum(len(series_paths) for series_paths in grouped.values())
            progress = Qtw.QProgressDialog(tr("registration_progress"), tr("cancel"), 0, total, self)
            progress.setWindowTitle(tr("registration_tool_title"))
            progress.setWindowModality(Qt.WindowModality.WindowModal)
            progress.setMinimumDuration(250)
            completed_before = 0
            results: dict[str, TimeSeriesRegistrationResult] = {}
            try:
                for group, series_paths in grouped.items():

                    def update_progress(done: int, _total: int, name: str, *, offset: int = completed_before) -> None:
                        """Update progress after one image.

                        Parameters
                        ----------
                        done:
                            Completed images in the current series.
                        _total:
                            Total images in the current series.
                        name:
                            Current image filename.
                        offset:
                            Images completed in preceding series.
                        """
                        progress.setValue(offset + done)
                        progress.setLabelText(tr("registration_progress_detail", group=group, name=name))
                        Qtw.QApplication.processEvents()

                    results[group] = register_image_paths(
                        series_paths,
                        settings=settings,
                        progress_callback=update_progress,
                        cancel_callback=progress.wasCanceled,
                    )
                    completed_before += len(series_paths)
                progress.setValue(total)
            finally:
                progress.close()
            self._results = results
            self._paths = grouped
            self._populate_quality()
            self._preview_button.setEnabled(True)
            self._export_button.setEnabled(True)
            self._logger.info(
                f"Standalone image registration completed: source={self._source_edit.text().strip()}, "
                f"series={len(results)}, images={total}, settings={settings.to_dict()}"
            )
        except RegistrationCancelled:
            self._logger.info("Standalone image registration was cancelled")
            self._show_warning(tr("registration_cancelled"))
        except Exception as exc:
            self._logger.error("Standalone image registration failed", exc)
            Qtw.QMessageBox.critical(self, tr("registration_tool_title"), str(exc))

    def _populate_quality(self) -> None:
        """Render all frame quality measurements in the result table."""
        rows = [(group, result, frame) for group, result in self._results.items() for frame in result.frames]
        self._quality_table.setRowCount(len(rows))
        for row, (group, result, frame) in enumerate(rows):
            if frame.index == 0:
                status = tr("registration_status_reference")
            elif frame.included:
                status = tr("registration_status_included")
            elif frame.is_error:
                status = tr("registration_status_error")
            else:
                status = tr("registration_status_excluded")
            values: tuple[Any, ...] = (
                group,
                frame.name,
                result.frames[frame.reference_index].name,
                f"{frame.ecc_score:.4f}",
                f"({frame.translation_x:.2f}, {frame.translation_y:.2f})",
                f"{frame.rotation_degrees:.3f}",
                f"({frame.scale_x:.5f}, {frame.scale_y:.5f})",
                "-" if not np.isfinite(frame.bidirectional_error_px) else f"{frame.bidirectional_error_px:.3f}",
                status,
            )
            for column, value in enumerate(values):
                self._quality_table.setItem(row, column, Qtw.QTableWidgetItem(str(value)))
        included = sum(len(result.included_indices) for result in self._results.values())
        total = sum(len(result.frames) for result in self._results.values())
        minimum_common = min((result.common_area_ratio for result in self._results.values()), default=0.0)
        self._summary.setText(
            tr(
                "registration_summary",
                series=len(self._results),
                included=included,
                excluded=total - included,
                common=f"{minimum_common * 100:.2f}",
            )
        )

    def _show_preview(self) -> None:
        """Open the shared visual registration preview."""
        if self._results:
            series = {group: (self._paths[group], result) for group, result in self._results.items()}
            RegistrationPreviewDialog(series, self).exec()

    def _export(self) -> None:
        """Export aligned images, valid masks, and quality metadata."""
        if not self._results:
            return
        output_text = self._output_edit.text().strip()
        if not output_text:
            self._show_warning(tr("registration_output_required"))
            return
        output_root = Path(output_text)
        destinations = {
            group: output_root / f"{index:03d}_{re.sub(r'[^0-9A-Za-z_.-]+', '_', group).strip('_') or 'series'}"
            for index, group in enumerate(self._results, start=1)
        }
        overwrite = False
        if any(destination.exists() and any(destination.iterdir()) for destination in destinations.values()):
            answer = Qtw.QMessageBox.question(
                self,
                tr("export_registration_results"),
                tr("registration_output_overwrite_confirmation"),
                Qtw.QMessageBox.StandardButton.Yes | Qtw.QMessageBox.StandardButton.No,
                Qtw.QMessageBox.StandardButton.No,
            )
            if answer != Qtw.QMessageBox.StandardButton.Yes:
                return
            overwrite = True
        try:
            file_count = 0
            for group, result in self._results.items():
                exported = export_registration_result(
                    result,
                    self._paths[group],
                    destinations[group],
                    overwrite=overwrite,
                )
                file_count += len(exported.files)
            self._logger.info(f"Standalone image registration exported: series={len(destinations)}, files={file_count}, path={output_root}")
            Qtw.QMessageBox.information(
                self,
                tr("registration_tool_title"),
                tr("registration_export_complete", series=len(destinations), files=file_count, path=output_root),
            )
        except Exception as exc:
            self._logger.error("Standalone registration export failed", exc)
            Qtw.QMessageBox.critical(self, tr("registration_export_error"), str(exc))

    def _on_bidirectional_changed(self, *_args) -> None:
        """Refresh dependent controls and invalidate stale results."""
        self._round_trip_spin.setEnabled(self._bidirectional_check.isChecked())
        self._invalidate_results()

    def _update_advanced_visibility(self, *_args) -> None:
        """Hide specialist quality thresholds by default."""
        visible = self._advanced_check.isChecked()
        for widget in (
            self._ecc_caption,
            self._ecc_spin,
            self._translation_caption,
            self._translation_spin,
            self._round_trip_caption,
            self._round_trip_spin,
        ):
            widget.setHidden(not visible)

    def _invalidate_results(self, *_args) -> None:
        """Clear results after any input or registration setting changes."""
        self._results.clear()
        self._paths.clear()
        self._summary.clear()
        self._quality_table.setRowCount(0)
        self._preview_button.setEnabled(False)
        self._export_button.setEnabled(False)

    def _show_warning(self, message: str) -> None:
        """Display a localized non-fatal validation message.

        Parameters
        ----------
        message:
            Warning text.
        """
        Qtw.QMessageBox.warning(self, tr("registration_tool_title"), message)
