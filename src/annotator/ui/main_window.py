from __future__ import annotations

from collections.abc import Iterator
from copy import deepcopy
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PySide6.QtCore import QProcess, QSize, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QIcon, QKeySequence, QPixmap
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListView,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPlainTextEdit,
    QProgressDialog,
    QPushButton,
    QRadioButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTableWidget,
    QTableWidgetItem,
    QTabWidget,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from annotator.app_logging import ApplicationLogger
from annotator.classes import ClassDefinition, load_classes
from annotator.i18n import current_language, set_language, tr
from annotator.mask_ops import ToolKind, copy_mask_from_previous
from annotator.project import IMAGE_EXTENSIONS, AnnotationProject
from annotator.project_registry import ProjectAnalysisSettings, ProjectProfile, ProjectRegistry
from annotator.script_plugins import ScriptInvocation, ScriptPlugin, ScriptPluginRegistry, create_invocation
from annotator.ui.analysis_settings import AnalysisSettingsDialog
from annotator.ui.canvas import AnnotationCanvas
from annotator.ui.class_editor import ClassEditorDialog
from annotator.ui.model_settings import ModelExportDialog, ModelSettingsDialog, ModelStructureDialog
from annotator.ui.preprocessing_settings import PreprocessingSettingsDialog
from annotator.ui.probability_viewer import ProbabilityMapViewer, viridis_legend_pixmap
from annotator.ui.refinement_settings import ProbabilityRefinementSettingsDialog, RefinementTuningImageDialog
from annotator.ui.registration_preview import RegistrationPreviewDialog
from rootstats.analysis.core import SpatialCalibration
from rootstats.img.registration import (
    RegistrationCancelled,
    TimeSeriesRegistrationResult,
    TimeSeriesRegistrationSettings,
    export_registration_result,
    group_time_series_paths,
    register_image_paths,
)
from rootstats.ml.container.checkpoint import CheckPoint, CheckpointInspection
from rootstats.ml.container.meta import OversamplingSetting, TaskKind, TrainingStartMode
from rootstats.ml.run.inference import SegmentationInferenceResult
from rootstats.ml.run.probability_refinement import (
    ProbabilityFieldRefinementSettings,
    RefinementTuningSample,
    SegmentationRefinementResult,
    default_probability_refinement_settings,
    probability_refinement_digest,
    probability_refinement_maps,
    probability_refinement_settings_digest,
    propose_probability_refinement_settings,
    reconcile_probability_refinement_settings,
    refine_segmentation_probabilities,
)
from rootstats.ui.components.notif import QtUpdateNotifier
from rootstats.ui.components.thumbnail import ThumbnailCache
from rootstats.ui.widgets.graph_viewer import GraphViewer, OnlineLineChart
from rootstats.utils.cache import DiskCacheManager


class MainWindow(QMainWindow):
    """Main window for the integrated annotation and model workflow.

    Parameters
    ----------
    base_dir:
        Application directory containing configuration, models, and logs.
    logger:
        Application logger used for user and background operations.
    """

    def __init__(self, base_dir: Path, logger: ApplicationLogger) -> None:
        super().__init__()
        self._base_dir = base_dir
        self._logger = logger
        self._project: AnnotationProject | None = None
        self._project_registry = ProjectRegistry(base_dir / "config")
        self._project_form_classes: list[ClassDefinition] = []
        self._project_analysis_settings = ProjectAnalysisSettings(profile="fine_root")
        self._project_refinement_settings = ProbabilityFieldRefinementSettings()
        self._refinement_tuning_images: tuple[str, ...] = ()
        self._current_index = -1
        self._dirty = False
        self._clean_mask: np.ndarray | None = None
        self._previous_mask = None
        self._inference_assistant: Any | None = None
        self._script_registry = ScriptPluginRegistry(base_dir / "config")
        self._active_script_process: QProcess | None = None
        self._active_script_invocation: ScriptInvocation | None = None
        self._script_timeout_timer: QTimer | None = None
        self._script_timed_out = False
        self._crop_tool: Any | None = None
        self._registration_tool: Any | None = None
        self._training_runner: Any | None = None
        self._training_hooks: Any | None = None
        self._training_output_dir: Path | None = None
        self._training_poll_timer: QTimer | None = None
        self._training_settings = self._default_training_settings()
        self._training_mode_settings: dict[TrainingStartMode, dict[str, Any]] = {
            TrainingStartMode.new: deepcopy(self._training_settings)
        }
        self._training_progress_csv: Path | None = None
        self._training_start_mode = TrainingStartMode.new
        self._training_checkpoint_path: Path | None = None
        self._training_checkpoint_inspection: CheckpointInspection | None = None
        self._training_last_resume_checkpoint: Path | None = None
        self._training_last_recommended_checkpoint: Path | None = None
        self._inference_previews: dict[int, np.ndarray] = {}
        self._evaluation_result: Any | None = None
        self._evaluation_refined_result: Any | None = None
        self._inference_statistics_result: Any | None = None
        self._model_prediction_cache = DiskCacheManager(base_dir / ".model_prediction_cache", cleanup_on_exit=True)
        self._model_prediction_cache.clear_cache()
        self._evaluation_prediction_indices: tuple[int, ...] = ()
        self._statistics_prediction_indices: tuple[int, ...] = ()
        self._last_model_prediction_indices: tuple[int, ...] = ()
        self._current_probability_result: SegmentationInferenceResult | None = None
        self._current_probability_refinement: SegmentationRefinementResult | None = None
        self._current_probability_index = -1
        self._analysis_result: Any | None = None
        self._analysis_result_kind: str | None = None
        self._analysis_result_source: str | None = None
        self._analysis_registration_results: dict[str, TimeSeriesRegistrationResult] = {}
        self._analysis_registration_paths: dict[str, tuple[Path, ...]] = {}
        self._analysis_registration_signature: tuple[Any, ...] | None = None
        self._thumbnail_cache = ThumbnailCache(str(base_dir / ".thumbnail_cache"))

        self._canvas = AnnotationCanvas()
        self._canvas.mask_changed.connect(self._on_mask_changed)

        self._file_list = QListWidget()
        self._file_list.currentRowChanged.connect(self._on_file_selected)
        self._thumbnail_check = QCheckBox()
        self._thumbnail_check.toggled.connect(self._set_thumbnail_view)

        self._class_list = QListWidget()
        self._class_list.currentRowChanged.connect(self._on_class_selected)

        self._brush_spin = QSpinBox()
        self._brush_spin.setRange(1, 128)
        self._brush_spin.setValue(8)
        self._brush_spin.valueChanged.connect(self._canvas.set_brush_radius)

        self._tolerance_spin = QSpinBox()
        self._tolerance_spin.setRange(0, 120)
        self._tolerance_spin.setValue(20)
        self._tolerance_spin.valueChanged.connect(self._canvas.set_tolerance)

        self._overlay_check = QCheckBox()
        self._overlay_check.setChecked(True)
        self._overlay_check.toggled.connect(self._canvas.set_overlay_visible)

        self._alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self._alpha_slider.setRange(5, 90)
        self._alpha_slider.setValue(45)
        self._alpha_slider.valueChanged.connect(lambda value: self._canvas.set_overlay_alpha(value / 100))

        self._progress_label = QLabel()
        self._image_label = QLabel("-")

        self._build_layout()
        self._canvas.status_message.connect(self.statusBar().showMessage)
        self._build_actions()
        self._canvas.history_changed.connect(self._update_history_actions)
        self._build_toolbar()
        self._build_shortcuts()
        self._retranslate_ui()
        self._try_load_default_project()

    def _build_layout(self) -> None:
        """Assemble the top-level workspaces and annotation canvas layout."""
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        self._project_box = QGroupBox()
        project_form = QFormLayout(self._project_box)
        self._status_caption = QLabel()
        self._current_image_caption = QLabel()
        project_form.addRow(self._status_caption, self._progress_label)
        project_form.addRow(self._current_image_caption, self._image_label)

        self._tool_box = QGroupBox()
        tool_form = QFormLayout(self._tool_box)
        self._brush_radius_caption = QLabel()
        self._tolerance_caption = QLabel()
        self._overlay_opacity_caption = QLabel()
        tool_form.addRow(self._brush_radius_caption, self._brush_spin)
        tool_form.addRow(self._tolerance_caption, self._tolerance_spin)
        tool_form.addRow(self._overlay_check)
        tool_form.addRow(self._overlay_opacity_caption, self._alpha_slider)

        self._class_box = QGroupBox()
        class_layout = QVBoxLayout(self._class_box)
        class_layout.addWidget(self._class_list)

        self._file_box = QGroupBox()
        file_layout = QVBoxLayout(self._file_box)
        file_layout.addWidget(self._thumbnail_check)
        file_layout.addWidget(self._file_list)

        left_layout.addWidget(self._project_box)
        left_layout.addWidget(self._tool_box)
        left_layout.addWidget(self._class_box)
        left_layout.addWidget(self._file_box, stretch=1)

        splitter = QSplitter()
        splitter.addWidget(left_panel)
        splitter.addWidget(self._canvas)
        splitter.setStretchFactor(1, 1)

        self._workspace_tabs = QTabWidget()
        self._project_workspace = self._build_project_workspace()
        self._training_workspace = self._build_training_workspace()
        self._inference_workspace = self._build_inference_workspace()
        self._analysis_workspace = self._build_analysis_workspace()
        self._workspace_tabs.addTab(self._project_workspace, "")
        self._workspace_tabs.addTab(self._inference_workspace, "")
        self._workspace_tabs.addTab(splitter, "")
        self._workspace_tabs.addTab(self._training_workspace, "")
        self._workspace_tabs.addTab(self._analysis_workspace, "")
        self.setCentralWidget(self._workspace_tabs)
        self.setStatusBar(QStatusBar())

    def _build_project_workspace(self) -> QWidget:
        """Construct the project-management page.

        Returns
        -------
        QWidget
            Configured project page.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        self._saved_projects_box = QGroupBox()
        saved_layout = QVBoxLayout(self._saved_projects_box)
        self._project_selector = QComboBox()
        self._project_load_button = QPushButton()
        self._project_load_button.clicked.connect(self._load_selected_project)
        self._project_new_button = QPushButton()
        self._project_new_button.clicked.connect(self._new_project)
        self._project_delete_button = QPushButton()
        self._project_delete_button.clicked.connect(self._delete_selected_project)
        saved_layout.addWidget(self._project_selector)
        saved_layout.addWidget(self._project_load_button)
        saved_layout.addWidget(self._project_new_button)
        saved_layout.addWidget(self._project_delete_button)

        self._project_settings_box = QGroupBox()
        form = QFormLayout(self._project_settings_box)
        self._project_name_edit = QLineEdit()
        self._project_image_dir_edit = QLineEdit()
        self._project_label_dir_edit = QLineEdit()
        self._project_image_browse_button = QPushButton("…")
        self._project_image_browse_button.clicked.connect(lambda: self._choose_project_directory(self._project_image_dir_edit))
        self._project_label_browse_button = QPushButton("…")
        self._project_label_browse_button.clicked.connect(lambda: self._choose_project_directory(self._project_label_dir_edit))
        self._project_classes_summary = QLabel()
        self._project_edit_classes_button = QPushButton()
        self._project_edit_classes_button.clicked.connect(self._edit_project_classes)
        self._project_analysis_profile_combo = QComboBox()
        self._project_analysis_profile_combo.addItem("", "fine_root")
        self._project_analysis_profile_combo.addItem("", "generic")
        self._project_analysis_profile_combo.currentIndexChanged.connect(self._on_analysis_profile_changed)
        self._project_analysis_settings_button = QPushButton()
        self._project_analysis_settings_button.clicked.connect(self._edit_analysis_settings)
        self._project_refinement_summary = QLabel()
        self._project_refinement_settings_button = QPushButton()
        self._project_refinement_settings_button.clicked.connect(self._edit_refinement_settings)
        self._project_save_button = QPushButton()
        self._project_save_button.clicked.connect(self._save_project_profile)
        self._project_active_status = QLabel()
        self._project_name_caption = QLabel()
        self._project_image_dir_caption = QLabel()
        self._project_label_dir_caption = QLabel()
        self._project_classes_caption = QLabel()
        self._project_analysis_profile_caption = QLabel()
        self._project_refinement_caption = QLabel()
        image_row = QHBoxLayout()
        image_row.addWidget(self._project_image_dir_edit)
        image_row.addWidget(self._project_image_browse_button)
        label_row = QHBoxLayout()
        label_row.addWidget(self._project_label_dir_edit)
        label_row.addWidget(self._project_label_browse_button)
        class_row = QHBoxLayout()
        class_row.addWidget(self._project_classes_summary)
        class_row.addWidget(self._project_edit_classes_button)
        analysis_row = QHBoxLayout()
        analysis_row.addWidget(self._project_analysis_profile_combo)
        analysis_row.addWidget(self._project_analysis_settings_button)
        refinement_row = QHBoxLayout()
        refinement_row.addWidget(self._project_refinement_summary, stretch=1)
        refinement_row.addWidget(self._project_refinement_settings_button)
        form.addRow(self._project_name_caption, self._project_name_edit)
        form.addRow(self._project_image_dir_caption, image_row)
        form.addRow(self._project_label_dir_caption, label_row)
        form.addRow(self._project_classes_caption, class_row)
        form.addRow(self._project_analysis_profile_caption, analysis_row)
        form.addRow(self._project_refinement_caption, refinement_row)
        layout.addWidget(self._saved_projects_box)
        layout.addWidget(self._project_settings_box)
        layout.addWidget(self._project_save_button)
        layout.addWidget(self._project_active_status)
        layout.addStretch(1)
        return page

    def _build_training_workspace(self) -> QWidget:
        """Construct the model-training page.

        Returns
        -------
        QWidget
            Configured training page.
        """
        page = QWidget()
        layout = QVBoxLayout(page)

        self._training_method_box = QGroupBox()
        method_layout = QHBoxLayout(self._training_method_box)
        self._training_mode_group = QButtonGroup(self)
        self._training_mode_buttons: dict[TrainingStartMode, QRadioButton] = {}
        self._training_mode_descriptions: dict[TrainingStartMode, QLabel] = {}
        for mode in (
            TrainingStartMode.new,
            TrainingStartMode.exact_resume,
            TrainingStartMode.warm_start,
        ):
            card = QFrame()
            card.setFrameShape(QFrame.Shape.StyledPanel)
            card_layout = QVBoxLayout(card)
            button = QRadioButton()
            description = QLabel()
            description.setWordWrap(True)
            card_layout.addWidget(button)
            card_layout.addWidget(description)
            card_layout.addStretch(1)
            method_layout.addWidget(card, stretch=1)
            self._training_mode_group.addButton(button)
            self._training_mode_buttons[mode] = button
            self._training_mode_descriptions[mode] = description
            button.toggled.connect(
                lambda checked, selected_mode=mode: self._on_training_mode_toggled(selected_mode, checked)
            )
        layout.addWidget(self._training_method_box)

        self._training_checkpoint_box = QGroupBox()
        checkpoint_form = QFormLayout(self._training_checkpoint_box)
        self._training_checkpoint_edit = QLineEdit()
        self._training_checkpoint_edit.editingFinished.connect(self._load_training_checkpoint_from_edit)
        self._training_checkpoint_browse_button = QPushButton("…")
        self._training_checkpoint_browse_button.clicked.connect(self._browse_training_checkpoint)
        checkpoint_row = QHBoxLayout()
        checkpoint_row.addWidget(self._training_checkpoint_edit, stretch=1)
        checkpoint_row.addWidget(self._training_checkpoint_browse_button)
        self._training_checkpoint_caption = QLabel()
        self._training_checkpoint_summary = QLabel()
        self._training_checkpoint_summary.setWordWrap(True)
        self._training_checkpoint_compatibility = QLabel()
        self._training_checkpoint_compatibility.setWordWrap(True)
        self._training_switch_warm_button = QPushButton()
        self._training_switch_warm_button.clicked.connect(
            lambda: self._set_training_mode(TrainingStartMode.warm_start)
        )
        checkpoint_form.addRow(self._training_checkpoint_caption, checkpoint_row)
        checkpoint_form.addRow(self._training_checkpoint_summary)
        checkpoint_form.addRow(self._training_checkpoint_compatibility)
        checkpoint_form.addRow(self._training_switch_warm_button)
        layout.addWidget(self._training_checkpoint_box)

        self._training_box = QGroupBox()
        training_form = QFormLayout(self._training_box)
        self._training_model_combo = QComboBox()
        self._training_model_combo.addItem("DeepLabV3+", "deeplabv3+")
        self._training_model_combo.addItem("U-Net", "unet")
        self._training_model_combo.addItem("ViT", "vit")
        self._training_model_combo.currentIndexChanged.connect(self._training_model_changed)
        self._training_epochs_spin = QSpinBox()
        self._training_epochs_spin.setRange(1, 10_000)
        self._training_epochs_spin.setValue(50)
        self._training_epochs_spin.valueChanged.connect(lambda _value: self._refresh_training_mode_ui())
        self._training_model_caption = QLabel()
        self._training_epochs_caption = QLabel()
        training_form.addRow(self._training_model_caption, self._training_model_combo)
        training_form.addRow(self._training_epochs_caption, self._training_epochs_spin)
        self._training_epoch_projection = QLabel()
        self._training_epoch_projection.setWordWrap(True)
        training_form.addRow(self._training_epoch_projection)
        self._training_preprocessing_caption = QLabel()
        self._training_preprocessing_summary = QLabel()
        self._training_preprocessing_summary.setWordWrap(True)
        self._training_preprocessing_button = QPushButton()
        self._training_preprocessing_button.clicked.connect(self._edit_training_preprocessing)
        preprocessing_row = QHBoxLayout()
        preprocessing_row.addWidget(self._training_preprocessing_summary, stretch=1)
        preprocessing_row.addWidget(self._training_preprocessing_button)
        training_form.addRow(self._training_preprocessing_caption, preprocessing_row)
        self._training_output_caption = QLabel()
        self._training_output_edit = QLineEdit()
        self._training_output_browse_button = QPushButton("…")
        self._training_output_browse_button.clicked.connect(self._browse_training_output)
        output_row = QHBoxLayout()
        output_row.addWidget(self._training_output_edit, stretch=1)
        output_row.addWidget(self._training_output_browse_button)
        training_form.addRow(self._training_output_caption, output_row)
        training_details_buttons = QHBoxLayout()
        self._training_details_button = QPushButton()
        self._training_details_button.clicked.connect(self._edit_training_model_settings)
        training_details_buttons.addWidget(self._training_details_button)
        self._training_export_button = QPushButton()
        self._training_export_button.clicked.connect(self._export_training_model_structure)
        training_details_buttons.addWidget(self._training_export_button)
        self._training_estimate_button = QPushButton()
        self._training_estimate_button.clicked.connect(self._show_training_resource_estimate)
        training_details_buttons.addWidget(self._training_estimate_button)
        training_form.addRow(training_details_buttons)
        self._training_exec_box = QGroupBox()
        training_exec_buttons = QHBoxLayout()
        exec_buttons = QFormLayout(self._training_exec_box)
        self._training_start_button = QPushButton()
        self._training_start_button.clicked.connect(self._start_training)
        training_exec_buttons.addWidget(self._training_start_button)
        self._training_stop_button = QPushButton()
        self._training_stop_button.clicked.connect(self._stop_training)
        training_exec_buttons.addWidget(self._training_stop_button)
        exec_buttons.addRow(training_exec_buttons)
        self._training_status_caption = QLabel()
        self._training_status_label = QLabel()
        exec_buttons.addRow(self._training_status_caption, self._training_status_label)
        training_log = QVBoxLayout()
        self._training_log = QPlainTextEdit()
        self._training_log.setReadOnly(True)
        training_log.addWidget(self._training_log, stretch=1)
        exec_buttons.addRow(training_log)

        self._training_structure_view_button = QPushButton()
        self._training_structure_view_button.clicked.connect(self._show_training_model_structure)
        self._training_progress_box = QGroupBox()
        self._training_progress_notifier = QtUpdateNotifier()
        self._training_chart = OnlineLineChart(tr("epochs"), tr("loss"), tr("training_progress"))
        self._training_graph = GraphViewer(
            self._training_progress_notifier,
            self._training_chart,
            self._training_progress_box,
            columns=("Epoch", "T_Loss", "V_Loss"),
        )
        self._training_metrics_chart = OnlineLineChart(
            tr("epochs"),
            tr("percent"),
            tr("validation_metrics"),
            y_range=(0.0, 100.0),
            value_scale=100.0,
        )
        self._training_metrics_graph = GraphViewer(
            self._training_progress_notifier,
            self._training_metrics_chart,
            self._training_progress_box,
            columns=("Epoch", "V_MeanIoU", "V_MacroF1", "V_Accuracy"),
        )
        self._training_metric_scope = QComboBox()
        self._training_metric_scope.addItem(tr("aggregate_metrics"), "aggregate")
        self._training_metric_scope.addItem(tr("class_metrics"), "class")
        self._training_metric_class = QComboBox()
        self._training_metric_scope.currentIndexChanged.connect(self._update_training_metric_graph)
        self._training_metric_class.currentIndexChanged.connect(self._update_training_metric_graph)
        self._training_recommended_checkpoint = QLabel(tr("recommended_checkpoint_none"))
        self._training_resume_checkpoint = QLabel()
        self._training_continue_latest_button = QPushButton()
        self._training_continue_latest_button.clicked.connect(self._continue_from_latest_training_state)
        self._training_continue_latest_button.setVisible(False)
        self._training_progress_notifier.updated.connect(self._on_training_progress)
        metrics_page = QWidget()
        metrics_layout = QVBoxLayout(metrics_page)
        metric_filters = QHBoxLayout()
        metric_filters.addWidget(self._training_metric_scope)
        metric_filters.addWidget(self._training_metric_class)
        metric_filters.addStretch(1)
        metrics_layout.addLayout(metric_filters)
        metrics_layout.addWidget(self._training_metrics_graph)
        self._training_progress_tabs = QTabWidget()
        self._training_progress_tabs.addTab(self._training_graph, tr("loss"))
        self._training_progress_tabs.addTab(metrics_page, tr("validation_metrics"))
        self._update_training_metric_graph()
        progress_layout = QVBoxLayout(self._training_progress_box)
        progress_layout.addWidget(self._training_recommended_checkpoint)
        progress_layout.addWidget(self._training_resume_checkpoint)
        progress_layout.addWidget(self._training_continue_latest_button)
        progress_layout.addWidget(self._training_progress_tabs)
        layout.addWidget(self._training_box)
        layout.addWidget(self._training_exec_box)
        layout.addWidget(self._training_progress_box)
        self._training_mode_buttons[TrainingStartMode.new].setChecked(True)
        self._refresh_training_mode_ui(reset_output=True)
        return page

    def _build_inference_workspace(self) -> QWidget:
        """Construct the shared model-use page.

        Returns
        -------
        QWidget
            Page containing evaluation, statistics, and assistance tabs.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        self._inference_box = QGroupBox()
        form = QFormLayout(self._inference_box)
        self._inference_model_caption = QLabel()
        self._inference_model_label = QLabel()
        self._inference_model_label.setWordWrap(True)
        form.addRow(self._inference_model_caption, self._inference_model_label)
        self._inference_load_button = QPushButton()
        self._inference_load_button.clicked.connect(self._load_model_dialog)
        self._model_use_description = QLabel()
        self._model_use_description.setWordWrap(True)
        self._model_use_tabs = QTabWidget()
        self._evaluation_page = self._build_evaluation_page()
        self._model_statistics_page = self._build_model_statistics_page()
        self._probability_page = self._build_probability_page()
        self._prediction_export_page = self._build_prediction_export_page()
        self._annotation_assistance_page = self._build_annotation_assistance_page()
        self._model_use_tabs.addTab(self._evaluation_page, "")
        self._model_use_tabs.addTab(self._model_statistics_page, "")
        self._model_use_tabs.addTab(self._probability_page, "")
        self._model_use_tabs.addTab(self._prediction_export_page, "")
        self._model_use_tabs.addTab(self._annotation_assistance_page, "")
        self._model_use_tabs.setCurrentIndex(0)
        layout.addWidget(self._inference_box)
        layout.addWidget(self._inference_load_button)
        layout.addWidget(self._model_use_description)
        layout.addWidget(self._model_use_tabs, stretch=1)
        return page

    def _build_evaluation_page(self) -> QWidget:
        """Construct the model-evaluation subpage.

        Returns
        -------
        QWidget
            Evaluation controls and result tables.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        self._evaluation_description = QLabel()
        self._evaluation_description.setWordWrap(True)
        self._evaluation_run_button = QPushButton()
        self._evaluation_run_button.clicked.connect(self._run_model_evaluation)
        self._evaluation_refinement_suggest_button = QPushButton()
        self._evaluation_refinement_suggest_button.clicked.connect(self._suggest_refinement_settings)
        self._evaluation_export_button = QPushButton()
        self._evaluation_export_button.setEnabled(False)
        self._evaluation_export_button.clicked.connect(self._export_model_evaluation)
        self._evaluation_prediction_export_button = QPushButton()
        self._evaluation_prediction_export_button.setEnabled(False)
        self._evaluation_prediction_export_button.clicked.connect(
            lambda _checked=False: self._show_cached_prediction_export(self._evaluation_prediction_indices)
        )
        self._evaluation_probability_button = QPushButton()
        self._evaluation_probability_button.setEnabled(False)
        self._evaluation_probability_button.clicked.connect(
            lambda _checked=False: self._open_probability_result(self._evaluation_prediction_indices)
        )
        self._evaluation_summary = QLabel()
        self._evaluation_summary.setWordWrap(True)
        self._evaluation_table = QTableWidget(0, 11)
        self._evaluation_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._evaluation_table.setAlternatingRowColors(True)
        self._evaluation_confusion_caption = QLabel()
        self._evaluation_confusion_table = QTableWidget(0, 0)
        self._evaluation_confusion_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._evaluation_confusion_table.setAlternatingRowColors(True)
        self._evaluation_refined_confusion_caption = QLabel()
        self._evaluation_refined_confusion_table = QTableWidget(0, 0)
        self._evaluation_refined_confusion_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._evaluation_refined_confusion_table.setAlternatingRowColors(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self._evaluation_run_button)
        buttons.addWidget(self._evaluation_refinement_suggest_button)
        buttons.addWidget(self._evaluation_export_button)
        buttons.addWidget(self._evaluation_prediction_export_button)
        buttons.addWidget(self._evaluation_probability_button)
        layout.addWidget(self._evaluation_description)
        layout.addLayout(buttons)
        layout.addWidget(self._evaluation_summary)
        layout.addWidget(self._evaluation_table, stretch=1)
        layout.addWidget(self._evaluation_confusion_caption)
        layout.addWidget(self._evaluation_confusion_table, stretch=1)
        layout.addWidget(self._evaluation_refined_confusion_caption)
        layout.addWidget(self._evaluation_refined_confusion_table, stretch=1)
        return page

    def _build_model_statistics_page(self) -> QWidget:
        """Construct the prediction-statistics subpage.

        Returns
        -------
        QWidget
            Statistics controls and result table.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        self._model_statistics_description = QLabel()
        self._model_statistics_description.setWordWrap(True)
        self._model_statistics_scope_caption = QLabel()
        self._model_statistics_scope_combo = QComboBox()
        self._model_statistics_scope_combo.addItem("", "all")
        self._model_statistics_scope_combo.addItem("", "current")
        scope_form = QFormLayout()
        scope_form.addRow(self._model_statistics_scope_caption, self._model_statistics_scope_combo)
        self._model_statistics_run_button = QPushButton()
        self._model_statistics_run_button.clicked.connect(self._run_model_statistics)
        self._model_statistics_export_button = QPushButton()
        self._model_statistics_export_button.setEnabled(False)
        self._model_statistics_export_button.clicked.connect(self._export_model_statistics)
        self._model_statistics_prediction_export_button = QPushButton()
        self._model_statistics_prediction_export_button.setEnabled(False)
        self._model_statistics_prediction_export_button.clicked.connect(
            lambda _checked=False: self._show_cached_prediction_export(self._statistics_prediction_indices)
        )
        self._model_statistics_probability_button = QPushButton()
        self._model_statistics_probability_button.setEnabled(False)
        self._model_statistics_probability_button.clicked.connect(
            lambda _checked=False: self._open_probability_result(self._statistics_prediction_indices)
        )
        self._model_statistics_summary = QLabel()
        self._model_statistics_table = QTableWidget(0, 4)
        self._model_statistics_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._model_statistics_table.setAlternatingRowColors(True)
        buttons = QHBoxLayout()
        buttons.addWidget(self._model_statistics_run_button)
        buttons.addWidget(self._model_statistics_export_button)
        buttons.addWidget(self._model_statistics_prediction_export_button)
        buttons.addWidget(self._model_statistics_probability_button)
        layout.addWidget(self._model_statistics_description)
        layout.addLayout(scope_form)
        layout.addLayout(buttons)
        layout.addWidget(self._model_statistics_summary)
        layout.addWidget(self._model_statistics_table, stretch=1)
        return page

    def _build_probability_page(self) -> QWidget:
        """Construct the class-probability inspection and export page.

        Returns
        -------
        QWidget
            Probability controls, zoomable heatmap, and export options.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        self._probability_description = QLabel()
        self._probability_description.setWordWrap(True)
        self._probability_calibration_warning = QLabel()
        self._probability_calibration_warning.setWordWrap(True)
        layout.addWidget(self._probability_description)
        layout.addWidget(self._probability_calibration_warning)

        self._probability_viewer = ProbabilityMapViewer()
        self._probability_viewer.cursor_changed.connect(self._update_probability_cursor)
        self._probability_viewer.cursor_left.connect(self._clear_probability_cursor)

        controls = QWidget()
        controls_layout = QVBoxLayout(controls)
        display_box = QGroupBox()
        display_form = QFormLayout(display_box)
        self._probability_image_caption = QLabel()
        self._probability_image_combo = QComboBox()
        self._probability_image_combo.currentIndexChanged.connect(self._on_probability_image_changed)
        display_form.addRow(self._probability_image_caption, self._probability_image_combo)
        self._probability_class_caption = QLabel()
        self._probability_class_combo = QComboBox()
        self._probability_class_combo.currentIndexChanged.connect(self._on_probability_class_changed)
        display_form.addRow(self._probability_class_caption, self._probability_class_combo)
        self._probability_display_caption = QLabel()
        self._probability_display_combo = QComboBox()
        self._probability_display_combo.addItem("", "probability")
        self._probability_display_combo.addItem("", "raw")
        self._probability_display_combo.addItem("", "refined")
        self._probability_display_combo.addItem("", "added")
        self._probability_display_combo.addItem("", "removed")
        self._probability_display_combo.addItem("", "seeds")
        self._probability_display_combo.addItem("", "weak_seeds")
        self._probability_display_combo.addItem("", "strength")
        self._probability_display_combo.addItem("", "gradient")
        self._probability_display_combo.addItem("", "threshold")
        self._probability_display_combo.currentIndexChanged.connect(self._on_probability_class_changed)
        display_form.addRow(self._probability_display_caption, self._probability_display_combo)
        self._probability_overlay_check = QCheckBox()
        self._probability_overlay_check.setChecked(True)
        self._probability_overlay_check.toggled.connect(self._probability_viewer.set_overlay_enabled)
        display_form.addRow(self._probability_overlay_check)
        self._probability_opacity_caption = QLabel()
        self._probability_opacity_slider = QSlider(Qt.Orientation.Horizontal)
        self._probability_opacity_slider.setRange(0, 100)
        self._probability_opacity_slider.setValue(55)
        self._probability_opacity_slider.valueChanged.connect(
            lambda value: self._probability_viewer.set_heatmap_alpha(value / 100.0)
        )
        display_form.addRow(self._probability_opacity_caption, self._probability_opacity_slider)
        self._probability_show_button = QPushButton()
        self._probability_show_button.clicked.connect(self._show_probability_map)
        self._probability_summary = QLabel()
        self._probability_summary.setWordWrap(True)
        self._probability_cursor = QLabel()
        self._probability_cursor.setWordWrap(True)
        controls_layout.addWidget(display_box)
        controls_layout.addWidget(self._probability_show_button)
        controls_layout.addWidget(self._probability_summary)
        controls_layout.addWidget(self._probability_cursor)

        export_box = QGroupBox()
        export_form = QFormLayout(export_box)
        self._probability_export_scope_caption = QLabel()
        self._probability_export_scope_combo = QComboBox()
        self._probability_export_scope_combo.addItem("", "current")
        self._probability_export_scope_combo.addItem("", "last_result")
        self._probability_export_scope_combo.addItem("", "all")
        export_form.addRow(self._probability_export_scope_caption, self._probability_export_scope_combo)
        self._probability_export_classes_caption = QLabel()
        self._probability_export_classes_combo = QComboBox()
        self._probability_export_classes_combo.addItem("", "selected")
        self._probability_export_classes_combo.addItem("", "all")
        export_form.addRow(self._probability_export_classes_caption, self._probability_export_classes_combo)
        self._probability_export_format_caption = QLabel()
        self._probability_export_format_combo = QComboBox()
        self._probability_export_format_combo.addItem("", "both")
        self._probability_export_format_combo.addItem("", "npz")
        self._probability_export_format_combo.addItem("", "png16")
        export_form.addRow(self._probability_export_format_caption, self._probability_export_format_combo)
        self._probability_output_dir_caption = QLabel()
        self._probability_output_dir_edit = QLineEdit(str(self._base_dir / "probabilities"))
        self._probability_output_browse_button = QPushButton("…")
        self._probability_output_browse_button.clicked.connect(self._choose_probability_output_directory)
        output_row = QHBoxLayout()
        output_row.addWidget(self._probability_output_dir_edit)
        output_row.addWidget(self._probability_output_browse_button)
        export_form.addRow(self._probability_output_dir_caption, output_row)
        self._probability_overwrite_check = QCheckBox()
        export_form.addRow(self._probability_overwrite_check)
        self._probability_export_size_warning = QLabel()
        self._probability_export_size_warning.setWordWrap(True)
        self._probability_export_button = QPushButton()
        self._probability_export_button.clicked.connect(self._export_probability_data)
        self._probability_export_summary = QLabel()
        self._probability_export_summary.setWordWrap(True)
        controls_layout.addWidget(export_box)
        controls_layout.addWidget(self._probability_export_size_warning)
        controls_layout.addWidget(self._probability_export_button)
        controls_layout.addWidget(self._probability_export_summary)
        controls_layout.addStretch(1)

        viewer_panel = QWidget()
        viewer_layout = QVBoxLayout(viewer_panel)
        viewer_layout.addWidget(self._probability_viewer, stretch=1)
        legend_layout = QHBoxLayout()
        self._probability_legend_min = QLabel("0%")
        self._probability_legend = QLabel()
        self._probability_legend.setPixmap(viridis_legend_pixmap())
        self._probability_legend.setScaledContents(True)
        self._probability_legend.setMinimumWidth(160)
        self._probability_legend.setMaximumHeight(18)
        self._probability_legend_max = QLabel("100%")
        self._probability_legend_caption = QLabel()
        self._probability_legend_caption.setWordWrap(True)
        legend_layout.addWidget(self._probability_legend_caption)
        legend_layout.addWidget(self._probability_legend_min)
        legend_layout.addWidget(self._probability_legend, stretch=1)
        legend_layout.addWidget(self._probability_legend_max)
        viewer_layout.addLayout(legend_layout)

        splitter = QSplitter()
        splitter.addWidget(controls)
        splitter.addWidget(viewer_panel)
        splitter.setStretchFactor(1, 1)
        layout.addWidget(splitter, stretch=1)
        return page

    def _build_prediction_export_page(self) -> QWidget:
        """Construct the non-annotation prediction-image export page.

        Returns
        -------
        QWidget
            Controls for independent inference and image persistence.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        self._prediction_export_description = QLabel()
        self._prediction_export_description.setWordWrap(True)
        form = QFormLayout()
        self._prediction_export_scope_caption = QLabel()
        self._prediction_export_scope_combo = QComboBox()
        self._prediction_export_scope_combo.addItem("", "last_result")
        self._prediction_export_scope_combo.addItem("", "all")
        self._prediction_export_scope_combo.addItem("", "current")
        self._prediction_export_scope_combo.setCurrentIndex(1)
        form.addRow(self._prediction_export_scope_caption, self._prediction_export_scope_combo)
        self._prediction_result_mode_caption = QLabel()
        self._prediction_result_mode_combo = QComboBox()
        self._prediction_result_mode_combo.addItem("", "refined")
        self._prediction_result_mode_combo.addItem("", "raw")
        form.addRow(self._prediction_result_mode_caption, self._prediction_result_mode_combo)

        self._prediction_output_dir_caption = QLabel()
        self._prediction_output_dir_edit = QLineEdit(str(self._base_dir / "predictions"))
        self._prediction_output_browse_button = QPushButton("…")
        self._prediction_output_browse_button.clicked.connect(self._choose_prediction_output_directory)
        output_row = QHBoxLayout()
        output_row.addWidget(self._prediction_output_dir_edit)
        output_row.addWidget(self._prediction_output_browse_button)
        form.addRow(self._prediction_output_dir_caption, output_row)

        self._prediction_image_format_caption = QLabel()
        self._prediction_image_format_combo = QComboBox()
        self._prediction_image_format_combo.addItem("", "color")
        self._prediction_image_format_combo.addItem("", "class_id")
        self._prediction_image_format_combo.addItem("", "both")
        form.addRow(self._prediction_image_format_caption, self._prediction_image_format_combo)
        self._prediction_overwrite_check = QCheckBox()
        form.addRow(self._prediction_overwrite_check)

        self._prediction_export_button = QPushButton()
        self._prediction_export_button.clicked.connect(self._export_prediction_images)
        self._prediction_export_summary = QLabel()
        self._prediction_export_summary.setWordWrap(True)
        layout.addWidget(self._prediction_export_description)
        layout.addLayout(form)
        layout.addWidget(self._prediction_export_button)
        layout.addWidget(self._prediction_export_summary)
        layout.addStretch(1)
        return page

    def _build_annotation_assistance_page(self) -> QWidget:
        """Construct the annotation-assistance subpage.

        Returns
        -------
        QWidget
            Inference preview and apply controls.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        self._annotation_assistance_description = QLabel()
        self._annotation_assistance_description.setWordWrap(True)
        self._annotation_inference_box = QGroupBox()
        form = QFormLayout(self._annotation_inference_box)
        self._inference_scope_caption = QLabel()
        self._inference_scope_combo = QComboBox()
        self._inference_scope_combo.addItem("", "current")
        self._inference_scope_combo.addItem("", "unlabeled")
        self._inference_scope_combo.addItem("", "all")
        form.addRow(self._inference_scope_caption, self._inference_scope_combo)
        self._annotation_result_mode_caption = QLabel()
        self._annotation_result_mode_combo = QComboBox()
        self._annotation_result_mode_combo.addItem("", "raw")
        self._annotation_result_mode_combo.addItem("", "refined")
        form.addRow(self._annotation_result_mode_caption, self._annotation_result_mode_combo)
        self._inference_preview_button = QPushButton()
        self._inference_preview_button.clicked.connect(self._run_inference_preview)
        self._inference_apply_button = QPushButton()
        self._inference_apply_button.clicked.connect(self._apply_inference_previews)
        self._annotation_probability_button = QPushButton()
        self._annotation_probability_button.setEnabled(False)
        self._annotation_probability_button.clicked.connect(
            lambda _checked=False: self._open_probability_result(tuple(self._inference_previews))
        )
        layout.addWidget(self._annotation_assistance_description)
        layout.addWidget(self._annotation_inference_box)
        layout.addWidget(self._inference_preview_button)
        layout.addWidget(self._inference_apply_button)
        layout.addWidget(self._annotation_probability_button)
        layout.addStretch(1)
        return page

    def _build_analysis_workspace(self) -> QWidget:
        """Construct the profile-aware segmentation analysis page.

        Returns
        -------
        QWidget
            Generic and fine-root analysis controls, chart, and table.
        """
        page = QWidget()
        layout = QVBoxLayout(page)
        self._analysis_box = QGroupBox()
        analysis_form = QFormLayout(self._analysis_box)
        self._analysis_source_caption = QLabel()
        self._analysis_source_combo = QComboBox()
        self._analysis_source_combo.addItem("", "manual")
        self._analysis_source_combo.addItem("", "prediction")
        self._analysis_source_combo.currentIndexChanged.connect(self._on_analysis_source_changed)
        self._analysis_mode_caption = QLabel()
        self._analysis_mode_combo = QComboBox()
        self._analysis_mode_combo.addItem("", "fine_root")
        self._analysis_mode_combo.addItem("", "generic")
        self._analysis_mode_combo.currentIndexChanged.connect(self._update_analysis_mode_visibility)
        analysis_form.addRow(self._analysis_source_caption, self._analysis_source_combo)
        analysis_form.addRow(self._analysis_mode_caption, self._analysis_mode_combo)

        self._analysis_registration_box = QGroupBox()
        registration_form = QFormLayout(self._analysis_registration_box)
        self._analysis_registration_enabled = QCheckBox()
        self._analysis_registration_enabled.toggled.connect(self._on_registration_setting_changed)
        self._analysis_registration_strategy_caption = QLabel()
        self._analysis_registration_strategy = QComboBox()
        self._analysis_registration_strategy.addItem("", "sequential")
        self._analysis_registration_strategy.addItem("", "fixed")
        self._analysis_registration_strategy.currentIndexChanged.connect(self._on_registration_setting_changed)
        self._analysis_registration_common_region = QCheckBox()
        self._analysis_registration_common_region.setChecked(True)
        self._analysis_registration_common_region.toggled.connect(self._on_registration_setting_changed)
        self._analysis_registration_bidirectional = QCheckBox()
        self._analysis_registration_bidirectional.setChecked(True)
        self._analysis_registration_bidirectional.toggled.connect(self._on_registration_setting_changed)
        self._analysis_registration_failure_caption = QLabel()
        self._analysis_registration_failure = QComboBox()
        self._analysis_registration_failure.addItem("", "exclude")
        self._analysis_registration_failure.addItem("", "stop")
        self._analysis_registration_failure.currentIndexChanged.connect(self._on_registration_setting_changed)
        self._analysis_registration_advanced = QCheckBox()
        self._analysis_registration_advanced.toggled.connect(self._update_registration_advanced_visibility)
        self._analysis_registration_ecc_caption = QLabel()
        self._analysis_registration_ecc = QDoubleSpinBox()
        self._analysis_registration_ecc.setRange(0.0, 1.0)
        self._analysis_registration_ecc.setDecimals(3)
        self._analysis_registration_ecc.setSingleStep(0.01)
        self._analysis_registration_ecc.setValue(0.8)
        self._analysis_registration_ecc.valueChanged.connect(self._on_registration_setting_changed)
        self._analysis_registration_translation_caption = QLabel()
        self._analysis_registration_translation = QDoubleSpinBox()
        self._analysis_registration_translation.setRange(0.0, 10000.0)
        self._analysis_registration_translation.setDecimals(1)
        self._analysis_registration_translation.setValue(50.0)
        self._analysis_registration_translation.valueChanged.connect(self._on_registration_setting_changed)
        self._analysis_registration_fb_caption = QLabel()
        self._analysis_registration_fb = QDoubleSpinBox()
        self._analysis_registration_fb.setRange(0.0, 1000.0)
        self._analysis_registration_fb.setDecimals(2)
        self._analysis_registration_fb.setValue(3.0)
        self._analysis_registration_fb.valueChanged.connect(self._on_registration_setting_changed)
        registration_form.addRow(self._analysis_registration_enabled)
        registration_form.addRow(self._analysis_registration_strategy_caption, self._analysis_registration_strategy)
        registration_form.addRow(self._analysis_registration_common_region)
        registration_form.addRow(self._analysis_registration_bidirectional)
        registration_form.addRow(self._analysis_registration_failure_caption, self._analysis_registration_failure)
        registration_form.addRow(self._analysis_registration_advanced)
        registration_form.addRow(self._analysis_registration_ecc_caption, self._analysis_registration_ecc)
        registration_form.addRow(self._analysis_registration_translation_caption, self._analysis_registration_translation)
        registration_form.addRow(self._analysis_registration_fb_caption, self._analysis_registration_fb)
        registration_buttons = QHBoxLayout()
        self._analysis_registration_prepare_button = QPushButton()
        self._analysis_registration_prepare_button.clicked.connect(self._prepare_registration_from_ui)
        self._analysis_registration_preview_button = QPushButton()
        self._analysis_registration_preview_button.setEnabled(False)
        self._analysis_registration_preview_button.clicked.connect(self._show_registration_preview)
        self._analysis_registration_export_button = QPushButton()
        self._analysis_registration_export_button.setEnabled(False)
        self._analysis_registration_export_button.clicked.connect(self._export_registration_results)
        registration_buttons.addWidget(self._analysis_registration_prepare_button)
        registration_buttons.addWidget(self._analysis_registration_preview_button)
        registration_buttons.addWidget(self._analysis_registration_export_button)
        self._analysis_registration_summary = QLabel()
        self._analysis_registration_summary.setWordWrap(True)
        self._analysis_registration_table = QTableWidget(0, 9)
        self._analysis_registration_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._analysis_registration_table.setAlternatingRowColors(True)
        self._analysis_registration_table.setMaximumHeight(210)
        registration_layout = QVBoxLayout()
        registration_layout.addLayout(registration_buttons)
        registration_layout.addWidget(self._analysis_registration_summary)
        registration_layout.addWidget(self._analysis_registration_table)
        registration_form.addRow(registration_layout)
        self._analysis_description = QLabel()
        self._analysis_description.setWordWrap(True)
        self._analysis_summary = QLabel()
        self._analysis_summary.setWordWrap(True)
        self._analysis_run_button = QPushButton()
        self._analysis_run_button.clicked.connect(self._run_label_analysis)
        self._analysis_export_button = QPushButton()
        self._analysis_export_button.setEnabled(False)
        self._analysis_export_button.clicked.connect(self._export_analysis_result)
        self._analysis_table = QTableWidget(0, 4)
        self._analysis_table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
        self._analysis_table.setAlternatingRowColors(True)
        analysis_buttons = QHBoxLayout()
        analysis_buttons.addWidget(self._analysis_run_button)
        analysis_buttons.addWidget(self._analysis_export_button)

        self._analysis_graph_box = QGroupBox()
        self._analysis_notifier = QtUpdateNotifier()
        self._analysis_chart = OnlineLineChart(tr("observation_index"), tr("measurement"), tr("fine_root_trend"))
        self._analysis_graph = GraphViewer(self._analysis_notifier, self._analysis_chart, self._analysis_graph_box)
        graph_layout = QVBoxLayout(self._analysis_graph_box)
        graph_layout.addWidget(self._analysis_graph)
        layout.addWidget(self._analysis_box)
        layout.addWidget(self._analysis_registration_box)
        layout.addWidget(self._analysis_description)
        layout.addLayout(analysis_buttons)
        layout.addWidget(self._analysis_summary)
        layout.addWidget(self._analysis_graph_box)
        layout.addWidget(self._analysis_table, stretch=1)
        self._update_registration_controls()
        self._update_registration_advanced_visibility()
        self._update_analysis_mode_visibility()
        return page

    def _build_actions(self) -> None:
        """Create menu and toolbar actions shared by application workspaces."""
        self._open_project_action = QAction(self)
        self._open_project_action.triggered.connect(self._show_project_workspace)

        self._save_action = QAction(self)
        self._save_action.triggered.connect(self._save_current_mask)

        self._undo_action = QAction(self)
        self._undo_action.setEnabled(False)
        self._undo_action.triggered.connect(self._canvas.undo)

        self._redo_action = QAction(self)
        self._redo_action.setEnabled(False)
        self._redo_action.triggered.connect(self._canvas.redo)

        self._prev_action = QAction(self)
        self._prev_action.triggered.connect(self._goto_previous)

        self._next_action = QAction(self)
        self._next_action.triggered.connect(self._goto_next)

        self._copy_prev_action = QAction(self)
        self._copy_prev_action.triggered.connect(self._copy_from_previous)

        self._reload_classes_action = QAction(self)
        self._reload_classes_action.triggered.connect(self._edit_project_classes)

        self._load_model_action = QAction(self)
        self._load_model_action.triggered.connect(self._load_model_dialog)

        self._infer_action = QAction(self)
        self._infer_action.triggered.connect(self._run_inference)

        self._register_script_action = QAction(self)
        self._register_script_action.triggered.connect(self._register_script_dialog)

        self._language_menu = self.menuBar().addMenu("")
        language_group = QActionGroup(self)
        language_group.setExclusive(True)
        self._japanese_action = QAction(self, checkable=True)
        self._japanese_action.triggered.connect(lambda: self._set_language("ja"))
        self._english_action = QAction(self, checkable=True)
        self._english_action.triggered.connect(lambda: self._set_language("en"))
        language_group.addAction(self._japanese_action)
        language_group.addAction(self._english_action)
        self._language_menu.addActions((self._japanese_action, self._english_action))

        self._crop_action = QAction(self)
        self._crop_action.triggered.connect(self._show_crop_tool)
        self._registration_tool_action = QAction(self)
        self._registration_tool_action.triggered.connect(self._show_registration_tool)
        self._tools_menu = self.menuBar().addMenu("")
        self._tools_menu.addAction(self._crop_action)
        self._tools_menu.addAction(self._registration_tool_action)

        self._scripts_menu = self.menuBar().addMenu("")
        self._scripts_menu.aboutToShow.connect(self._populate_scripts_menu)

        for action in (
            self._open_project_action,
            self._save_action,
            self._undo_action,
            self._redo_action,
            self._prev_action,
            self._next_action,
            self._copy_prev_action,
            self._reload_classes_action,
            self._load_model_action,
            self._infer_action,
            self._register_script_action,
            self._crop_action,
            self._registration_tool_action,
        ):
            self.addAction(action)

    def _build_toolbar(self) -> None:
        """Create annotation, semi-automatic, and model-assistance toolbars."""
        self._toolbar = QToolBar()
        self.addToolBar(self._toolbar)

        self._tool_actions: dict[ToolKind, QAction] = {}
        self._tool_action_keys = {
            ToolKind.BRUSH: "brush",
            ToolKind.ERASER: "eraser",
            ToolKind.FLOOD_FILL: "flood_fill",
            ToolKind.SMART_SELECT: "smart_select",
            ToolKind.GRABCUT: "select_grabcut",
        }
        for kind in self._tool_action_keys:
            action = QAction(self)
            action.setCheckable(True)
            action.triggered.connect(lambda checked=False, selected=kind: self._select_tool(selected))
            self._tool_actions[kind] = action
            self._toolbar.addAction(action)
        self._tool_actions[ToolKind.BRUSH].setChecked(True)

        self._toolbar.addSeparator()
        for action in (
            self._open_project_action,
            self._save_action,
            self._undo_action,
            self._redo_action,
            self._copy_prev_action,
            self._prev_action,
            self._next_action,
        ):
            self._toolbar.addAction(action)

        self._semi_auto_bar = QToolBar()
        self.addToolBar(self._semi_auto_bar)
        self._semi_auto_bar.addAction(self._copy_prev_action)
        self._semi_auto_bar.addAction(self._reload_classes_action)

        self._model_bar = QToolBar()
        self.addToolBar(self._model_bar)
        self._model_bar.addAction(self._load_model_action)
        self._model_bar.addAction(self._infer_action)
        self._workspace_tabs.currentChanged.connect(self._update_workspace_toolbar_visibility)
        self._update_workspace_toolbar_visibility(self._workspace_tabs.currentIndex())

    def _update_workspace_toolbar_visibility(self, index: int) -> None:
        """Show annotation toolbars only on the annotation page.

        Parameters
        ----------
        index:
            Current top-level workspace index.
        """
        annotation_visible = index == 2
        self._toolbar.setVisible(annotation_visible)
        self._semi_auto_bar.setVisible(annotation_visible)
        self._model_bar.setVisible(annotation_visible)

    def _build_shortcuts(self) -> None:
        """Assign standard and annotation-specific keyboard shortcuts."""
        self._save_action.setShortcut(QKeySequence.StandardKey.Save)
        self._undo_action.setShortcut(QKeySequence.StandardKey.Undo)
        self._redo_action.setShortcut(QKeySequence.StandardKey.Redo)
        self._prev_action.setShortcut(QKeySequence("A"))
        self._next_action.setShortcut(QKeySequence("D"))
        self._copy_prev_action.setShortcut(QKeySequence("C"))

        shortcut_map = {
            "B": ToolKind.BRUSH,
            "E": ToolKind.ERASER,
            "F": ToolKind.FLOOD_FILL,
            "S": ToolKind.SMART_SELECT,
            "G": ToolKind.GRABCUT,
        }
        for key, kind in shortcut_map.items():
            action = QAction(self)
            action.setShortcut(QKeySequence(key))
            action.triggered.connect(lambda checked=False, selected=kind: self._select_tool(selected))
            self.addAction(action)

        for index in range(1, 10):
            action = QAction(self)
            action.setShortcut(QKeySequence(str(index)))
            action.triggered.connect(lambda checked=False, selected=index: self._select_class_by_index(selected - 1))
            self.addAction(action)

    def _retranslate_ui(self) -> None:
        """Refresh visible text after initialization or a language change."""
        self.setWindowTitle(tr("window_title"))
        self._project_box.setTitle(tr("project"))
        self._tool_box.setTitle(tr("tool_settings"))
        self._class_box.setTitle(tr("classes"))
        self._file_box.setTitle(tr("images"))
        self._thumbnail_check.setText(tr("show_thumbnails"))
        self._status_caption.setText(tr("status"))
        self._current_image_caption.setText(tr("current_image"))
        self._brush_radius_caption.setText(tr("brush_radius"))
        self._tolerance_caption.setText(tr("color_tolerance"))
        self._overlay_check.setText(tr("show_mask_overlay"))
        self._overlay_opacity_caption.setText(tr("overlay_opacity"))

        action_text = {
            self._open_project_action: "open_project",
            self._save_action: "save",
            self._undo_action: "undo",
            self._redo_action: "redo",
            self._prev_action: "previous_image",
            self._next_action: "next_image",
            self._copy_prev_action: "copy_previous",
            self._reload_classes_action: "edit_classes",
            self._load_model_action: "load_model",
            self._infer_action: "run_inference",
            self._register_script_action: "register_script",
            self._crop_action: "crop",
            self._registration_tool_action: "image_registration_tool",
        }
        for action, key in action_text.items():
            action.setText(tr(key))
        for kind, action in self._tool_actions.items():
            action.setText(tr(self._tool_action_keys[kind]))

        self._toolbar.setWindowTitle(tr("tools"))
        self._semi_auto_bar.setWindowTitle(tr("semi_automatic"))
        self._model_bar.setWindowTitle(tr("model_assistance"))
        self._language_menu.setTitle(tr("language"))
        self._tools_menu.setTitle(tr("tools"))
        self._scripts_menu.setTitle(tr("scripts"))
        self._japanese_action.setText(tr("language_japanese"))
        self._english_action.setText(tr("language_english"))
        self._japanese_action.setChecked(current_language() == "ja")
        self._english_action.setChecked(current_language() == "en")
        self._workspace_tabs.setTabText(0, tr("workspace_project"))
        self._workspace_tabs.setTabText(1, tr("workspace_inference"))
        self._workspace_tabs.setTabText(2, tr("workspace_annotation"))
        self._workspace_tabs.setTabText(3, tr("workspace_training"))
        self._workspace_tabs.setTabText(4, tr("workspace_analysis"))
        self._saved_projects_box.setTitle(tr("saved_projects"))
        self._project_settings_box.setTitle(tr("project_overview"))
        self._project_name_caption.setText(tr("project_name"))
        self._project_image_dir_caption.setText(tr("image_folder"))
        self._project_label_dir_caption.setText(tr("label_folder"))
        self._project_classes_caption.setText(tr("class_summary"))
        self._project_analysis_profile_caption.setText(tr("analysis_profile"))
        self._project_refinement_caption.setText(tr("probability_refinement"))
        self._project_analysis_profile_combo.setItemText(0, tr("analysis_profile_fine_root"))
        self._project_analysis_profile_combo.setItemText(1, tr("analysis_profile_generic"))
        self._project_analysis_settings_button.setText(tr("analysis_settings"))
        self._project_refinement_settings_button.setText(tr("probability_refinement_settings"))
        self._update_refinement_summary()
        self._project_load_button.setText(tr("load_project"))
        self._project_new_button.setText(tr("new_project"))
        self._project_delete_button.setText(tr("delete_project"))
        self._project_edit_classes_button.setText(tr("edit_classes"))
        self._project_save_button.setText(tr("save_project"))
        self._training_method_box.setTitle(tr("training_method"))
        for mode in (
            TrainingStartMode.new,
            TrainingStartMode.exact_resume,
            TrainingStartMode.warm_start,
        ):
            self._training_mode_buttons[mode].setText(tr(f"training_mode_{mode.value}"))
            self._training_mode_descriptions[mode].setText(
                tr(f"training_mode_{mode.value}_description")
            )
        self._training_checkpoint_box.setTitle(tr("training_checkpoint_information"))
        self._training_checkpoint_caption.setText(tr("training_checkpoint_source"))
        self._training_switch_warm_button.setText(tr("switch_to_warm_start"))
        self._training_box.setTitle(tr("training_setup"))
        self._training_exec_box.setTitle(tr("training_execution"))
        self._training_model_caption.setText(tr("training_model"))
        self._training_preprocessing_caption.setText(tr("training_preprocessing"))
        self._training_preprocessing_button.setText(tr("edit_preprocessing"))
        self._training_output_caption.setText(tr("training_output_directory"))
        self._refresh_training_preprocessing_summary()
        self._training_details_button.setText(tr("open_model_details"))
        self._training_estimate_button.setText(tr("training_resource_estimate"))
        self._training_stop_button.setText(tr("stop_training"))
        self._training_status_caption.setText(tr("training_status"))
        self._training_structure_view_button.setText(tr("view_model_structure"))
        self._training_export_button.setText(tr("export_advanced_model_structure"))
        self._training_continue_latest_button.setText(tr("continue_latest_training"))
        self._training_progress_box.setTitle(tr("training_progress"))
        self._refresh_training_mode_ui()
        if self._training_runner is None:
            self._training_status_label.setText(tr("training_idle"))
        self._inference_box.setTitle(tr("model_use_setup"))
        self._inference_model_caption.setText(tr("loaded_model"))
        self._model_use_description.setText(tr("model_use_description"))
        self._model_use_tabs.setTabText(0, tr("model_evaluation"))
        self._model_use_tabs.setTabText(1, tr("model_statistics"))
        self._model_use_tabs.setTabText(2, tr("class_probability"))
        self._model_use_tabs.setTabText(3, tr("prediction_image_export"))
        self._model_use_tabs.setTabText(4, tr("annotation_assistance"))
        self._evaluation_description.setText(tr("evaluation_description"))
        self._evaluation_run_button.setText(tr("run_evaluation"))
        self._evaluation_refinement_suggest_button.setText(tr("suggest_refinement_settings"))
        self._evaluation_export_button.setText(tr("export_csv"))
        self._evaluation_prediction_export_button.setText(tr("open_prediction_export"))
        self._evaluation_probability_button.setText(tr("open_class_probability"))
        self._evaluation_table.setHorizontalHeaderLabels(
            [
                tr("class_name"),
                tr("manual_pixels"),
                tr("raw_metric", metric=tr("predicted_pixels")),
                tr("raw_metric", metric=tr("precision")),
                tr("raw_metric", metric=tr("recall")),
                tr("raw_metric", metric=tr("f1_score")),
                tr("raw_metric", metric=tr("mean_iou_class")),
                tr("refined_metric", metric=tr("precision")),
                tr("refined_metric", metric=tr("recall")),
                tr("refined_metric", metric=tr("f1_score")),
                tr("refined_metric", metric=tr("mean_iou_class")),
            ]
        )
        self._evaluation_confusion_caption.setText(tr("raw_confusion_matrix"))
        self._evaluation_refined_confusion_caption.setText(tr("refined_confusion_matrix"))
        self._model_statistics_description.setText(tr("model_statistics_description"))
        self._model_statistics_scope_caption.setText(tr("prediction_scope"))
        self._model_statistics_scope_combo.setItemText(0, tr("all_images"))
        self._model_statistics_scope_combo.setItemText(1, tr("current_image_only"))
        self._model_statistics_run_button.setText(tr("run_model_statistics"))
        self._model_statistics_export_button.setText(tr("export_csv"))
        self._model_statistics_prediction_export_button.setText(tr("open_prediction_export"))
        self._model_statistics_probability_button.setText(tr("open_class_probability"))
        self._model_statistics_table.setHorizontalHeaderLabels([tr("class_name"), tr("predicted_pixels"), tr("area_ratio"), tr("images_present")])
        self._probability_description.setText(tr("probability_description"))
        self._probability_calibration_warning.setText(tr("probability_calibration_warning"))
        self._probability_image_caption.setText(tr("probability_image"))
        self._probability_class_caption.setText(tr("probability_class"))
        self._probability_display_caption.setText(tr("probability_display"))
        self._probability_display_combo.setItemText(0, tr("probability_display_probability"))
        self._probability_display_combo.setItemText(1, tr("probability_display_raw"))
        self._probability_display_combo.setItemText(2, tr("probability_display_refined"))
        self._probability_display_combo.setItemText(3, tr("probability_display_added"))
        self._probability_display_combo.setItemText(4, tr("probability_display_removed"))
        self._probability_display_combo.setItemText(5, tr("probability_display_seeds"))
        self._probability_display_combo.setItemText(6, tr("probability_display_weak_seeds"))
        self._probability_display_combo.setItemText(7, tr("probability_display_strength"))
        self._probability_display_combo.setItemText(8, tr("probability_display_gradient"))
        self._probability_display_combo.setItemText(9, tr("probability_display_threshold"))
        self._probability_overlay_check.setText(tr("probability_overlay_source"))
        self._probability_opacity_caption.setText(tr("probability_heatmap_opacity"))
        self._probability_show_button.setText(tr("show_probability"))
        self._probability_export_scope_caption.setText(tr("prediction_scope"))
        self._probability_export_scope_combo.setItemText(0, tr("current_image_only"))
        self._probability_export_scope_combo.setItemText(1, tr("last_model_result"))
        self._probability_export_scope_combo.setItemText(2, tr("all_images"))
        self._probability_export_classes_caption.setText(tr("probability_export_classes"))
        self._probability_export_classes_combo.setItemText(0, tr("probability_selected_class"))
        self._probability_export_classes_combo.setItemText(1, tr("probability_all_classes"))
        self._probability_export_format_caption.setText(tr("probability_export_format"))
        self._probability_export_format_combo.setItemText(0, tr("probability_format_both"))
        self._probability_export_format_combo.setItemText(1, tr("probability_format_npz"))
        self._probability_export_format_combo.setItemText(2, tr("probability_format_png16"))
        self._probability_output_dir_caption.setText(tr("probability_output_directory"))
        self._probability_overwrite_check.setText(tr("overwrite_existing_probabilities"))
        self._probability_export_size_warning.setText(tr("probability_export_size_warning"))
        self._probability_export_button.setText(tr("export_probability_data"))
        self._prediction_export_description.setText(tr("prediction_export_description"))
        self._prediction_export_scope_caption.setText(tr("prediction_scope"))
        self._prediction_export_scope_combo.setItemText(0, tr("last_model_result"))
        self._prediction_export_scope_combo.setItemText(1, tr("all_images"))
        self._prediction_export_scope_combo.setItemText(2, tr("current_image_only"))
        self._prediction_result_mode_caption.setText(tr("prediction_result_mode"))
        self._prediction_result_mode_combo.setItemText(0, tr("refined_prediction"))
        self._prediction_result_mode_combo.setItemText(1, tr("raw_prediction"))
        self._prediction_output_dir_caption.setText(tr("prediction_output_directory"))
        self._prediction_image_format_caption.setText(tr("prediction_image_format"))
        self._prediction_image_format_combo.setItemText(0, tr("prediction_format_color"))
        self._prediction_image_format_combo.setItemText(1, tr("prediction_format_class_id"))
        self._prediction_image_format_combo.setItemText(2, tr("prediction_format_both"))
        self._prediction_overwrite_check.setText(tr("overwrite_existing_predictions"))
        self._prediction_export_button.setText(tr("export_prediction_images"))
        self._annotation_assistance_description.setText(tr("annotation_assistance_description"))
        self._annotation_inference_box.setTitle(tr("annotation_assistance_setup"))
        self._inference_scope_caption.setText(tr("prediction_scope"))
        self._inference_scope_combo.setItemText(0, tr("current_image_only"))
        self._inference_scope_combo.setItemText(1, tr("unlabeled_images"))
        self._inference_scope_combo.setItemText(2, tr("all_images"))
        self._annotation_result_mode_caption.setText(tr("prediction_result_mode"))
        self._annotation_result_mode_combo.setItemText(0, tr("raw_prediction"))
        self._annotation_result_mode_combo.setItemText(1, tr("refined_prediction"))
        self._inference_load_button.setText(tr("load_model"))
        self._inference_preview_button.setText(tr("run_preview"))
        self._inference_apply_button.setText(tr("apply_preview"))
        self._annotation_probability_button.setText(tr("open_class_probability"))
        self._analysis_box.setTitle(tr("analysis_setup"))
        self._analysis_source_caption.setText(tr("analysis_source"))
        self._analysis_source_combo.setItemText(0, tr("analysis_source_manual"))
        self._analysis_source_combo.setItemText(1, tr("analysis_source_prediction"))
        self._analysis_mode_caption.setText(tr("analysis_profile"))
        self._analysis_mode_combo.setItemText(0, tr("analysis_profile_fine_root"))
        self._analysis_mode_combo.setItemText(1, tr("analysis_profile_generic"))
        self._analysis_description.setText(tr("analysis_workspace_description"))
        self._analysis_registration_box.setTitle(tr("time_series_registration"))
        self._analysis_registration_enabled.setText(tr("enable_registration"))
        self._analysis_registration_strategy_caption.setText(tr("registration_strategy"))
        self._analysis_registration_strategy.setItemText(0, tr("registration_strategy_sequential"))
        self._analysis_registration_strategy.setItemText(1, tr("registration_strategy_fixed"))
        self._analysis_registration_common_region.setText(tr("use_common_valid_region"))
        self._analysis_registration_bidirectional.setText(tr("bidirectional_quality_check"))
        self._analysis_registration_failure_caption.setText(tr("registration_failure_policy"))
        self._analysis_registration_failure.setItemText(0, tr("registration_failure_exclude"))
        self._analysis_registration_failure.setItemText(1, tr("registration_failure_stop"))
        self._analysis_registration_advanced.setText(tr("show_advanced_quality_settings"))
        self._analysis_registration_ecc_caption.setText(tr("minimum_ecc_score"))
        self._analysis_registration_translation_caption.setText(tr("maximum_translation_px"))
        self._analysis_registration_fb_caption.setText(tr("maximum_round_trip_error_px"))
        self._analysis_registration_prepare_button.setText(tr("prepare_registration"))
        self._analysis_registration_preview_button.setText(tr("registration_preview"))
        self._analysis_registration_export_button.setText(tr("export_registration_results"))
        self._analysis_registration_strategy.setToolTip(tr("tooltip_registration_strategy"))
        self._analysis_registration_common_region.setToolTip(tr("tooltip_common_valid_region"))
        self._analysis_registration_bidirectional.setToolTip(tr("tooltip_bidirectional_quality_check"))
        self._analysis_registration_failure.setToolTip(tr("tooltip_registration_failure_policy"))
        self._analysis_registration_ecc.setToolTip(tr("tooltip_minimum_ecc_score"))
        self._analysis_registration_translation.setToolTip(tr("tooltip_maximum_translation_px"))
        self._analysis_registration_fb.setToolTip(tr("tooltip_maximum_round_trip_error_px"))
        self._analysis_registration_table.setHorizontalHeaderLabels(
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
        self._analysis_run_button.setText(tr("run_analysis"))
        self._analysis_export_button.setText(tr("export_csv"))
        self._analysis_graph_box.setTitle(tr("fine_root_trend"))
        self._update_analysis_table_headers()
        self._refresh_project_overview()
        self._refresh_inference_workspace()
        self._update_progress_label()

    def _set_language(self, language: str) -> None:
        """Switch the application and open utility windows to a language.

        Parameters
        ----------
        language:
            Supported language identifier.
        """
        set_language(language)
        self._retranslate_ui()
        if self._crop_tool is not None:
            self._crop_tool.retranslate_ui()
        if self._registration_tool is not None:
            self._registration_tool.retranslate_ui()

    def _try_load_default_project(self) -> None:
        """Initialize the project selector and a blank project form."""
        self._refresh_project_selector()
        self._new_project()

    def _show_project_workspace(self) -> None:
        """Switch the main workspace to project management."""
        self._workspace_tabs.setCurrentIndex(0)

    def _show_crop_tool(self) -> None:
        """Show and focus the image crop utility window."""
        if self._crop_tool is None:
            from annotator.ui.crop_tool import CropTool

            self._crop_tool = CropTool(self)
        self._crop_tool.show()
        self._crop_tool.raise_()
        self._crop_tool.activateWindow()

    def _show_registration_tool(self) -> None:
        """Show and focus the standalone time-series registration utility."""
        if self._registration_tool is None:
            from annotator.ui.registration_tool import RegistrationTool

            self._registration_tool = RegistrationTool(self._logger, self)
        if self._project is not None:
            self._registration_tool.set_source_directory(self._project.image_dir)
        self._registration_tool.show()
        self._registration_tool.raise_()
        self._registration_tool.activateWindow()

    def _refresh_project_selector(self, selected_name: str | None = None) -> None:
        """Reload saved profiles and optionally select one by name.

        Parameters
        ----------
        selected_name:
            Profile name to select after reloading.
        """
        profiles = self._project_registry.list_profiles()
        self._project_selector.blockSignals(True)
        self._project_selector.clear()
        if not profiles:
            self._project_selector.addItem(tr("no_saved_projects"), None)
            self._project_load_button.setEnabled(False)
            self._project_delete_button.setEnabled(False)
        else:
            for profile in profiles:
                self._project_selector.addItem(profile.name, profile)
            self._project_load_button.setEnabled(True)
            self._project_delete_button.setEnabled(True)
            if selected_name:
                index = self._project_selector.findText(selected_name)
                if index >= 0:
                    self._project_selector.setCurrentIndex(index)
        self._project_selector.blockSignals(False)

    def _new_project(self) -> None:
        """Reset the project form with default class definitions."""
        try:
            self._project_form_classes = load_classes(self._base_dir / "config" / "classes.example.json")
        except Exception:
            self._project_form_classes = [ClassDefinition(id=0, name="background", value=0, weight=1, ignore=False, color="#000000")]
        root_values = tuple(item.value for item in self._project_form_classes[1:] if not item.ignore)
        self._project_analysis_settings = ProjectAnalysisSettings(profile="fine_root", root_class_values=root_values)
        background, ignored = self._refinement_class_roles()
        self._project_refinement_settings = default_probability_refinement_settings(
            (item.value for item in self._project_form_classes),
            background,
            ignored,
        )
        self._refinement_tuning_images = ()
        self._sync_registration_controls_from_project()
        self._project_analysis_profile_combo.blockSignals(True)
        self._project_analysis_profile_combo.setCurrentIndex(0)
        self._project_analysis_profile_combo.blockSignals(False)
        self._analysis_mode_combo.setCurrentIndex(0)
        self._project_name_edit.clear()
        self._project_image_dir_edit.clear()
        self._project_label_dir_edit.clear()
        self._update_project_class_summary()
        self._update_refinement_summary()
        self._project_active_status.setText("")

    def _choose_project_directory(self, target: QLineEdit) -> None:
        """Select a directory and assign it to a project field.

        Parameters
        ----------
        target:
            Line edit receiving the selected directory.
        """
        start_dir = target.text().strip() or str(self._base_dir)
        directory = QFileDialog.getExistingDirectory(self, tr("select_image_folder"), start_dir)
        if directory:
            target.setText(directory)

    def _edit_project_classes(self) -> None:
        """Edit form classes and apply accepted changes to the active project."""
        dialog = ClassEditorDialog(self._project_form_classes, self)
        if dialog.exec() == dialog.DialogCode.Accepted:
            self._project_form_classes = dialog.classes()
            available_values = {item.value for item in self._project_form_classes}
            root_values = tuple(value for value in self._project_analysis_settings.root_class_values if value in available_values)
            if self._project_analysis_settings.profile == "fine_root" and not root_values:
                root_values = tuple(item.value for item in self._project_form_classes[1:] if not item.ignore)
            self._project_analysis_settings = replace(self._project_analysis_settings, root_class_values=root_values)
            self._reconcile_refinement_settings()
            self._update_project_class_summary()
            self._update_refinement_summary()
            if self._project is not None:
                self._project.classes = list(self._project_form_classes)
                self._project._value_to_class = {item.value: item for item in self._project.classes}
                self._project._color_lut = self._project._build_color_lut(self._project.classes)
                self._inference_assistant = None
                self._inference_previews.clear()
                self._reset_model_use_results()
                self._reset_analysis_result()
                self._refresh_inference_workspace()
                self._populate_class_list()
                if self._current_index >= 0:
                    self._load_entry(self._current_index)
                self._logger.info("Updated project classes in the editor")

    def _on_analysis_profile_changed(self) -> None:
        """Synchronize the project analysis profile with its selector."""
        profile = str(self._project_analysis_profile_combo.currentData())
        if profile:
            changed = profile != self._project_analysis_settings.profile
            if profile == "fine_root" and not self._project_analysis_settings.root_class_values:
                root_values = tuple(item.value for item in self._project_form_classes[1:] if not item.ignore)
                self._project_analysis_settings = replace(self._project_analysis_settings, root_class_values=root_values)
            self._project_analysis_settings = replace(self._project_analysis_settings, profile=profile)
            self._analysis_mode_combo.setCurrentIndex(max(0, self._analysis_mode_combo.findData(profile)))
            if changed and hasattr(self, "_probability_viewer"):
                self._invalidate_refinement_cache()
                self._reset_model_use_results(clear_prediction_cache=False)
                self._reset_analysis_result()

    def _edit_analysis_settings(self) -> None:
        """Open project-level calibration and fine-root analysis settings."""
        profile = str(self._project_analysis_profile_combo.currentData())
        settings = replace(self._project_analysis_settings, profile=profile)
        dialog = AnalysisSettingsDialog(
            self._project_form_classes,
            settings,
            self,
            sample_image_path=self._analysis_sample_image_path(),
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        self._project_analysis_settings = dialog.settings()
        self._project_analysis_profile_combo.blockSignals(True)
        self._project_analysis_profile_combo.setCurrentIndex(
            max(0, self._project_analysis_profile_combo.findData(self._project_analysis_settings.profile))
        )
        self._project_analysis_profile_combo.blockSignals(False)
        self._analysis_mode_combo.setCurrentIndex(max(0, self._analysis_mode_combo.findData(self._project_analysis_settings.profile)))
        self._reset_analysis_result()
        self._invalidate_analysis_registration()
        self._invalidate_refinement_cache()
        self._reset_model_use_results(clear_prediction_cache=False)
        self._logger.info(
            "Updated project analysis settings: "
            f"profile={self._project_analysis_settings.profile}, "
            f"pixel_size=({self._project_analysis_settings.pixel_size_x_mm}, "
            f"{self._project_analysis_settings.pixel_size_y_mm}) mm/pixel, "
            f"calibration_source={self._project_analysis_settings.calibration_source}"
        )

    def _refinement_class_roles(self) -> tuple[int, tuple[int, ...]]:
        """Return background and Ignore values for current project classes.

        Returns
        -------
        tuple[int, tuple[int, ...]]
            Background class value and protected Ignore values.
        """
        if not self._project_form_classes:
            return 0, ()
        background = next(
            (item.value for item in self._project_form_classes if item.value == 0),
            self._project_form_classes[0].value,
        )
        ignored = tuple(item.value for item in self._project_form_classes if item.ignore)
        return background, ignored

    def _reconcile_refinement_settings(self) -> None:
        """Synchronize refinement settings after class definitions change."""
        background, ignored = self._refinement_class_roles()
        self._project_refinement_settings = reconcile_probability_refinement_settings(
            self._project_refinement_settings,
            (item.value for item in self._project_form_classes),
            background,
            ignored,
        )
        self._invalidate_refinement_cache()

    def _edit_refinement_settings(self) -> None:
        """Open class-specific probability-field refinement settings."""
        self._reconcile_refinement_settings()
        calibrated = self._project_analysis_settings.calibration_source != "unset"
        dialog = ProbabilityRefinementSettingsDialog(
            self._project_form_classes,
            self._project_refinement_settings,
            calibrated,
            self,
            analysis_profile=self._project_analysis_settings.profile,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        self._project_refinement_settings = dialog.settings()
        self._invalidate_refinement_cache()
        self._reset_model_use_results(clear_prediction_cache=False)
        self._reset_analysis_result()
        self._update_refinement_summary()
        enabled = [item.class_value for item in self._project_refinement_settings.enabled_classes]
        self._logger.info(
            "Updated project probability refinement settings: "
            f"enabled_classes={enabled}, digest={probability_refinement_settings_digest(self._project_refinement_settings)}"
        )

    def _update_refinement_summary(self) -> None:
        """Display whether project probability refinement is enabled."""
        enabled = len(self._project_refinement_settings.enabled_classes)
        self._project_refinement_summary.setText(
            tr("refinement_summary_enabled", count=enabled) if enabled else tr("refinement_summary_disabled")
        )

    def _invalidate_refinement_cache(self) -> None:
        """Discard derived refinement results without removing raw inference."""
        self._model_prediction_cache.clear_prefix("refinement_")
        self._current_probability_result = None
        self._current_probability_refinement = None

    def _analysis_sample_image_path(self) -> Path | None:
        """Select the most relevant project image for DPI calibration.

        Returns
        -------
        pathlib.Path or None
            Current image when it belongs to the configured image directory,
            otherwise the first supported image in that directory.
        """
        image_dir_text = self._project_image_dir_edit.text().strip()
        if not image_dir_text:
            return None
        image_dir = Path(image_dir_text)
        if not image_dir.is_dir():
            return None
        if self._project is not None and 0 <= self._current_index < len(self._project.entries):
            current = self._project.entries[self._current_index].image_path
            try:
                if current.parent.resolve() == image_dir.resolve():
                    return current
            except OSError:
                pass
        return next(
            (path for path in sorted(image_dir.iterdir()) if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS),
            None,
        )

    def _update_project_class_summary(self) -> None:
        """Display the number of classes currently defined in the form."""
        self._project_classes_summary.setText(str(len(self._project_form_classes)))

    def _profile_from_form(self) -> ProjectProfile:
        """Validate project fields and build a profile.

        Returns
        -------
        ProjectProfile
            Profile represented by the project form.

        Raises
        ------
        ValueError
            If names, directories, or classes are invalid.
        """
        name = self._project_name_edit.text().strip()
        image_dir = Path(self._project_image_dir_edit.text().strip())
        label_dir = Path(self._project_label_dir_edit.text().strip())
        if not name:
            raise ValueError("Project name is required.")
        if not image_dir.is_dir():
            raise ValueError("The image directory does not exist.")
        if not label_dir.exists():
            label_dir.mkdir(parents=True, exist_ok=True)
        if not label_dir.is_dir():
            raise ValueError("The label directory is not a directory.")
        if not self._project_form_classes:
            raise ValueError("At least one class is required.")
        analysis = replace(self._project_analysis_settings, profile=str(self._project_analysis_profile_combo.currentData()))
        if analysis.profile == "fine_root" and not analysis.root_class_values:
            raise ValueError(tr("root_class_required"))
        return ProjectProfile(
            name,
            image_dir,
            label_dir,
            tuple(self._project_form_classes),
            analysis,
            self._project_refinement_settings,
            self._refinement_tuning_images,
        )

    def _save_project_profile(self) -> None:
        """Validate, persist, and activate the project form."""
        try:
            profile = self._profile_from_form()
            self._project_registry.save(profile)
            self._refresh_project_selector(profile.name)
            self._load_profile(profile)
            self._logger.info(f"Saved project profile: {profile.name}")
            self.statusBar().showMessage(tr("project_saved", name=profile.name), 5000)
        except Exception as exc:
            self._logger.error("Project save failed", exc)
            QMessageBox.critical(self, tr("project_save_error"), str(exc))

    def _load_selected_project(self) -> None:
        """Activate the profile selected in the saved-project list."""
        profile = self._project_selector.currentData()
        if isinstance(profile, ProjectProfile):
            self._load_profile(profile)

    def _delete_selected_project(self) -> None:
        """Delete the selected profile while preserving all project data."""
        profile = self._project_selector.currentData()
        if not isinstance(profile, ProjectProfile):
            return
        answer = QMessageBox.question(
            self,
            tr("delete_project"),
            tr("delete_project_confirmation", name=profile.name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        try:
            if not self._project_registry.delete(profile.name):
                return
            self._refresh_project_selector()
            if self._project_name_edit.text().strip().casefold() == profile.name.casefold():
                self._project_name_edit.clear()
                self._project_active_status.setText(tr("deleted_project_still_open"))
            self._logger.info(f"Deleted project profile without deleting data: {profile.name}")
            self.statusBar().showMessage(tr("project_deleted", name=profile.name), 5000)
        except Exception as exc:
            self._logger.error("Project profile deletion failed", exc)
            QMessageBox.critical(self, tr("project_delete_error"), str(exc))

    def _load_profile(self, profile: ProjectProfile) -> None:
        """Load a saved profile into the form and activate its project.

        Parameters
        ----------
        profile:
            Saved project configuration to open.
        """
        self._project_name_edit.setText(profile.name)
        self._project_image_dir_edit.setText(str(profile.image_dir))
        self._project_label_dir_edit.setText(str(profile.label_dir))
        self._project_form_classes = list(profile.classes)
        self._project_analysis_settings = profile.analysis
        assert profile.refinement is not None
        self._project_refinement_settings = profile.refinement
        self._refinement_tuning_images = profile.refinement_tuning_images
        self._sync_registration_controls_from_project()
        self._project_analysis_profile_combo.blockSignals(True)
        self._project_analysis_profile_combo.setCurrentIndex(max(0, self._project_analysis_profile_combo.findData(profile.analysis.profile)))
        self._project_analysis_profile_combo.blockSignals(False)
        self._analysis_mode_combo.setCurrentIndex(max(0, self._analysis_mode_combo.findData(profile.analysis.profile)))
        self._update_project_class_summary()
        self._update_refinement_summary()
        try:
            self._load_project(profile.image_dir, profile.label_dir, list(profile.classes))
            self._logger.info(f"Opened project profile: {profile.name}")
            self.statusBar().showMessage(tr("project_loaded", name=profile.name), 5000)
        except Exception as exc:
            self._logger.error("Project profile loading failed", exc)
            QMessageBox.critical(self, tr("project_settings_error"), str(exc))

    def _load_project(
        self,
        image_dir: Path,
        label_dir: Path,
        classes: list[ClassDefinition],
        class_config_path: Path | None = None,
    ) -> None:
        """Activate an annotation project from validated settings.

        Parameters
        ----------
        image_dir:
            Directory containing source images.
        label_dir:
            Directory containing or receiving annotation masks.
        classes:
            Project class definitions.
        class_config_path:
            Optional source class-definition file retained for file-based
            projects.
        """
        if not self._confirm_discard_changes():
            return

        self._project = AnnotationProject(
            image_dir=image_dir,
            label_dir=label_dir,
            classes=classes,
            class_config_path=class_config_path,
        )
        self._inference_assistant = None
        self._inference_previews.clear()
        self._reset_model_use_results()
        self._reset_analysis_result()
        self._invalidate_analysis_registration()
        self._populate_class_list()
        self._refresh_training_metric_classes()
        self._canvas.set_background_value(self._project.background_value())
        self._populate_file_list()
        self._update_progress_label()
        self._refresh_project_overview()
        self._refresh_inference_workspace()
        self._logger.info(f"Loaded project: images={image_dir}, labels={label_dir}, classes={len(classes)}")

        if self._project.entries:
            self._file_list.setCurrentRow(0)
        else:
            self.statusBar().showMessage(tr("no_images"), 5000)

    def _populate_class_list(self) -> None:
        """Rebuild the annotation class list from the active project."""
        self._class_list.clear()
        assert self._project is not None
        for cls in self._project.classes:
            item = QListWidgetItem(f"{cls.value}: {cls.name}")
            item.setData(Qt.ItemDataRole.UserRole, cls.value)
            color = QColor(cls.color)
            item.setBackground(color)
            item.setForeground(Qt.GlobalColor.white if color.lightness() < 128 else Qt.GlobalColor.black)
            self._class_list.addItem(item)
        if self._class_list.count() > 0:
            self._class_list.setCurrentRow(min(1, self._class_list.count() - 1))

    def _populate_file_list(self) -> None:
        """Rebuild the image list while preserving its configured view mode."""
        self._file_list.clear()
        assert self._project is not None
        self._configure_file_list_mode()
        for entry in self._project.entries:
            item = self._create_file_list_item(entry)
            item.setData(Qt.ItemDataRole.UserRole, entry)
            self._file_list.addItem(item)
        self._file_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)

    def _set_thumbnail_view(self, enabled: bool) -> None:
        """Switch between compact filenames and cached thumbnail tiles.

        Parameters
        ----------
        enabled:
            ``True`` to display thumbnails; ``False`` for compact filenames.
        """
        if self._project is None:
            return
        selected_row = self._file_list.currentRow()
        self._populate_file_list()
        if selected_row >= 0:
            self._file_list.setCurrentRow(selected_row)

    def _configure_file_list_mode(self) -> None:
        """Configure list geometry for compact or thumbnail presentation."""
        if self._thumbnail_check.isChecked():
            self._file_list.setViewMode(QListView.ViewMode.IconMode)
            self._file_list.setIconSize(QSize(100, 100))
            self._file_list.setGridSize(QSize(130, 145))
            self._file_list.setResizeMode(QListView.ResizeMode.Adjust)
            self._file_list.setWordWrap(True)
            return
        self._file_list.setViewMode(QListView.ViewMode.ListMode)
        self._file_list.setIconSize(QSize())
        self._file_list.setGridSize(QSize())
        self._file_list.setWordWrap(False)

    def _create_file_list_item(self, entry) -> QListWidgetItem:
        """Create one image-list item for the active display mode.

        Parameters
        ----------
        entry:
            Project image entry represented by the item.

        Returns
        -------
        QListWidgetItem
            Item containing a filename and, when enabled, a cached thumbnail.
        """
        item = QListWidgetItem(entry.image_path.name)
        item.setToolTip(str(entry.image_path))
        if not self._thumbnail_check.isChecked():
            return item
        thumbnail = self._thumbnail_cache.get_thumbnail(entry.image_path, (100, 100))
        if thumbnail is None:
            pixmap = QPixmap(str(entry.image_path))
            if not pixmap.isNull():
                thumbnail = pixmap.scaled(100, 100, Qt.AspectRatioMode.KeepAspectRatio, Qt.TransformationMode.SmoothTransformation)
                self._thumbnail_cache.store_thumbnail(entry.image_path, thumbnail, (100, 100))
        if thumbnail is not None:
            item.setIcon(QIcon(thumbnail))
        return item

    def _update_progress_label(self) -> None:
        """Refresh the active project's labeled-image progress text."""
        if self._project is None:
            self._progress_label.setText(tr("no_project"))
            return
        self._progress_label.setText(tr("progress", labeled=self._project.labeled_count(), total=len(self._project.entries)))

    def _on_file_selected(self, row: int) -> None:
        """Load the image selected in the project file list.

        Parameters
        ----------
        row:
            Zero-based list row, or a negative value when selection is cleared.
        """
        if row < 0 or self._project is None or self._current_index == row:
            return
        if not self._confirm_discard_changes():
            self._file_list.blockSignals(True)
            self._file_list.setCurrentRow(self._current_index)
            self._file_list.blockSignals(False)
            return
        self._load_entry(row)

    def _load_entry(self, index: int) -> None:
        """Load an image and its current mask into the annotation canvas.

        Parameters
        ----------
        index:
            Zero-based project entry index.
        """
        assert self._project is not None
        if self._canvas.mask is not None:
            self._previous_mask = self._canvas.mask.copy()
        entry = self._project.entries[index]
        image = self._project.load_image(entry)
        mask = self._project.load_mask(entry)
        self._canvas.set_background_value(self._project.background_value())
        self._canvas.set_content(image, mask, self._project._color_lut)
        self._current_index = index
        self._clean_mask = mask.copy()
        self._dirty = False
        self._image_label.setText(entry.image_path.name)
        self.statusBar().showMessage(tr("image_position", current=index + 1, total=len(self._project.entries), name=entry.image_path.name))

    def _on_class_selected(self, row: int) -> None:
        """Set the canvas class from a class-list selection.

        Parameters
        ----------
        row:
            Zero-based class row, or a negative value when selection is
            cleared.
        """
        if row < 0:
            return
        item = self._class_list.item(row)
        if item is not None:
            self._canvas.set_class_value(int(item.data(Qt.ItemDataRole.UserRole)))

    def _select_class_by_index(self, index: int) -> None:
        """Select a class by zero-based index from a keyboard shortcut.

        Parameters
        ----------
        index:
            Class-list index to select.
        """
        if 0 <= index < self._class_list.count():
            self._class_list.setCurrentRow(index)

    def _select_tool(self, kind: ToolKind) -> None:
        """Activate an annotation tool and synchronize toolbar state.

        Parameters
        ----------
        kind:
            Tool mode to activate on the canvas.
        """
        for tool_kind, action in self._tool_actions.items():
            action.setChecked(tool_kind == kind)
        self._canvas.set_tool(kind)

    def _on_mask_changed(self) -> None:
        """Update the dirty flag after the canvas mask changes."""
        mask = self._canvas.mask
        self._dirty = self._clean_mask is None or mask is None or not np.array_equal(mask, self._clean_mask)

    def _update_history_actions(self, can_undo: bool, can_redo: bool) -> None:
        """Keep annotation history actions synchronized with the current image.

        Parameters
        ----------
        can_undo, can_redo:
            Whether the corresponding history operation is currently valid.
        """
        self._undo_action.setEnabled(can_undo)
        self._redo_action.setEnabled(can_redo)

    def _save_current_mask(self) -> None:
        """Persist the current mask and synchronize project status."""
        if self._project is None or self._current_index < 0 or self._canvas.mask is None:
            return
        entry = self._project.entries[self._current_index]
        self._project.save_mask(entry, self._canvas.mask)
        self._dirty = False
        self._clean_mask = self._canvas.mask.copy()
        self._previous_mask = self._canvas.mask.copy()
        self._reset_model_use_results(clear_prediction_cache=False)
        self._reset_analysis_result()
        self._refresh_file_list_item(self._current_index)
        self._update_progress_label()
        self.statusBar().showMessage(tr("saved", name=entry.label_path.name), 3000)
        self._logger.info(f"Saved annotation mask: {entry.label_path}")

    def _refresh_file_list_item(self, index: int) -> None:
        """Refresh one image-list item after its label state changes.

        Parameters
        ----------
        index:
            Zero-based project entry index.
        """
        assert self._project is not None
        entry = self._project.entries[index]
        item = self._file_list.item(index)
        if item is not None:
            replacement = self._create_file_list_item(entry)
            item.setText(replacement.text())
            item.setIcon(replacement.icon())
            item.setToolTip(replacement.toolTip())

    def _goto_previous(self) -> None:
        """Select the previous project image when available."""
        if self._current_index > 0:
            self._file_list.setCurrentRow(self._current_index - 1)

    def _goto_next(self) -> None:
        """Select the next project image when available."""
        if self._project and self._current_index < len(self._project.entries) - 1:
            self._file_list.setCurrentRow(self._current_index + 1)

    def _copy_from_previous(self) -> None:
        """Copy the previous image mask into the current canvas."""
        if self._canvas.mask is None:
            return
        copied = copy_mask_from_previous(self._previous_mask, self._canvas.mask.shape)
        if copied is None:
            QMessageBox.information(self, tr("copy"), tr("no_previous_mask"))
            return
        self._canvas.replace_mask(copied)
        self.statusBar().showMessage(tr("copied_previous_mask"), 3000)

    def _reload_classes(self) -> None:
        """Reload legacy file-based class definitions for the active project."""
        if self._project is None or self._project.class_config_path is None:
            QMessageBox.information(self, tr("class_definition"), tr("no_class_file"))
            return
        classes = load_classes(self._project.class_config_path)
        self._project.classes = classes
        self._project_form_classes = list(classes)
        self._reconcile_refinement_settings()
        self._update_refinement_summary()
        self._project._value_to_class = {cls.value: cls for cls in classes}
        self._project._color_lut = self._project._build_color_lut(classes)
        self._inference_assistant = None
        self._inference_previews.clear()
        self._reset_model_use_results()
        self._reset_analysis_result()
        self._refresh_inference_workspace()
        self._populate_class_list()
        if self._current_index >= 0:
            self._load_entry(self._current_index)
        self.statusBar().showMessage(tr("classes_reloaded"), 3000)
        self._logger.info("Reloaded class definitions")

    def _load_model_dialog(self) -> None:
        """Select and load a class-compatible RootStats checkpoint."""
        if self._project is None:
            QMessageBox.information(self, tr("model_assistance"), tr("no_project"))
            return
        model_path, _ = QFileDialog.getOpenFileName(
            self,
            tr("select_model_file"),
            str(self._base_dir),
            tr("checkpoint_files"),
        )
        if not model_path:
            return
        try:
            from annotator.inference import SegmentationInferenceAssistant

            assistant = SegmentationInferenceAssistant.from_file(Path(model_path), self._project.classes)
            self._validate_model_classes(assistant)
            self._inference_assistant = assistant
            self._inference_previews.clear()
            self._reset_model_use_results()
            self._reset_analysis_result()
            self._refresh_inference_workspace()
            self.statusBar().showMessage(tr("model_loaded", name=Path(model_path).name), 5000)
            self._logger.info(
                "Loaded inference model: "
                f"path={model_path}, input_size={assistant.info.input_size}, "
                f"preprocessing={assistant.info.preprocessing_config}, "
                f"preprocessing_metadata_present={assistant.info.preprocessing_metadata_present}"
            )
            if not assistant.info.preprocessing_metadata_present:
                self._logger.warning(
                    f"Checkpoint does not record preprocessing metadata; inference will use no preprocessing: {model_path}"
                )
                QMessageBox.warning(
                    self,
                    tr("preprocessing_metadata_warning_title"),
                    tr("preprocessing_metadata_missing"),
                )
        except Exception as exc:
            self._logger.error("Model loading failed", exc)
            QMessageBox.critical(self, tr("model_error"), str(exc))

    def _validate_model_classes(self, assistant: Any) -> None:
        """Ensure a loaded model uses the active project's class values.

        Parameters
        ----------
        assistant:
            Inference assistant whose checkpoint metadata is validated.

        Raises
        ------
        ValueError
            If the checkpoint contains class values absent from the project.
        """
        assert self._project is not None
        model_values = set(assistant.info.class_values)
        project_values = {item.value for item in self._project.classes}
        if not model_values.issubset(project_values):
            raise ValueError(
                tr(
                    "model_class_mismatch",
                    model_values=sorted(model_values),
                    project_values=sorted(project_values),
                )
            )

    def _run_inference(self) -> None:
        """Predict and preview a mask for the current annotation image."""
        if self._project is None or self._current_index < 0:
            return
        if self._inference_assistant is None:
            QMessageBox.information(self, tr("model_assistance"), tr("model_not_loaded"))
            return
        try:
            self._validate_model_classes(self._inference_assistant)
            entry = self._project.entries[self._current_index]
            use_refined = self._annotation_result_mode_combo.currentData() == "refined"
            prediction = self._workflow_prediction_for_entry(
                self._current_index,
                entry,
                refined=use_refined,
            )
            self._canvas.replace_mask(prediction)
            self.statusBar().showMessage(tr("inference_complete"), 5000)
            self._logger.info(f"Applied inference to current image: {entry.image_path}")
        except Exception as exc:
            self._logger.error("Current-image inference failed", exc)
            QMessageBox.critical(self, tr("inference_error"), str(exc))

    def _populate_scripts_menu(self) -> None:
        """Rebuild the script menu from the persistent plugin registry."""
        self._scripts_menu.clear()
        self._scripts_menu.addAction(self._register_script_action)
        plugins = self._script_registry.list_plugins()
        if not plugins:
            empty_action = QAction(tr("no_registered_scripts"), self)
            empty_action.setEnabled(False)
            self._scripts_menu.addAction(empty_action)
            return

        self._scripts_menu.addSeparator()
        for plugin in plugins:
            action = QAction(plugin.name, self)
            action.setToolTip(str(plugin.path))
            action.triggered.connect(lambda checked=False, selected=plugin: self._run_registered_script(selected))
            self._scripts_menu.addAction(action)

    def _register_script_dialog(self) -> None:
        """Select and register a Python annotation script."""
        script_path, _ = QFileDialog.getOpenFileName(
            self,
            tr("select_script"),
            str(self._base_dir / "config"),
            tr("python_scripts"),
        )
        if not script_path:
            return
        try:
            plugin = self._script_registry.register(Path(script_path))
            self.statusBar().showMessage(tr("script_registered", name=plugin.name), 5000)
        except Exception as exc:
            QMessageBox.critical(self, tr("script_registration_error"), str(exc))

    def _run_registered_script(self, plugin: ScriptPlugin) -> None:
        """Launch a registered annotation script for the current image.

        Parameters
        ----------
        plugin:
            Registered script descriptor to execute in an isolated temporary
            directory.
        """
        if self._active_script_process is not None:
            QMessageBox.information(self, tr("scripts"), tr("script_running", name=self._active_script_invocation.plugin.name))
            return
        if self._project is None or self._current_index < 0 or self._canvas.mask is None:
            QMessageBox.information(self, tr("scripts"), tr("no_project"))
            return

        answer = QMessageBox.question(
            self,
            tr("run_script"),
            tr("run_script_confirmation", name=plugin.name),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return

        entry = self._project.entries[self._current_index]
        try:
            invocation = create_invocation(
                plugin,
                image_path=entry.image_path,
                label_path=entry.label_path,
                mask=self._canvas.mask,
                classes=self._project.classes,
            )
            program, arguments = invocation.command
            process = QProcess(self)
            process.setProgram(program)
            process.setArguments(arguments)
            process.setWorkingDirectory(str(plugin.path.parent))
            process.finished.connect(lambda exit_code, _status, current=process: self._finish_script(current, exit_code))
            process.errorOccurred.connect(lambda _error, current=process: self._on_script_process_error(current))

            timer = QTimer(self)
            timer.setSingleShot(True)
            timer.timeout.connect(self._stop_timed_out_script)

            self._active_script_invocation = invocation
            self._active_script_process = process
            self._script_timeout_timer = timer
            self._script_timed_out = False
            process.start()
            timer.start(60_000)
            self.statusBar().showMessage(tr("script_running", name=plugin.name))
        except Exception as exc:
            QMessageBox.critical(self, tr("script_error"), str(exc))

    def _stop_timed_out_script(self) -> None:
        """Kill the active plugin process after its execution timeout."""
        if self._active_script_process is not None and self._active_script_process.state() != QProcess.ProcessState.NotRunning:
            self._script_timed_out = True
            self._active_script_process.kill()

    def _on_script_process_error(self, process: QProcess) -> None:
        """Handle a process error for the currently running plugin.

        Parameters
        ----------
        process:
            Script process that emitted the error signal.
        """
        if process is not self._active_script_process:
            return
        if process.state() == QProcess.ProcessState.NotRunning:
            self._finish_script(process, -1)

    def _finish_script(self, process: QProcess, exit_code: int) -> None:
        """Validate and apply outputs from a completed annotation script.

        Parameters
        ----------
        process:
            Process that completed.
        exit_code:
            Operating-system process exit code.
        """
        if process is not self._active_script_process or self._active_script_invocation is None:
            return

        invocation = self._active_script_invocation
        timer = self._script_timeout_timer
        if timer is not None:
            timer.stop()
        stdout = bytes(process.readAllStandardOutput()).decode(errors="replace").strip()
        stderr = bytes(process.readAllStandardError()).decode(errors="replace").strip()
        self._active_script_process = None
        self._active_script_invocation = None
        self._script_timeout_timer = None

        if self._script_timed_out:
            invocation.discard()
            QMessageBox.critical(self, tr("script_error"), f"{tr('script_failed')}: timed out after 60 seconds.")
            return
        if exit_code != 0:
            invocation.discard()
            details = stderr or stdout or process.errorString()
            QMessageBox.critical(self, tr("script_error"), f"{tr('script_failed')} ({exit_code})\n{details}")
            return

        try:
            result = invocation.collect_result()
            if result.mask is not None:
                self._canvas.replace_mask(result.mask)
                self.statusBar().showMessage(tr("script_mask_applied"), 5000)
            elif result.message:
                self.statusBar().showMessage(result.message, 5000)
            else:
                self.statusBar().showMessage(tr("script_finished", name=invocation.plugin.name), 5000)
        except Exception as exc:
            QMessageBox.critical(self, tr("script_error"), f"{tr('script_failed')}\n{exc}\n{stderr or stdout}")

    def _cancel_active_script(self) -> None:
        """Stop an active plugin process before the application is closed."""
        if self._script_timeout_timer is not None:
            self._script_timeout_timer.stop()
        if self._active_script_process is not None and self._active_script_process.state() != QProcess.ProcessState.NotRunning:
            self._active_script_process.kill()
        if self._active_script_invocation is not None:
            self._active_script_invocation.discard()
        self._active_script_process = None
        self._active_script_invocation = None
        self._script_timeout_timer = None

    def _refresh_project_overview(self) -> None:
        """Refresh the project status shown on the project workspace."""
        if self._project is None:
            self._project_active_status.setText(tr("no_project"))
            return
        self._project_active_status.setText(tr("progress", labeled=self._project.labeled_count(), total=len(self._project.entries)))

    def _refresh_inference_workspace(self) -> None:
        """Refresh the loaded-model summary on the model-use workspace."""
        self._refresh_probability_selectors()
        if self._inference_assistant is None:
            self._inference_model_label.setText(tr("no_model_loaded"))
            return
        info = self._inference_assistant.info
        enabled_steps = [
            tr(f"preprocessing_{step['name']}")
            for step in info.preprocessing_config
            if step.get("enabled", True)
        ]
        pipeline = " → ".join(enabled_steps) if enabled_steps else tr("preprocessing_none")
        size_summary = (
            tr("model_input_size_summary", width=info.input_size[0], height=info.input_size[1])
            if info.input_size is not None
            else tr("model_input_size_unavailable")
        )
        lines = [
            f"{info.path.name} ({info.model_name})",
            size_summary,
            tr("model_preprocessing_summary", pipeline=pipeline),
        ]
        if not info.preprocessing_metadata_present:
            lines.append(tr("preprocessing_metadata_missing"))
        self._inference_model_label.setText("\n".join(lines))

    def _set_training_mode(self, mode: TrainingStartMode) -> None:
        """Select one training-start route.

        Parameters
        ----------
        mode:
            New, exact-resume, or weights-only warm-start route.
        """
        self._training_mode_buttons[mode].setChecked(True)

    def _on_training_mode_toggled(self, mode: TrainingStartMode, checked: bool) -> None:
        """Apply settings and control states after a training-route change.

        Parameters
        ----------
        mode:
            Route represented by the toggled radio button.
        checked:
            Whether the button became selected.
        """
        if not checked:
            return
        previous_mode = self._training_start_mode
        self._training_mode_settings[previous_mode] = deepcopy(self._training_settings)
        self._training_start_mode = mode
        if mode in self._training_mode_settings:
            self._training_settings = deepcopy(self._training_mode_settings[mode])
        elif self._training_checkpoint_inspection is not None:
            self._apply_training_checkpoint_settings(self._training_checkpoint_inspection)
        self._refresh_training_preprocessing_summary()
        self._refresh_training_mode_ui(reset_output=True)

    def _default_training_output_path(self) -> Path:
        """Return a non-overwriting output directory for the selected route.

        Returns
        -------
        Path
            Timestamped path under the application model directory.
        """
        suffix = {
            TrainingStartMode.new: "new",
            TrainingStartMode.exact_resume: "resume",
            TrainingStartMode.warm_start: "warm-start",
        }[self._training_start_mode]
        return self._base_dir / "models" / f"{datetime.now():%Y%m%d-%H%M%S}-{suffix}"

    def _training_checkpoint_reason(self) -> str | None:
        """Return a stable incompatibility reason for the selected route.

        Returns
        -------
        str or None
            Translation-key suffix, or ``None`` when compatible.
        """
        inspection = self._training_checkpoint_inspection
        if inspection is None:
            return "not_selected"
        meta = inspection.meta
        if meta.task is not TaskKind.semantic_segmentation:
            return "task"
        if self._training_model_combo.findData(meta.model.model) < 0:
            return "model"
        if meta.input is None or not meta.input.classes:
            return "input"
        if self._project is None:
            return "project"
        checkpoint_values = [int(item.value) for item in meta.input.classes]
        project_values = [int(item.value) for item in self._project.classes if not item.ignore]
        if checkpoint_values != project_values:
            return "classes"
        if self._training_start_mode is TrainingStartMode.exact_resume:
            if meta.input.dataset_fingerprint is None:
                return "input"
            if not inspection.exact_resume_available:
                return inspection.exact_resume_reason
        return None

    def _training_checkpoint_summary_text(self, inspection: CheckpointInspection) -> str:
        """Format checkpoint metadata for the training-source panel.

        Parameters
        ----------
        inspection:
            Metadata-only checkpoint inspection.

        Returns
        -------
        str
            Localized multi-line summary.
        """
        meta = inspection.meta
        result = meta.result
        optimizer = meta.parameters.optimizer
        scheduler = optimizer.scheduler
        steps = []
        if meta.input is not None:
            steps = [
                tr(f"preprocessing_{step['name']}")
                for step in meta.input.preprocessing or []
                if step.get("enabled", True)
            ]
        classes = (
            ", ".join(f"{item.name} ({item.value})" for item in meta.input.classes or [])
            if meta.input is not None
            else "-"
        )
        monitor = result.selection_metric if result is not None and result.selection_metric else meta.parameters.checkpoint.monitor.value
        score = "-"
        if result is not None and result.selection_score is not None:
            score = (
                f"{result.selection_score:.6f}"
                if monitor == "validation_loss"
                else f"{result.selection_score * 100:.2f}%"
            )
        return tr(
            "training_checkpoint_summary",
            model=meta.model.model,
            epoch=result.end_epoch if result is not None else "-",
            monitor=tr(f"monitor_{monitor}"),
            score=score,
            optimizer=optimizer.method,
            scheduler=scheduler.method if scheduler is not None else tr("scheduler_none"),
            preprocessing=" → ".join(steps) if steps else tr("preprocessing_none"),
            classes=classes or "-",
        )

    def _refresh_training_mode_ui(self, *, reset_output: bool = False) -> None:
        """Refresh controls, labels, and compatibility for the selected route.

        Parameters
        ----------
        reset_output:
            Whether to generate a new default output directory.
        """
        mode = self._training_start_mode
        checkpoint_required = mode is not TrainingStartMode.new
        self._training_checkpoint_box.setVisible(checkpoint_required)
        self._training_model_combo.setEnabled(mode is TrainingStartMode.new)
        self._training_preprocessing_button.setEnabled(mode is not TrainingStartMode.exact_resume)
        if reset_output or not self._training_output_edit.text().strip():
            self._training_output_edit.setText(str(self._default_training_output_path()))

        completed_epoch = 0
        if self._training_checkpoint_inspection is not None:
            result = self._training_checkpoint_inspection.meta.result
            completed_epoch = result.end_epoch if result is not None else 0
            self._training_checkpoint_summary.setText(
                self._training_checkpoint_summary_text(self._training_checkpoint_inspection)
            )
        else:
            self._training_checkpoint_summary.setText(tr("training_checkpoint_not_selected"))

        reason = self._training_checkpoint_reason() if checkpoint_required else None
        if checkpoint_required and reason is None:
            compatibility_key = (
                "training_checkpoint_exact_available"
                if mode is TrainingStartMode.exact_resume
                else "training_checkpoint_warm_available"
            )
            self._training_checkpoint_compatibility.setText(tr(compatibility_key))
        elif checkpoint_required and reason == "not_selected":
            self._training_checkpoint_compatibility.setText(tr("training_checkpoint_not_selected"))
        elif checkpoint_required and reason == "project":
            self._training_checkpoint_compatibility.setText(
                tr("training_checkpoint_incompatible", reason=tr("no_project"))
            )
        elif checkpoint_required and reason is not None:
            self._training_checkpoint_compatibility.setText(
                tr(
                    "training_checkpoint_incompatible",
                    reason=tr(f"training_checkpoint_reason_{reason}"),
                )
            )
        else:
            self._training_checkpoint_compatibility.clear()

        self._training_switch_warm_button.setVisible(
            mode is TrainingStartMode.exact_resume
            and self._training_checkpoint_inspection is not None
            and reason is not None
            and reason not in {"classes", "task", "model", "project"}
        )
        self._training_epochs_caption.setText(
            tr("additional_epochs") if mode is TrainingStartMode.exact_resume else tr("epochs")
        )
        self._training_epoch_projection.setVisible(mode is TrainingStartMode.exact_resume)
        if mode is TrainingStartMode.exact_resume:
            self._training_epoch_projection.setText(
                tr(
                    "training_epoch_projection",
                    completed=completed_epoch,
                    additional=self._training_epochs_spin.value(),
                    total=completed_epoch + self._training_epochs_spin.value(),
                )
            )
            self._training_start_button.setText(tr("start_exact_resume", epoch=completed_epoch))
        elif mode is TrainingStartMode.warm_start:
            self._training_start_button.setText(tr("start_warm_training"))
        else:
            self._training_start_button.setText(tr("start_new_training"))
        self._training_start_button.setEnabled(
            self._training_runner is None and (not checkpoint_required or reason is None)
        )
        self._training_estimate_button.setEnabled(self._training_start_button.isEnabled())

        if self._training_last_resume_checkpoint is not None:
            epoch = "-"
            try:
                resume_inspection = CheckPoint.inspect(self._training_last_resume_checkpoint)
                epoch = resume_inspection.meta.result.end_epoch if resume_inspection.meta.result is not None else "-"
            except Exception:
                pass
            self._training_resume_checkpoint.setText(
                tr(
                    "resume_checkpoint",
                    path=self._training_last_resume_checkpoint.name,
                    epoch=epoch,
                )
            )
        else:
            self._training_resume_checkpoint.setText(tr("resume_checkpoint_none"))
        self._training_continue_latest_button.setVisible(
            self._training_runner is None
            and self._training_last_resume_checkpoint is not None
            and self._training_last_resume_checkpoint.exists()
        )

    def _browse_training_checkpoint(self) -> None:
        """Select and inspect a model or continuation checkpoint."""
        selected, _ = QFileDialog.getOpenFileName(
            self,
            tr("training_checkpoint_source"),
            str(self._base_dir / "models"),
            tr("checkpoint_files"),
        )
        if selected:
            self._training_checkpoint_edit.setText(selected)
            self._load_training_checkpoint(Path(selected))

    def _load_training_checkpoint_from_edit(self) -> None:
        """Inspect the checkpoint path entered by the user."""
        value = self._training_checkpoint_edit.text().strip()
        if value:
            self._load_training_checkpoint(Path(value))

    def _load_training_checkpoint(self, path: Path) -> None:
        """Load checkpoint metadata and populate inherited training settings.

        Parameters
        ----------
        path:
            RootStats checkpoint archive.
        """
        try:
            inspection = CheckPoint.inspect(path)
            self._training_checkpoint_path = path
            self._training_checkpoint_inspection = inspection
            self._apply_training_checkpoint_settings(inspection)
            self._training_mode_settings[self._training_start_mode] = deepcopy(self._training_settings)
            self._refresh_training_preprocessing_summary()
            self._refresh_training_mode_ui()
            self._logger.info(f"Loaded training checkpoint metadata: {path}")
        except Exception as exc:
            self._training_checkpoint_path = None
            self._training_checkpoint_inspection = None
            self._training_checkpoint_summary.setText(tr("training_checkpoint_not_selected"))
            self._training_checkpoint_compatibility.setText(str(exc))
            self._logger.error("Training checkpoint inspection failed", exc)
            QMessageBox.critical(self, tr("training_checkpoint_load_error"), str(exc))
            self._refresh_training_mode_ui()

    def _apply_training_checkpoint_settings(self, inspection: CheckpointInspection) -> None:
        """Restore checkpoint settings into the training form.

        Parameters
        ----------
        inspection:
            Inspected source checkpoint.
        """
        meta = inspection.meta
        input_setting = meta.input
        optimizer = meta.parameters.optimizer
        scheduler = optimizer.scheduler
        model_index = self._training_model_combo.findData(meta.model.model)
        if model_index >= 0:
            self._training_model_combo.setCurrentIndex(model_index)
        device_text = str(meta.device)
        gpu_ids: list[int] = []
        if device_text.startswith("cuda:"):
            try:
                gpu_ids = [int(device_text.split(":", 1)[1])]
            except ValueError:
                gpu_ids = []
        options = input_setting.options if input_setting is not None else None
        self._training_settings = {
            "model_name": meta.model.model,
            "architecture": deepcopy(meta.model.architecture),
            "preprocessing": deepcopy(input_setting.preprocessing or []) if input_setting is not None else [],
            "batch_size": int(input_setting.batch_size or 4) if input_setting is not None else 4,
            "num_workers": int(options.num_loader_workers) if options is not None else 0,
            "validation_ratio": float(options.validation_ratio) if options is not None else 0.2,
            "split_seed": int(options.split_seed) if options is not None else 42,
            "oversampling": (
                {
                    "enabled": options.oversampling.enabled,
                    "strategy": options.oversampling.strategy,
                    "target_class_values": list(options.oversampling.target_class_values),
                    "saturation_ratio": options.oversampling.saturation_ratio,
                    "maximum_multiplier": options.oversampling.maximum_multiplier,
                    "baseline_share": options.oversampling.baseline_share,
                    "minimum_target_pixels": options.oversampling.minimum_target_pixels,
                }
                if options is not None
                else {
                    "enabled": False, "strategy": "ratio", "target_class_values": [],
                    "saturation_ratio": 0.05, "maximum_multiplier": 3.0,
                    "baseline_share": 0.5, "minimum_target_pixels": 1,
                }
            ),
            "device": "cuda" if device_text.startswith("cuda") else "cpu",
            "gpu_ids": gpu_ids,
            "optimizer_method": optimizer.method,
            "optimizer_options": deepcopy(optimizer.options),
            "scheduler_method": scheduler.method if scheduler is not None else None,
            "scheduler_options": deepcopy(scheduler.options) if scheduler is not None else {},
            "enable_earlystop": meta.parameters.early_stop.enable,
            "earlystop_patience": meta.parameters.early_stop.patience,
            "earlystop_delta": meta.parameters.early_stop.delta,
            "checkpoint_save_policy": meta.parameters.checkpoint.save_policy.value,
            "checkpoint_monitor": meta.parameters.checkpoint.monitor.value,
            "checkpoint_class_value": meta.parameters.checkpoint.class_value,
        }

    def _browse_training_output(self) -> None:
        """Select an existing empty output directory."""
        selected = QFileDialog.getExistingDirectory(
            self,
            tr("training_output_directory"),
            self._training_output_edit.text() or str(self._base_dir / "models"),
        )
        if selected:
            self._training_output_edit.setText(selected)

    def _continue_from_latest_training_state(self) -> None:
        """Populate the exact-resume route from the latest completed run."""
        if self._training_last_resume_checkpoint is None:
            return
        self._set_training_mode(TrainingStartMode.exact_resume)
        self._training_checkpoint_edit.setText(str(self._training_last_resume_checkpoint))
        self._load_training_checkpoint(self._training_last_resume_checkpoint)

    def _edit_training_model_settings(self) -> None:
        """Open advanced settings for the selected training model."""
        model_name = str(self._training_model_combo.currentData())
        classes = (
            [
                (item.value, item.name)
                for item in self._project.classes
                if not item.ignore and item.value != self._project.background_value()
            ]
            if self._project is not None
            else []
        )
        edit_policy = {
            TrainingStartMode.new: "all",
            TrainingStartMode.exact_resume: "runtime",
            TrainingStartMode.warm_start: "warm_start",
        }[self._training_start_mode]
        dialog = ModelSettingsDialog(
            model_name,
            self._training_settings,
            self,
            classes=classes,
            edit_policy=edit_policy,
        )
        if dialog.exec() == dialog.DialogCode.Accepted:
            settings = deepcopy(self._training_settings)
            settings.update(dialog.settings())
            settings["model_name"] = model_name
            self._training_settings = settings
            self._training_mode_settings[self._training_start_mode] = deepcopy(settings)
            self._training_log.appendPlainText(tr("training_settings_updated", model=self._training_model_combo.currentText()))
            self._logger.info(f"Updated training settings: {self._training_settings}")

    def _refresh_training_metric_classes(self) -> None:
        """Populate the progress class selector from the active project."""
        selected = self._training_metric_class.currentData()
        self._training_metric_class.blockSignals(True)
        self._training_metric_class.clear()
        if self._project is not None:
            for item in self._project.classes:
                if not item.ignore:
                    self._training_metric_class.addItem(item.name, item.value)
        if selected is not None:
            self._training_metric_class.setCurrentIndex(
                max(0, self._training_metric_class.findData(selected))
            )
        self._training_metric_class.blockSignals(False)
        self._update_training_metric_graph()
        self._refresh_training_mode_ui()

    def _update_training_metric_graph(self) -> None:
        """Switch between aggregate and selected-class validation series."""
        class_view = self._training_metric_scope.currentData() == "class"
        self._training_metric_class.setVisible(class_view)
        if class_view and self._training_metric_class.currentData() is not None:
            class_value = int(self._training_metric_class.currentData())
            prefix = f"V_Class_{class_value}"
            columns = (
                "Epoch",
                f"{prefix}_IoU",
                f"{prefix}_F1",
                f"{prefix}_Precision",
                f"{prefix}_Recall",
            )
        else:
            columns = ("Epoch", "V_MeanIoU", "V_MacroF1", "V_Accuracy")
        self._training_metrics_graph.set_columns(columns)

    def _reset_training_progress(self) -> None:
        """Clear charts and checkpoint recommendation before a new run."""
        self._training_graph.clear()
        self._training_metrics_graph.clear()
        self._training_recommended_checkpoint.setText(tr("recommended_checkpoint_none"))
        self._training_resume_checkpoint.setText(tr("resume_checkpoint_none"))
        self._training_continue_latest_button.setVisible(False)

    def _on_training_progress(self, packet: Any) -> None:
        """Update the live recommended-checkpoint summary from a progress packet."""
        data = packet.data.data
        if not isinstance(data, dict):
            return
        resume_path = str(data.get("ResumeCheckpointPath", ""))
        if resume_path:
            self._training_last_resume_checkpoint = Path(resume_path)
            self._training_resume_checkpoint.setText(
                tr(
                    "resume_checkpoint",
                    path=Path(resume_path).name,
                    epoch=data.get("Epoch", "-"),
                )
            )
        if not data.get("NewBest") or not data.get("CheckpointPath"):
            return
        self._training_last_recommended_checkpoint = Path(str(data["CheckpointPath"]))
        monitor = str(data.get("SelectionMetric", ""))
        score = float(data.get("SelectionScore", 0.0))
        score_text = f"{score:.6f}" if monitor == "validation_loss" else f"{score * 100:.2f}%"
        self._training_recommended_checkpoint.setText(
            tr(
                "recommended_checkpoint",
                path=Path(str(data["CheckpointPath"])).name,
                epoch=data.get("Epoch", "-"),
                metric=tr(f"monitor_{monitor}"),
                score=score_text,
            )
        )

    def _training_model_changed(self) -> None:
        """Replace architecture options with defaults for the selected model."""
        model_name = str(self._training_model_combo.currentData())
        self._training_settings["model_name"] = model_name
        try:
            from rootstats.ml.run.builder import complete_model_architecture

            self._training_settings["architecture"] = complete_model_architecture(model_name, {})
            if self._training_start_mode is TrainingStartMode.new:
                self._training_mode_settings[TrainingStartMode.new] = deepcopy(self._training_settings)
        except Exception as exc:
            self._logger.error(f"Could not initialize {model_name} architecture settings", exc)

    def _edit_training_preprocessing(self) -> None:
        """Open the ordered deterministic preprocessing editor."""
        dialog = PreprocessingSettingsDialog(
            self._training_settings["preprocessing"],
            self._analysis_sample_image_path(),
            self,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        self._training_settings["preprocessing"] = dialog.settings()
        self._training_mode_settings[self._training_start_mode] = deepcopy(self._training_settings)
        self._refresh_training_preprocessing_summary()
        self._training_log.appendPlainText(tr("preprocessing_updated"))
        self._logger.info(f"Updated training preprocessing: {self._training_settings['preprocessing']}")

    def _refresh_training_preprocessing_summary(self) -> None:
        """Refresh the concise preprocessing pipeline shown on the training page."""
        steps = [
            tr(f"preprocessing_{step['name']}")
            for step in self._training_settings["preprocessing"]
            if step.get("enabled", True)
        ]
        self._training_preprocessing_summary.setText(" → ".join(steps) if steps else tr("preprocessing_none"))

    def _create_training_model_for_inspection(self) -> tuple[Any, tuple[int, int]]:
        """Build the currently configured training model on the CPU.

        Returns
        -------
        tuple[typing.Any, tuple[int, int]]
            Model instance and source image height/width.

        Raises
        ------
        RuntimeError
            If no project image is available.
        """
        if self._project is None or not self._project.entries:
            raise RuntimeError(tr("no_project"))
        from rootstats.ml.run.builder import create_segmentation_model

        image = self._project.load_image(self._project.entries[0])
        height, width = image.shape[:2]
        model = create_segmentation_model(
            str(self._training_model_combo.currentData()),
            len(self._project.classes),
            self._training_settings["architecture"],
            max(height, width),
        )
        return model.cpu().eval(), (height, width)

    def _show_training_model_structure(self) -> None:
        """Show a human-readable summary of the configured training model."""
        if self._project is None or not self._project.entries:
            QMessageBox.information(self, tr("workspace_training"), tr("no_project"))
            return
        try:
            from rootstats.ml.utils.model_summary import summarize_model_structure

            model, input_size = self._create_training_model_for_inspection()
            summary = summarize_model_structure(model)
            dialog = ModelStructureDialog(
                summary,
                self._training_model_combo.currentText(),
                input_size,
                len(self._project.classes),
                dict(self._training_settings["architecture"]),
                self,
            )
            dialog.exec()
            self._logger.info(f"Displayed model structure for {self._training_model_combo.currentData()}")
        except Exception as exc:
            self._logger.error("Model structure display failed", exc)
            QMessageBox.critical(self, tr("model_structure_error"), str(exc))

    def _export_training_model_structure(self) -> None:
        """Export optional ONNX and TensorBoard model structure files."""
        if self._project is None or not self._project.entries:
            QMessageBox.information(self, tr("workspace_training"), tr("no_project"))
            return
        format_dialog = ModelExportDialog(self)
        if format_dialog.exec() != format_dialog.DialogCode.Accepted:
            return
        write_onnx, write_tfevent = format_dialog.formats()
        if not write_onnx and not write_tfevent:
            QMessageBox.information(self, tr("model_structure_output"), tr("select_output_format"))
            return

        default_dir = self._base_dir / "models" / "exports"
        default_dir.mkdir(parents=True, exist_ok=True)
        selected_dir = QFileDialog.getExistingDirectory(self, tr("select_export_directory"), str(default_dir))
        if not selected_dir:
            return
        try:
            import torch

            from rootstats.ml.run.builder import export_model_structure

            model, (height, width) = self._create_training_model_for_inspection()
            sample = torch.zeros((1, 3, height, width), dtype=torch.float32)
            export_model_structure(
                model,
                sample,
                Path(selected_dir),
                write_onnx=write_onnx,
                write_tfevent=write_tfevent,
            )
            self._training_log.appendPlainText(tr("model_exported_log", path=selected_dir))
            self._logger.info(f"Exported model structure to {selected_dir}")
            self.statusBar().showMessage(tr("model_exported", path=selected_dir), 5000)
        except Exception as exc:
            self._logger.error("Model structure export failed", exc)
            QMessageBox.critical(self, tr("model_export_error"), str(exc))

    def _estimate_training_resources(self):
        """Inspect current settings and source headers before allocating training data."""
        from rootstats.ml.run.resources import estimate_training_resources

        if self._project is None:
            raise ValueError(tr("no_project"))
        entries = [entry for entry in self._project.entries if entry.is_labeled]
        if len(entries) < 2:
            raise ValueError(tr("training_requires_labels"))
        checkpoint_input = None
        if self._training_start_mode is not TrainingStartMode.new:
            entered = self._training_checkpoint_edit.text().strip()
            if entered and self._training_checkpoint_path != Path(entered):
                self._load_training_checkpoint(Path(entered))
            if not entered or self._training_checkpoint_reason() is not None:
                raise ValueError(tr("training_checkpoint_not_selected"))
            checkpoint_input = self._training_checkpoint_inspection.meta.input
        options = checkpoint_input.options if checkpoint_input is not None else None
        return estimate_training_resources(
            [(entry.image_path, entry.label_path) for entry in entries],
            model_name=str(self._training_model_combo.currentData()),
            architecture=dict(self._training_settings["architecture"]),
            num_classes=sum(not item.ignore for item in self._project.classes),
            batch_size=self._training_settings["batch_size"],
            optimizer_method=self._training_settings["optimizer_method"],
            optimizer_options=dict(self._training_settings["optimizer_options"]),
            device=self._training_settings["device"],
            gpu_ids=self._training_settings["gpu_ids"],
            num_workers=options.num_loader_workers if options is not None else 0,
            use_cache=options.use_cache if options is not None else False,
            checkpoint_source=checkpoint_input is not None,
        )

    @staticmethod
    def _training_resource_report(estimate) -> str:
        """Format the estimate in the current UI language."""
        def memory(value):
            return tr("resource_unknown") if value is None else f"{value / 1024**3:.2f} GiB"

        lines = [tr(
            "training_resource_summary", model=estimate.model_name, count=estimate.image_count,
            width=estimate.input_size[0], height=estimate.input_size[1], batch=estimate.batch_size,
            parameters=f"{estimate.parameter_count:,}", status=tr(f"resource_{estimate.status}"),
        )]
        for item in (estimate.host, *estimate.gpus):
            lines.append(tr(
                "training_resource_memory", name=item.name, required=memory(item.required_bytes),
                available=memory(item.available_bytes), total=memory(item.total_bytes),
                status=tr(f"resource_{item.status}"),
            ))
        lines.extend([
            tr("training_resource_breakdown", weights=memory(estimate.parameter_bytes),
               optimizer=memory(estimate.optimizer_bytes), activations=memory(estimate.activation_bytes),
               dataset=memory(estimate.dataset_bytes)),
            tr("training_resource_note"),
            tr("training_resource_advice"),
        ])
        return "\n\n".join(lines)

    def _show_training_resource_estimate(self) -> None:
        """Show a read-only estimate without creating a training run."""
        try:
            estimate = self._estimate_training_resources()
            report = self._training_resource_report(estimate)
            self._training_log.appendPlainText(report)
            QMessageBox.information(self, tr("training_resource_estimate"), report)
        except Exception as exc:
            self._logger.error("Training resource estimation failed", exc)
            QMessageBox.critical(self, tr("training_resource_estimate"), str(exc))

    def _start_training(self) -> None:
        """Validate project data, construct a runner, and start training."""
        if self._project is None:
            QMessageBox.information(self, tr("workspace_training"), tr("no_project"))
            return
        if self._training_runner is not None:
            QMessageBox.information(self, tr("workspace_training"), tr("training_running"))
            return

        labeled_entries = [entry for entry in self._project.entries if entry.is_labeled]
        if len(labeled_entries) < 2:
            QMessageBox.information(self, tr("workspace_training"), tr("training_requires_labels"))
            return

        if self._training_start_mode is not TrainingStartMode.new:
            entered_value = self._training_checkpoint_edit.text().strip()
            if not entered_value:
                self._refresh_training_mode_ui()
                return
            entered_path = Path(entered_value)
            if self._training_checkpoint_path != entered_path:
                self._load_training_checkpoint(entered_path)
            reason = self._training_checkpoint_reason()
            if reason is not None:
                self._refresh_training_mode_ui()
                return

        output_dir = Path(self._training_output_edit.text().strip())
        if not self._training_output_edit.text().strip() or output_dir.is_file():
            QMessageBox.information(self, tr("workspace_training"), tr("training_output_not_empty"))
            return
        if output_dir.exists() and any(output_dir.iterdir()):
            QMessageBox.information(self, tr("workspace_training"), tr("training_output_not_empty"))
            return

        try:
            from rootstats.analysis import parse_group
            from rootstats.ml.container.data import ImageClassificationClass
            from rootstats.ml.container.meta import TrainingType
            from rootstats.ml.run.builder import InputDataManager, TrainingConfig, create_runner
            from rootstats.ml.run.progress import CsvTrainingProgressWriter
            from rootstats.utils.transfer import Packet, PacketData, PacketHeader

            if self._training_settings["device"] == "cuda" and not self._training_settings["gpu_ids"]:
                QMessageBox.information(self, tr("workspace_training"), tr("select_gpu"))
                return

            estimate = self._estimate_training_resources()
            report = self._training_resource_report(estimate)
            self._training_log.appendPlainText(report)
            if estimate.status != "available":
                answer = QMessageBox.warning(
                    self, tr("training_resource_estimate"), report + "\n\n" + tr("training_resource_continue"),
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                    QMessageBox.StandardButton.No,
                )
                if answer != QMessageBox.StandardButton.Yes:
                    return

            data_manager = InputDataManager()
            split_groups = [
                parse_group(entry.image_path.name, self._project_analysis_settings.group_pattern)
                for entry in labeled_entries
            ]
            data_manager.add_data(
                [entry.image_path for entry in labeled_entries],
                [entry.label_path for entry in labeled_entries],
                group_ids=split_groups if len(set(split_groups)) >= 2 else None,
            )
            classes = [
                ImageClassificationClass(
                    id=item.id,
                    name=item.name,
                    value=item.value,
                    weight=item.weight,
                    ignore=item.ignore,
                    color=item.color,
                )
                for item in self._project.classes
            ]
            data_manager.add_classes(classes)
            output_dir.mkdir(parents=True, exist_ok=True)
            self._training_output_dir = output_dir
            self._training_progress_csv = output_dir / "training_progress.csv"
            self._reset_training_progress()
            progress_writer = CsvTrainingProgressWriter(self._training_progress_csv)
            subscribers = [self._training_progress_notifier, progress_writer]
            if self._training_start_mode is TrainingStartMode.new:
                config = TrainingConfig.create_new(
                    TrainingType.classification,
                    TaskKind.semantic_segmentation,
                    output_dir,
                    model_name=str(self._training_model_combo.currentData()),
                    model_architecture=dict(self._training_settings["architecture"]),
                    optimizer_method=self._training_settings["optimizer_method"],
                    optimizer_options=dict(self._training_settings["optimizer_options"]),
                    loss_method="CrossEntropy",
                    loss_options=[item.weight for item in classes if not item.ignore],
                    scheduler_method=self._training_settings["scheduler_method"],
                    scheduler_options=dict(self._training_settings["scheduler_options"]),
                    enable_earlystop=self._training_settings["enable_earlystop"],
                    earlystop_patience=self._training_settings["earlystop_patience"],
                    earlystop_delta=self._training_settings["earlystop_delta"],
                    checkpoint_save_policy=self._training_settings["checkpoint_save_policy"],
                    checkpoint_monitor=self._training_settings["checkpoint_monitor"],
                    checkpoint_class_value=self._training_settings["checkpoint_class_value"],
                    device=self._training_settings["device"],
                    gpu_ids=self._training_settings["gpu_ids"],
                    batch_size=self._training_settings["batch_size"],
                    num_workers=0,
                    report_subscribers=subscribers,
                    preprocessing=list(self._training_settings["preprocessing"]),
                )
                assert config.meta.input is not None and config.meta.input.options is not None
                config.meta.input.options.validation_ratio = float(self._training_settings["validation_ratio"])
                config.meta.input.options.split_seed = int(self._training_settings["split_seed"])
                config.meta.input.options.oversampling = OversamplingSetting(**self._training_settings["oversampling"])
            elif self._training_start_mode is TrainingStartMode.exact_resume:
                assert self._training_checkpoint_path is not None
                config = TrainingConfig.resume_exact(
                    output_dir,
                    self._training_checkpoint_path,
                    subscribers,
                    device=self._training_settings["device"],
                    gpu_ids=self._training_settings["gpu_ids"],
                    batch_size=self._training_settings["batch_size"],
                )
            else:
                assert self._training_checkpoint_path is not None
                config = TrainingConfig.create_from_checkpoint(
                    output_dir,
                    self._training_checkpoint_path,
                    subscribers,
                    device=self._training_settings["device"],
                    gpu_ids=self._training_settings["gpu_ids"],
                    batch_size=self._training_settings["batch_size"],
                )
                config.set_optimizer_setting(
                    self._training_settings["optimizer_method"],
                    dict(self._training_settings["optimizer_options"]),
                    self._training_settings["scheduler_method"],
                    dict(self._training_settings["scheduler_options"]),
                )
                config.set_loss_setting(
                    "CrossEntropy",
                    [item.weight for item in classes if not item.ignore],
                )
                config.set_early_stop_setting(
                    self._training_settings["enable_earlystop"],
                    self._training_settings["earlystop_patience"],
                    self._training_settings["earlystop_delta"],
                )
                config.set_checkpoint_setting(
                    self._training_settings["checkpoint_save_policy"],
                    self._training_settings["checkpoint_monitor"],
                    self._training_settings["checkpoint_class_value"],
                )
                assert config.meta.input is not None and config.meta.input.options is not None
                config.meta.input.preprocessing = deepcopy(self._training_settings["preprocessing"])
                config.meta.input.options.validation_ratio = float(self._training_settings["validation_ratio"])
                config.meta.input.options.split_seed = int(self._training_settings["split_seed"])
                config.meta.input.options.oversampling = OversamplingSetting(**self._training_settings["oversampling"])

            bundle = create_runner(data_manager, config)
            self._training_runner = bundle.runner
            self._training_hooks = bundle.hooks
            self._training_last_resume_checkpoint = None
            self._training_last_recommended_checkpoint = None

            if self._training_start_mode is TrainingStartMode.exact_resume and config.meta.result is not None:
                result = config.meta.result
                anchor = {
                    "Epoch": result.end_epoch,
                    "RunEpoch": 0,
                    "ResumeAnchor": True,
                    "StartMode": TrainingStartMode.exact_resume.value,
                    "ParentCheckpoint": config.meta.lineage.parent_checkpoint or "",
                    "T_Loss": result.final_loss,
                    "V_Loss": result.final_valloss,
                    **result.metrics,
                    "SelectionMetric": result.selection_metric,
                    "SelectionScore": result.selection_score,
                    "NewBest": False,
                    "CheckpointSaved": False,
                    "CheckpointPath": "",
                    "ResumeCheckpointPath": str(self._training_checkpoint_path or ""),
                }
                anchor_packet = Packet(
                    PacketHeader("TrainingProgress", seq_no=0, partial=True),
                    PacketData(anchor),
                )
                self._training_progress_notifier.update(anchor_packet)
                progress_writer.update(anchor_packet)
                self._training_log.appendPlainText(
                    tr("training_resume_anchor_log", epoch=result.end_epoch)
                )
            for warning in config.resume_warnings:
                warning_text = tr(f"training_resume_warning_{warning}")
                self._training_log.appendPlainText(
                    tr("training_resume_runtime_warning", warning=warning_text)
                )
                self._logger.warning(f"Training resume adaptation: {warning_text}")

            self._training_runner.run(self._training_epochs_spin.value())
            self._training_status_label.setText(tr("training_running"))
            self._training_log.appendPlainText(
                tr(
                    "training_started_log",
                    model=self._training_model_combo.currentText(),
                    count=len(labeled_entries),
                    csv=self._training_progress_csv,
                )
            )
            self._logger.info(f"Training started with {len(labeled_entries)} images in {output_dir}")
            self.statusBar().showMessage(tr("training_started"), 5000)
            self._refresh_training_mode_ui()
            self._training_poll_timer = QTimer(self)
            self._training_poll_timer.timeout.connect(self._poll_training)
            self._training_poll_timer.start(1000)
        except Exception as exc:
            self._logger.error("Unable to start training", exc)
            message = str(exc)
            if "current images, labels, classes, preprocessing, or split settings differ" in message:
                message = tr("training_exact_data_mismatch")
            QMessageBox.critical(self, tr("training_error"), message)

    def _stop_training(self) -> None:
        """Request cancellation of the active training run."""
        if self._training_runner is None:
            return
        self._training_runner.abort()
        self._training_log.appendPlainText(tr("training_stop_requested"))
        self._logger.warning("Training stop requested")

    def _poll_training(self) -> None:
        """Poll the worker thread and finalize the UI after training stops."""
        if self._training_runner is None:
            return
        training_thread = self._training_runner._training_thread
        if training_thread is not None and training_thread.is_alive():
            return
        if self._training_poll_timer is not None:
            self._training_poll_timer.stop()
        if self._training_hooks is not None and self._training_hooks.recommended_checkpoint is not None:
            self._training_last_recommended_checkpoint = self._training_hooks.recommended_checkpoint
        if self._training_output_dir is not None:
            resume_path = self._training_output_dir / "resume_latest.zip"
            if resume_path.exists():
                self._training_last_resume_checkpoint = resume_path
        self._training_runner = None
        self._training_status_label.setText(tr("training_completed"))
        self._training_log.appendPlainText(tr("training_finished_log", csv=self._training_progress_csv or "-"))
        self._logger.info("Training finished")
        self._refresh_training_mode_ui()
        self._refresh_project_overview()

    @staticmethod
    def _default_training_settings() -> dict[str, Any]:
        """Return UI-independent recommended training values.

        Returns
        -------
        dict[str, Any]
            Values accepted by ``TrainingConfig`` and the advanced-settings
            dialog.
        """
        try:
            from rootstats.ml.run.builder import recommended_semantic_segmentation_training_settings

            return recommended_semantic_segmentation_training_settings()
        except Exception:
            return {
                "model_name": "deeplabv3+",
                "architecture": {
                    "backbone_type": "xception",
                    "pretrained_backbone": False,
                    "mid_layer_num": 16,
                    "mid_layer_scale": 16,
                    "normalization": "group",
                    "activation": "relu",
                    "context_module": "aspp",
                },
                "preprocessing": [
                    {
                        "name": "clahe",
                        "enabled": True,
                        "options": {"clip_limit": 2.0, "tile_grid_size": 8},
                    }
                ],
                "batch_size": 4,
                "num_workers": 0,
                "validation_ratio": 0.2,
                "split_seed": 42,
                "oversampling": {
                    "enabled": False,
                    "strategy": "class_balanced_mixture",
                    "target_class_values": [],
                    "saturation_ratio": 0.05,
                    "maximum_multiplier": 3.0,
                    "baseline_share": 0.5,
                    "minimum_target_pixels": 1,
                },
                "device": "cpu",
                "gpu_ids": [],
                "optimizer_method": "AdamW",
                "optimizer_options": {"lr": 3e-4, "weight_decay": 1e-4},
                "scheduler_method": "CosineAnnealingLR",
                "scheduler_options": {"T_max": 50},
                "enable_earlystop": True,
                "earlystop_patience": 10,
                "earlystop_delta": 0.0,
                "checkpoint_save_policy": "best",
                "checkpoint_monitor": "mean_iou",
                "checkpoint_class_value": None,
            }

    def _suggest_refinement_settings(self) -> None:
        """Search deterministic class settings on a reserved labeled subset."""
        if not self._check_model_use_ready():
            return
        assert self._project is not None
        labeled_entries = [
            (index, entry)
            for index, entry in enumerate(self._project.entries)
            if entry.is_labeled
        ]
        if len(labeled_entries) < 2:
            QMessageBox.information(
                self,
                tr("refinement_tuning_images"),
                tr("refinement_tuning_split_required"),
            )
            return
        dialog = RefinementTuningImageDialog(
            [entry.image_path.name for _index, entry in labeled_entries],
            self._refinement_tuning_images,
            self,
        )
        if dialog.exec() != dialog.DialogCode.Accepted:
            return
        selected_names = dialog.selected_names()
        if len(selected_names) >= len(labeled_entries):
            QMessageBox.information(
                self,
                tr("refinement_tuning_images"),
                tr("refinement_tuning_split_required"),
            )
            return
        selected = set(selected_names)
        tuning_entries = [item for item in labeled_entries if item[1].image_path.name in selected]
        progress = QProgressDialog(
            tr("refinement_tuning_progress"),
            tr("cancel"),
            0,
            len(tuning_entries),
            self,
        )
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(0)
        try:
            samples = []
            calibration = self._verified_spatial_calibration()
            for position, (index, entry) in enumerate(tuning_entries, start=1):
                if progress.wasCanceled():
                    return
                QApplication.processEvents()
                samples.append(
                    RefinementTuningSample(
                        inference=self._prediction_result_for_entry(index, entry),
                        target=self._project.load_mask(entry),
                        calibration=calibration,
                    )
                )
                progress.setValue(position)
            progress.setLabelText(tr("refinement_parameter_search"))
            progress.setRange(0, 0)
            QApplication.processEvents()
            suggestion = propose_probability_refinement_settings(
                samples, self._project_refinement_settings, analysis_profile=self._project_analysis_settings.profile
            )
        except Exception as exc:
            self._logger.error("Probability refinement suggestion failed", exc)
            QMessageBox.critical(self, tr("refinement_tuning_error"), str(exc))
            return
        finally:
            progress.close()

        self._refinement_tuning_images = selected_names
        self._reset_model_use_results(clear_prediction_cache=False)
        names = {item.value: item.name for item in self._project.classes}
        lines = [tr("refinement_suggestion_intro", count=suggestion.tuning_image_count)]
        for item in suggestion.suggestions:
            lines.append(
                tr(
                    "refinement_suggestion_class",
                    name=names.get(item.class_value, str(item.class_value)),
                    raw=f"{item.raw_iou * 100:.2f}",
                    refined=f"{item.refined_iou * 100:.2f}",
                    precision=f"{item.refined_precision * 100:.2f}",
                    components=item.false_positive_components,
                    action=tr("refinement_suggestion_enable") if item.setting.enabled else tr("refinement_suggestion_disable"),
                )
            )
        answer = QMessageBox.question(
            self,
            tr("refinement_suggestion_title"),
            "\n".join(lines) + "\n\n" + tr("refinement_suggestion_apply_question"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            self._logger.info(
                f"Reserved {len(selected_names)} refinement tuning images; suggested settings were not applied"
            )
            return
        self._project_refinement_settings = suggestion.settings
        self._invalidate_refinement_cache()
        self._reset_analysis_result()
        self._update_refinement_summary()
        self._logger.info(
            f"Accepted refinement suggestions from {suggestion.tuning_image_count} tuning images"
        )
        QMessageBox.information(
            self,
            tr("refinement_suggestion_title"),
            tr("refinement_suggestion_applied"),
        )

    def _run_model_evaluation(self) -> None:
        """Compare model predictions with every manually labeled image."""
        if not self._check_model_use_ready():
            return
        assert self._project is not None
        all_labeled = [(index, entry) for index, entry in enumerate(self._project.entries) if entry.is_labeled]
        if not all_labeled:
            QMessageBox.information(self, tr("model_evaluation"), tr("evaluation_requires_labels"))
            return
        tuning_names = set(self._refinement_tuning_images)
        labeled_entries = [item for item in all_labeled if item[1].image_path.name not in tuning_names]
        if not labeled_entries:
            QMessageBox.information(self, tr("model_evaluation"), tr("evaluation_only_tuning_images"))
            return
        try:
            from rootstats.ml.run.segmentation_analysis import evaluate_segmentation_pairs

            class_values = [item.value for item in self._project.classes]
            ignored_values = [item.value for item in self._project.classes if item.ignore]

            def prediction_pairs(*, refined: bool):
                """Yield manual and predicted masks for each labeled image.

                Parameters
                ----------
                refined:
                    Whether project probability-field refinement is applied.

                Yields
                ------
                tuple[numpy.ndarray, numpy.ndarray]
                    Manual and model-predicted class-value masks.
                """
                for index, entry in labeled_entries:
                    manual = self._project.load_mask(entry)
                    predicted = self._workflow_prediction_for_entry(index, entry, refined=refined)
                    yield manual, predicted

            result = evaluate_segmentation_pairs(
                prediction_pairs(refined=False),
                class_values,
                ignored_values=ignored_values,
            )
            refined_result = (
                evaluate_segmentation_pairs(
                    prediction_pairs(refined=True),
                    class_values,
                    ignored_values=ignored_values,
                )
                if self._project_refinement_settings.enabled_classes
                else result
            )
            self._evaluation_result = result
            self._evaluation_refined_result = refined_result
            self._populate_evaluation_result(result, refined_result, len(all_labeled) - len(labeled_entries))
            self._evaluation_export_button.setEnabled(True)
            self._evaluation_prediction_export_button.setEnabled(True)
            self._evaluation_probability_button.setEnabled(True)
            self._evaluation_prediction_indices = tuple(index for index, _entry in labeled_entries)
            self._last_model_prediction_indices = self._evaluation_prediction_indices
            self._logger.info(
                f"Evaluated raw and refined model results on {result.image_count} manually labeled images; "
                f"excluded_tuning_images={len(all_labeled) - len(labeled_entries)}"
            )
            self.statusBar().showMessage(tr("evaluation_complete", count=result.image_count), 5000)
        except Exception as exc:
            self._logger.error("Model evaluation failed", exc)
            QMessageBox.critical(self, tr("evaluation_error"), str(exc))

    def _populate_evaluation_result(self, result: Any, refined_result: Any, excluded_tuning: int = 0) -> None:
        """Render segmentation evaluation metrics in the result tables.

        Parameters
        ----------
        result:
            Raw evaluation result produced by ``evaluate_segmentation_pairs``.
        refined_result:
            Evaluation result for the derived refinement mask.
        excluded_tuning:
            Number of tuning images excluded from final evaluation.
        """
        assert self._project is not None
        classes = {item.value: item for item in self._project.classes}
        summary_text = tr(
                "evaluation_comparison_summary",
                images=result.image_count,
                pixels=result.evaluated_pixels,
                raw_accuracy=f"{result.accuracy * 100:.2f}",
                raw_miou=f"{result.mean_iou * 100:.2f}",
                raw_f1=f"{result.mean_f1_score * 100:.2f}",
                refined_accuracy=f"{refined_result.accuracy * 100:.2f}",
                refined_miou=f"{refined_result.mean_iou * 100:.2f}",
                refined_f1=f"{refined_result.mean_f1_score * 100:.2f}",
                excluded=excluded_tuning,
            )
        enabled_count = len(self._project_refinement_settings.enabled_classes)
        summary_text += "\n" + (
            tr("refinement_summary_enabled", count=enabled_count)
            if enabled_count
            else tr("refinement_summary_disabled")
        )
        self._evaluation_summary.setText(summary_text)
        refined_by_class = {metric.class_value: metric for metric in refined_result.classes}
        self._evaluation_table.setRowCount(len(result.classes))
        for row, metric in enumerate(result.classes):
            refined_metric = refined_by_class[metric.class_value]
            class_name = classes[metric.class_value].name if metric.class_value in classes else str(metric.class_value)
            values = (
                class_name,
                str(metric.support),
                str(metric.predicted_pixels),
                f"{metric.precision * 100:.2f}",
                f"{metric.recall * 100:.2f}",
                f"{metric.f1_score * 100:.2f}",
                f"{metric.iou * 100:.2f}",
                f"{refined_metric.precision * 100:.2f}",
                f"{refined_metric.recall * 100:.2f}",
                f"{refined_metric.f1_score * 100:.2f}",
                f"{refined_metric.iou * 100:.2f}",
            )
            for column, value in enumerate(values):
                self._evaluation_table.setItem(row, column, QTableWidgetItem(value))

        self._populate_confusion_table(self._evaluation_confusion_table, result.confusion_matrix)
        self._populate_confusion_table(self._evaluation_refined_confusion_table, refined_result.confusion_matrix)

    def _populate_confusion_table(self, table: QTableWidget, matrix: np.ndarray) -> None:
        """Populate one raw or refined confusion matrix table.

        Parameters
        ----------
        table:
            Destination Qt table.
        matrix:
            Class-by-class confusion matrix.
        """
        assert self._project is not None
        class_names = [item.name for item in self._project.classes]
        table.setRowCount(len(class_names))
        table.setColumnCount(len(class_names))
        table.setHorizontalHeaderLabels(class_names)
        table.setVerticalHeaderLabels(class_names)
        for row in range(len(class_names)):
            for column in range(len(class_names)):
                table.setItem(row, column, QTableWidgetItem(str(int(matrix[row, column]))))

    def _export_model_evaluation(self) -> None:
        """Export class metrics and the confusion matrix as CSV files."""
        if (
            self._evaluation_result is None
            or self._evaluation_refined_result is None
            or self._project is None
            or self._inference_assistant is None
        ):
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            tr("export_evaluation_csv"),
            str(self._base_dir / "model_evaluation.csv"),
            tr("csv_files"),
        )
        if not path:
            return
        try:
            from rootstats.ml.run.segmentation_analysis import write_csv_records

            classes = {item.value: item.name for item in self._project.classes}
            result = self._evaluation_result
            metric_records = []
            for variant, variant_result in (("raw", result), ("refined", self._evaluation_refined_result)):
                metric_records.extend(
                    {
                        "model": self._inference_assistant.info.path.name,
                        "variant": variant,
                        "class_id": metric.class_value,
                        "class_name": classes.get(metric.class_value, str(metric.class_value)),
                        "manual_pixels": metric.support,
                        "predicted_pixels": metric.predicted_pixels,
                        "precision": metric.precision,
                        "recall": metric.recall,
                        "f1_score": metric.f1_score,
                        "iou": metric.iou,
                        "overall_accuracy": variant_result.accuracy,
                        "mean_iou": variant_result.mean_iou,
                        "mean_f1_score": variant_result.mean_f1_score,
                    }
                    for metric in variant_result.classes
                )
            output_path = Path(path)
            write_csv_records(output_path, metric_records)
            class_items = list(self._project.classes)
            for variant, variant_result in (("raw", result), ("refined", self._evaluation_refined_result)):
                confusion_records = []
                for row, manual_class in enumerate(class_items):
                    record: dict[str, object] = {
                        "manual_class_id": manual_class.value,
                        "manual_class_name": manual_class.name,
                    }
                    for column, predicted_class in enumerate(class_items):
                        key = f"predicted_{predicted_class.value}_{predicted_class.name}"
                        record[key] = int(variant_result.confusion_matrix[row, column])
                    confusion_records.append(record)
                confusion_path = output_path.with_name(
                    f"{output_path.stem}_{variant}_confusion{output_path.suffix}"
                )
                write_csv_records(confusion_path, confusion_records)
            self._logger.info(f"Exported model evaluation CSV: {output_path}")
            self.statusBar().showMessage(tr("csv_exported", path=output_path), 5000)
        except Exception as exc:
            self._logger.error("Model evaluation CSV export failed", exc)
            QMessageBox.critical(self, tr("csv_export_error"), str(exc))

    def _run_model_statistics(self) -> None:
        """Calculate class-area statistics from model predictions."""
        if not self._check_model_use_ready():
            return
        assert self._project is not None
        if self._model_statistics_scope_combo.currentData() == "current":
            entries = [(self._current_index, self._project.entries[self._current_index])] if self._current_index >= 0 else []
        else:
            entries = list(enumerate(self._project.entries))
        if not entries:
            return
        try:
            from rootstats.ml.run.segmentation_analysis import summarize_segmentation_masks

            def predictions():
                """Yield image names and predicted masks for analysis.

                Yields
                ------
                tuple[str, numpy.ndarray]
                    Source filename and model-predicted class-value mask.
                """
                for index, entry in entries:
                    predicted = self._workflow_prediction_for_entry(index, entry, refined=True)
                    yield entry.image_path.name, predicted

            result = summarize_segmentation_masks(
                predictions(),
                [item.value for item in self._project.classes],
            )
            self._inference_statistics_result = result
            self._populate_model_statistics(result)
            self._model_statistics_export_button.setEnabled(True)
            self._model_statistics_prediction_export_button.setEnabled(True)
            self._model_statistics_probability_button.setEnabled(True)
            self._statistics_prediction_indices = tuple(index for index, _entry in entries)
            self._last_model_prediction_indices = self._statistics_prediction_indices
            self._logger.info(f"Calculated model-prediction statistics for {result.image_count} images")
            self.statusBar().showMessage(tr("model_statistics_complete", count=result.image_count), 5000)
        except Exception as exc:
            self._logger.error("Model statistics failed", exc)
            QMessageBox.critical(self, tr("model_statistics_error"), str(exc))

    def _populate_model_statistics(self, result: Any) -> None:
        """Render predicted-area statistics in the model statistics table.

        Parameters
        ----------
        result:
            Summary produced by ``summarize_segmentation_masks``.
        """
        assert self._project is not None
        classes = {item.value: item for item in self._project.classes}
        self._model_statistics_summary.setText(tr("model_statistics_summary", images=result.image_count, pixels=result.total_pixels))
        self._model_statistics_table.setRowCount(len(result.classes))
        for row, summary in enumerate(result.classes):
            class_name = classes[summary.class_value].name if summary.class_value in classes else str(summary.class_value)
            values = (
                class_name,
                str(summary.pixels),
                f"{summary.ratio * 100:.2f}",
                str(summary.images_present),
            )
            for column, value in enumerate(values):
                self._model_statistics_table.setItem(row, column, QTableWidgetItem(value))

    def _export_model_statistics(self) -> None:
        """Export per-image model prediction areas as CSV."""
        if self._inference_statistics_result is None or self._project is None or self._inference_assistant is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            tr("export_model_statistics_csv"),
            str(self._base_dir / "model_prediction_statistics.csv"),
            tr("csv_files"),
        )
        if not path:
            return
        try:
            from rootstats.ml.run.segmentation_analysis import write_csv_records

            classes = {item.value: item.name for item in self._project.classes}
            records = [
                {
                    "model": self._inference_assistant.info.path.name,
                    "image": area.image_name,
                    "class_id": area.class_value,
                    "class_name": classes.get(area.class_value, str(area.class_value)),
                    "pixels": area.pixels,
                    "ratio": area.ratio,
                    "ratio_percent": area.ratio * 100,
                }
                for area in self._inference_statistics_result.image_areas
            ]
            write_csv_records(path, records)
            self._logger.info(f"Exported model statistics CSV: {path}")
            self.statusBar().showMessage(tr("csv_exported", path=path), 5000)
        except Exception as exc:
            self._logger.error("Model statistics CSV export failed", exc)
            QMessageBox.critical(self, tr("csv_export_error"), str(exc))

    def _prediction_for_entry(self, index: int, entry: Any) -> np.ndarray:
        """Return a cached prediction or infer and cache it on disk.

        Parameters
        ----------
        index:
            Project entry index used as the session-cache key.
        entry:
            Project image entry to infer when no cached mask exists.

        Returns
        -------
        numpy.ndarray
            Two-dimensional class-value prediction mask.
        """
        return self._prediction_result_for_entry(index, entry).prediction

    def _prediction_result_for_entry(self, index: int, entry: Any) -> SegmentationInferenceResult:
        """Return one cached mask-and-probability result or infer it once.

        Parameters
        ----------
        index:
            Project entry index used as the session-cache key.
        entry:
            Project image entry to infer when no cached result exists.

        Returns
        -------
        SegmentationInferenceResult
            Source-aligned class mask and reusable native-resolution
            probabilities.
        """
        cache_key = f"prediction_{index}"
        if self._model_prediction_cache.is_cached(cache_key):
            cached = self._model_prediction_cache.load_cached_data(cache_key)
            if isinstance(cached, SegmentationInferenceResult):
                return cached
        assert self._project is not None
        assert self._inference_assistant is not None
        prediction = self._inference_assistant.predict_result(self._project.load_image(entry))
        self._model_prediction_cache.cache_data(prediction, cache_key)
        return prediction

    def _verified_spatial_calibration(self) -> SpatialCalibration | None:
        """Return project calibration only when its source was verified.

        Returns
        -------
        SpatialCalibration | None
            Physical pixel dimensions, or ``None`` for px fallback.
        """
        settings = self._project_analysis_settings
        if settings.calibration_source == "unset":
            return None
        return SpatialCalibration(settings.pixel_size_x_mm, settings.pixel_size_y_mm)

    def _refinement_for_entry(
        self,
        index: int,
        entry: Any,
        inference: SegmentationInferenceResult | None = None,
    ) -> SegmentationRefinementResult:
        """Return a cached derived refinement without repeating inference.

        Parameters
        ----------
        index:
            Project entry index used in the session cache key.
        entry:
            Project entry whose raw inference is required.
        inference:
            Optional already-loaded raw result.

        Returns
        -------
        SegmentationRefinementResult
            Source-aligned refined mask, overlays, and diagnostics.
        """
        calibration = self._verified_spatial_calibration()
        raw = inference if inference is not None else self._prediction_result_for_entry(index, entry)
        digest = probability_refinement_digest(
            self._project_refinement_settings,
            calibration,
            raw.source_shape,
            tuple(int(value) for value in raw.probabilities.shape[1:]),
            analysis_profile=self._project_analysis_settings.profile,
        )
        cache_key = f"refinement_{index}_{digest}"
        if self._model_prediction_cache.is_cached(cache_key):
            cached = self._model_prediction_cache.load_cached_data(cache_key)
            if isinstance(cached, SegmentationRefinementResult):
                return cached
        refined = refine_segmentation_probabilities(
            raw, self._project_refinement_settings, calibration, analysis_profile=self._project_analysis_settings.profile
        )
        self._model_prediction_cache.cache_data(refined, cache_key)
        return refined

    def _workflow_prediction_for_entry(self, index: int, entry: Any, *, refined: bool) -> np.ndarray:
        """Return raw or project-refined prediction for one workflow.

        Parameters
        ----------
        index, entry:
            Project entry identity and object.
        refined:
            Whether to use the optional project-derived result.

        Returns
        -------
        numpy.ndarray
            Source-aligned class-value mask.
        """
        raw = self._prediction_result_for_entry(index, entry)
        if refined and self._project_refinement_settings.enabled_classes:
            return self._refinement_for_entry(index, entry, raw).prediction
        return raw.prediction

    def _refresh_probability_selectors(self) -> None:
        """Synchronize probability image and class selectors with app state."""
        selected_image = self._probability_image_combo.currentData()
        selected_class = self._probability_class_combo.currentData()
        self._probability_image_combo.blockSignals(True)
        self._probability_class_combo.blockSignals(True)
        self._probability_image_combo.clear()
        self._probability_class_combo.clear()
        if self._project is not None:
            for index, entry in enumerate(self._project.entries):
                self._probability_image_combo.addItem(entry.image_path.name, index)
            model_values = (
                set(self._inference_assistant.info.class_values) if self._inference_assistant is not None else None
            )
            for item in self._project.classes:
                if model_values is None or item.value in model_values:
                    self._probability_class_combo.addItem(item.name, item.value)

        image_target = selected_image if selected_image is not None else self._current_index
        image_position = self._probability_image_combo.findData(image_target)
        if image_position >= 0:
            self._probability_image_combo.setCurrentIndex(image_position)
        if selected_class is not None and self._probability_class_combo.findData(selected_class) >= 0:
            self._probability_class_combo.setCurrentIndex(self._probability_class_combo.findData(selected_class))
        elif self._project is not None and self._probability_class_combo.count():
            preferred = next(
                (
                    item.value
                    for item in self._project.classes
                    if not item.ignore and item.value != self._project.background_value()
                ),
                self._probability_class_combo.itemData(0),
            )
            self._probability_class_combo.setCurrentIndex(max(0, self._probability_class_combo.findData(preferred)))
        self._probability_image_combo.blockSignals(False)
        self._probability_class_combo.blockSignals(False)

    def _on_probability_image_changed(self, _index: int) -> None:
        """Clear the displayed map after selecting a different source image."""
        selected = self._probability_image_combo.currentData()
        if selected is None or int(selected) == self._current_probability_index:
            return
        self._current_probability_result = None
        self._current_probability_refinement = None
        self._current_probability_index = -1
        self._probability_viewer.clear()
        self._probability_summary.clear()
        self._clear_probability_cursor()

    def _on_probability_class_changed(self, _index: int) -> None:
        """Rebuild the heatmap from cached probabilities after class changes."""
        if self._current_probability_result is not None and self._current_probability_index >= 0:
            self._render_probability_result(self._current_probability_index, self._current_probability_result)

    def _show_probability_map(self) -> None:
        """Load or infer the selected image and display one class probability."""
        if not self._check_model_use_ready():
            return
        assert self._project is not None
        selected = self._probability_image_combo.currentData()
        if selected is None:
            QMessageBox.information(self, tr("class_probability"), tr("no_images"))
            return
        index = int(selected)
        try:
            result = self._prediction_result_for_entry(index, self._project.entries[index])
            self._render_probability_result(index, result)
            self._logger.info(f"Displayed class probabilities for {self._project.entries[index].image_path.name}")
        except Exception as exc:
            self._logger.error("Class-probability display failed", exc)
            QMessageBox.critical(self, tr("probability_error"), str(exc))

    def _render_probability_result(self, index: int, result: SegmentationInferenceResult) -> None:
        """Render a cached probability result for the selected class.

        Parameters
        ----------
        index:
            Project entry index represented by ``result``.
        result:
            Cached segmentation mask and probabilities.
        """
        assert self._project is not None
        class_value = self._probability_class_combo.currentData()
        if class_value is None:
            return
        probability = result.probability_map(int(class_value))
        image = self._project.load_image(self._project.entries[index])
        refinement = self._refinement_for_entry(index, self._project.entries[index], result)
        mode = str(self._probability_display_combo.currentData())
        raw_class = result.prediction == int(class_value)
        refined_class = refinement.prediction == int(class_value)
        region_overlay: np.ndarray | None = None
        scalar_map = None
        scalar_range = (0.0, 1.0)
        self._probability_legend_min.setText("0%")
        self._probability_legend_max.setText("100%")
        self._probability_legend_caption.setText(tr("probability_display_probability"))
        region_color = (0, 255, 255)
        display_prediction = result.prediction
        if mode == "raw":
            region_overlay = raw_class
            region_color = (255, 255, 0)
        elif mode == "refined":
            region_overlay = refined_class
            region_color = (0, 255, 0)
            display_prediction = refinement.prediction
        elif mode == "added":
            region_overlay = refined_class & ~raw_class
            region_color = (0, 255, 0)
            display_prediction = refinement.prediction
        elif mode == "removed":
            region_overlay = raw_class & ~refined_class
            region_color = (0, 0, 255)
            display_prediction = refinement.prediction
        elif mode == "seeds":
            region_overlay = (
                refinement.seed_mask(int(class_value))
                if int(class_value) in refinement.class_values
                else np.zeros(result.source_shape, dtype=bool)
            )
            region_color = (0, 255, 255)
            display_prediction = refinement.prediction
        elif mode == "weak_seeds":
            region_overlay = (refinement.weak_seed_mask(int(class_value)) if int(class_value) in refinement.class_values
                              else np.zeros(result.source_shape, dtype=bool))
            region_color = (255, 0, 255)
            display_prediction = refinement.prediction
        elif mode in {"strength", "gradient", "threshold"}:
            setting = self._project_refinement_settings.setting_for(int(class_value))
            if setting is not None:
                maps = probability_refinement_maps(result, setting, self._verified_spatial_calibration())
                scalar_map = cv2.resize(maps[mode], result.source_shape[::-1], interpolation=cv2.INTER_NEAREST)
                if mode == "gradient":
                    scalar_range = (0.0, setting.gradient_limit)
                self._probability_legend_min.setText("0")
                self._probability_legend_max.setText(f"{scalar_range[1]:g}")
                self._probability_legend_caption.setText(tr(f"probability_legend_{mode}"))
        for widget in (self._probability_legend_min, self._probability_legend_max, self._probability_legend,
                       self._probability_legend_caption):
            widget.setVisible(region_overlay is None)
        self._probability_viewer.set_content(
            image,
            probability,
            display_prediction,
            region_overlay=region_overlay,
            region_color_bgr=region_color,
            scalar_map=scalar_map,
            scalar_range=scalar_range,
        )
        self._current_probability_result = result
        self._current_probability_refinement = refinement
        self._current_probability_index = index
        summary = tr(
                "probability_summary",
                minimum=f"{float(probability.min()) * 100:.2f}",
                mean=f"{float(probability.mean()) * 100:.2f}",
                maximum=f"{float(probability.max()) * 100:.2f}",
            )
        diagnostic = next(
            (item for item in refinement.diagnostics if item.class_value == int(class_value)),
            None,
        )
        if diagnostic is not None:
            summary += "\n" + tr(
                "refinement_diagnostics_summary",
                seeds=diagnostic.seed_pixels,
                grown=diagnostic.grown_pixels,
                added=diagnostic.added_pixels,
                removed=diagnostic.removed_pixels,
                components=diagnostic.removed_components,
                version=refinement.algorithm_version,
            )
            summary += "\n" + tr(
                "refinement_adaptive_summary",
                method=tr("refinement_method_adaptive") if diagnostic.method == "adaptive_gradient" else tr("refinement_method_legacy"),
                weak=diagnostic.weak_seed_pixels,
            )
        else:
            summary += "\n" + tr("refinement_not_enabled_for_class")
        self._probability_summary.setText(summary)
        self.statusBar().showMessage(tr("probability_ready", name=self._project.entries[index].image_path.name), 5000)

    def _update_probability_cursor(self, x: int, y: int, probability: float, predicted_value: int) -> None:
        """Show the probability and predicted class under the pointer."""
        class_name = str(predicted_value)
        if self._project is not None:
            class_name = next(
                (item.name for item in self._project.classes if item.value == predicted_value),
                class_name,
            )
        self._probability_cursor.setText(
            tr(
                "probability_cursor",
                x=x,
                y=y,
                probability=f"{probability * 100:.2f}",
                predicted=class_name,
            )
        )
        scalar = self._probability_viewer.scalar_value_at(x, y)
        if scalar is not None:
            self._probability_cursor.setText(self._probability_cursor.text() + "\n" + tr(
                "probability_diagnostic_cursor", name=self._probability_display_combo.currentText(), value=f"{scalar:.5f}"
            ))

    def _clear_probability_cursor(self) -> None:
        """Clear the probability pixel readout."""
        self._probability_cursor.setText(tr("probability_cursor_none"))

    def _open_probability_result(self, indices: tuple[int, ...]) -> None:
        """Open the probability page using an existing result scope.

        Parameters
        ----------
        indices:
            Project entry indices represented by the originating workflow.
        """
        if not indices:
            return
        self._last_model_prediction_indices = tuple(indices)
        self._probability_export_scope_combo.setCurrentIndex(
            max(0, self._probability_export_scope_combo.findData("last_result"))
        )
        target = self._current_index if self._current_index in indices else indices[0]
        position = self._probability_image_combo.findData(target)
        if position >= 0:
            self._probability_image_combo.setCurrentIndex(position)
        self._model_use_tabs.setCurrentWidget(self._probability_page)
        self._show_probability_map()

    def _choose_probability_output_directory(self) -> None:
        """Choose a directory for numeric probability outputs."""
        start_dir = self._probability_output_dir_edit.text().strip() or str(self._base_dir)
        directory = QFileDialog.getExistingDirectory(self, tr("select_probability_output_directory"), start_dir)
        if directory:
            self._probability_output_dir_edit.setText(directory)

    def _export_probability_data(self) -> None:
        """Export cached or newly inferred class probabilities."""
        if not self._check_model_use_ready():
            return
        assert self._project is not None
        assert self._inference_assistant is not None
        output_text = self._probability_output_dir_edit.text().strip()
        if not output_text:
            QMessageBox.information(self, tr("class_probability"), tr("probability_output_directory_required"))
            return
        scope = str(self._probability_export_scope_combo.currentData())
        if scope == "last_result":
            entries = [
                (index, self._project.entries[index])
                for index in self._last_model_prediction_indices
                if 0 <= index < len(self._project.entries)
            ]
        elif scope == "current":
            selected = self._probability_image_combo.currentData()
            entries = [(int(selected), self._project.entries[int(selected)])] if selected is not None else []
        else:
            entries = list(enumerate(self._project.entries))
        if not entries:
            message = tr("no_cached_prediction_result") if scope == "last_result" else tr("no_images")
            QMessageBox.information(self, tr("class_probability"), message)
            return
        selected_class = self._probability_class_combo.currentData()
        class_values = (
            [int(selected_class)]
            if self._probability_export_classes_combo.currentData() == "selected" and selected_class is not None
            else None
        )
        try:
            from rootstats.ml.run.prediction_export import export_segmentation_probabilities

            cached_count = sum(
                self._model_prediction_cache.is_cached(f"prediction_{index}") for index, _entry in entries
            )

            def predictions() -> Iterator[tuple[str, SegmentationInferenceResult]]:
                """Yield source names and reusable probability results."""
                for index, entry in entries:
                    yield entry.image_path.name, self._prediction_result_for_entry(index, entry)

            result = export_segmentation_probabilities(
                predictions(),
                Path(output_text),
                class_values=class_values,
                output_format=str(self._probability_export_format_combo.currentData()),
                class_names={item.value: item.name for item in self._project.classes},
                model_name=self._inference_assistant.info.path.name,
                overwrite=self._probability_overwrite_check.isChecked(),
            )
            self._probability_export_summary.setText(
                tr(
                    "probability_export_complete",
                    count=result.image_count,
                    files=len(result.files),
                    path=result.output_dir,
                    reused=cached_count,
                    inferred=result.image_count - cached_count,
                )
            )
            self._logger.info(
                f"Exported probabilities for {result.image_count} images ({len(result.files)} files) to {result.output_dir}"
            )
        except FileExistsError as exc:
            self._logger.error("Probability export stopped because an output exists", exc)
            QMessageBox.warning(self, tr("probability_export_error"), tr("probability_output_exists", path=str(exc)))
        except Exception as exc:
            self._logger.error("Probability export failed", exc)
            QMessageBox.critical(self, tr("probability_export_error"), str(exc))

    def _show_cached_prediction_export(self, indices: tuple[int, ...]) -> None:
        """Open prediction export with an existing result scope selected.

        Parameters
        ----------
        indices:
            Project entry indices represented by the originating result page.
        """
        if not indices:
            return
        self._last_model_prediction_indices = indices
        self._prediction_export_scope_combo.setCurrentIndex(max(0, self._prediction_export_scope_combo.findData("last_result")))
        self._prediction_export_summary.setText(tr("prediction_cache_ready", count=len(indices)))
        self._model_use_tabs.setCurrentWidget(self._prediction_export_page)

    def _choose_prediction_output_directory(self) -> None:
        """Choose a directory for prediction images independent of labels."""
        start_dir = self._prediction_output_dir_edit.text().strip() or str(self._base_dir)
        directory = QFileDialog.getExistingDirectory(self, tr("select_prediction_output_directory"), start_dir)
        if directory:
            self._prediction_output_dir_edit.setText(directory)

    def _export_prediction_images(self) -> None:
        """Run inference and save prediction images outside the label store."""
        if not self._check_model_use_ready():
            return
        assert self._project is not None
        assert self._inference_assistant is not None
        output_text = self._prediction_output_dir_edit.text().strip()
        if not output_text:
            QMessageBox.information(self, tr("prediction_image_export"), tr("prediction_output_directory_required"))
            return
        scope = str(self._prediction_export_scope_combo.currentData())
        if scope == "last_result":
            entries = [
                (index, self._project.entries[index]) for index in self._last_model_prediction_indices if 0 <= index < len(self._project.entries)
            ]
        elif scope == "current":
            entries = [(self._current_index, self._project.entries[self._current_index])] if self._current_index >= 0 else []
        else:
            entries = list(enumerate(self._project.entries))
        if not entries:
            message = tr("no_cached_prediction_result") if scope == "last_result" else tr("no_images")
            QMessageBox.information(self, tr("prediction_image_export"), message)
            return

        try:
            from rootstats.ml.run.prediction_export import export_segmentation_predictions

            cached_count = sum(self._model_prediction_cache.is_cached(f"prediction_{index}") for index, _entry in entries)

            def predictions() -> Iterator[tuple[str, np.ndarray]]:
                """Yield source names and freshly inferred class masks.

                Yields
                ------
                tuple[str, numpy.ndarray]
                    Source filename and two-dimensional class-value mask.
                """
                for index, entry in entries:
                    use_refined = self._prediction_result_mode_combo.currentData() == "refined"
                    yield entry.image_path.name, self._workflow_prediction_for_entry(
                        index,
                        entry,
                        refined=use_refined,
                    )

            result = export_segmentation_predictions(
                predictions(),
                Path(output_text),
                image_format=str(self._prediction_image_format_combo.currentData()),
                class_colors={item.value: item.bgr for item in self._project.classes},
                overwrite=self._prediction_overwrite_check.isChecked(),
            )
            self._prediction_export_summary.setText(
                tr(
                    "prediction_export_complete",
                    count=result.image_count,
                    files=len(result.files),
                    path=result.output_dir,
                    reused=cached_count,
                    inferred=result.image_count - cached_count,
                )
            )
            self._logger.info(f"Exported {result.image_count} prediction masks ({len(result.files)} files) to {result.output_dir}")
            self.statusBar().showMessage(tr("prediction_export_complete_short", count=result.image_count), 5000)
        except FileExistsError as exc:
            self._logger.error("Prediction image export stopped because an output exists", exc)
            QMessageBox.warning(
                self,
                tr("prediction_export_error"),
                tr("prediction_output_exists", path=str(exc)),
            )
        except Exception as exc:
            self._logger.error("Prediction image export failed", exc)
            QMessageBox.critical(self, tr("prediction_export_error"), str(exc))

    def _check_model_use_ready(self) -> bool:
        """Check that a project and class-compatible model are active.

        Returns
        -------
        bool
            ``True`` when model-use operations may proceed; otherwise
            ``False`` after displaying an explanatory message.
        """
        if self._project is None:
            QMessageBox.information(self, tr("workspace_inference"), tr("no_project"))
            return False
        if self._inference_assistant is None:
            QMessageBox.information(self, tr("workspace_inference"), tr("model_not_loaded"))
            return False
        try:
            self._validate_model_classes(self._inference_assistant)
            return True
        except Exception as exc:
            QMessageBox.critical(self, tr("model_error"), str(exc))
            return False

    def _reset_model_use_results(self, *, clear_prediction_cache: bool = True) -> None:
        """Clear evaluation and model-statistics results after state changes.

        Parameters
        ----------
        clear_prediction_cache:
            Whether raw mask-and-probability inference results must also be
            discarded. Refinement-only setting changes keep raw results.
        """
        self._evaluation_result = None
        self._evaluation_refined_result = None
        self._inference_statistics_result = None
        self._evaluation_export_button.setEnabled(False)
        self._model_statistics_export_button.setEnabled(False)
        self._evaluation_prediction_export_button.setEnabled(False)
        self._model_statistics_prediction_export_button.setEnabled(False)
        self._evaluation_probability_button.setEnabled(False)
        self._model_statistics_probability_button.setEnabled(False)
        self._annotation_probability_button.setEnabled(False)
        self._evaluation_prediction_indices = ()
        self._statistics_prediction_indices = ()
        self._last_model_prediction_indices = ()
        self._current_probability_result = None
        self._current_probability_refinement = None
        self._current_probability_index = -1
        if clear_prediction_cache:
            self._model_prediction_cache.clear_cache()
        self._prediction_export_scope_combo.setCurrentIndex(max(0, self._prediction_export_scope_combo.findData("all")))
        self._prediction_export_summary.clear()
        self._probability_export_scope_combo.setCurrentIndex(
            max(0, self._probability_export_scope_combo.findData("current"))
        )
        self._probability_summary.clear()
        self._probability_export_summary.clear()
        self._probability_viewer.clear()
        self._clear_probability_cursor()
        self._evaluation_summary.clear()
        self._model_statistics_summary.clear()
        self._evaluation_table.setRowCount(0)
        self._evaluation_confusion_table.setRowCount(0)
        self._evaluation_confusion_table.setColumnCount(0)
        self._evaluation_refined_confusion_table.setRowCount(0)
        self._evaluation_refined_confusion_table.setColumnCount(0)
        self._model_statistics_table.setRowCount(0)

    def _run_inference_preview(self) -> None:
        """Generate non-persistent annotation previews for the selected scope."""
        if self._project is None:
            QMessageBox.information(self, tr("workspace_inference"), tr("no_project"))
            return
        if self._inference_assistant is None:
            QMessageBox.information(self, tr("workspace_inference"), tr("model_not_loaded"))
            return
        scope = str(self._inference_scope_combo.currentData())
        entries = list(enumerate(self._project.entries))
        if scope == "current":
            entries = [(self._current_index, self._project.entries[self._current_index])] if self._current_index >= 0 else []
        elif scope == "unlabeled":
            entries = [(index, entry) for index, entry in entries if not entry.is_labeled]
        if not entries:
            return

        try:
            self._validate_model_classes(self._inference_assistant)
            self._inference_previews.clear()
            self._annotation_probability_button.setEnabled(False)
            for index, entry in entries:
                use_refined = self._annotation_result_mode_combo.currentData() == "refined"
                self._inference_previews[index] = self._workflow_prediction_for_entry(
                    index,
                    entry,
                    refined=use_refined,
                )
            self._annotation_probability_button.setEnabled(bool(self._inference_previews))
            if self._current_index in self._inference_previews:
                self._canvas.replace_mask(self._inference_previews[self._current_index])
            self.statusBar().showMessage(tr("preview_ready", count=len(self._inference_previews)), 5000)
            self._logger.info(f"Created {len(self._inference_previews)} inference previews")
        except Exception as exc:
            self._logger.error("Inference preview failed", exc)
            QMessageBox.critical(self, tr("inference_error"), str(exc))

    def _apply_inference_previews(self) -> None:
        """Persist all generated inference previews after confirmation."""
        if self._project is None or not self._inference_previews:
            QMessageBox.information(self, tr("workspace_inference"), tr("no_preview"))
            return
        answer = QMessageBox.question(
            self,
            tr("workspace_inference"),
            tr("apply_preview_confirmation", count=len(self._inference_previews)),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if answer != QMessageBox.StandardButton.Yes:
            return
        for index, mask in self._inference_previews.items():
            self._project.save_mask(self._project.entries[index], mask)
            self._refresh_file_list_item(index)
        if self._current_index in self._inference_previews:
            self._canvas.replace_mask(self._inference_previews[self._current_index])
            if self._canvas.mask is not None:
                self._clean_mask = self._canvas.mask.copy()
            self._dirty = False
        count = len(self._inference_previews)
        self._inference_previews.clear()
        self._reset_model_use_results(clear_prediction_cache=False)
        self._reset_analysis_result()
        self._update_progress_label()
        self._refresh_project_overview()
        self._logger.info(f"Applied {count} inference previews")
        self.statusBar().showMessage(tr("inference_applied", count=count), 5000)

    def _on_analysis_source_changed(self, *_args) -> None:
        """Invalidate measured results after changing the mask source."""
        self._reset_analysis_result()

    def _on_registration_setting_changed(self, *_args) -> None:
        """Invalidate registration results after changing a registration option."""
        self._project_analysis_settings = replace(
            self._project_analysis_settings,
            registration_enabled=self._analysis_registration_enabled.isChecked(),
            registration_strategy=str(self._analysis_registration_strategy.currentData()),
            registration_common_region=self._analysis_registration_common_region.isChecked(),
            registration_bidirectional_check=self._analysis_registration_bidirectional.isChecked(),
            registration_failure_policy=str(self._analysis_registration_failure.currentData()),
            registration_min_ecc_score=self._analysis_registration_ecc.value(),
            registration_max_translation_px=self._analysis_registration_translation.value(),
            registration_max_round_trip_error_px=self._analysis_registration_fb.value(),
        )
        self._reset_analysis_result()
        self._invalidate_analysis_registration()
        self._update_registration_controls()

    def _sync_registration_controls_from_project(self) -> None:
        """Load persistent project registration settings into analysis controls."""
        settings = self._project_analysis_settings
        controls = (
            self._analysis_registration_enabled,
            self._analysis_registration_strategy,
            self._analysis_registration_common_region,
            self._analysis_registration_bidirectional,
            self._analysis_registration_failure,
            self._analysis_registration_ecc,
            self._analysis_registration_translation,
            self._analysis_registration_fb,
        )
        for control in controls:
            control.blockSignals(True)
        try:
            self._analysis_registration_enabled.setChecked(settings.registration_enabled)
            self._analysis_registration_strategy.setCurrentIndex(
                max(0, self._analysis_registration_strategy.findData(settings.registration_strategy))
            )
            self._analysis_registration_common_region.setChecked(settings.registration_common_region)
            self._analysis_registration_bidirectional.setChecked(settings.registration_bidirectional_check)
            self._analysis_registration_failure.setCurrentIndex(
                max(0, self._analysis_registration_failure.findData(settings.registration_failure_policy))
            )
            self._analysis_registration_ecc.setValue(settings.registration_min_ecc_score)
            self._analysis_registration_translation.setValue(settings.registration_max_translation_px)
            self._analysis_registration_fb.setValue(settings.registration_max_round_trip_error_px)
        finally:
            for control in controls:
                control.blockSignals(False)
        self._invalidate_analysis_registration()
        self._update_registration_controls()

    def _update_registration_controls(self) -> None:
        """Enable registration controls only when registration is requested."""
        enabled = self._analysis_registration_enabled.isChecked()
        for widget in (
            self._analysis_registration_strategy,
            self._analysis_registration_common_region,
            self._analysis_registration_bidirectional,
            self._analysis_registration_failure,
            self._analysis_registration_ecc,
            self._analysis_registration_translation,
            self._analysis_registration_fb,
            self._analysis_registration_prepare_button,
        ):
            widget.setEnabled(enabled)
        self._analysis_registration_fb.setEnabled(enabled and self._analysis_registration_bidirectional.isChecked())
        self._analysis_registration_preview_button.setEnabled(enabled and bool(self._analysis_registration_results))
        self._analysis_registration_export_button.setEnabled(enabled and bool(self._analysis_registration_results))

    def _update_registration_advanced_visibility(self, *_args) -> None:
        """Show specialist quality thresholds only when explicitly requested."""
        visible = self._analysis_registration_advanced.isChecked()
        for widget in (
            self._analysis_registration_ecc_caption,
            self._analysis_registration_ecc,
            self._analysis_registration_translation_caption,
            self._analysis_registration_translation,
            self._analysis_registration_fb_caption,
            self._analysis_registration_fb,
        ):
            widget.setHidden(not visible)

    def _registration_settings(self) -> TimeSeriesRegistrationSettings:
        """Build UI-independent registration settings from analysis controls.

        Returns
        -------
        TimeSeriesRegistrationSettings
            Validated settings represented by the analysis page.
        """
        return TimeSeriesRegistrationSettings(
            strategy=str(self._analysis_registration_strategy.currentData()),
            failure_policy=str(self._analysis_registration_failure.currentData()),
            bidirectional_check=self._analysis_registration_bidirectional.isChecked(),
            min_ecc_score=self._analysis_registration_ecc.value(),
            max_translation_px=self._analysis_registration_translation.value(),
            max_bidirectional_error_px=self._analysis_registration_fb.value(),
        )

    def _analysis_entries_for_source(self) -> list[tuple[int, Any]]:
        """Return project entries participating in the selected analysis source.

        Returns
        -------
        list[tuple[int, Any]]
            Project indices and entries in project order.
        """
        assert self._project is not None
        entries = list(enumerate(self._project.entries))
        if str(self._analysis_source_combo.currentData()) == "manual":
            entries = [(index, entry) for index, entry in entries if entry.is_labeled]
        return entries

    def _group_registration_entries(self, entries: list[tuple[int, Any]]) -> dict[str, list[tuple[int, Any]]]:
        """Group and chronologically order entries for independent registration.

        Parameters
        ----------
        entries:
            Project indices and entries selected for analysis.

        Returns
        -------
        dict[str, list[tuple[int, Any]]]
            Ordered entries keyed by series identifier.
        """
        settings = self._project_analysis_settings
        by_path = {entry.image_path: (index, entry) for index, entry in entries}
        grouped_paths = group_time_series_paths(
            tuple(by_path),
            group_pattern=settings.group_pattern,
            timestamp_pattern=settings.timestamp_pattern,
            timestamp_format=settings.timestamp_format,
        )
        return {group: [by_path[path] for path in paths] for group, paths in grouped_paths.items()}

    def _registration_signature(
        self,
        grouped: dict[str, list[tuple[int, Any]]],
        settings: TimeSeriesRegistrationSettings,
    ) -> tuple[Any, ...]:
        """Build a cache signature for registration inputs and settings.

        Parameters
        ----------
        grouped:
            Chronologically ordered project entries by series.
        settings:
            Registration settings represented by the analysis page.

        Returns
        -------
        tuple[Any, ...]
            Hashable signature containing source files and settings.
        """
        files = []
        for group, items in grouped.items():
            for _index, entry in items:
                try:
                    modified = entry.image_path.stat().st_mtime_ns
                except OSError:
                    modified = None
                files.append((group, str(entry.image_path), modified))
        return (
            self._project_analysis_settings.group_pattern,
            self._project_analysis_settings.timestamp_pattern,
            self._project_analysis_settings.timestamp_format,
            settings,
            tuple(files),
        )

    def _prepare_registration_from_ui(self) -> None:
        """Run or refresh registration from the explicit analysis-page action."""
        if self._project is None:
            QMessageBox.information(self, tr("workspace_analysis"), tr("no_project"))
            return
        entries = list(enumerate(self._project.entries))
        if not entries:
            QMessageBox.information(self, tr("workspace_analysis"), tr("analysis_empty"))
            return
        try:
            self._prepare_analysis_registration(entries, force=True)
        except RegistrationCancelled:
            self.statusBar().showMessage(tr("registration_cancelled"), 5000)
        except Exception as exc:
            self._logger.error("Time-series image registration failed", exc)
            QMessageBox.critical(self, tr("registration_error"), str(exc))

    def _prepare_analysis_registration(
        self,
        entries: list[tuple[int, Any]],
        *,
        force: bool = False,
    ) -> dict[str, TimeSeriesRegistrationResult]:
        """Register analysis image series and cache reusable transforms.

        Parameters
        ----------
        entries:
            Project indices and entries participating in analysis.
        force:
            Whether to ignore a matching in-memory result.

        Returns
        -------
        dict[str, TimeSeriesRegistrationResult]
            Registration result for each independent series.
        """
        settings = self._registration_settings()
        grouped = self._group_registration_entries(entries)
        signature = self._registration_signature(grouped, settings)
        if not force and signature == self._analysis_registration_signature:
            return self._analysis_registration_results

        total = sum(len(items) for items in grouped.values())
        progress = QProgressDialog(tr("registration_progress"), tr("cancel"), 0, total, self)
        progress.setWindowTitle(tr("time_series_registration"))
        progress.setWindowModality(Qt.WindowModality.WindowModal)
        progress.setMinimumDuration(250)
        completed_before = 0
        results: dict[str, TimeSeriesRegistrationResult] = {}
        paths_by_group: dict[str, tuple[Path, ...]] = {}
        try:
            for group, group_entries in grouped.items():
                paths = tuple(entry.image_path for _index, entry in group_entries)

                def update_progress(done: int, _group_total: int, name: str, *, offset: int = completed_before) -> None:
                    """Update the modal progress display between frames.

                    Parameters
                    ----------
                    done:
                        Number of completed frames in the current series.
                    _group_total:
                        Total frames in the current series.
                    name:
                        Current image name.
                    offset:
                        Number of frames completed in preceding series.
                    """
                    progress.setValue(offset + done)
                    progress.setLabelText(tr("registration_progress_detail", group=group, name=name))
                    QApplication.processEvents()

                result = register_image_paths(
                    paths,
                    settings=settings,
                    progress_callback=update_progress,
                    cancel_callback=progress.wasCanceled,
                )
                results[group] = result
                paths_by_group[group] = paths
                completed_before += len(paths)
            progress.setValue(total)
        finally:
            progress.close()

        self._analysis_registration_results = results
        self._analysis_registration_paths = paths_by_group
        self._analysis_registration_signature = signature
        self._populate_registration_quality()
        self._update_registration_controls()
        included = sum(len(result.included_indices) for result in results.values())
        excluded = total - included
        self._logger.info(
            f"Prepared sequential image registration: series={len(results)}, included={included}, excluded={excluded}, settings={settings.to_dict()}"
        )
        return results

    def _populate_registration_quality(self) -> None:
        """Display registration quality measurements and common-area coverage."""
        rows = [(group, result, frame) for group, result in self._analysis_registration_results.items() for frame in result.frames]
        self._analysis_registration_table.setRowCount(len(rows))
        for row, (group, result, frame) in enumerate(rows):
            if frame.index == 0:
                status = tr("registration_status_reference")
            elif frame.included:
                status = tr("registration_status_included")
            elif frame.is_error:
                status = tr("registration_status_error")
            else:
                status = tr("registration_status_excluded")
            reference_name = result.frames[frame.reference_index].name
            values = (
                group,
                frame.name,
                reference_name,
                f"{frame.ecc_score:.4f}",
                f"({frame.translation_x:.2f}, {frame.translation_y:.2f})",
                f"{frame.rotation_degrees:.3f}",
                f"({frame.scale_x:.5f}, {frame.scale_y:.5f})",
                "-" if not np.isfinite(frame.bidirectional_error_px) else f"{frame.bidirectional_error_px:.3f}",
                status,
            )
            for column, value in enumerate(values):
                self._analysis_registration_table.setItem(row, column, QTableWidgetItem(value))
        included = sum(len(result.included_indices) for result in self._analysis_registration_results.values())
        total = sum(len(result.frames) for result in self._analysis_registration_results.values())
        minimum_common = min((result.common_area_ratio for result in self._analysis_registration_results.values()), default=0.0)
        self._analysis_registration_summary.setText(
            tr(
                "registration_summary",
                series=len(self._analysis_registration_results),
                included=included,
                excluded=total - included,
                common=f"{minimum_common * 100:.2f}",
            )
        )

    def _show_registration_preview(self) -> None:
        """Open visual registration inspection for cached series."""
        if not self._analysis_registration_results:
            return
        series = {group: (self._analysis_registration_paths[group], result) for group, result in self._analysis_registration_results.items()}
        RegistrationPreviewDialog(series, self).exec()

    def _export_registration_results(self) -> None:
        """Export aligned images, common regions, and quality diagnostics."""
        if not self._analysis_registration_results:
            return
        directory = QFileDialog.getExistingDirectory(
            self,
            tr("select_registration_output_directory"),
            str(self._base_dir / "registration"),
        )
        if not directory:
            return
        import re

        root = Path(directory)
        destinations = {
            group: root / f"{index:03d}_{re.sub(r'[^0-9A-Za-z_.-]+', '_', group).strip('_') or 'series'}"
            for index, group in enumerate(self._analysis_registration_results, start=1)
        }
        overwrite = False
        if any(destination.exists() and any(destination.iterdir()) for destination in destinations.values()):
            answer = QMessageBox.question(
                self,
                tr("export_registration_results"),
                tr("registration_output_overwrite_confirmation"),
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                return
            overwrite = True
        try:
            file_count = 0
            for group, result in self._analysis_registration_results.items():
                exported = export_registration_result(
                    result,
                    self._analysis_registration_paths[group],
                    destinations[group],
                    overwrite=overwrite,
                )
                file_count += len(exported.files)
            self._logger.info(f"Exported registration results: series={len(destinations)}, files={file_count}, path={root}")
            self.statusBar().showMessage(
                tr("registration_export_complete", series=len(destinations), files=file_count, path=root),
                5000,
            )
        except Exception as exc:
            self._logger.error("Registration result export failed", exc)
            QMessageBox.critical(self, tr("registration_export_error"), str(exc))

    def _invalidate_analysis_registration(self) -> None:
        """Discard cached transforms after project, source, or settings changes."""
        self._analysis_registration_results.clear()
        self._analysis_registration_paths.clear()
        self._analysis_registration_signature = None
        self._analysis_registration_summary.clear()
        self._analysis_registration_table.setRowCount(0)
        self._analysis_registration_preview_button.setEnabled(False)
        self._analysis_registration_export_button.setEnabled(False)

    def _update_analysis_mode_visibility(self) -> None:
        """Adapt analysis result controls to the selected profile."""
        selected = str(self._analysis_mode_combo.currentData())
        if selected in {"generic", "fine_root"} and selected != self._project_analysis_settings.profile:
            self._project_analysis_profile_combo.setCurrentIndex(self._project_analysis_profile_combo.findData(selected))
        if self._analysis_result_kind is not None and self._analysis_result_kind != selected:
            self._reset_analysis_result()
        fine_root = self._analysis_mode_combo.currentData() == "fine_root"
        self._analysis_graph_box.setVisible(fine_root)
        self._update_analysis_table_headers()

    def _update_analysis_table_headers(self) -> None:
        """Set result-table columns for the selected analysis profile."""
        if self._analysis_mode_combo.currentData() == "fine_root":
            headers = [
                tr("image"),
                tr("series_group"),
                tr("capture_time"),
                tr("root_length_mm"),
                tr("projected_area_mm2"),
                tr("area_ratio"),
                tr("root_length_density"),
                tr("trend_root_length_mm"),
            ]
        else:
            headers = [tr("class_name"), tr("labeled_pixels"), tr("area_ratio"), tr("images_present")]
        self._analysis_table.setColumnCount(len(headers))
        self._analysis_table.setHorizontalHeaderLabels(headers)

    def _collect_analysis_masks(self) -> list[tuple[int, Any, np.ndarray]]:
        """Load masks from the selected manual or prediction source.

        Returns
        -------
        list[tuple[int, Any, numpy.ndarray]]
            Project indices and entries paired with class-value masks.

        Raises
        ------
        ValueError
            If the selected source has no data or requires an unloaded model.
        """
        assert self._project is not None
        source = str(self._analysis_source_combo.currentData())
        indexed_entries = self._analysis_entries_for_source()
        if source == "manual":
            if not indexed_entries:
                raise ValueError(tr("analysis_empty"))
            return [(index, entry, self._project.load_mask(entry)) for index, entry in indexed_entries]
        if self._inference_assistant is None:
            raise ValueError(tr("model_not_loaded"))
        self._validate_model_classes(self._inference_assistant)
        return [
            (index, entry, self._workflow_prediction_for_entry(index, entry, refined=True))
            for index, entry in indexed_entries
        ]

    def _registered_analysis_masks(
        self,
        masks: list[tuple[int, Any, np.ndarray]],
    ) -> list[tuple[Any, np.ndarray, np.ndarray | None, str]]:
        """Align analysis masks and attach the selected valid region.

        Parameters
        ----------
        masks:
            Project indices, entries, and source masks.

        Returns
        -------
        list[tuple[Any, numpy.ndarray, numpy.ndarray or None, str]]
            Entries, analysis masks, optional valid-region masks, and series
            identifiers. Frames rejected by registration are omitted.
        """
        from rootstats.analysis import parse_group

        if not self._analysis_registration_enabled.isChecked():
            return [
                (
                    entry,
                    mask,
                    None,
                    parse_group(entry.image_path.name, self._project_analysis_settings.group_pattern),
                )
                for _index, entry, mask in masks
            ]

        results = self._prepare_analysis_registration(list(enumerate(self._project.entries)))
        mask_by_path = {entry.image_path: mask for _index, entry, mask in masks}
        entry_by_path = {entry.image_path: entry for _index, entry, _mask in masks}
        registered: list[tuple[Any, np.ndarray, np.ndarray | None, str]] = []
        for group, result in results.items():
            if self._analysis_registration_common_region.isChecked() and not np.any(result.common_valid_mask):
                raise ValueError(tr("registration_common_region_empty", group=group))
            paths = self._analysis_registration_paths[group]
            for frame, path, valid_mask in zip(result.frames, paths, result.valid_masks, strict=True):
                if not frame.included or path not in mask_by_path:
                    continue
                source_mask = mask_by_path[path]
                aligned = result.warp_mask(source_mask, frame.index, border_value=self._project.background_value())
                region = result.common_valid_mask if self._analysis_registration_common_region.isChecked() else valid_mask
                registered.append((entry_by_path[path], aligned, region, group))
        if not registered:
            raise ValueError(tr("registration_no_valid_frames"))
        return registered

    def _run_label_analysis(self) -> None:
        """Run the selected generic or fine-root analysis workflow."""
        if self._project is None:
            QMessageBox.information(self, tr("workspace_analysis"), tr("no_project"))
            return

        try:
            source_masks = self._collect_analysis_masks()
            masks = self._registered_analysis_masks(source_masks)
            mode = str(self._analysis_mode_combo.currentData())
            if mode == "fine_root":
                from rootstats.analysis import (
                    AnalysisRecord,
                    SpatialCalibration,
                    analyze_fine_root_records,
                    parse_capture_time,
                )

                settings = self._project_analysis_settings
                if not settings.root_class_values:
                    raise ValueError(tr("root_class_required"))
                records = [
                    AnalysisRecord(
                        name=entry.image_path.name,
                        mask=mask,
                        captured_at=parse_capture_time(
                            entry.image_path.name,
                            settings.timestamp_pattern,
                            settings.timestamp_format,
                        ),
                        group=group,
                        valid_mask=valid_mask,
                    )
                    for entry, mask, valid_mask, group in masks
                ]
                result = analyze_fine_root_records(
                    records,
                    root_class_values=settings.root_class_values,
                    calibration=SpatialCalibration(settings.pixel_size_x_mm, settings.pixel_size_y_mm),
                    minimum_component_area_mm2=settings.minimum_component_area_mm2,
                    trend_method=settings.trend_method,
                    trend_window=settings.trend_window,
                )
                self._populate_fine_root_analysis(result)
            else:
                from rootstats.ml.run.segmentation_analysis import summarize_segmentation_masks

                result = summarize_segmentation_masks(
                    ((entry.image_path.name, mask) for entry, mask, _valid_mask, _group in masks),
                    [item.value for item in self._project.classes],
                    valid_masks=(valid_mask for _entry, _mask, valid_mask, _group in masks),
                )
                self._populate_generic_analysis(result)

            self._analysis_result = result
            self._analysis_result_kind = mode
            self._analysis_result_source = str(self._analysis_source_combo.currentData())
            self._analysis_export_button.setEnabled(True)
            self._logger.info(f"Completed {mode} analysis for {len(masks)} images")
            self.statusBar().showMessage(tr("analysis_complete", count=len(masks)), 5000)
        except Exception as exc:
            self._logger.error("Segmentation analysis failed", exc)
            QMessageBox.critical(self, tr("workspace_analysis"), str(exc))

    def _populate_generic_analysis(self, result: Any) -> None:
        """Render generic class-area statistics.

        Parameters
        ----------
        result:
            Segmentation statistics result.
        """
        assert self._project is not None
        self._analysis_mode_combo.setCurrentIndex(max(0, self._analysis_mode_combo.findData("generic")))
        self._update_analysis_table_headers()
        classes = {item.value: item for item in self._project.classes}
        self._analysis_table.setRowCount(len(result.classes))
        for row, summary in enumerate(result.classes):
            item = classes[summary.class_value]
            values = (item.name, str(summary.pixels), f"{summary.ratio * 100:.2f}", str(summary.images_present))
            for column, value in enumerate(values):
                self._analysis_table.setItem(row, column, QTableWidgetItem(value))
        self._analysis_summary.setText(tr("generic_analysis_summary", images=result.image_count, pixels=result.total_pixels))
        self._analysis_graph_box.setVisible(False)

    def _populate_fine_root_analysis(self, result: Any) -> None:
        """Render physical fine-root metrics and their trend graph.

        Parameters
        ----------
        result:
            Fine-root analysis result.
        """
        import pandas as pd

        self._analysis_mode_combo.setCurrentIndex(max(0, self._analysis_mode_combo.findData("fine_root")))
        self._update_analysis_table_headers()
        self._analysis_table.setRowCount(len(result.records))
        for row, metric in enumerate(result.records):
            values = (
                metric.image_name,
                metric.group,
                metric.captured_at.isoformat(sep=" ") if metric.captured_at else "-",
                f"{metric.root_length_mm:.4f}",
                f"{metric.projected_area_mm2:.4f}",
                f"{metric.area_ratio * 100:.4f}",
                f"{metric.length_density_mm_per_cm2:.4f}",
                f"{metric.trend_root_length_mm:.4f}",
            )
            for column, value in enumerate(values):
                self._analysis_table.setItem(row, column, QTableWidgetItem(value))
        self._analysis_summary.setText(
            tr(
                "fine_root_analysis_summary",
                images=len(result.records),
                length=f"{result.mean_root_length_mm:.4f}",
                area=f"{result.mean_projected_area_mm2:.4f}",
                ratio=f"{result.mean_area_ratio * 100:.4f}",
            )
        )
        chart_data: dict[str, list[float]] = {tr("observation_index"): [float(index) for index in range(1, len(result.records) + 1)]}
        groups = sorted({item.group for item in result.records})
        for group in groups:
            chart_data[f"{group}: {tr('root_length_mm')}"] = [item.root_length_mm if item.group == group else np.nan for item in result.records]
            chart_data[f"{group}: {tr('trend_root_length_mm')}"] = [
                item.trend_root_length_mm if item.group == group else np.nan for item in result.records
            ]
        frame = pd.DataFrame(chart_data)
        self._analysis_chart.initialize(frame)
        self._analysis_graph.setChart(self._analysis_chart.chart)
        self._analysis_graph_box.setVisible(True)

    def _export_analysis_result(self) -> None:
        """Export the current generic or fine-root analysis as CSV."""
        if self._analysis_result is None or self._project is None:
            return
        path, _ = QFileDialog.getSaveFileName(
            self,
            tr("export_analysis_csv"),
            str(self._base_dir / "analysis.csv"),
            tr("csv_files"),
        )
        if not path:
            return
        try:
            from rootstats.analysis import write_analysis_metadata
            from rootstats.ml.run.segmentation_analysis import write_csv_records

            if self._analysis_result_kind == "fine_root":
                records = [
                    {
                        "source": self._analysis_result_source,
                        "image": item.image_name,
                        "group": item.group,
                        "captured_at": item.captured_at.isoformat() if item.captured_at else "",
                        "root_pixels": item.root_pixels,
                        "component_count": item.component_count,
                        "root_length_mm": item.root_length_mm,
                        "projected_area_mm2": item.projected_area_mm2,
                        "area_ratio": item.area_ratio,
                        "length_density_mm_per_cm2": item.length_density_mm_per_cm2,
                        "trend_root_length_mm": item.trend_root_length_mm,
                        "trend_projected_area_mm2": item.trend_projected_area_mm2,
                    }
                    for item in self._analysis_result.records
                ]
            else:
                classes = {item.value: item.name for item in self._project.classes}
                records = [
                    {
                        "source": self._analysis_result_source,
                        "image": item.image_name,
                        "class_id": item.class_value,
                        "class_name": classes.get(item.class_value, str(item.class_value)),
                        "pixels": item.pixels,
                        "ratio": item.ratio,
                    }
                    for item in self._analysis_result.image_areas
                ]
            write_csv_records(path, records)
            write_analysis_metadata(
                path,
                {
                    "schema_version": 1,
                    "project": self._project_name_edit.text().strip(),
                    "profile": self._analysis_result_kind,
                    "source": self._analysis_result_source,
                    "analysis_settings": self._project_analysis_settings.to_dict(),
                    "registration": {
                        "enabled": self._analysis_registration_enabled.isChecked(),
                        "use_common_valid_region": self._analysis_registration_common_region.isChecked(),
                        "settings": self._registration_settings().to_dict(),
                        "series": {
                            group: {
                                "common_area_ratio": result.common_area_ratio,
                                "quality": result.quality_records(),
                            }
                            for group, result in self._analysis_registration_results.items()
                        },
                    },
                },
            )
            self._logger.info(f"Exported analysis CSV: {path}")
            self.statusBar().showMessage(tr("csv_exported", path=path), 5000)
        except Exception as exc:
            self._logger.error("Analysis CSV export failed", exc)
            QMessageBox.critical(self, tr("csv_export_error"), str(exc))

    def _reset_analysis_result(self) -> None:
        """Clear analysis output after project, labels, or settings change."""
        self._analysis_result = None
        self._analysis_result_kind = None
        self._analysis_result_source = None
        self._analysis_export_button.setEnabled(False)
        self._analysis_summary.clear()
        self._analysis_table.setRowCount(0)

    def _confirm_discard_changes(self) -> bool:
        """Ask whether unsaved canvas changes may be discarded.

        Returns
        -------
        bool
            ``True`` when no changes exist or the user confirms discarding
            them.
        """
        if not self._dirty:
            return True
        answer = QMessageBox.question(
            self,
            tr("unsaved_changes"),
            tr("discard_changes"),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def closeEvent(self, event) -> None:
        """Handle window closing while protecting unsaved annotations.

        Parameters
        ----------
        event:
            Qt close event to accept or reject.
        """
        if self._confirm_discard_changes():
            self._stop_training()
            self._cancel_active_script()
            self._model_prediction_cache.clear_cache()
            self._logger.info("Application window closed")
            event.accept()
        else:
            event.ignore()
