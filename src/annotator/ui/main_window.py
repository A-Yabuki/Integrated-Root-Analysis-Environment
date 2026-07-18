from __future__ import annotations

from pathlib import Path
from typing import Any

from PySide6.QtCore import QProcess, Qt, QTimer
from PySide6.QtGui import QAction, QActionGroup, QColor, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from annotator.classes import ClassDefinition, load_classes
from annotator.i18n import current_language, set_language, tr
from annotator.mask_ops import ToolKind, copy_mask_from_previous
from annotator.project import AnnotationProject
from annotator.script_plugins import ScriptInvocation, ScriptPlugin, ScriptPluginRegistry, create_invocation
from annotator.ui.canvas import AnnotationCanvas


class MainWindow(QMainWindow):
    """Main window for manual and model-assisted semantic-segmentation annotation."""

    def __init__(self, base_dir: Path) -> None:
        super().__init__()
        self._base_dir = base_dir
        self._project: AnnotationProject | None = None
        self._current_index = -1
        self._dirty = False
        self._previous_mask = None
        self._inference_assistant: Any | None = None
        self._script_registry = ScriptPluginRegistry(base_dir / "config")
        self._active_script_process: QProcess | None = None
        self._active_script_invocation: ScriptInvocation | None = None
        self._script_timeout_timer: QTimer | None = None
        self._script_timed_out = False

        self._canvas = AnnotationCanvas()
        self._canvas.mask_changed.connect(self._on_mask_changed)

        self._file_list = QListWidget()
        self._file_list.currentRowChanged.connect(self._on_file_selected)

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
        self._build_toolbar()
        self._build_shortcuts()
        self._retranslate_ui()
        self._try_load_default_project()

    def _build_layout(self) -> None:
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
        file_layout.addWidget(self._file_list)

        left_layout.addWidget(self._project_box)
        left_layout.addWidget(self._tool_box)
        left_layout.addWidget(self._class_box)
        left_layout.addWidget(self._file_box, stretch=1)

        splitter = QSplitter()
        splitter.addWidget(left_panel)
        splitter.addWidget(self._canvas)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar())

    def _build_actions(self) -> None:
        self._open_project_action = QAction(self)
        self._open_project_action.triggered.connect(self._open_project_dialog)

        self._save_action = QAction(self)
        self._save_action.triggered.connect(self._save_current_mask)

        self._prev_action = QAction(self)
        self._prev_action.triggered.connect(self._goto_previous)

        self._next_action = QAction(self)
        self._next_action.triggered.connect(self._goto_next)

        self._copy_prev_action = QAction(self)
        self._copy_prev_action.triggered.connect(self._copy_from_previous)

        self._reload_classes_action = QAction(self)
        self._reload_classes_action.triggered.connect(self._reload_classes)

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

        self._scripts_menu = self.menuBar().addMenu("")
        self._scripts_menu.aboutToShow.connect(self._populate_scripts_menu)

        for action in (
            self._open_project_action,
            self._save_action,
            self._prev_action,
            self._next_action,
            self._copy_prev_action,
            self._reload_classes_action,
            self._load_model_action,
            self._infer_action,
            self._register_script_action,
        ):
            self.addAction(action)

    def _build_toolbar(self) -> None:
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

    def _build_shortcuts(self) -> None:
        self._save_action.setShortcut(QKeySequence.StandardKey.Save)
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
        self.setWindowTitle(tr("window_title"))
        self._project_box.setTitle(tr("project"))
        self._tool_box.setTitle(tr("tool_settings"))
        self._class_box.setTitle(tr("classes"))
        self._file_box.setTitle(tr("images"))
        self._status_caption.setText(tr("status"))
        self._current_image_caption.setText(tr("current_image"))
        self._brush_radius_caption.setText(tr("brush_radius"))
        self._tolerance_caption.setText(tr("color_tolerance"))
        self._overlay_check.setText(tr("show_mask_overlay"))
        self._overlay_opacity_caption.setText(tr("overlay_opacity"))

        action_text = {
            self._open_project_action: "open_project",
            self._save_action: "save",
            self._prev_action: "previous_image",
            self._next_action: "next_image",
            self._copy_prev_action: "copy_previous",
            self._reload_classes_action: "reload_classes",
            self._load_model_action: "load_model",
            self._infer_action: "run_inference",
            self._register_script_action: "register_script",
        }
        for action, key in action_text.items():
            action.setText(tr(key))
        for kind, action in self._tool_actions.items():
            action.setText(tr(self._tool_action_keys[kind]))

        self._toolbar.setWindowTitle(tr("tools"))
        self._semi_auto_bar.setWindowTitle(tr("semi_automatic"))
        self._model_bar.setWindowTitle(tr("model_assistance"))
        self._language_menu.setTitle(tr("language"))
        self._scripts_menu.setTitle(tr("scripts"))
        self._japanese_action.setText(tr("language_japanese"))
        self._english_action.setText(tr("language_english"))
        self._japanese_action.setChecked(current_language() == "ja")
        self._english_action.setChecked(current_language() == "en")
        self._update_progress_label()

    def _set_language(self, language: str) -> None:
        set_language(language)
        self._retranslate_ui()

    def _try_load_default_project(self) -> None:
        image_dir = self._base_dir / "data" / "images"
        label_dir = self._base_dir / "data" / "labels"
        class_path = self._base_dir / "config" / "classes.example.json"
        if image_dir.exists():
            try:
                self._load_project(image_dir, label_dir, load_classes(class_path))
            except Exception:
                pass

    def _open_project_dialog(self) -> None:
        image_dir = QFileDialog.getExistingDirectory(self, tr("select_image_folder"), str(self._base_dir))
        if not image_dir:
            return
        label_dir = QFileDialog.getExistingDirectory(self, tr("select_label_folder"), image_dir)
        if not label_dir:
            return
        class_path, _ = QFileDialog.getOpenFileName(
            self,
            tr("select_class_file"),
            str(self._base_dir / "config"),
            tr("json_files"),
        )
        if not class_path:
            class_path = str(self._base_dir / "config" / "classes.example.json")
        try:
            classes = load_classes(Path(class_path))
            self._load_project(Path(image_dir), Path(label_dir), classes, Path(class_path))
        except Exception as exc:
            QMessageBox.critical(self, tr("load_error"), str(exc))

    def _load_project(
        self,
        image_dir: Path,
        label_dir: Path,
        classes: list[ClassDefinition],
        class_config_path: Path | None = None,
    ) -> None:
        if not self._confirm_discard_changes():
            return

        self._project = AnnotationProject(
            image_dir=image_dir,
            label_dir=label_dir,
            classes=classes,
            class_config_path=class_config_path,
        )
        self._inference_assistant = None
        self._populate_class_list()
        self._canvas.set_background_value(self._project.background_value())
        self._populate_file_list()
        self._update_progress_label()

        if self._project.entries:
            self._file_list.setCurrentRow(0)
        else:
            self.statusBar().showMessage(tr("no_images"), 5000)

    def _populate_class_list(self) -> None:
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
        self._file_list.clear()
        assert self._project is not None
        for entry in self._project.entries:
            status = "✓" if entry.is_labeled else " "
            item = QListWidgetItem(f"[{status}] {entry.image_path.name}")
            item.setData(Qt.ItemDataRole.UserRole, entry)
            self._file_list.addItem(item)
        self._file_list.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)

    def _update_progress_label(self) -> None:
        if self._project is None:
            self._progress_label.setText(tr("no_project"))
            return
        self._progress_label.setText(tr("progress", labeled=self._project.labeled_count(), total=len(self._project.entries)))

    def _on_file_selected(self, row: int) -> None:
        if row < 0 or self._project is None or self._current_index == row:
            return
        if not self._confirm_discard_changes():
            self._file_list.blockSignals(True)
            self._file_list.setCurrentRow(self._current_index)
            self._file_list.blockSignals(False)
            return
        self._load_entry(row)

    def _load_entry(self, index: int) -> None:
        assert self._project is not None
        if self._canvas.mask is not None:
            self._previous_mask = self._canvas.mask.copy()
        entry = self._project.entries[index]
        image = self._project.load_image(entry)
        mask = self._project.load_mask(entry)
        self._canvas.set_background_value(self._project.background_value())
        self._canvas.set_content(image, mask, self._project._color_lut)
        self._current_index = index
        self._dirty = False
        self._image_label.setText(entry.image_path.name)
        self.statusBar().showMessage(tr("image_position", current=index + 1, total=len(self._project.entries), name=entry.image_path.name))

    def _on_class_selected(self, row: int) -> None:
        if row < 0:
            return
        item = self._class_list.item(row)
        if item is not None:
            self._canvas.set_class_value(int(item.data(Qt.ItemDataRole.UserRole)))

    def _select_class_by_index(self, index: int) -> None:
        if 0 <= index < self._class_list.count():
            self._class_list.setCurrentRow(index)

    def _select_tool(self, kind: ToolKind) -> None:
        for tool_kind, action in self._tool_actions.items():
            action.setChecked(tool_kind == kind)
        self._canvas.set_tool(kind)

    def _on_mask_changed(self) -> None:
        self._dirty = True

    def _save_current_mask(self) -> None:
        if self._project is None or self._current_index < 0 or self._canvas.mask is None:
            return
        entry = self._project.entries[self._current_index]
        self._project.save_mask(entry, self._canvas.mask)
        self._dirty = False
        self._previous_mask = self._canvas.mask.copy()
        self._refresh_file_list_item(self._current_index)
        self._update_progress_label()
        self.statusBar().showMessage(tr("saved", name=entry.label_path.name), 3000)

    def _refresh_file_list_item(self, index: int) -> None:
        assert self._project is not None
        entry = self._project.entries[index]
        item = self._file_list.item(index)
        if item is not None:
            status = "✓" if entry.is_labeled else " "
            item.setText(f"[{status}] {entry.image_path.name}")

    def _goto_previous(self) -> None:
        if self._current_index > 0:
            self._file_list.setCurrentRow(self._current_index - 1)

    def _goto_next(self) -> None:
        if self._project and self._current_index < len(self._project.entries) - 1:
            self._file_list.setCurrentRow(self._current_index + 1)

    def _copy_from_previous(self) -> None:
        if self._canvas.mask is None:
            return
        copied = copy_mask_from_previous(self._previous_mask, self._canvas.mask.shape)
        if copied is None:
            QMessageBox.information(self, tr("copy"), tr("no_previous_mask"))
            return
        self._canvas.replace_mask(copied)
        self.statusBar().showMessage(tr("copied_previous_mask"), 3000)

    def _reload_classes(self) -> None:
        if self._project is None or self._project.class_config_path is None:
            QMessageBox.information(self, tr("class_definition"), tr("no_class_file"))
            return
        classes = load_classes(self._project.class_config_path)
        self._project.classes = classes
        self._project._value_to_class = {cls.value: cls for cls in classes}
        self._project._color_lut = self._project._build_color_lut(classes)
        self._inference_assistant = None
        self._populate_class_list()
        if self._current_index >= 0:
            self._load_entry(self._current_index)
        self.statusBar().showMessage(tr("classes_reloaded"), 3000)

    def _load_model_dialog(self) -> None:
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
            self.statusBar().showMessage(tr("model_loaded", name=Path(model_path).name), 5000)
        except Exception as exc:
            QMessageBox.critical(self, tr("model_error"), str(exc))

    def _validate_model_classes(self, assistant: Any) -> None:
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
        if self._project is None or self._current_index < 0:
            return
        if self._inference_assistant is None:
            QMessageBox.information(self, tr("model_assistance"), tr("model_not_loaded"))
            return
        try:
            self._validate_model_classes(self._inference_assistant)
            entry = self._project.entries[self._current_index]
            prediction = self._inference_assistant.predict_mask(self._project.load_image(entry))
            self._canvas.replace_mask(prediction)
            self.statusBar().showMessage(tr("inference_complete"), 5000)
        except Exception as exc:
            QMessageBox.critical(self, tr("inference_error"), str(exc))

    def _populate_scripts_menu(self) -> None:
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
        if self._active_script_process is not None and self._active_script_process.state() != QProcess.ProcessState.NotRunning:
            self._script_timed_out = True
            self._active_script_process.kill()

    def _on_script_process_error(self, process: QProcess) -> None:
        if process is not self._active_script_process:
            return
        if process.state() == QProcess.ProcessState.NotRunning:
            self._finish_script(process, -1)

    def _finish_script(self, process: QProcess, exit_code: int) -> None:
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

    def _confirm_discard_changes(self) -> bool:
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
        if self._confirm_discard_changes():
            self._cancel_active_script()
            event.accept()
        else:
            event.ignore()
