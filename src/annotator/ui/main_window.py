from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtGui import QAction, QColor, QKeySequence
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QFileDialog,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from annotator.classes import ClassDefinition, load_classes
from annotator.mask_ops import ToolKind, copy_mask_from_previous
from annotator.project import AnnotationProject
from annotator.ui.canvas import AnnotationCanvas


class MainWindow(QMainWindow):
    def __init__(self, base_dir: Path) -> None:
        super().__init__()
        self._base_dir = base_dir
        self._project: AnnotationProject | None = None
        self._current_index = -1
        self._dirty = False
        self._previous_mask = None

        self.setWindowTitle("半自動アノテーションツール")
        self.resize(1400, 900)

        self._canvas = AnnotationCanvas()
        self._canvas.mask_changed.connect(self._on_mask_changed)
        self._canvas.status_message.connect(self.statusBar().showMessage)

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

        self._overlay_check = QCheckBox("マスクを重ねて表示")
        self._overlay_check.setChecked(True)
        self._overlay_check.toggled.connect(self._canvas.set_overlay_visible)

        self._alpha_slider = QSlider(Qt.Orientation.Horizontal)
        self._alpha_slider.setRange(5, 90)
        self._alpha_slider.setValue(45)
        self._alpha_slider.valueChanged.connect(lambda v: self._canvas.set_overlay_alpha(v / 100))

        self._progress_label = QLabel("プロジェクト未読み込み")
        self._image_label = QLabel("-")

        self._build_layout()
        self._build_actions()
        self._build_toolbar()
        self._build_shortcuts()
        self._try_load_default_project()

    def _build_layout(self) -> None:
        left_panel = QWidget()
        left_layout = QVBoxLayout(left_panel)

        project_box = QGroupBox("プロジェクト")
        project_form = QFormLayout(project_box)
        project_form.addRow("状態", self._progress_label)
        project_form.addRow("現在の画像", self._image_label)

        tool_box = QGroupBox("ツール設定")
        tool_form = QFormLayout(tool_box)
        tool_form.addRow("ブラシ半径", self._brush_spin)
        tool_form.addRow("類似色許容", self._tolerance_spin)
        tool_form.addRow(self._overlay_check)
        tool_form.addRow("重ね表示", self._alpha_slider)

        class_box = QGroupBox("クラス")
        class_layout = QVBoxLayout(class_box)
        class_layout.addWidget(self._class_list)

        file_box = QGroupBox("画像一覧")
        file_layout = QVBoxLayout(file_box)
        file_layout.addWidget(self._file_list)

        left_layout.addWidget(project_box)
        left_layout.addWidget(tool_box)
        left_layout.addWidget(class_box)
        left_layout.addWidget(file_box, stretch=1)

        splitter = QSplitter()
        splitter.addWidget(left_panel)
        splitter.addWidget(self._canvas)
        splitter.setStretchFactor(1, 1)
        self.setCentralWidget(splitter)
        self.setStatusBar(QStatusBar())

    def _build_actions(self) -> None:
        self._open_project_action = QAction("プロジェクトを開く", self)
        self._open_project_action.triggered.connect(self._open_project_dialog)

        self._save_action = QAction("保存", self)
        self._save_action.triggered.connect(self._save_current_mask)

        self._prev_action = QAction("前の画像", self)
        self._prev_action.triggered.connect(self._goto_previous)

        self._next_action = QAction("次の画像", self)
        self._next_action.triggered.connect(self._goto_next)

        self._copy_prev_action = QAction("前フレームからコピー", self)
        self._copy_prev_action.triggered.connect(self._copy_from_previous)

        self._reload_classes_action = QAction("クラス定義を再読み込み", self)
        self._reload_classes_action.triggered.connect(self._reload_classes)

        for action in (
            self._open_project_action,
            self._save_action,
            self._prev_action,
            self._next_action,
            self._copy_prev_action,
            self._reload_classes_action,
        ):
            self.addAction(action)

    def _build_toolbar(self) -> None:
        toolbar = QToolBar("ツール")
        self.addToolBar(toolbar)

        self._tool_actions: dict[ToolKind, QAction] = {}
        tool_specs = [
            (ToolKind.BRUSH, "ブラシ (B)"),
            (ToolKind.ERASER, "消しゴム (E)"),
            (ToolKind.FLOOD_FILL, "塗りつぶし (F)"),
            (ToolKind.SMART_SELECT, "類似色選択 (S)"),
            (ToolKind.GRABCUT, "GrabCut (G)"),
        ]
        for kind, label in tool_specs:
            action = QAction(label, self)
            action.setCheckable(True)
            action.triggered.connect(lambda checked=False, k=kind: self._select_tool(k))
            self._tool_actions[kind] = action
            toolbar.addAction(action)
        self._tool_actions[ToolKind.BRUSH].setChecked(True)

        toolbar.addSeparator()
        toolbar.addAction(self._open_project_action)
        toolbar.addAction(self._save_action)
        toolbar.addAction(self._copy_prev_action)
        toolbar.addAction(self._prev_action)
        toolbar.addAction(self._next_action)

        semi_auto_bar = QToolBar("半自動補助")
        self.addToolBar(semi_auto_bar)
        semi_auto_bar.addAction(self._copy_prev_action)
        semi_auto_bar.addAction(self._reload_classes_action)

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
            action.triggered.connect(lambda checked=False, k=kind: self._select_tool(k))
            self.addAction(action)

        for index in range(1, 10):
            action = QAction(self)
            action.setShortcut(QKeySequence(str(index)))
            action.triggered.connect(lambda checked=False, i=index: self._select_class_by_index(i - 1))
            self.addAction(action)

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
        image_dir = QFileDialog.getExistingDirectory(self, "画像フォルダを選択", str(self._base_dir))
        if not image_dir:
            return
        label_dir = QFileDialog.getExistingDirectory(self, "ラベル保存フォルダを選択", image_dir)
        if not label_dir:
            return
        class_path, _ = QFileDialog.getOpenFileName(
            self,
            "クラス定義 JSON を選択",
            str(self._base_dir / "config"),
            "JSON (*.json)",
        )
        if not class_path:
            class_path = str(self._base_dir / "config" / "classes.example.json")
        try:
            classes = load_classes(Path(class_path))
            self._load_project(Path(image_dir), Path(label_dir), classes, Path(class_path))
        except Exception as exc:
            QMessageBox.critical(self, "読み込みエラー", str(exc))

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
        self._populate_class_list()
        self._canvas.set_background_value(self._project.background_value())
        self._populate_file_list()
        self._update_progress_label()

        if self._project.entries:
            self._file_list.setCurrentRow(0)
        else:
            self.statusBar().showMessage("画像が見つかりませんでした", 5000)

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
            self._progress_label.setText("プロジェクト未読み込み")
            return
        total = len(self._project.entries)
        labeled = self._project.labeled_count()
        self._progress_label.setText(f"{labeled}/{total} 枚ラベル済み")

    def _on_file_selected(self, row: int) -> None:
        if row < 0 or self._project is None:
            return
        if self._current_index == row:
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
        self.statusBar().showMessage(f"{index + 1}/{len(self._project.entries)}: {entry.image_path.name}")

    def _on_class_selected(self, row: int) -> None:
        if row < 0:
            return
        item = self._class_list.item(row)
        if item is None:
            return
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
        if self._project is None or self._current_index < 0:
            return
        mask = self._canvas.mask
        if mask is None:
            return
        entry = self._project.entries[self._current_index]
        self._project.save_mask(entry, mask)
        self._dirty = False
        self._previous_mask = mask.copy()
        self._refresh_file_list_item(self._current_index)
        self._update_progress_label()
        self.statusBar().showMessage(f"保存しました: {entry.label_path.name}", 3000)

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
            QMessageBox.information(self, "コピー", "前の画像のマスクがありません。先に1枚保存してください。")
            return
        self._canvas.replace_mask(copied)
        self.statusBar().showMessage("前フレームのマスクをコピーしました", 3000)

    def _reload_classes(self) -> None:
        if self._project is None or self._project.class_config_path is None:
            QMessageBox.information(self, "クラス定義", "クラス定義ファイルが設定されていません。")
            return
        classes = load_classes(self._project.class_config_path)
        self._project.classes = classes
        self._project._value_to_class = {cls.value: cls for cls in classes}
        self._project._color_lut = self._project._build_color_lut(classes)
        self._populate_class_list()
        if self._current_index >= 0:
            self._load_entry(self._current_index)
        self.statusBar().showMessage("クラス定義を再読み込みしました", 3000)

    def _confirm_discard_changes(self) -> bool:
        if not self._dirty:
            return True
        answer = QMessageBox.question(
            self,
            "未保存の変更",
            "変更が保存されていません。破棄して続行しますか？",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
        )
        return answer == QMessageBox.StandardButton.Yes

    def closeEvent(self, event) -> None:
        if self._confirm_discard_changes():
            event.accept()
        else:
            event.ignore()
