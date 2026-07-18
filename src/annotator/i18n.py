"""Minimal Japanese/English translation support for the annotation UI."""

from __future__ import annotations

Language = str

_language: Language = "ja"

_MESSAGES: dict[Language, dict[str, str]] = {
    "ja": {
        "window_title": "半自動アノテーションツール",
        "language": "言語",
        "language_japanese": "日本語",
        "language_english": "English",
        "scripts": "スクリプト",
        "register_script": "Python スクリプトを登録…",
        "no_registered_scripts": "登録済みスクリプトはありません",
        "select_script": "Python スクリプトを選択",
        "python_scripts": "Python スクリプト (*.py)",
        "script_registered": "スクリプトを登録しました: {name}",
        "script_registration_error": "スクリプト登録エラー",
        "run_script": "スクリプトを実行",
        "run_script_confirmation": (
            "「{name}」を実行します。登録したスクリプトは、このコンピューター上で任意の操作を実行できます。"
            "信頼できるスクリプトだけを実行してください。"
        ),
        "script_running": "スクリプトを実行中: {name}",
        "script_failed": "スクリプトの実行に失敗しました",
        "script_finished": "スクリプトを完了しました: {name}",
        "script_mask_applied": "スクリプトのマスク出力を適用しました",
        "script_error": "スクリプトエラー",
        "project": "プロジェクト",
        "status": "状態",
        "current_image": "現在の画像",
        "tool_settings": "ツール設定",
        "brush_radius": "ブラシ半径",
        "color_tolerance": "類似色許容",
        "show_mask_overlay": "マスクを重ねて表示",
        "overlay_opacity": "重ね表示",
        "classes": "クラス",
        "images": "画像一覧",
        "no_project": "プロジェクト未読み込み",
        "open_project": "プロジェクトを開く",
        "save": "保存",
        "previous_image": "前の画像",
        "next_image": "次の画像",
        "copy_previous": "前フレームからコピー",
        "reload_classes": "クラス定義を再読み込み",
        "load_model": "学習済みモデルを読み込む",
        "run_inference": "現在の画像を推論",
        "tools": "ツール",
        "semi_automatic": "半自動補助",
        "model_assistance": "モデル推論支援",
        "brush": "ブラシ (B)",
        "eraser": "消しゴム (E)",
        "flood_fill": "塗りつぶし (F)",
        "smart_select": "類似色選択 (S)",
        "select_grabcut": "GrabCut (G)",
        "select_image_folder": "画像フォルダを選択",
        "select_label_folder": "ラベル保存フォルダを選択",
        "select_class_file": "クラス定義 JSON を選択",
        "select_model_file": "学習済みモデルを選択",
        "checkpoint_files": "学習チェックポイント (*.zip);;重みファイル (*.pt *.pth);;すべてのファイル (*)",
        "json_files": "JSON (*.json)",
        "load_error": "読み込みエラー",
        "model_error": "モデルエラー",
        "inference_error": "推論エラー",
        "no_images": "画像が見つかりませんでした",
        "progress": "{labeled}/{total} 枚ラベル済み",
        "image_position": "{current}/{total}: {name}",
        "saved": "保存しました: {name}",
        "copy": "コピー",
        "no_previous_mask": "前の画像のマスクがありません。先に1枚保存してください。",
        "copied_previous_mask": "前フレームのマスクをコピーしました",
        "class_definition": "クラス定義",
        "no_class_file": "クラス定義ファイルが設定されていません。",
        "classes_reloaded": "クラス定義を再読み込みしました",
        "unsaved_changes": "未保存の変更",
        "discard_changes": "変更が保存されていません。破棄して続行しますか？",
        "model_loaded": "モデルを読み込みました: {name}",
        "model_not_loaded": "先に学習済みモデルを読み込んでください。",
        "inference_complete": "モデル推論結果をマスクに適用しました",
        "model_class_mismatch": "モデルのクラス値 {model_values} はプロジェクトのクラス値 {project_values} と一致しません。",
        "applied_flood_fill": "塗りつぶしを適用しました",
        "applied_smart_select": "類似色領域を適用しました",
        "applied_grabcut": "GrabCut を適用しました",
    },
    "en": {
        "window_title": "Semi-Automatic Annotation Tool",
        "language": "Language",
        "language_japanese": "日本語",
        "language_english": "English",
        "scripts": "Scripts",
        "register_script": "Register Python script…",
        "no_registered_scripts": "No registered scripts",
        "select_script": "Select Python script",
        "python_scripts": "Python scripts (*.py)",
        "script_registered": "Registered script: {name}",
        "script_registration_error": "Script registration error",
        "run_script": "Run script",
        "run_script_confirmation": "Run \"{name}\"? Registered scripts can perform arbitrary actions on this computer. Run only scripts you trust.",
        "script_running": "Running script: {name}",
        "script_failed": "Script execution failed",
        "script_finished": "Script finished: {name}",
        "script_mask_applied": "Applied the script output mask",
        "script_error": "Script error",
        "project": "Project",
        "status": "Status",
        "current_image": "Current image",
        "tool_settings": "Tool settings",
        "brush_radius": "Brush radius",
        "color_tolerance": "Color tolerance",
        "show_mask_overlay": "Show mask overlay",
        "overlay_opacity": "Overlay opacity",
        "classes": "Classes",
        "images": "Images",
        "no_project": "No project loaded",
        "open_project": "Open project",
        "save": "Save",
        "previous_image": "Previous image",
        "next_image": "Next image",
        "copy_previous": "Copy previous mask",
        "reload_classes": "Reload class definitions",
        "load_model": "Load trained model",
        "run_inference": "Infer current image",
        "tools": "Tools",
        "semi_automatic": "Semi-automatic assistance",
        "model_assistance": "Model inference assistance",
        "brush": "Brush (B)",
        "eraser": "Eraser (E)",
        "flood_fill": "Flood fill (F)",
        "smart_select": "Similar color selection (S)",
        "select_grabcut": "GrabCut (G)",
        "select_image_folder": "Select image folder",
        "select_label_folder": "Select label output folder",
        "select_class_file": "Select class definition JSON",
        "select_model_file": "Select trained model",
        "checkpoint_files": "Training checkpoints (*.zip);;Weight files (*.pt *.pth);;All files (*)",
        "json_files": "JSON (*.json)",
        "load_error": "Load error",
        "model_error": "Model error",
        "inference_error": "Inference error",
        "no_images": "No images were found",
        "progress": "{labeled}/{total} images labeled",
        "image_position": "{current}/{total}: {name}",
        "saved": "Saved: {name}",
        "copy": "Copy",
        "no_previous_mask": "No mask is available from the previous image. Save one image first.",
        "copied_previous_mask": "Copied the previous image mask",
        "class_definition": "Class definitions",
        "no_class_file": "No class definition file is configured.",
        "classes_reloaded": "Reloaded class definitions",
        "unsaved_changes": "Unsaved changes",
        "discard_changes": "There are unsaved changes. Discard them and continue?",
        "model_loaded": "Loaded model: {name}",
        "model_not_loaded": "Load a trained model first.",
        "inference_complete": "Applied the model prediction to the mask",
        "model_class_mismatch": "The model class values {model_values} do not match the project class values {project_values}.",
        "applied_flood_fill": "Applied flood fill",
        "applied_smart_select": "Applied similar color selection",
        "applied_grabcut": "Applied GrabCut",
    },
}


def set_language(language: Language) -> None:
    """Set the language used by :func:`tr`."""
    if language not in _MESSAGES:
        raise ValueError(f"Unsupported language: {language}")
    global _language
    _language = language


def current_language() -> Language:
    """Return the active UI language."""
    return _language


def tr(key: str, **values: object) -> str:
    """Translate a UI message and substitute named values."""
    text = _MESSAGES[_language].get(key, key)
    return text.format_map(_FormatValues(values))


class _FormatValues(dict[str, object]):
    """Leave missing placeholders visible while formatting diagnostic messages."""

    def __missing__(self, key: str) -> str:
        return "{" + key + "}"
