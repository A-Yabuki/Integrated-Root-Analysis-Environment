"""GUI coverage for explicit new, exact-resume, and warm-start routes."""

from datetime import datetime
from types import SimpleNamespace

import torch
from PySide6.QtWidgets import QApplication

from annotator.ui.main_window import MainWindow
from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.container.data import MLClass
from rootstats.ml.container.meta import (
    EarlyStopSetting,
    InputOptions,
    InputSetting,
    LossSetting,
    ModelSetting,
    OptimizerSetting,
    ParameterSetting,
    TaskKind,
    TrainingMeta,
    TrainingResult,
    TrainingStartMode,
    TrainingType,
)


def _logger() -> SimpleNamespace:
    """Return a silent logger accepted by ``MainWindow``."""
    return SimpleNamespace(
        info=lambda *_args: None,
        warning=lambda *_args: None,
        error=lambda *_args: None,
    )


def _model_checkpoint(path) -> None:
    """Write a lightweight model checkpoint without exact runtime state."""
    classes = [
        MLClass(0, "background", 0, 1, False),
        MLClass(1, "root", 1, 1, False),
    ]
    meta = TrainingMeta(
        type=TrainingType.classification,
        task=TaskKind.semantic_segmentation,
        device="cpu",
        input=InputSetting(
            batch_size=2,
            classes=classes,
            options=InputOptions(0, False, None),
            preprocessing=[],
            dataset_fingerprint="dataset-1",
        ),
        model=ModelSetting("unet", {"base_channels": 16, "depth": 3}),
        parameters=ParameterSetting(
            OptimizerSetting("AdamW", {"lr": 0.001}, None),
            LossSetting("CrossEntropy", [1, 1]),
            EarlyStopSetting(True, 5, 0.0),
        ),
        result=TrainingResult(
            str(path),
            0,
            4,
            0.3,
            0.4,
            selection_metric="mean_iou",
            selection_score=0.6,
        ),
        last_update_time=datetime.now(),
    )
    CheckPoint(meta, {"weight": torch.tensor([1.0])}).save_to(path)


def test_training_mode_cards_control_visible_and_editable_sections(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path, _logger())

    assert window._training_start_mode is TrainingStartMode.new
    assert window._training_checkpoint_box.isHidden()
    assert window._training_model_combo.isEnabled()
    assert window._training_preprocessing_button.isEnabled()

    window._set_training_mode(TrainingStartMode.exact_resume)
    assert not window._training_checkpoint_box.isHidden()
    assert not window._training_model_combo.isEnabled()
    assert not window._training_preprocessing_button.isEnabled()
    assert not window._training_epoch_projection.isHidden()

    window._set_training_mode(TrainingStartMode.warm_start)
    assert not window._training_model_combo.isEnabled()
    assert window._training_preprocessing_button.isEnabled()
    assert "warm-start" in window._training_output_edit.text()
    window.close()
    app.processEvents()


def test_model_checkpoint_is_redirected_from_exact_resume_to_warm_start(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    checkpoint_path = tmp_path / "checkpoint_4.zip"
    _model_checkpoint(checkpoint_path)
    window = MainWindow(tmp_path, _logger())
    window._project = SimpleNamespace(
        classes=[
            MLClass(0, "background", 0, 1, False),
            MLClass(1, "root", 1, 1, False),
        ]
    )

    window._set_training_mode(TrainingStartMode.exact_resume)
    window._training_checkpoint_edit.setText(str(checkpoint_path))
    window._load_training_checkpoint(checkpoint_path)

    assert window._training_checkpoint_reason() == "runtime_state_missing"
    assert not window._training_switch_warm_button.isHidden()
    window._training_switch_warm_button.click()
    assert window._training_start_mode is TrainingStartMode.warm_start
    assert window._training_checkpoint_reason() is None
    assert window._training_start_button.isEnabled()
    window.close()
    app.processEvents()
