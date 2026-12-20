"""GUI coverage for explicit new, exact-resume, and warm-start routes."""

from datetime import datetime
from types import SimpleNamespace

import pytest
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


@pytest.mark.parametrize("accepted", [False, True])
def test_training_resource_warning_requires_acceptance_before_setup(tmp_path, monkeypatch, accepted) -> None:
    from PySide6.QtWidgets import QMessageBox

    from annotator.ui.training_resources import TrainingResourceEstimateDialog
    from rootstats.ml.run.resources import MemoryEstimate, TrainingResourceEstimate

    app = QApplication.instance() or QApplication([])
    window = MainWindow(tmp_path, _logger())
    window._project = SimpleNamespace(entries=[SimpleNamespace(is_labeled=True)] * 2)
    output = tmp_path / "cancelled-run"
    window._training_output_edit.setText(str(output))
    window._training_settings["device"] = "cpu"
    result = TrainingResourceEstimate(
        "unet", 2, (512, 512), 8, 100, 400, 800, 1024, 2048,
        MemoryEstimate("RAM", 10 * 1024**3, 1024**3, 16 * 1024**3), (),
    )
    calls = []
    setup_calls = []
    monkeypatch.setattr(window, "_estimate_training_resources", lambda: result)

    def warning(dialog):
        calls.append(dialog)
        return dialog.DialogCode.Accepted if accepted else dialog.DialogCode.Rejected

    def begin_setup():
        setup_calls.append(True)
        raise RuntimeError("Stopped at setup boundary")

    errors = []
    monkeypatch.setattr("rootstats.ml.run.builder.InputDataManager", begin_setup)

    monkeypatch.setattr(TrainingResourceEstimateDialog, "exec", warning)
    monkeypatch.setattr(QMessageBox, "critical", lambda *_args: errors.append(_args[-1]))
    window._start_training()
    assert len(calls) == 1
    assert calls[0].back_button.isDefault()
    assert calls[0].cards[0].balance.text() == "9.00 GiB"
    assert setup_calls == ([True] if accepted else [])
    assert errors == (["Stopped at setup boundary"] if accepted else [])
    assert not output.exists()
    assert window._training_runner is None
    window.close()
    app.processEvents()


def test_warm_start_estimate_uses_checkpoint_settings_and_active_classes(tmp_path, monkeypatch) -> None:
    from rootstats.ml.run import resources

    app = QApplication.instance() or QApplication([])
    checkpoint_path = tmp_path / "checkpoint_4.zip"
    _model_checkpoint(checkpoint_path)
    window = MainWindow(tmp_path, _logger())
    window._project = SimpleNamespace(
        entries=[SimpleNamespace(is_labeled=True, image_path=tmp_path / "i.png", label_path=tmp_path / "l.png")] * 2,
        classes=[MLClass(0, "background", 0, 1, False), MLClass(1, "root", 1, 1, False), MLClass(2, "ignored", 2, 1, True)],
    )
    window._set_training_mode(TrainingStartMode.warm_start)
    window._training_checkpoint_edit.setText(str(checkpoint_path))
    window._load_training_checkpoint(checkpoint_path)
    window._training_settings["batch_size"] = 3
    captured = {}

    def capture(_pairs, **settings):
        captured.update(settings)
        return "estimate"

    monkeypatch.setattr(resources, "estimate_training_resources", capture)
    assert window._estimate_training_resources() == "estimate"
    assert captured["model_name"] == "unet"
    assert captured["architecture"]["base_channels"] == 16
    assert captured["batch_size"] == 3
    assert captured["num_classes"] == 2
    assert captured["checkpoint_source"] is True
    window.close()
    app.processEvents()
