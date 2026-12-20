from __future__ import annotations

import io
import json
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from irae_cli.commands import run_train
from irae_cli.protocol import EventWriter
from rootstats.ml.container.meta import TrainingResult
from rootstats.ml.run.runner import TrainingRunner, TrainingRunnerConfig
from rootstats.utils.transfer import Packet, PacketData, PacketHeader


def _write_png(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image)
    assert success
    encoded.tofile(str(path))


def _project_file(tmp_path: Path) -> Path:
    image_dir = tmp_path / "images"
    label_dir = tmp_path / "labels"
    for index in range(2):
        image = np.full((8, 8, 3), 64 + index, dtype=np.uint8)
        label = np.zeros((8, 8, 3), dtype=np.uint8)
        label[:, 4:] = (255, 255, 255)
        _write_png(image_dir / f"sample-{index}.png", image)
        _write_png(label_dir / f"sample-{index}.png", label)
    path = tmp_path / "project.json"
    path.write_text(
        json.dumps(
            {
                "name": "training-test",
                "image_dir": str(image_dir),
                "label_dir": str(label_dir),
                "classes": [
                    {"id": 0, "name": "background", "value": 0, "weight": 1, "ignore": False, "color": "#000000"},
                    {"id": 1, "name": "root", "value": 1, "weight": 2, "ignore": False, "color": "#ffffff"},
                ],
            }
        ),
        encoding="utf-8",
    )
    return path


def test_train_command_uses_recommended_defaults_and_emits_progress(monkeypatch, tmp_path: Path) -> None:
    project_path = _project_file(tmp_path)
    output_dir = tmp_path / "training"
    captured = {}

    def fake_create_runner(_data_manager, config):
        captured["config"] = config

        class FakeRunner:
            def run_blocking(self, epochs: int) -> None:
                config.publisher.publish(
                    Packet(
                        PacketHeader("TrainingProgress", 1, partial=True),
                        PacketData({"Epoch": 1, "T_Loss": 0.2, "V_Loss": 0.3}),
                    )
                )
                checkpoint = output_dir / "checkpoint_1.zip"
                checkpoint.write_bytes(b"checkpoint")
                config.meta.result = TrainingResult(str(checkpoint), 0, 1, 0.2, 0.3)
                config.meta.last_update_time = datetime.now()
                captured["epochs"] = epochs

        return SimpleNamespace(runner=FakeRunner())

    monkeypatch.setattr("rootstats.ml.run.builder.available_gpu_devices", lambda: [])
    monkeypatch.setattr("rootstats.ml.run.builder.create_runner", fake_create_runner)
    stderr = io.StringIO()

    outcome = run_train(
        {"project": str(project_path), "output_dir": str(output_dir), "epochs": 3},
        EventWriter(stderr),
    )

    config = captured["config"]
    assert captured["epochs"] == 3
    assert config.meta.model.model == "deeplabv3+"
    assert config.meta.model.architecture["context_module"] == "aspp"
    assert config.meta.input.batch_size == 4
    assert config.meta.device == "cpu"
    assert outcome.result["completed_epochs"] == 1
    assert outcome.result["best_checkpoint"] == output_dir / "checkpoint_1.zip"
    assert (output_dir / "training_progress.csv").read_text(encoding="utf-8").splitlines()[0] == "Epoch,T_Loss,V_Loss"
    events = [json.loads(line) for line in stderr.getvalue().splitlines()]
    assert "training_progress" in [event["event"] for event in events]


def test_training_runner_blocking_propagates_training_errors() -> None:
    class FailingTrainer:
        def train(self, *_args, **_kwargs):
            raise RuntimeError("training exploded")

    runner = TrainingRunner(TrainingRunnerConfig(FailingTrainer(), None, None))

    with pytest.raises(RuntimeError, match="training exploded"):
        runner.run_blocking(1)


def test_recommended_training_settings_include_shared_gui_cli_defaults(monkeypatch) -> None:
    from rootstats.ml.run import builder

    monkeypatch.setattr(builder, "available_gpu_devices", lambda: [])

    settings = builder.recommended_semantic_segmentation_training_settings("deeplabv3+")

    assert settings["device"] == "cpu"
    assert settings["batch_size"] == 4
    assert settings["optimizer_method"] == "AdamW"
    assert settings["scheduler_method"] == "CosineAnnealingLR"
    assert settings["preprocessing"][0]["name"] == "clahe"


def test_estimate_only_does_not_create_training_output_or_load_pixels(tmp_path, monkeypatch) -> None:
    from rootstats.ml.run import builder

    project_path = _project_file(tmp_path)
    output_dir = tmp_path / "estimate-output"
    progress = tmp_path / "existing.csv"
    progress.write_text("keep me", encoding="utf-8")
    monkeypatch.setattr(builder, "create_runner", lambda *_args: pytest.fail("Estimate started training"))
    monkeypatch.setattr(builder, "load_image", lambda *_args: pytest.fail("Estimate loaded pixels"))
    events = io.StringIO()
    outcome = run_train(
        {"project": str(project_path), "estimate_only": True, "output_dir": str(output_dir),
         "device": "cpu", "progress_csv": str(progress), "overwrite": True},
        EventWriter(events),
    )
    assert outcome.result["estimate_only"] is True
    assert outcome.result["resource_estimate"]["parameter_count"] > 0
    assert not output_dir.exists()
    assert progress.read_text(encoding="utf-8") == "keep me"
    assert "training_started" not in events.getvalue()


def test_resource_shortage_stops_before_runner_and_output_changes(tmp_path, monkeypatch) -> None:
    from irae_cli.protocol import CliError
    from rootstats.ml.run import builder, resources

    project_path = _project_file(tmp_path)
    output_dir = tmp_path / "blocked-output"
    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=1, total=1024**3))
    monkeypatch.setattr(builder, "create_runner", lambda *_args: pytest.fail("Unsafe training started"))
    parameters = {"project": str(project_path), "output_dir": str(output_dir), "epochs": 1, "device": "cpu"}
    with pytest.raises(CliError) as error:
        run_train(parameters, EventWriter(io.StringIO()))
    assert error.value.code == "training_resource_limit"
    assert not output_dir.exists()

    # An explicit override reaches setup. The test aborts there without training.
    def reached_setup(*_args):
        raise RuntimeError("override reached setup")

    monkeypatch.setattr(builder, "create_runner", reached_setup)
    with pytest.raises(CliError, match="override reached setup"):
        run_train({**parameters, "allow_resource_risk": True}, EventWriter(io.StringIO()))


def test_estimate_flags_work_without_epochs_or_output_directory(tmp_path) -> None:
    from irae_cli.cli import run

    project = _project_file(tmp_path)
    output = io.StringIO()
    code = run(["train", "--project", str(project), "--device", "cpu", "--estimate-only"], stdout=output, stderr=io.StringIO())
    assert code == 0
    assert json.loads(output.getvalue())["result"]["estimate_only"] is True


def test_small_cpu_training_and_metadata_only_resume_estimate(tmp_path, monkeypatch) -> None:
    from rootstats.ml.container.checkpoint import CheckPoint
    from rootstats.ml.run import resources

    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=64 * 1024**3, total=128 * 1024**3))
    project = _project_file(tmp_path)
    output = tmp_path / "small-run"
    outcome = run_train(
        {"project": str(project), "device": "cpu", "output_dir": str(output), "epochs": 1,
         "model_name": "unet", "architecture": {"base_channels": 4, "depth": 2}, "batch_size": 1},
        EventWriter(io.StringIO()),
    )
    assert outcome.result["completed_epochs"] == 1
    assert outcome.result["best_checkpoint"].is_file()
    assert outcome.result["resource_estimate"]["model_name"] == "unet"

    continued = run_train(
        {"project": str(project), "device": "cpu", "output_dir": str(tmp_path / "continued-run"), "epochs": 1,
         "resume_checkpoint": str(outcome.result["best_checkpoint"]), "batch_size": 1,
         "optimizer": {"method": "SGD", "options": {"lr": 0.001, "momentum": 0}},
         "checkpoint": {"save_policy": "every_epoch"}},
        EventWriter(io.StringIO()),
    )
    assert continued.result["training"].result.end_epoch == 2
    assert continued.result["training"].parameters.optimizer.method == "SGD"
    assert continued.result["resource_estimate"]["optimizer_bytes"] == 0

    def forbid_weights(*_args, **_kwargs):
        pytest.fail("Resume estimation loaded checkpoint tensors")

    monkeypatch.setattr(CheckPoint, "load_from", forbid_weights)
    resumed = run_train(
        {"project": str(project), "resume_checkpoint": str(outcome.result["best_checkpoint"]),
         "estimate_only": True, "batch_size": 3, "device": "cpu"},
        EventWriter(io.StringIO()),
    )
    report = resumed.result["resource_estimate"]
    assert report["model_name"] == "unet"
    assert report["batch_size"] == 3
    assert report["parameter_count"] == outcome.result["resource_estimate"]["parameter_count"]
