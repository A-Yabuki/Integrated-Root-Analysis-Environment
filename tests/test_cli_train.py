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
