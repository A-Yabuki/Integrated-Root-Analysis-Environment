import os
from datetime import datetime
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader, TensorDataset

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.container.data import MLClass
from rootstats.ml.container.meta import (
    CheckpointSavePolicy,
    CheckpointSetting,
    EarlyStopSetting,
    InputSetting,
    LossSetting,
    ModelSetting,
    OptimizerSetting,
    ParameterSetting,
    TaskKind,
    TrainingMeta,
    TrainingMonitorMetric,
    TrainingType,
)
from rootstats.ml.run.checkpoint_admin import TrainingCheckpointAdmin
from rootstats.ml.run.segmentation_analysis import evaluate_indexed_segmentation_pairs
from rootstats.ml.run.trainer import (
    ImageClassificationTrainer,
    IntermediateTrainingResult,
    IntermediateValidationResult,
    Trainer,
)
from rootstats.ml.run.training_hooks import StandardTrainingTrainerHooks, resolve_training_monitor
from rootstats.ui.components.notif import QtUpdateNotifier
from rootstats.ui.widgets.graph_viewer import GraphViewer, OnlineLineChart
from rootstats.utils.transfer import DataPublisher, DataSubscriber, Packet, PacketData, PacketHeader


class _PacketCollector(DataSubscriber):
    def __init__(self) -> None:
        self.packets: list[Packet] = []

    def update(self, packet: Packet) -> None:
        self.packets.append(packet)


class _CheckpointAdmin:
    def __init__(self, output_dir: Path) -> None:
        self.output_dir = output_dir
        self.start_point = None
        self.calls: list[dict[str, object]] = []

    def absolute_epoch_range(self, run_epoch_index: int) -> tuple[int, int]:
        return 0, run_epoch_index

    def save_checkpoint(self, **kwargs) -> Path:
        self.calls.append(kwargs)
        return self.output_dir / f"checkpoint_{kwargs['run_epoch_index']}.zip"


def _meta(policy: CheckpointSavePolicy) -> TrainingMeta:
    return TrainingMeta(
        type=TrainingType.classification,
        task=TaskKind.semantic_segmentation,
        device="cpu",
        input=None,
        model=ModelSetting("test", {}),
        parameters=ParameterSetting(
            OptimizerSetting("SGD", {"lr": 0.1}, None),
            LossSetting("CrossEntropy", [1, 1]),
            EarlyStopSetting(True, 2, 0.0),
            CheckpointSetting(policy, TrainingMonitorMetric.mean_iou),
        ),
        result=None,
        last_update_time=datetime.now(),
    )


def _validation_result() -> IntermediateValidationResult:
    teacher = np.array([[0, 0], [1, 255]], dtype=np.int64)
    prediction = np.array([[0, 1], [1, 0]], dtype=np.int64)
    return IntermediateValidationResult(np.float64(0.4), [(teacher, prediction)])


def test_indexed_training_metrics_match_multiclass_definitions() -> None:
    result = evaluate_indexed_segmentation_pairs(_validation_result().result, [10, 20])

    assert result.evaluated_pixels == 3
    assert result.accuracy == pytest.approx(2 / 3)
    assert result.mean_iou == pytest.approx(0.5)
    assert result.mean_f1_score == pytest.approx(2 / 3)
    assert [item.class_value for item in result.classes] == [10, 20]
    assert [item.iou for item in result.classes] == pytest.approx([0.5, 0.5])


def test_class_monitor_rejects_a_class_without_validation_support() -> None:
    result = evaluate_indexed_segmentation_pairs(
        [(np.zeros((2, 2), dtype=np.int64), np.zeros((2, 2), dtype=np.int64))],
        [10, 20],
    )
    setting = CheckpointSetting(
        CheckpointSavePolicy.best,
        TrainingMonitorMetric.class_iou,
        20,
    )

    with pytest.raises(ValueError, match="not present"):
        resolve_training_monitor(setting, 0.2, result)


def test_adviser_supports_minimum_and_maximum_monitors() -> None:
    minimize = Trainer.Adviser(patience=2, delta=0.05, mode="min")
    minimize(1.0)
    minimize(0.98)
    assert minimize.best_score_updated is False
    minimize(0.90)
    assert minimize.best_score_updated is True

    maximize = Trainer.Adviser(patience=2, delta=0.05, mode="max")
    maximize(0.5)
    maximize(0.53)
    assert maximize.best_score_updated is False
    maximize(0.60)
    assert maximize.best_score_updated is True


@pytest.mark.parametrize(
    ("policy", "best_calls", "epoch_calls"),
    [
        (CheckpointSavePolicy.best, 1, 1),
        (CheckpointSavePolicy.every_epoch, 0, 1),
    ],
)
def test_checkpoint_policy_and_progress_packet(
    tmp_path: Path,
    policy: CheckpointSavePolicy,
    best_calls: int,
    epoch_calls: int,
) -> None:
    admin = _CheckpointAdmin(tmp_path)
    collector = _PacketCollector()
    publisher = DataPublisher()
    publisher.subscribe(collector)
    classes = [MLClass(0, "background", 10, 1, False), MLClass(1, "root", 20, 1, False)]
    hooks = StandardTrainingTrainerHooks(admin, publisher, classes, training_meta=_meta(policy))
    validation = _validation_result()
    validation.monitor_value = hooks.evaluate_validation(validation)
    validation.new_best = True
    training = IntermediateTrainingResult(np.float64(0.5))

    hooks._on_best_score(1, torch.nn.Identity(), training, validation)
    assert len(admin.calls) == best_calls
    hooks._on_epoch_end(1, torch.nn.Identity(), training, validation)
    assert len(admin.calls) == epoch_calls
    assert hooks.recommended_checkpoint == tmp_path / "checkpoint_1.zip"
    row = collector.packets[-1].data.data
    assert row["V_MeanIoU"] == pytest.approx(0.5)
    assert row["V_MacroF1"] == pytest.approx(2 / 3)
    assert row["V_Class_20_IoU"] == pytest.approx(0.5)
    assert row["CheckpointSaved"] is True
    assert row["NewBest"] is True


def test_epoch_hook_always_writes_latest_resume_state(tmp_path: Path) -> None:
    classes = [MLClass(0, "background", 10, 1, False), MLClass(1, "root", 20, 1, False)]
    meta = _meta(CheckpointSavePolicy.best)
    meta.input = InputSetting(classes=classes, dataset_fingerprint="dataset-1")
    publisher = DataPublisher()
    loader = DataLoader(
        TensorDataset(torch.ones((4, 2))),
        batch_size=2,
        shuffle=True,
        generator=torch.Generator().manual_seed(42),
    )
    admin = TrainingCheckpointAdmin(tmp_path)
    hooks = StandardTrainingTrainerHooks(
        admin,
        publisher,
        classes,
        training_meta=meta,
        dataloaders=[loader],
    )
    model = torch.nn.Linear(2, 2)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001)
    trainer = ImageClassificationTrainer()
    trainer.setup(model, torch.nn.CrossEntropyLoss(), optimizer, None, device="cpu")
    trainer._adviser = Trainer.Adviser(patience=2, mode="max")
    trainer._adviser(0.5)
    trainer.current_stop_reason = "epoch_complete"
    hooks.attach(trainer)
    validation = _validation_result()
    validation.monitor_value = hooks.evaluate_validation(validation)
    validation.new_best = True
    training = IntermediateTrainingResult(np.float64(0.5))
    hooks._on_best_score(1, model, training, validation)

    hooks._on_epoch_end(
        1,
        model,
        training,
        validation,
    )

    resume_path = tmp_path / "resume_latest.zip"
    inspection = CheckPoint.inspect(resume_path)
    assert resume_path.exists()
    assert inspection.exact_resume_available is True
    assert validation.resume_checkpoint_path == str(resume_path.absolute())
    assert hooks.recommended_checkpoint == tmp_path.absolute() / "checkpoint_1.zip"
    assert inspection.meta.resume is not None
    assert inspection.meta.resume.recommended_checkpoint == str(hooks.recommended_checkpoint)

    loaded = CheckPoint.load_from(resume_path, device="cpu", load_training_state=True)
    resumed_admin = TrainingCheckpointAdmin(tmp_path / "continued")
    resumed_admin.load_for_resume(loaded, require_runtime_state=True)
    resumed_hooks = StandardTrainingTrainerHooks(
        resumed_admin,
        DataPublisher(),
        classes,
        training_meta=loaded.meta,
    )
    assert resumed_hooks.recommended_checkpoint == hooks.recommended_checkpoint
    assert resumed_hooks.initial_best_score == pytest.approx(0.5)


def test_metric_graph_replays_buffered_rows_when_class_changes() -> None:
    app = QApplication.instance() or QApplication([])
    notifier = QtUpdateNotifier()
    chart = OnlineLineChart("epoch", "percent", "metrics", y_range=(0.0, 100.0), value_scale=100.0)
    viewer = GraphViewer(notifier, chart, columns=("Epoch", "V_MeanIoU"))
    notifier.update(
        Packet(
            PacketHeader("TrainingProgress", 1, partial=True),
            PacketData({"Epoch": 1, "V_MeanIoU": 0.5, "V_Class_20_IoU": 0.25}),
        )
    )
    notifier.update(
        Packet(
            PacketHeader("TrainingProgress", 2, partial=True),
            PacketData({"Epoch": 2, "V_MeanIoU": 0.6, "V_Class_20_IoU": 0.4}),
        )
    )

    viewer.set_columns(("Epoch", "V_Class_20_IoU"))

    assert list(chart.data.columns) == ["Epoch", "V_Class_20_IoU"]
    assert chart.data["V_Class_20_IoU"].tolist() == pytest.approx([25.0, 40.0])
    viewer.close()
    app.processEvents()
