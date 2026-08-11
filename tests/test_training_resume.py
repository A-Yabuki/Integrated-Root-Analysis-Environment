import random
from datetime import datetime

import cv2
import numpy as np
import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.container.data import ImageClassificationClass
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
    TrainingResumeSummary,
    TrainingStartMode,
    TrainingType,
)
from rootstats.ml.run.builder import InputDataManager, TrainingConfig, _load_model
from rootstats.ml.run.checkpoint_admin import TrainingCheckpointAdmin
from rootstats.ml.run.trainer import (
    ImageClassificationTrainer,
    IntermediateTrainingResult,
    IntermediateValidationResult,
    Trainer,
)
from rootstats.ml.run.training_state import (
    TRAINING_RUNTIME_STATE_VERSION,
    TrainingRuntimeState,
    capture_training_runtime_state,
    restore_training_runtime_state,
)
from rootstats.ml.utils.weights import load_weight, save_weight


def _training_meta(*, end_epoch: int = 4, result: bool = True) -> TrainingMeta:
    training_result = (
        TrainingResult(
            save_as="checkpoint.zip",
            start_epoch=0,
            end_epoch=end_epoch,
            final_loss=0.2,
            final_valloss=0.3,
        )
        if result
        else None
    )
    return TrainingMeta(
        type=TrainingType.classification,
        task=TaskKind.semantic_segmentation,
        device="cpu",
        input=None,
        model=ModelSetting("test-model", {}),
        parameters=ParameterSetting(
            optimizer=OptimizerSetting("SGD", {"lr": 0.1}, None),
            lossfun=LossSetting("CrossEntropy", [1]),
            early_stop=EarlyStopSetting(False, 5, 0.0),
        ),
        result=training_result,
        last_update_time=datetime.now(),
    )


def _exact_runtime_state(
    *,
    stop_reason: str = "completed",
    completed_epoch: int = 4,
) -> TrainingRuntimeState:
    numpy_state = np.random.get_state()
    return TrainingRuntimeState(
        schema_version=TRAINING_RUNTIME_STATE_VERSION,
        completed_epoch=completed_epoch,
        stop_reason=stop_reason,
        dataset_fingerprint="dataset-1",
        optimizer_state={"state": {}, "param_groups": []},
        scheduler_state=None,
        scaler_state=None,
        adviser_state={
            "patience": 5,
            "delta": 0.0,
            "mode": "max",
            "best_score_updated": False,
            "best_score": 0.7,
            "counter": 1,
            "early_stopping": False,
            "val_loss_min": float("inf"),
        },
        python_random_state=random.getstate(),
        numpy_random_state={
            "bit_generator": numpy_state[0],
            "state": torch.from_numpy(numpy_state[1].copy()),
            "position": numpy_state[2],
            "has_gauss": numpy_state[3],
            "cached_gaussian": numpy_state[4],
        },
        torch_random_state=torch.random.get_rng_state(),
        cuda_random_states=[],
        dataloader_random_states=[],
    )


def _exact_checkpoint(stop_reason: str = "completed") -> CheckPoint:
    meta = _training_meta()
    meta.input = InputSetting(
        batch_size=2,
        classes=[],
        options=InputOptions(0, False, None),
        preprocessing=[],
        dataset_fingerprint="dataset-1",
    )
    meta.resume = TrainingResumeSummary(
        TRAINING_RUNTIME_STATE_VERSION,
        4,
        stop_reason,
    )
    return CheckPoint(
        meta,
        {"weight": torch.tensor([1.0])},
        _exact_runtime_state(stop_reason=stop_reason),
    )


def test_training_config_load_registers_resume_checkpoint(tmp_path) -> None:
    checkpoint = CheckPoint(_training_meta(), {"weight": torch.tensor([1.0])})

    config = TrainingConfig.load(tmp_path, checkpoint, device="cpu", gpu_ids=[0, 2])

    assert config.meta.type is TrainingType.classification
    assert config.meta.task is TaskKind.semantic_segmentation
    assert config.checkpoint_admin.start_point is checkpoint
    assert config.checkpoint_admin.absolute_epoch_range(2) == (4, 6)
    assert config.gpu_ids == (0, 2)


def test_training_config_load_restores_cuda_device_id_when_gpu_ids_are_omitted(tmp_path) -> None:
    checkpoint = CheckPoint(_training_meta(), {"weight": torch.tensor([1.0])})

    config = TrainingConfig.load(tmp_path, checkpoint, device="cuda:2")

    assert config.meta.device == "cuda:2"
    assert config.gpu_ids == (2,)


def test_resume_rejects_checkpoint_without_completed_epoch(tmp_path) -> None:
    checkpoint = CheckPoint(_training_meta(result=False), {})

    with pytest.raises(ValueError, match="training result"):
        TrainingConfig.load(tmp_path, checkpoint)


def test_resume_load_preserves_parameter_objects_used_by_optimizer(tmp_path) -> None:
    source = nn.Linear(2, 1)
    with torch.no_grad():
        source.weight.fill_(2.5)
        source.bias.fill_(-0.5)

    target = nn.Linear(2, 1)
    optimizer = torch.optim.SGD(target.parameters(), lr=0.1)
    parameters_before = tuple(target.parameters())
    checkpoint = CheckPoint(_training_meta(), source.state_dict())
    admin = TrainingCheckpointAdmin(tmp_path)
    admin.load_for_resume(checkpoint)

    _load_model(admin, target)

    assert all(after is before for after, before in zip(target.parameters(), parameters_before, strict=True))
    assert all(
        optimizer_parameter is model_parameter
        for optimizer_parameter, model_parameter in zip(
            optimizer.param_groups[0]["params"],
            parameters_before,
            strict=True,
        )
    )
    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.bias, source.bias)


def test_resume_rejects_partial_state_dict(tmp_path) -> None:
    target = nn.Linear(2, 1)
    checkpoint = CheckPoint(_training_meta(), {"weight": torch.ones_like(target.weight)})
    admin = TrainingCheckpointAdmin(tmp_path)
    admin.load_for_resume(checkpoint)

    with pytest.raises(RuntimeError, match="Missing key"):
        _load_model(admin, target)


def test_weight_file_load_is_strict_and_uses_supported_torch_option(tmp_path) -> None:
    source = nn.Linear(2, 1)
    target = nn.Linear(2, 1)
    path = tmp_path / "weights.pt"
    save_weight(source, str(path))

    load_weight(target, str(path), "cpu")

    assert torch.equal(target.weight, source.weight)
    assert torch.equal(target.bias, source.bias)


def test_checkpoint_inspection_and_runtime_state_round_trip(tmp_path) -> None:
    path = tmp_path / "resume_latest.zip"
    _exact_checkpoint().save_to(path)

    inspection = CheckPoint.inspect(path)
    loaded = CheckPoint.load_from(path, device="cpu", load_training_state=True)

    assert inspection.contains_training_state is True
    assert inspection.exact_resume_available is True
    assert inspection.exact_resume_reason == "available"
    assert loaded.training_state is not None
    assert loaded.training_state.completed_epoch == 4
    assert loaded.training_state.dataset_fingerprint == "dataset-1"


def test_checkpoint_without_runtime_state_routes_to_warm_start(tmp_path) -> None:
    path = tmp_path / "checkpoint_4.zip"
    CheckPoint(_training_meta(), {"weight": torch.tensor([1.0])}).save_to(path)

    inspection = CheckPoint.inspect(path)

    assert inspection.exact_resume_available is False
    assert inspection.exact_resume_reason == "runtime_state_missing"


def test_early_stopped_checkpoint_cannot_resume_exactly(tmp_path) -> None:
    path = tmp_path / "resume_latest.zip"
    _exact_checkpoint("early_stopping").save_to(path)

    inspection = CheckPoint.inspect(path)

    assert inspection.exact_resume_available is False
    assert inspection.exact_resume_reason == "early_stopping"


def test_exact_resume_and_warm_start_have_distinct_epoch_state(tmp_path) -> None:
    path = tmp_path / "resume_latest.zip"
    _exact_checkpoint().save_to(path)

    exact = TrainingConfig.resume_exact(tmp_path / "exact", path, batch_size=8)
    warm = TrainingConfig.create_from_checkpoint(tmp_path / "warm", path, batch_size=6)

    assert exact.meta.lineage.start_mode is TrainingStartMode.exact_resume
    assert exact.meta.result is not None
    assert exact.meta.input is not None and exact.meta.input.batch_size == 8
    assert exact.checkpoint_admin.absolute_epoch_range(2) == (4, 6)
    assert exact.checkpoint_admin.runtime_state is not None
    assert warm.meta.lineage.start_mode is TrainingStartMode.warm_start
    assert warm.meta.result is None
    assert warm.meta.input is not None and warm.meta.input.batch_size == 6
    assert warm.checkpoint_admin.absolute_epoch_range(2) == (0, 2)
    assert warm.checkpoint_admin.start_point is None
    assert warm.checkpoint_admin.weight_source is not None


def test_runtime_state_restores_optimizer_scheduler_and_random_generators() -> None:
    source = nn.Linear(2, 2)
    source_optimizer = torch.optim.AdamW(source.parameters(), lr=0.01)
    source_scheduler = torch.optim.lr_scheduler.StepLR(source_optimizer, step_size=1, gamma=0.5)
    source_trainer = ImageClassificationTrainer()
    source_trainer.setup(
        source,
        nn.CrossEntropyLoss(),
        source_optimizer,
        source_scheduler,
        device="cpu",
    )
    source_optimizer.zero_grad()
    source(torch.ones((2, 2))).sum().backward()
    source_optimizer.step()
    source_scheduler.step()
    source_trainer._adviser = Trainer.Adviser(patience=5, mode="max")
    source_trainer._adviser(0.7)
    loader = DataLoader(
        TensorDataset(torch.arange(8).reshape(4, 2)),
        batch_size=2,
        shuffle=True,
        generator=torch.Generator().manual_seed(123),
    )
    next(iter(loader))
    state = capture_training_runtime_state(
        source_trainer,
        [loader],
        completed_epoch=1,
        stop_reason="completed",
        dataset_fingerprint="dataset-1",
    )
    expected_python = random.random()
    expected_numpy = float(np.random.random())
    expected_torch = torch.rand(1)

    target = nn.Linear(2, 2)
    target_optimizer = torch.optim.AdamW(target.parameters(), lr=0.01)
    target_scheduler = torch.optim.lr_scheduler.StepLR(target_optimizer, step_size=1, gamma=0.5)
    target_trainer = ImageClassificationTrainer()
    target_trainer.setup(
        target,
        nn.CrossEntropyLoss(),
        target_optimizer,
        target_scheduler,
        device="cpu",
    )
    target_loader = DataLoader(
        TensorDataset(torch.arange(8).reshape(4, 2)),
        batch_size=2,
        shuffle=True,
        generator=torch.Generator().manual_seed(999),
    )

    warnings = restore_training_runtime_state(state, target_trainer, [target_loader])

    assert warnings == []
    assert target_scheduler.state_dict() == source_scheduler.state_dict()
    source_states = list(source_optimizer.state_dict()["state"].values())
    target_states = list(target_optimizer.state_dict()["state"].values())
    assert len(target_states) == len(source_states)
    assert torch.equal(target_states[0]["exp_avg"], source_states[0]["exp_avg"])
    assert torch.equal(target_loader.generator.get_state(), state.dataloader_random_states[0])
    assert random.random() == expected_python
    assert float(np.random.random()) == expected_numpy
    assert torch.equal(torch.rand(1), expected_torch)


def test_resume_latest_is_atomically_overwritten_at_each_epoch(tmp_path) -> None:
    admin = TrainingCheckpointAdmin(tmp_path)
    meta = _exact_checkpoint().meta
    model = nn.Linear(2, 1)
    training = IntermediateTrainingResult(np.float64(0.5))
    validation = IntermediateValidationResult(np.float64(0.4), [])
    validation.monitor_name = "mean_iou"
    validation.monitor_value = 0.6

    first = admin.save_resume_checkpoint(
        model=model,
        run_epoch_index=4,
        t_result=training,
        v_result=validation,
        training_meta=meta,
        runtime_state=_exact_runtime_state(completed_epoch=4),
    )
    second = admin.save_resume_checkpoint(
        model=model,
        run_epoch_index=5,
        t_result=training,
        v_result=validation,
        training_meta=meta,
        runtime_state=_exact_runtime_state(completed_epoch=5),
    )

    inspection = CheckPoint.inspect(second)
    assert first == second == tmp_path.absolute() / "resume_latest.zip"
    assert inspection.meta.result is not None
    assert inspection.meta.result.end_epoch == 5
    assert inspection.meta.resume is not None
    assert inspection.meta.resume.completed_epoch == 5


def test_dataset_fingerprint_detects_decoded_label_changes(tmp_path) -> None:
    image_paths = []
    label_paths = []
    for index in range(2):
        image_path = tmp_path / f"image_{index}.png"
        label_path = tmp_path / f"label_{index}.png"
        image = np.full((8, 8, 3), index * 30, dtype=np.uint8)
        label = np.zeros((8, 8, 3), dtype=np.uint8)
        label[:, 4:] = (0, 0, 255)
        assert cv2.imwrite(str(image_path), image)
        assert cv2.imwrite(str(label_path), label)
        image_paths.append(image_path)
        label_paths.append(label_path)
    classes = [
        ImageClassificationClass(0, "background", 0, 1, False, "#000000"),
        ImageClassificationClass(1, "root", 1, 1, False, "#FF0000"),
    ]

    first_manager = InputDataManager()
    first_manager.add_data(image_paths, label_paths)
    first_manager.add_classes(classes)
    first = first_manager.create_bundle(for_train=False, num_workers=0)

    changed = cv2.imread(str(label_paths[1]), cv2.IMREAD_COLOR)
    changed[0, 0] = (0, 0, 255)
    assert cv2.imwrite(str(label_paths[1]), changed)
    second_manager = InputDataManager()
    second_manager.add_data(image_paths, label_paths)
    second_manager.add_classes(classes)
    second = second_manager.create_bundle(for_train=False, num_workers=0)

    assert first.setting.dataset_fingerprint is not None
    assert second.setting.dataset_fingerprint is not None
    assert first.setting.dataset_fingerprint != second.setting.dataset_fingerprint
