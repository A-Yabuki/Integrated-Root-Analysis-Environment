from datetime import datetime

import pytest
import torch
from torch import nn

from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.container.meta import (
    EarlyStopSetting,
    LossSetting,
    ModelSetting,
    OptimizerSetting,
    ParameterSetting,
    TaskKind,
    TrainingMeta,
    TrainingResult,
    TrainingType,
)
from rootstats.ml.run.builder import TrainingConfig, _load_model
from rootstats.ml.run.checkpoint_admin import TrainingCheckpointAdmin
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
