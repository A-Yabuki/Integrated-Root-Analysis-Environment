from dataclasses import dataclass
from datetime import datetime
from typing import Any, Union
from enum import StrEnum, auto
from .data import MLClass
from ...utils.deco import validate_dataclass


class TrainingType(StrEnum):
    classification = auto()
    regression = auto()


class TrainingGenre(StrEnum):
    semantic_segmentation = auto()


@validate_dataclass
@dataclass
class TrainingMeta:
    type: TrainingType
    genre: TrainingGenre
    input: InputSetting
    model: ModelSetting
    training: TrainingSetting
    result: TrainingResult
    last_update_time: datetime


### INPUT_DATA_SETTINGS
@validate_dataclass
@dataclass
class InputSetting:
    input_data: ImageInput
    supervisor_data: Union[ScalarInput, ImageInput] | None
    classes: list[MLClass]
    stats: ImageStatistics


@validate_dataclass
@dataclass
class ScalarInput:
    num_data: int


@validate_dataclass
@dataclass
class ImageInput:
    num_data: int
    size: tuple[int, int]
    num_channel: int
    color_space: str
    resolution: int | None


@validate_dataclass
@dataclass
class ImageStatistics:
    mean: float | tuple[float, ...] | list[float]
    std: float | tuple[float, ...] | list[float]


### MODEL_SETTINGS
@validate_dataclass
@dataclass
class ModelSetting:
    model: str
    architecture: dict[str, Any]#DeepLabV3Architecture


@validate_dataclass
@dataclass
class DeepLabV3Architecture:
    mid_layer_num: int
    mid_layer_scale: int


### TRAINING_SETTINGS
@validate_dataclass
@dataclass
class TrainingSetting:
    optimizer: OptimizerSetting
    lossfun: LossSetting
    early_stop: EarlyStopSetting


@validate_dataclass
@dataclass
class OptimizerSetting:
    method: str
    learning_rate: float
    momentum: float | None
    weight_decay: float | None
    scheduler: SchedulerSetting | None


@validate_dataclass
@dataclass
class SchedulerSetting:
    step_size: int
    gamma: float
    last_epoch: int


@validate_dataclass
@dataclass
class LossSetting:
    method: str
    weight: list[int]


@validate_dataclass
@dataclass
class EarlyStopSetting:
    enable: bool
    patience: int
    delta: float


### TRAINING_RESULT
@validate_dataclass
@dataclass
class TrainingResult:
    save_as: str
    start_epoch: int
    end_epoch: int
    final_loss: float
    final_valloss: float
