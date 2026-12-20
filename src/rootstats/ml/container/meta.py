"""
Typed metadata schema for ML training sessions and checkpoints.

``TrainingMeta`` is the root document stored in checkpoint zips. Nested dataclasses
describe input data, model architecture, optimizer/loss settings, and run results.
All dataclasses are validated at runtime via :func:`~rootstats.utils.deco.validate_dataclass`.
"""

from dataclasses import dataclass, field
from datetime import datetime
from enum import StrEnum, auto
from typing import Any

from rootstats.ml.container.data import MLClass
from rootstats.utils.deco import validate_dataclass


class TrainingType(StrEnum):
    """High-level learning objective for a training session."""

    classification = auto()
    regression = auto()


class TaskKind(StrEnum):
    """Task-specific kind within a :class:`TrainingType`."""

    semantic_segmentation = auto()


class CheckpointSavePolicy(StrEnum):
    """Policy controlling when training checkpoints are persisted."""

    every_epoch = auto()
    best = auto()


class TrainingMonitorMetric(StrEnum):
    """Validation value used for checkpoint selection and early stopping."""

    validation_loss = auto()
    mean_iou = auto()
    macro_f1 = auto()
    pixel_accuracy = auto()
    class_iou = auto()
    class_f1 = auto()


class TrainingStartMode(StrEnum):
    """How a training run obtains its initial model state."""

    new = auto()
    exact_resume = auto()
    warm_start = auto()


@validate_dataclass
@dataclass
class TrainingLineage:
    """Provenance linking a training run to an optional parent checkpoint.

    Parameters
    ----------
    start_mode:
        Whether the run is new, an exact resume, or a weights-only warm start.
    parent_checkpoint:
        Portable parent checkpoint file name, or ``None`` for a new run.
    parent_sha256:
        SHA-256 digest of the parent archive when it was loaded from a path.
    parent_epoch:
        Last completed epoch represented by the parent checkpoint.
    """

    start_mode: TrainingStartMode = TrainingStartMode.new
    parent_checkpoint: str | None = None
    parent_sha256: str | None = None
    parent_epoch: int | None = None


@validate_dataclass
@dataclass
class TrainingResumeSummary:
    """Small exact-resume summary stored in checkpoint JSON metadata.

    The large optimizer and random-number-generator states remain in
    ``training_state.pt``. This summary lets callers inspect resume capability
    without loading model or optimizer tensors.

    Parameters
    ----------
    schema_version:
        Runtime-state serialization version.
    completed_epoch:
        Absolute epoch represented by the resume archive.
    stop_reason:
        Reason the represented epoch ended.
    recommended_checkpoint:
        Best lightweight model checkpoint selected so far, kept separate from
        the latest exact-continuation archive.
    """

    schema_version: int
    completed_epoch: int
    stop_reason: str
    recommended_checkpoint: str | None = None


@validate_dataclass
@dataclass
class TrainingMeta:
    """
    Root metadata record for a training run or checkpoint.

    Attributes
    ----------
    type, task:
        Task classification labels.
    device:
        Torch device string used for training and checkpoint loading.
    input:
        Data and loader settings. May be partially filled before ``create_runner``
        completes and fully populated afterward.
    model:
        Model name and architecture options.
    parameters:
        Optimizer, loss, and early-stop settings.
    result:
        Summary of the last saved checkpoint, or ``None`` before the first save.
    last_update_time:
        Timestamp of the most recent metadata update.
    """

    type: TrainingType
    task: TaskKind
    device: str
    input: InputSetting | None
    model: ModelSetting
    parameters: ParameterSetting
    result: TrainingResult | None
    last_update_time: datetime
    lineage: TrainingLineage = field(default_factory=TrainingLineage)
    resume: TrainingResumeSummary | None = None


# --- Input data settings -----------------------------------------------------


@validate_dataclass
@dataclass
class InputSetting:
    """
    Description of training/validation input data and loader options.

    ``input_data`` and ``supervisor_data`` describe the feature and label sources.
    ``batch_size``, ``classes``, ``stats``, and ``options`` may be set incrementally
    as a session is prepared by :mod:`rootstats.ml.run.builder`.
    ``preprocessing`` stores deterministic image operations that must also run
    during validation and inference.
    """

    input_data: ImageInput | None = None
    supervisor_data: ScalarInput | ImageInput | None = None
    batch_size: int | None = None
    classes: list[MLClass] | None = None
    stats: ImageStatistics | None = None
    options: InputOptions | None = None
    preprocessing: list[dict[str, Any]] | None = None
    dataset_fingerprint: str | None = None


@validate_dataclass
@dataclass
class OversamplingSetting:
    """Image-level sampling weights derived from selected label classes."""

    enabled: bool = False
    target_class_values: list[int] = field(default_factory=list)
    saturation_ratio: float = 0.05
    maximum_multiplier: float = 3.0
    strategy: str = "ratio"
    baseline_share: float = 0.5
    minimum_target_pixels: int = 1


@validate_dataclass
@dataclass
class InputOptions:
    """Data loading, caching, and deterministic split options."""

    num_loader_workers: int
    use_cache: bool
    cache_dir: str | None
    split_seed: int = 42
    validation_ratio: float = 0.2
    oversampling: OversamplingSetting = field(default_factory=OversamplingSetting)


@validate_dataclass
@dataclass
class ScalarInput:
    """Non-image supervisor input (e.g. tabular labels) identified by sample count."""

    num_data: int


@validate_dataclass
@dataclass
class ImageInput:
    """
    Image-based input or label source metadata.

    Attributes
    ----------
    num_data:
        Number of image files.
    size:
        ``(width, height)`` in pixels.
    num_channel:
        Channel count (e.g. 3 for RGB).
    color_space:
        Color space identifier from image metadata.
    resolution:
        ``(x_dpi, y_dpi)`` when available, otherwise ``None`` components.
    """

    num_data: int
    size: tuple[int, int]
    num_channel: int
    color_space: str
    resolution: tuple[float | None, float | None]


@validate_dataclass
@dataclass
class ImageStatistics:
    """Per-channel mean and standard deviation used for input normalization."""

    mean: float | tuple[float, ...] | list[float]
    std: float | tuple[float, ...] | list[float]


# --- Model settings ----------------------------------------------------------


@validate_dataclass
@dataclass
class ModelSetting:
    """
    Model selection and architecture hyperparameters.

    ``architecture`` holds model-specific keys. DeepLab metadata includes the
    backbone, optional pretrained-weight flag, middle-flow settings,
    normalization, activation, and multi-scale context module. U-Net metadata
    includes the base channel count, encoder depth, normalization, and
    activation. ViT metadata includes transformer and input-shape settings.
    """

    model: str
    architecture: dict[str, Any]


# --- Training hyperparameters ------------------------------------------------


@validate_dataclass
@dataclass
class CheckpointSetting:
    """Checkpoint persistence and model-selection configuration.

    Parameters
    ----------
    save_policy:
        Save every epoch or only when the monitored validation value improves.
    monitor:
        Validation value used to rank checkpoints and drive early stopping.
    class_value:
        Project class value required by class-specific monitor metrics.
    """

    save_policy: CheckpointSavePolicy = CheckpointSavePolicy.best
    monitor: TrainingMonitorMetric = TrainingMonitorMetric.mean_iou
    class_value: int | None = None


@validate_dataclass
@dataclass
class ParameterSetting:
    """Grouped optimizer, loss, early-stop, and checkpoint configuration."""

    optimizer: OptimizerSetting
    lossfun: LossSetting
    early_stop: EarlyStopSetting
    checkpoint: CheckpointSetting = field(default_factory=CheckpointSetting)


@validate_dataclass
@dataclass
class OptimizerSetting:
    """Optimizer method, options dict, and optional LR scheduler."""

    method: str
    options: dict[str, Any]
    scheduler: SchedulerSetting | None


@validate_dataclass
@dataclass
class SchedulerSetting:
    """Learning-rate scheduler method and options dict."""

    method: str
    options: dict[str, Any]


@validate_dataclass
@dataclass
class LossSetting:
    """Loss function identifier and per-class weights."""

    method: str
    weight: list[int]


@validate_dataclass
@dataclass
class EarlyStopSetting:
    """Validation-based early stopping configuration."""

    enable: bool
    patience: int
    delta: float


# --- Training result ---------------------------------------------------------


@validate_dataclass
@dataclass
class TrainingResult:
    """
    Summary embedded in a saved checkpoint.

    ``start_epoch`` and ``end_epoch`` are absolute indices that account for
    resumed training (see :class:`~rootstats.ml.run.checkpoint_admin.TrainingCheckpointAdmin`).
    """

    save_as: str
    start_epoch: int
    end_epoch: int
    final_loss: float
    final_valloss: float
    metrics: dict[str, float] = field(default_factory=dict)
    selection_metric: str = ""
    selection_score: float | None = None
    selection_class_value: int | None = None
    checkpoint_reason: str = ""
