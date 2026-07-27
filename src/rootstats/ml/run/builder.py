"""
Assemble training inputs, hyperparameters, and runtime objects into a runnable session.

This module replaces the monolithic ``TrainingRunnerBuilder`` with two concerns:

- :class:`InputDataManager` — image/label paths, class definitions, and DataLoader construction.
- :class:`TrainingConfig` — :class:`~rootstats.ml.container.meta.TrainingMeta`, checkpoint admin,
  and progress subscribers.

:func:`create_runner` wires both together into a :class:`TrainingRunBundle`
(:class:`~rootstats.ml.run.runner.TrainingRunner` + :class:`~rootstats.ml.run.training_hooks.StandardTrainingTrainerHooks`).
"""

import os
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
from torch import nn, optim

from rootstats.img import cv2ext
from rootstats.img.colour import binarize, color_to_bgr
from rootstats.img.meta import ImageMeta
from rootstats.img.preprocessing import ImagePreprocessingPipeline, PreprocessingConfig
from rootstats.logic.stats import OnlineStats
from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.container.data import (
    ImageClassificationClass,
    ImageMLData,
    MLDataset,
    MLTransform,
    Normalization,
    SemanticSegmentationTransform,
    SupervisedMLData,
)
from rootstats.ml.container.meta import (
    EarlyStopSetting,
    ImageInput,
    ImageStatistics,
    InputOptions,
    InputSetting,
    LossSetting,
    ModelSetting,
    OptimizerSetting,
    ParameterSetting,
    SchedulerSetting,
    TaskKind,
    TrainingMeta,
    TrainingType,
)
from rootstats.ml.modules.deeplabv3plus import DeepLabV3Plus
from rootstats.ml.modules.vit import ViTSegmentation
from rootstats.ml.run.checkpoint_admin import TrainingCheckpointAdmin
from rootstats.ml.run.runner import TrainingRunner, TrainingRunnerConfig
from rootstats.ml.run.trainer import ImageClassificationTrainer, StopToken
from rootstats.ml.run.training_hooks import StandardTrainingTrainerHooks
from rootstats.ml.utils.io import export_onnx, write_tfevents
from rootstats.ml.utils.weights import init_weight
from rootstats.utils.cache import DiskCacheManager
from rootstats.utils.parallel import exec_parallel
from rootstats.utils.transfer import DataPublisher, DataSubscriber


def load_image(path: Path, use_disk_cache: bool, cache_manager: DiskCacheManager | None = None) -> ImageMLData:
    """Load an image from disk as an :class:`ImageMLData` instance.

    Parameters
    ----------
    path:
        Source image path.
    use_disk_cache:
        Whether image storage may use the supplied disk cache.
    cache_manager:
        Optional cache manager shared by the training data pipeline.

    Returns
    -------
    ImageMLData
        Loaded image container.
    """
    return ImageMLData.from_file(path, use_disk_cache=use_disk_cache, cache_manager=cache_manager)


def load_label(
    path: Path, classes: Iterable[ImageClassificationClass], use_disk_cache: bool, cache_manager: DiskCacheManager | None = None
) -> ImageMLData:
    """Build a class-value label by rasterizing configured class colors.

    Parameters
    ----------
    path:
        Color label image path.
    classes:
        Class definitions mapping label colors to integer values.
    use_disk_cache:
        Whether mask storage may use the supplied disk cache.
    cache_manager:
        Optional cache manager shared by the training data pipeline.

    Returns
    -------
    ImageMLData
        Two-dimensional class-value label container.
    """
    raw_label = cv2ext.imread(str(path), cv2.IMREAD_COLOR_BGR)
    label = np.zeros(raw_label.shape[:2])
    for cls in classes:
        color = color_to_bgr(cls.color)
        tmp = binarize(raw_label, color, color)
        label[tmp != 0] = cls.value

    return ImageMLData(label, use_disk_cache=use_disk_cache, cache_manager=cache_manager)


@dataclass
class DatasetBundle:
    """Container produced by :meth:`InputDataManager.create_bundle`.

    Parameters
    ----------
    datasets:
        Training and validation data loaders in partition order.
    transform:
        Transform shared by the generated datasets.
    setting:
        Complete input metadata derived from the source data.
    """

    datasets: list[torch.utils.data.DataLoader]
    transform: MLTransform
    setting: InputSetting


class InputDataManager:
    """
    Collects supervised image paths and builds train/validation DataLoaders.

    Mean/std statistics are updated incrementally: only paths added since the
    previous :meth:`load_data` call are scanned, but DataLoaders always cover
    the full registered dataset.
    """

    def __init__(self):
        """Initialize empty path lists, online statistics, and class registry."""
        self._datasrc: list[tuple[Path, Path]] = list()
        self._input_stats: OnlineStats = OnlineStats()
        self._classes: list[ImageClassificationClass] = list()

    def add_data(self, image_paths: Iterable[Path], label_paths: Iterable[Path]) -> None:
        """
        Register paired image and label file paths.

        Parameters
        ----------
        image_paths, label_paths:
            Parallel iterables of paths; each pair must refer to images of the same size.
        """
        ipaths = list(image_paths)
        lpaths = list(label_paths)
        if len(ipaths) != len(lpaths):
            raise ValueError("Data and label path counts differ; pass equal-length sequences to add_data.")

        self._datasrc.extend(zip(ipaths, lpaths, strict=True))

    def add_classes(self, classes: Iterable[ImageClassificationClass]) -> None:
        """Register output classes used for labeling and loss weighting.

        Parameters
        ----------
        classes:
            Class definitions to append to the manager.
        """
        self._classes.extend(classes)

    def create_bundle(
        self,
        cache_manager: DiskCacheManager | None = None,
        partitioning: Iterable[float] = [0.95, 0.05],
        batch_size: int = 8,
        num_workers: int = 1,
        for_train: bool = True,
        preprocessing: PreprocessingConfig | None = None,
    ) -> DatasetBundle:
        """
        Build :class:`~rootstats.ml.container.meta.InputSetting` and DataLoaders.

        Requires at least two image/label pairs and one registered class.
        Data are split ~95% train / ~5% validation (at least one training sample).

        Parameters
        ----------
        cache_manager:
            When provided, image bytes are read through the disk cache.
        partitioning:
            Relative sizes of the generated dataset partitions.
        batch_size, num_workers:
            ``torch.utils.data.DataLoader`` settings.
        for_train:
            Whether to enable training-time transforms and data shuffling.
        preprocessing:
            Ordered deterministic image operations applied before statistics,
            normalization, and any training-only augmentation.

        Returns
        -------
        DatasetBundle
            Bundle containing the split dataloaders, transform, and the generated input setting.

        Raises
        ------
        ValueError
            If fewer than two pairs or no class definitions are registered.
        """
        if len(self._datasrc) < 2:
            raise ValueError("At least two image/label pairs are required for train/validation split.")
        if not self._classes:
            raise ValueError("No classes registered; call add_classes first.")

        preprocessing_pipeline = ImagePreprocessingPipeline(preprocessing)

        def _load_and_update_stats(
            backet: list[SupervisedMLData], image_path: Path, label_path: Path, use_disk_cache: bool, cache_manager: DiskCacheManager | None = None
        ):
            """Load one pair, update image statistics, and append it.

            Parameters
            ----------
            backet:
                Shared result list populated by parallel workers.
            image_path, label_path:
                Paired source image and color-label paths.
            use_disk_cache:
                Whether loaded containers may use disk caching.
            cache_manager:
                Optional shared cache manager.
            """
            image = load_image(image_path, use_disk_cache, cache_manager)
            label = load_label(label_path, self._classes, use_disk_cache, cache_manager)
            processed = preprocessing_pipeline.apply(image.data).astype(np.float32) / 255.0
            self._input_stats.update(np.mean(processed, axis=(0, 1)))

            data = SupervisedMLData(image, label)
            backet.append(data)

        use_disk_cache = cache_manager is not None

        num_loaded = self._input_stats.count
        new_data_paths = self._datasrc[num_loaded:]
        loaded_data: list[SupervisedMLData] = []
        if new_data_paths:
            exec_parallel(
                lambda x, y: _load_and_update_stats(loaded_data, x, y, use_disk_cache, cache_manager),
                new_data_paths,
                max_workers=4,
            )

        image_meta = ImageMeta(self._datasrc[0][0])
        label_meta = ImageMeta(self._datasrc[0][1])
        transform = SemanticSegmentationTransform(
            image_meta.size,
            Normalization(self._input_stats.mean, self._input_stats.std),
            for_train,
            preprocessing_pipeline.config,
        )

        loader_kwargs = dict(
            shuffle=for_train,
            batch_size=batch_size,
            num_workers=num_workers,
            pin_memory=True,
        )

        if num_workers > 0:
            loader_kwargs["persistent_workers"] = True

        datasets = []
        total = sum(partitioning)
        ratios = [i / total for i in partitioning]
        start = 0
        for index, ratio in enumerate(ratios):
            if index == len(ratios) - 1:
                num_data = len(loaded_data) - start
            else:
                num_data = max(1, min(len(loaded_data) - start - 1, int(len(loaded_data) * ratio)))
            subset = MLDataset(loaded_data[start : start + num_data], transform)
            loader = torch.utils.data.DataLoader(subset, **loader_kwargs)
            datasets.append(loader)
            start += num_data

        input_setting = InputSetting(
            input_data=ImageInput(len(self._datasrc), image_meta.size, image_meta.channels, image_meta.color_space, image_meta.dpi),
            supervisor_data=ImageInput(len(self._datasrc), label_meta.size, label_meta.channels, label_meta.color_space, label_meta.dpi),
            batch_size=batch_size,
            classes=self._classes,
            stats=ImageStatistics(
                list(float(x) for x in self._input_stats.mean),
                list(float(x) for x in self._input_stats.std),
            ),
            preprocessing=preprocessing_pipeline.config,
        )

        return DatasetBundle(datasets, transform, input_setting)


class TrainingConfig:
    """
    Holds :class:`~rootstats.ml.container.meta.TrainingMeta`, checkpoint admin, and subscribers.

    Runtime options (device, batch size, cache) live in ``meta.input`` and ``meta.device``.
    Use :meth:`create_new` to start a fresh run or :meth:`load` to restore from a checkpoint.
    """

    def __init__(
        self,
        training_meta: TrainingMeta,
        checkpoint_admin: TrainingCheckpointAdmin,
        *,
        report_subscribers: Iterable[DataSubscriber] | None = None,
        gpu_ids: Iterable[int] | None = None,
    ):
        """Initialize a training configuration.

        Parameters
        ----------
        training_meta:
            Full training metadata. ``input`` may be partial until :func:`create_runner` runs.
        checkpoint_admin:
            Handles checkpoint paths, resume anchor, and persistence.
        report_subscribers:
            Optional progress subscribers attached to the internal :class:`~rootstats.utils.transfer.DataPublisher`.
        """
        self.meta: TrainingMeta = training_meta
        self.checkpoint_admin: TrainingCheckpointAdmin = checkpoint_admin
        self.publisher = DataPublisher()
        self._subscribers: list[DataSubscriber] = []
        self.gpu_ids = tuple(int(gpu_id) for gpu_id in (gpu_ids or ()))
        self.set_subscribers(report_subscribers)

    @classmethod
    def create_new(
        cls,
        training_type: TrainingType,
        training_genre: TaskKind,
        out_dir: Path,
        *,
        model_name: str,
        model_architecture: dict[str, Any],
        optimizer_method: str,
        optimizer_options: dict[str, Any],
        loss_method: str,
        loss_options: Any,
        scheduler_method: str | None = None,
        scheduler_options: dict[str, Any] | None = None,
        enable_earlystop: bool = False,
        earlystop_patience: int = 5,
        earlystop_delta: float = 0.0,
        use_cache: bool = False,
        cache_dir: Path = Path("./tmp"),
        device: str = "cpu",
        batch_size: int = 8,
        num_workers: int = 1,
        report_subscribers: Iterable[DataSubscriber] | None = None,
        gpu_ids: Iterable[int] | None = None,
        preprocessing: PreprocessingConfig | None = None,
    ) -> TrainingConfig:
        """
        Create a new training session.

        Seeds ``meta.input`` with batch/loader/cache options; image statistics and
        class lists are filled when :func:`create_runner` loads data from
        :class:`TrainingInputData`.

        Parameters
        ----------
        training_type, training_genre:
            Training mode and prediction task recorded in metadata.
        out_dir:
            Directory that receives checkpoint archives.
        model_name, model_architecture:
            Model factory identifier and architecture options.
        optimizer_method, optimizer_options:
            Optimizer identifier and keyword options.
        loss_method, loss_options:
            Loss identifier and loss-specific options.
        scheduler_method, scheduler_options:
            Optional learning-rate scheduler identifier and options.
        enable_earlystop, earlystop_patience, earlystop_delta:
            Early-stopping configuration.
        use_cache, cache_dir:
            Whether and where to cache loaded data.
        device:
            Requested compute target, such as ``"cpu"`` or ``"cuda"``.
        batch_size, num_workers:
            Data-loader batch size and worker count.
        report_subscribers:
            Optional consumers of training progress packets.
        gpu_ids:
            CUDA device IDs used for single- or multi-GPU training.
        preprocessing:
            Ordered deterministic image operations persisted in checkpoint
            input metadata.

        Returns
        -------
        TrainingConfig
            Mutable configuration ready for :func:`create_runner`.
        """
        model_setting = ModelSetting(model_name, complete_model_architecture(model_name, model_architecture))
        scheduler_setting = SchedulerSetting(scheduler_method, scheduler_options or {}) if scheduler_method else None
        optimizer_setting = OptimizerSetting(optimizer_method, optimizer_options, scheduler_setting)
        loss_setting = LossSetting(loss_method, loss_options)
        early_stop_setting = EarlyStopSetting(enable_earlystop, earlystop_patience, earlystop_delta)
        checkpoint_admin = TrainingCheckpointAdmin(out_dir, device=device, training_type=training_type, training_genre=training_genre)

        return cls(
            training_meta=TrainingMeta(
                type=training_type,
                task=training_genre,
                device=device,
                input=InputSetting(
                    batch_size=batch_size,
                    preprocessing=ImagePreprocessingPipeline(preprocessing).config,
                    options=InputOptions(
                        num_workers,
                        use_cache,
                        str(cache_dir),
                    ),
                ),
                model=model_setting,
                parameters=ParameterSetting(optimizer=optimizer_setting, lossfun=loss_setting, early_stop=early_stop_setting),
                result=None,
                last_update_time=datetime.now(),
            ),
            checkpoint_admin=checkpoint_admin,
            report_subscribers=report_subscribers,
            gpu_ids=gpu_ids,
        )

    @classmethod
    def load(
        cls,
        out_dir: Path,
        source: str | bytes | os.PathLike | CheckPoint,
        report_subscribers: Iterable[DataSubscriber] | None = None,
        *,
        device: str | None = None,
        gpu_ids: Iterable[int] | None = None,
    ) -> TrainingConfig:
        """
        Restore configuration from a checkpoint file or :class:`~rootstats.ml.container.checkpoint.CheckPoint`.

        ``TrainingMeta`` (including prior input settings) comes from the checkpoint.
        Task labels are taken from ``ckpt.meta``; a new
        :class:`~rootstats.ml.run.checkpoint_admin.TrainingCheckpointAdmin` is created for ``out_dir``.
        Checkpoint tensors are read onto CPU for portability. ``device`` may be
        used to override the saved compute device for the resumed run.

        Parameters
        ----------
        out_dir:
            Directory that receives checkpoints from the resumed run.
        source:
            Checkpoint archive path or loaded checkpoint object.
        report_subscribers:
            Optional consumers of training progress packets.
        device:
            Optional compute-device override.
        gpu_ids:
            CUDA device IDs used for the resumed run.

        Returns
        -------
        TrainingConfig
            Configuration populated from checkpoint metadata.
        """
        if isinstance(source, CheckPoint):
            ckpt = source
        else:
            ckpt = CheckPoint.load_from(source, device="cpu")

        resume_device = ckpt.meta.device if device is None else device
        ckpt.meta.device = resume_device
        admin = TrainingCheckpointAdmin(
            out_dir,
            device=resume_device,
            training_type=ckpt.meta.type,
            training_genre=ckpt.meta.task,
        )
        admin.load_for_resume(ckpt)
        instance = cls(
            ckpt.meta,
            admin,
            report_subscribers=report_subscribers,
            gpu_ids=gpu_ids,
        )
        return instance

    def set_model_setting(
        self,
        name: str,
        architecture: dict[str, Any],
    ) -> None:
        """Replace the model settings stored in metadata.

        Parameters
        ----------
        name:
            Model factory identifier.
        architecture:
            Architecture options; supported defaults are filled automatically.
        """
        self.meta.model = ModelSetting(name, complete_model_architecture(name, architecture))

    def set_optimizer_setting(
        self,
        optimizer_method: str,
        optimizer_options: dict[str, Any],
        scheduler_method: str | None = None,
        scheduler_options: dict[str, Any] | None = None,
    ) -> None:
        """Replace optimizer and optional scheduler settings in metadata.

        Parameters
        ----------
        optimizer_method, optimizer_options:
            Optimizer identifier and keyword options.
        scheduler_method, scheduler_options:
            Optional learning-rate scheduler identifier and options.
        """
        self.meta.parameters.optimizer = OptimizerSetting(
            method=optimizer_method,
            options=optimizer_options,
            scheduler=SchedulerSetting(method=scheduler_method, options=scheduler_options) if scheduler_method else None,
        )

    def set_loss_setting(self, method: str, weight: list[int] | None = None) -> None:
        """
        Replace the loss function setting in ``meta``.

        Parameters
        ----------
        method:
            Loss identifier (e.g. ``"CrossEntropy"``).
        weight:
            Per-class weights; defaults to ``[1]`` when omitted.
        """
        w = [1] if weight is None else list(weight)
        self.meta.parameters.lossfun = LossSetting(method=method, weight=w)

    def set_early_stop_setting(self, enable: bool = True, patience: int = 5, delta: float = 0.0) -> None:
        """Replace early-stopping settings in metadata.

        Parameters
        ----------
        enable:
            Whether early stopping is active.
        patience:
            Number of non-improving epochs tolerated.
        delta:
            Minimum score change considered an improvement.
        """
        self.meta.parameters.early_stop = EarlyStopSetting(
            enable=enable,
            patience=patience,
            delta=delta,
        )

    def set_subscribers(self, subscribers: Iterable[DataSubscriber] | None) -> None:
        """
        Replace progress report subscribers.

        Rebuilds the internal :class:`~rootstats.utils.transfer.DataPublisher` and
        registers each subscriber afresh.

        Parameters
        ----------
        subscribers:
            New progress subscribers, or ``None`` to remove all subscribers.
        """
        self._subscribers = list(subscribers or ())
        self.publisher = DataPublisher()
        for subscriber in self._subscribers:
            self.publisher.subscribe(subscriber)


@dataclass
class TrainingRunBundle:
    """
    Result of :func:`create_runner`: a configured runner and its attached hooks.

    Attributes
    ----------
    runner:
        Drives the training loop (epochs, pause/resume via :class:`~rootstats.ml.run.trainer.StopToken`).
    hooks:
        Checkpoint saving and progress publishing bound to the trainer.
    """

    runner: TrainingRunner
    hooks: StandardTrainingTrainerHooks


def create_runner(input_: InputDataManager, config: TrainingConfig) -> TrainingRunBundle:
    """
    Wire data, model, optimizer, and trainer into a ready-to-run bundle.

    Reads loader/cache options from ``config.meta.input.options``, loads or initializes
    model weights via ``config.checkpoint_admin``, and mutates ``config.meta.input``
    with the fully populated :class:`~rootstats.ml.container.meta.InputSetting`.

    Parameters
    ----------
    input_:
        Registered training data and class definitions.
    config:
        Model, optimization, checkpoint, and runtime configuration.

    Returns
    -------
    TrainingRunBundle
        Ready-to-run training controller and its attached event hooks.

    Raises
    ------
    ValueError
        If data, model, optimizer, scheduler, loss, or GPU settings are invalid.
    """
    cache_manager = DiskCacheManager(config.meta.input.options.cache_dir, True) if config.meta.input.options.use_cache else None
    bundle = input_.create_bundle(
        cache_manager=cache_manager,
        partitioning=[0.95, 0.05],
        batch_size=config.meta.input.batch_size,
        num_workers=config.meta.input.options.num_loader_workers,
        for_train=True,
        preprocessing=config.meta.input.preprocessing,
    )
    config.meta.input = bundle.setting

    device = resolve_compute_device(config.meta.device, config.gpu_ids)
    config.meta.device = str(device)
    model = _create_model(config.meta.model, config.meta.input, str(device))
    if len(config.gpu_ids) > 1 and device.type == "cuda":
        model = nn.DataParallel(model, device_ids=list(config.gpu_ids), output_device=device.index)
    optimizer = _create_optimizer(config.meta.parameters.optimizer, model)
    scheduler = _create_scheduler(config.meta.parameters.optimizer.scheduler, optimizer)
    lossfn = _create_lossfn(config.meta.parameters.lossfun, config.meta.device)

    _load_model(config.checkpoint_admin, model)

    trainer = ImageClassificationTrainer()
    trainer.setup(model, lossfn, optimizer, scheduler, device=device)
    hooks = StandardTrainingTrainerHooks(config.checkpoint_admin, config.publisher, config.meta.input.classes, training_meta=config.meta)
    hooks.attach(trainer)
    runner_cnf = TrainingRunnerConfig(trainer, bundle.datasets[0], bundle.datasets[1], StopToken(), config.meta.parameters.early_stop)

    runner = TrainingRunner(runner_cnf)
    return TrainingRunBundle(runner, hooks)


def create_segmentation_model(
    model_name: str,
    num_classes: int,
    architecture: dict[str, Any],
    image_size: int,
) -> nn.Module:
    """Create a supported segmentation model on the CPU.

    Parameters
    ----------
    model_name:
        Model factory identifier, currently ``"deeplabv3+"`` or ``"vit"``.
    num_classes:
        Number of model output channels.
    architecture:
        Model-specific architecture options.
    image_size:
        Fallback input size for architectures that require a fixed size.

    Returns
    -------
    torch.nn.Module
        Initialized segmentation model.

    Raises
    ------
    ValueError
        If ``model_name`` is unsupported or an architecture option is invalid.
    """
    architecture = complete_model_architecture(model_name, architecture)
    if model_name == "deeplabv3+":
        return DeepLabV3Plus(
            num_class=num_classes,
            mid_layers=int(architecture.get("mid_layer_num", 16)),
            mid_stride=int(architecture.get("mid_layer_scale", 16)),
            normalization=str(architecture.get("normalization", "batch")),
            activation=str(architecture.get("activation", "relu")),
        )
    if model_name == "vit":
        return ViTSegmentation(num_classes=num_classes, image_size=int(architecture.get("image_size", image_size)))
    raise ValueError(f"Unsupported model type: {model_name}")


def complete_model_architecture(model_name: str, architecture: dict[str, Any]) -> dict[str, Any]:
    """Return architecture metadata with explicit recommended defaults.

    Parameters
    ----------
    model_name:
        Model factory identifier.
    architecture:
        User-provided architecture options.

    Returns
    -------
    dict[str, Any]
        Copy of ``architecture`` completed with model-specific defaults.
    """
    completed = dict(architecture)
    if model_name == "deeplabv3+":
        completed.setdefault("mid_layer_num", 16)
        completed.setdefault("mid_layer_scale", 16)
        completed.setdefault("normalization", "batch")
        completed.setdefault("activation", "relu")
    elif model_name == "vit":
        completed.setdefault("image_size", 224)
    return completed


def export_model_structure(
    model: nn.Module,
    sample_input: torch.Tensor,
    output_dir: Path,
    *,
    write_onnx: bool,
    write_tfevent: bool,
) -> None:
    """Write selected ONNX and TensorBoard graph representations.

    Parameters
    ----------
    model:
        Model whose structure is exported.
    sample_input:
        Representative input tensor used to trace the model graph.
    output_dir:
        Destination directory for exported files.
    write_onnx, write_tfevent:
        Enable ONNX and TensorBoard event output respectively.

    Raises
    ------
    ValueError
        If neither output format is enabled.
    """
    if not write_onnx and not write_tfevent:
        raise ValueError("Select at least one output format.")
    output_dir.mkdir(parents=True, exist_ok=True)
    model = model.cpu().eval()
    sample_input = sample_input.cpu()
    if write_onnx:
        export_onnx(model, sample_input, str(output_dir))
    if write_tfevent:
        write_tfevents(model, sample_input, str(output_dir / "tfevents"))


def available_gpu_devices() -> list[tuple[int, str]]:
    """List CUDA devices available to the current Torch runtime.

    Returns
    -------
    list[tuple[int, str]]
        Device index and display-name pairs, or an empty list without CUDA.
    """
    if not torch.cuda.is_available():
        return []
    return [(index, torch.cuda.get_device_name(index)) for index in range(torch.cuda.device_count())]


def resolve_compute_device(device: str, gpu_ids: Iterable[int] | None = None) -> torch.device:
    """Validate a compute target and choose its primary CUDA device.

    Parameters
    ----------
    device:
        ``"cpu"`` for CPU execution or a CUDA selection.
    gpu_ids:
        Preferred CUDA IDs. The first ID becomes the primary device.

    Returns
    -------
    torch.device
        Validated CPU or CUDA device.

    Raises
    ------
    RuntimeError
        If CUDA is selected but unavailable.
    ValueError
        If a requested GPU ID is unavailable.
    """
    if str(device).lower() == "cpu":
        return torch.device("cpu")
    requested = tuple(int(gpu_id) for gpu_id in (gpu_ids or ()))
    available = dict(available_gpu_devices())
    if not available:
        raise RuntimeError("CUDA was selected, but no CUDA-capable GPU is available.")
    primary = requested[0] if requested else next(iter(available))
    if primary not in available or any(gpu_id not in available for gpu_id in requested):
        raise ValueError("One or more selected GPU IDs are not available.")
    return torch.device(f"cuda:{primary}")


def _create_model(config: ModelSetting, input_: InputSetting, device: str) -> nn.Module:
    """
    Instantiate a segmentation model from :class:`~rootstats.ml.container.meta.ModelSetting`.

    Supported ``config.model`` values: ``"deeplabv3+"``, ``"vit"``.

    Parameters
    ----------
    config:
        Model name and architecture metadata.
    input_:
        Complete input settings including classes and image size.
    device:
        Torch device receiving the model.

    Returns
    -------
    torch.nn.Module
        Initialized model on ``device``.
    """
    model = create_segmentation_model(
        config.model,
        len(input_.classes),
        config.architecture,
        int(max(input_.input_data.size)),
    )
    return model.to(device)


def _create_optimizer(config: OptimizerSetting, model: nn.Module) -> torch.optim.Optimizer:
    """
    Build a torch optimizer from :class:`~rootstats.ml.container.meta.OptimizerSetting`.

    Supported ``config.method`` values: ``"SGD"``, ``"AdamW"``.

    Parameters
    ----------
    config:
        Optimizer identifier and options.
    model:
        Model whose parameters will be optimized.

    Returns
    -------
    torch.optim.Optimizer
        Configured optimizer.

    Raises
    ------
    ValueError
        If the optimizer identifier is unsupported.
    """
    optimizer_name = config.method
    match optimizer_name:
        case "SGD":
            optimizer = optim.SGD(
                model.parameters(),
                lr=config.options.get("lr", 1e-3),
                momentum=config.options.get("momentum", 0.9),
                nesterov=config.options.get("nesterov", False),
                weight_decay=config.options.get("weight_decay", 5e-4),
            )

        case "AdamW":
            decay = []
            no_decay = []
            for name, param in model.named_parameters():
                if param.ndim == 1 or name.endswith(".bias"):
                    no_decay.append(param)
                else:
                    decay.append(param)

            optimizer = optim.AdamW(
                [
                    {"params": no_decay, "weight_decay": 0.0},
                    {
                        "params": decay,
                        "weight_decay": config.options.get("weight_decay", 0.05),
                    },
                ],
                lr=config.options.get("lr", 1e-3),
                weight_decay=config.options.get("weight_decay", 0.05),
                betas=(0.9, 0.999),
            )

        case _:
            raise ValueError(f"Unsupported optimizer: {optimizer_name}")

    return optimizer


def _create_scheduler(
    config: SchedulerSetting | None,
    optimizer: torch.optim.Optimizer,
) -> torch.optim.lr_scheduler.LRScheduler | None:
    """
    Build an LR scheduler from :class:`~rootstats.ml.container.meta.SchedulerSetting`.

    Returns ``None`` when ``config`` is ``None`` or ``config.method`` is unset.
    Supported methods: ``"StepLR"``, ``"CosineAnnealingLR"``.

    Parameters
    ----------
    config:
        Optional scheduler identifier and options.
    optimizer:
        Optimizer whose learning rate will be scheduled.

    Returns
    -------
    torch.optim.lr_scheduler.LRScheduler or None
        Configured scheduler, or ``None`` when disabled.

    Raises
    ------
    ValueError
        If the scheduler identifier is unsupported.
    """
    if config is None or config.method is None:
        return None

    scheduler_name = config.method
    match scheduler_name:
        case "StepLR":
            scheduler = optim.lr_scheduler.StepLR(
                optimizer,
                step_size=config.options.get("step_size", 1),
                gamma=config.options.get("gamma", 0.1),
                last_epoch=config.options.get("last_epoch", -1),
            )
        case "CosineAnnealingLR":
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=config.options.get("T_max", 100),
                last_epoch=config.options.get("last_epoch", -1),
            )

        case _:
            raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    return scheduler


def _create_lossfn(config: LossSetting, device: str) -> nn.Module:
    """
    Build a loss module from :class:`~rootstats.ml.container.meta.LossSetting`.

    Supported ``config.method`` values: ``"CrossEntropy"``.

    Parameters
    ----------
    config:
        Loss identifier and class weights.
    device:
        Torch device receiving loss weights.

    Returns
    -------
    torch.nn.Module
        Configured loss module.

    Raises
    ------
    ValueError
        If the loss identifier is unsupported.
    """
    loss_name = config.method
    match loss_name:
        case "CrossEntropy":
            lossfn = nn.CrossEntropyLoss(weight=torch.tensor(config.weight, device=device, dtype=torch.float32))

        case _:
            raise ValueError(f"Unsupported loss function: {loss_name}")

    return lossfn


def _load_model(checkpoint_admin: TrainingCheckpointAdmin, model: nn.Module) -> None:
    """
    Load resume weights from ``checkpoint_admin.start_point`` or initialize the model.

    Requires an exact state-dict match. Parameters are copied in place so an
    optimizer created before this call keeps references to the live parameters.

    Parameters
    ----------
    checkpoint_admin:
        Checkpoint state that optionally supplies resume parameters.
    model:
        Model to restore or initialize.
    """
    if checkpoint_admin.start_point:
        target = model.module if isinstance(model, nn.DataParallel) else model
        target.load_state_dict(checkpoint_admin.start_point.params, strict=True, assign=False)
    else:
        init_weight(model)
