"""
Assemble training inputs, hyperparameters, and runtime objects into a runnable session.

This module replaces the monolithic ``TrainingRunnerBuilder`` with two concerns:

- :class:`InputDataManager` — image/label paths, class definitions, and DataLoader construction.
- :class:`TrainingConfig` — :class:`~rootstats.ml.container.meta.TrainingMeta`, checkpoint admin,
  and progress subscribers.

:func:`create_runner` wires both together into a :class:`TrainingRunBundle`
(:class:`~rootstats.ml.run.runner.TrainingRunner` + :class:`~rootstats.ml.run.training_hooks.StandardTrainingTrainerHooks`).
"""

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
from torch import nn, optim
import torch


from rootstats.img import cv2ext
from rootstats.img.colour import binarize, color_to_bgr
from rootstats.img.meta import ImageMeta
from rootstats.logic.stats import OnlineStats
from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.container.data import (
    ImageClassificationClass, ImageMLData, MLDataset, 
    Normalization, SupervisedMLData,  MLTransform, SemanticSegmentationTransform)
from rootstats.ml.container.meta import (
    EarlyStopSetting, ImageInput, ImageStatistics, InputOptions, InputSetting, LossSetting, ModelSetting, OptimizerSetting, SchedulerSetting, TaskKind, TrainingMeta, ParameterSetting, TrainingType
)
from rootstats.ml.modules.deeplabv3plus import DeepLabV3Plus
from rootstats.ml.modules.vit import ViTSegmentation
from rootstats.ml.run.runner import TrainingRunner, TrainingRunnerConfig
from rootstats.ml.run.trainer import ImageClassificationTrainer, StopToken
from rootstats.ml.run.training_hooks import StandardTrainingTrainerHooks
from rootstats.ml.utils.weights import init_weight
from rootstats.utils.cache import DiskCacheManager
from rootstats.utils.parallel import exec_parallel
from rootstats.utils.transfer import DataPublisher, DataSubscriber

from rootstats.ml.run.checkpoint_admin import TrainingCheckpointAdmin

def load_image(path: Path, use_disk_cache: bool, cache_manager: DiskCacheManager | None = None) -> ImageMLData:
    """Load an image from disk as an :class:`ImageMLData` instance."""
    return ImageMLData.from_file(path, use_disk_cache=use_disk_cache, cache_manager=cache_manager)
    
def load_label(path: Path, classes: Iterable[ImageClassificationClass], use_disk_cache: bool, cache_manager: DiskCacheManager | None = None) -> ImageMLData:
    """Build a label image by rasterizing each configured class color onto a mask."""
    raw_label = cv2ext.imread(str(path), cv2.IMREAD_COLOR_BGR)
    label = np.zeros(raw_label.shape[:2])
    for cls in classes:
        color = color_to_bgr(cls.color)
        tmp = binarize(raw_label, color, color)
        label[tmp != 0] = cls.value

    return ImageMLData(label, use_disk_cache=use_disk_cache, cache_manager=cache_manager)


@dataclass
class DatasetBundle:
    """Container for the dataloaders, transform, and input settings produced by a bundle."""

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
            raise ValueError(
                "Data and label path counts differ; pass equal-length sequences to add_data."
            )

        self._datasrc.extend(zip(ipaths, lpaths, strict=True))

    def add_classes(self, classes: Iterable[ImageClassificationClass]) -> None:
        """Register output classes used for labeling and loss weighting."""
        self._classes.extend(classes)

    def create_bundle(
        self,
        cache_manager: DiskCacheManager | None = None,
        partitioning: Iterable[float] = [0.95, 0.05],
        batch_size: int = 8,
        num_workers: int = 1,
        for_train: bool = True
    ) -> DatasetBundle:
        """
        Build :class:`~rootstats.ml.container.meta.InputSetting` and DataLoaders.

        Requires at least two image/label pairs and one registered class.
        Data are split ~95% train / ~5% validation (at least one training sample).

        Parameters
        ----------
        cache_manager:
            When provided, image bytes are read through the disk cache.
        batch_size, num_workers:
            ``torch.utils.data.DataLoader`` settings.

        Returns
        -------
        DatasetBundle
            Bundle containing the split dataloaders, transform, and the generated input setting.
        """
        if len(self._datasrc) < 2:
            raise ValueError(
                "At least two image/label pairs are required for train/validation split."
            )
        if not self._classes:
            raise ValueError("No classes registered; call add_classes first.")

        def _load_and_update_stats(backet: list[SupervisedMLData], image_path: Path, label_path: Path, use_disk_cache: bool, cache_manager: DiskCacheManager | None = None):
            image = load_image(image_path, use_disk_cache, cache_manager)
            label = load_label(label_path, self._classes, use_disk_cache, cache_manager)
            self._input_stats.update(np.mean(image.data, axis=(0, 1)))
            
            data = SupervisedMLData(image, label)
            backet.append(data)

        use_disk_cache = cache_manager is not None

        num_loaded = self._input_stats.count
        new_data_paths = self._datasrc[num_loaded:]
        dataset = list()
        if new_data_paths:
            exec_parallel(
                lambda x, y: _load_and_update_stats(dataset, x, y, use_disk_cache, cache_manager),
                new_data_paths,
                max_workers=4,
            )

        image_meta = ImageMeta(self._datasrc[0][0])
        label_meta = ImageMeta(self._datasrc[0][1])
        transform = SemanticSegmentationTransform(image_meta.size, Normalization(self._input_stats.mean, self._input_stats.std), for_train)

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
        ratios = [ i / total for i in partitioning]
        for ratio in ratios: 
            num_data = max(1, min(len(self._datasrc) - 1, int(len(self._datasrc) * ratio)))
            dataset = MLDataset(dataset[:num_data], transform)
            loader = torch.utils.data.DataLoader(dataset, **loader_kwargs)
            datasets.append(loader)

        input_setting = InputSetting(
            ImageInput(len(self._datasrc), image_meta.size, image_meta.channels, image_meta.color_space, image_meta.dpi),
            ImageInput(len(self._datasrc), label_meta.size, label_meta.channels, label_meta.color_space, label_meta.dpi),
            batch_size,
            self._classes,
            ImageStatistics(
                list(float(x) for x in self._input_stats.mean),
                list(float(x) for x in self._input_stats.std),
            ),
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
        ):
        """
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
    ) -> TrainingConfig:
        """
        Factory for a new training session.

        Seeds ``meta.input`` with batch/loader/cache options; image statistics and
        class lists are filled when :func:`create_runner` loads data from
        :class:`TrainingInputData`.
        """
        model_setting = ModelSetting(model_name, model_architecture)
        scheduler_setting = (
            SchedulerSetting(scheduler_method, scheduler_options or {})
            if scheduler_method
            else None
        )
        optimizer_setting = OptimizerSetting(optimizer_method, optimizer_options, scheduler_setting)
        loss_setting = LossSetting(loss_method, loss_options)
        early_stop_setting = EarlyStopSetting(enable_earlystop, earlystop_patience, earlystop_delta)
        checkpoint_admin = TrainingCheckpointAdmin(
            out_dir,
            device=device,
            training_type=training_type,
            training_genre=training_genre
        )

        return cls(
            training_meta=TrainingMeta(
                type=training_type,
                task=training_genre,
                device=device,
                input=InputSetting(
                    batch_size=batch_size,
                    options=InputOptions(
                        num_workers,
                        use_cache,
                        str(cache_dir),
                    ),
                ),
                model=model_setting,
                parameters=ParameterSetting(
                    optimizer=optimizer_setting,
                    lossfun=loss_setting,
                    early_stop=early_stop_setting
                ),
                result=None,
                last_update_time=datetime.now()
            ),
            checkpoint_admin=checkpoint_admin,
            report_subscribers=report_subscribers,
        )

    @classmethod
    def load(cls,
            out_dir: Path,
            source: str | bytes | os.PathLike | CheckPoint,
            report_subscribers: Iterable[DataSubscriber] | None = None,
        ) -> TrainingConfig:
        """
        Restore configuration from a checkpoint file or :class:`~rootstats.ml.container.checkpoint.CheckPoint`.

        ``TrainingMeta`` (including prior input settings) comes from the checkpoint.
        Device and task labels are taken from ``ckpt.meta``; a new
        :class:`~rootstats.ml.run.checkpoint_admin.TrainingCheckpointAdmin` is created for ``out_dir``.
        """
        if isinstance(source, CheckPoint):
            ckpt = source
        else:
            ckpt = CheckPoint.load_from(source)

        admin = TrainingCheckpointAdmin(out_dir, device=ckpt.meta.device, training_type=ckpt.meta.training_type, training_genre=ckpt.meta.training_genre)
        instance = cls(
            ckpt.meta,
            admin,
            report_subscribers=report_subscribers,
        )
        return instance

    def set_model_setting(
        self,
        name: str,
        architecture: dict[str, Any],
    ) -> None:
        """Replace the model name and architecture dict in ``meta``."""
        self.meta.model = ModelSetting(name, architecture)

    def set_optimizer_setting(
        self,
        optimizer_method: str,
        optimizer_options: dict[str, Any],
        scheduler_method: str | None = None,
        scheduler_options: dict[str, Any] | None = None,
    ) -> None:
        """Replace optimizer and optional LR scheduler settings in ``meta``."""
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
        """Replace early-stopping patience and delta in ``meta``."""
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
    """
    cache_manager = DiskCacheManager(config.meta.input.options.cache_dir, True) if config.meta.input.options.use_cache else None
    bundle = input_.create_bundle(
        cache_manager=cache_manager,
        partitioning=[0.95, 0.05],
        batch_size=config.meta.input.batch_size,
        num_workers=config.meta.input.options.num_loader_workers,
        for_train=True
    )
    config.meta.input = bundle.setting

    model = _create_model(config.meta.model, config.meta.input, config.meta.device)
    optimizer = _create_optimizer(config.meta.parameters.optimizer, model)
    scheduler = _create_scheduler(config.meta.parameters.optimizer.scheduler, optimizer)
    lossfn = _create_lossfn(config.meta.parameters.lossfun, config.meta.device)

    _load_model(config.checkpoint_admin, model)

    trainer = ImageClassificationTrainer()
    trainer.setup(model, lossfn, optimizer, scheduler)
    hooks = StandardTrainingTrainerHooks(
        config.checkpoint_admin,
        config.publisher,
        config.meta.input.classes,
        training_meta=config.meta
    )
    hooks.attach(trainer)
    runner_cnf = TrainingRunnerConfig(
        trainer,
        bundle.datasets[0],
        bundle.datasets[1],
        StopToken(),
        config.meta.parameters.early_stop
    )

    runner = TrainingRunner(runner_cnf)
    return TrainingRunBundle(runner, hooks)


def _create_model(config: ModelSetting, input_: InputSetting, device: str) -> nn.Module:
    """
    Instantiate a segmentation model from :class:`~rootstats.ml.container.meta.ModelSetting`.

    Supported ``config.model`` values: ``"deeplabv3+"``, ``"vit"``.
    """
    model_name = config.model
    match model_name:
        case "deeplabv3+":
            model = DeepLabV3Plus(
                len(input_.classes),
                mid_layers=config.architecture.get("mid_layer_num", 16),
                mid_stride=config.architecture.get("mid_layer_scale", 16),
            )

        case "vit":
            image_size = int(max(input_.input_data.size))
            image_size = config.architecture.get("image_size", image_size)
            model = ViTSegmentation(len(input_.classes), image_size=image_size)

        case _:
            raise ValueError(f"Unsupported model type: {model_name}")

    model = model.to(device)
    return model


def _create_optimizer(config: OptimizerSetting, model: nn.Module) -> torch.optim.Optimizer:
    """
    Build a torch optimizer from :class:`~rootstats.ml.container.meta.OptimizerSetting`.

    Supported ``config.method`` values: ``"SGD"``, ``"AdamW"``.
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

    Uses ``strict=False`` and ``assign=True`` when loading a resume checkpoint.
    """
    if checkpoint_admin.start_point:
        model.load_state_dict(checkpoint_admin.start_point.params, strict=False, assign=True)
    else:
        init_weight(model)
