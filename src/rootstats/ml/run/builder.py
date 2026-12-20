"""
Assemble training inputs, hyperparameters, and runtime objects into a runnable session.

This module replaces the monolithic ``TrainingRunnerBuilder`` with two concerns:

- :class:`InputDataManager` — image/label paths, class definitions, and DataLoader construction.
- :class:`TrainingConfig` — :class:`~rootstats.ml.container.meta.TrainingMeta`, checkpoint admin,
  and progress subscribers.

:func:`create_runner` wires both together into a :class:`TrainingRunBundle`
(:class:`~rootstats.ml.run.runner.TrainingRunner` + :class:`~rootstats.ml.run.training_hooks.StandardTrainingTrainerHooks`).
"""

import hashlib
import json
import logging
import os
from copy import deepcopy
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
from rootstats.img.preprocessing import (
    ImagePreprocessingPipeline,
    PreprocessingConfig,
    recommended_preprocessing_config,
)
from rootstats.ml.container.checkpoint import CheckPoint, checkpoint_sha256
from rootstats.ml.container.data import (
    SEGMENTATION_IGNORE_INDEX,
    ImageClassificationClass,
    ImageMLData,
    MLDataset,
    MLTransform,
    Normalization,
    SemanticSegmentationTransform,
    SupervisedMLData,
)
from rootstats.ml.container.meta import (
    CheckpointSavePolicy,
    CheckpointSetting,
    EarlyStopSetting,
    ImageInput,
    ImageStatistics,
    InputOptions,
    InputSetting,
    LossSetting,
    ModelSetting,
    OptimizerSetting,
    OversamplingSetting,
    ParameterSetting,
    SchedulerSetting,
    TaskKind,
    TrainingLineage,
    TrainingMeta,
    TrainingMonitorMetric,
    TrainingStartMode,
    TrainingType,
)
from rootstats.ml.modules.deeplabv3plus import DeepLabV3Plus
from rootstats.ml.modules.unet import UNet
from rootstats.ml.modules.vit import ViTSegmentation
from rootstats.ml.run.checkpoint_admin import TrainingCheckpointAdmin
from rootstats.ml.run.runner import TrainingRunner, TrainingRunnerConfig
from rootstats.ml.run.trainer import ImageClassificationTrainer, StopToken
from rootstats.ml.run.training_hooks import StandardTrainingTrainerHooks
from rootstats.ml.run.training_state import restore_training_runtime_state
from rootstats.ml.utils.io import export_onnx, write_tfevents
from rootstats.ml.utils.weights import init_weight
from rootstats.utils.cache import DiskCacheManager
from rootstats.utils.parallel import exec_parallel
from rootstats.utils.transfer import DataPublisher, DataSubscriber

logger = logging.getLogger(__name__)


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
    """Build an internal-index label by rasterizing configured class colors.

    Parameters
    ----------
    path:
        Color label image path.
    classes:
        Class definitions mapping label colors to model classes. Non-ignored
        classes are mapped to contiguous indices in iteration order.
    use_disk_cache:
        Whether mask storage may use the supplied disk cache.
    cache_manager:
        Optional cache manager shared by the training data pipeline.

    Returns
    -------
    ImageMLData
        Two-dimensional internal-index label container. Ignored and unknown
        colors are assigned :data:`SEGMENTATION_IGNORE_INDEX`.
    """
    raw_label = cv2ext.imread(str(path), cv2.IMREAD_COLOR_BGR)
    label = np.full(raw_label.shape[:2], SEGMENTATION_IGNORE_INDEX, dtype=np.int64)
    model_index = 0
    for cls in classes:
        color = color_to_bgr(cls.color)
        tmp = binarize(raw_label, color, color)
        if not cls.ignore:
            label[tmp != 0] = model_index
            model_index += 1

    return ImageMLData(label, use_disk_cache=use_disk_cache, cache_manager=cache_manager)


def _partition_indices_by_group(
    group_ids: Iterable[str],
    partitioning: Iterable[float],
    random_seed: int,
    sample_class_counts: Iterable[Iterable[int]] | None = None,
) -> list[list[int]]:
    """Split sample indices without placing one group in multiple partitions.

    Parameters
    ----------
    group_ids:
        Group identifier for each sample. Samples with the same identifier
        always remain together.
    partitioning:
        Relative target size for each partition.
    random_seed:
        Seed used to randomize equally sized groups deterministically.
    sample_class_counts:
        Optional per-sample class histograms. When provided, allocation also
        approximates each partition's target class distribution.

    Returns
    -------
    list[list[int]]
        Source indices for each partition, sorted in source order.

    Raises
    ------
    ValueError
        If ratios are invalid or there are too few groups to populate every
        requested partition.
    """
    groups = [str(group_id) for group_id in group_ids]
    ratios = np.asarray(list(partitioning), dtype=np.float64)
    if ratios.ndim != 1 or len(ratios) < 2 or np.any(ratios <= 0) or not np.all(np.isfinite(ratios)):
        raise ValueError("Partitioning must contain at least two positive finite ratios.")
    if not groups:
        raise ValueError("At least one sample is required for partitioning.")

    grouped_indices: dict[str, list[int]] = {}
    for index, group_id in enumerate(groups):
        grouped_indices.setdefault(group_id, []).append(index)
    if len(grouped_indices) < len(ratios):
        raise ValueError("There are too few independent groups to populate every data partition.")

    class_counts = None
    if sample_class_counts is not None:
        class_counts = np.asarray(list(sample_class_counts), dtype=np.float64)
        if class_counts.ndim != 2 or class_counts.shape[0] != len(groups) or np.any(class_counts < 0):
            raise ValueError("Class counts must be a non-negative sample-by-class matrix.")

    rng = np.random.default_rng(random_seed)
    group_items = [
        (
            group_id,
            indices,
            np.sum(class_counts[indices], axis=0) if class_counts is not None else None,
        )
        for group_id, indices in grouped_indices.items()
    ]
    rng.shuffle(group_items)
    if class_counts is None:
        group_items.sort(key=lambda item: len(item[1]), reverse=True)
    else:
        group_presence = np.stack([item[2] > 0 for item in group_items])
        presence_frequency = np.maximum(np.sum(group_presence, axis=0), 1)
        group_items.sort(
            key=lambda item: (
                float(np.sum((item[2] > 0) / presence_frequency)),
                len(item[1]),
            ),
            reverse=True,
        )

    normalized_ratios = ratios / ratios.sum()
    targets = normalized_ratios * len(groups)
    partition_indices: list[list[int]] = [[] for _ in ratios]
    partition_counts = np.zeros(len(ratios), dtype=np.int64)
    partition_class_counts = (
        np.zeros((len(ratios), class_counts.shape[1]), dtype=np.float64) if class_counts is not None else None
    )
    target_class_counts = normalized_ratios[:, np.newaxis] * np.sum(class_counts, axis=0) if class_counts is not None else None

    # Seed every partition with one independent group, assigning the largest
    # groups to the largest target partitions. Remaining groups are allocated
    # to the currently least-filled partition relative to its target.
    partition_order = np.argsort(-targets)
    for item_index, (_, indices, group_class_counts) in enumerate(group_items):
        if item_index < len(partition_indices):
            partition_index = int(partition_order[item_index])
        else:
            candidate_scores = []
            for candidate in range(len(partition_indices)):
                projected_counts = partition_counts.copy()
                projected_counts[candidate] += len(indices)
                size_error = np.mean(np.square((projected_counts - targets) / np.maximum(targets, 1.0)))
                class_error = 0.0
                if partition_class_counts is not None and target_class_counts is not None and group_class_counts is not None:
                    projected_classes = partition_class_counts.copy()
                    projected_classes[candidate] += group_class_counts
                    class_error = float(
                        np.mean(
                            np.square(
                                (projected_classes - target_class_counts)
                                / np.maximum(target_class_counts, 1.0)
                            )
                        )
                    )
                candidate_scores.append(size_error + class_error)
            partition_index = int(np.argmin(candidate_scores))
        partition_indices[partition_index].extend(indices)
        partition_counts[partition_index] += len(indices)
        if partition_class_counts is not None and group_class_counts is not None:
            partition_class_counts[partition_index] += group_class_counts

    return [sorted(indices) for indices in partition_indices]


@dataclass
class DatasetBundle:
    """Container produced by :meth:`InputDataManager.create_bundle`.

    Parameters
    ----------
    datasets:
        Training and validation data loaders in partition order.
    transform:
        Training transform used by the first dataset.
    validation_transform:
        Deterministic transform used by validation datasets.
    setting:
        Complete input metadata derived from the source data.
    """

    datasets: list[torch.utils.data.DataLoader]
    transform: MLTransform
    validation_transform: MLTransform
    setting: InputSetting
    partition_class_counts: tuple[np.ndarray, ...]


def _calculate_oversampling_weights(
    sample_class_counts: Iterable[np.ndarray],
    target_indices: Iterable[int],
    setting: OversamplingSetting,
) -> tuple[list[float], list[float], int]:
    """Return per-image target ratios, sampling weights, and empty-label count."""
    selected = list(target_indices)
    ratios: list[float] = []
    weights: list[float] = []
    empty_count = 0
    for counts in sample_class_counts:
        valid_count = int(np.sum(counts))
        if valid_count == 0:
            empty_count += 1
            ratio = 0.0
        else:
            ratio = float(np.sum(counts[selected])) / valid_count
        weight = 1.0 + (setting.maximum_multiplier - 1.0) * min(
            ratio / setting.saturation_ratio,
            1.0,
        )
        ratios.append(ratio)
        weights.append(weight)
    return ratios, weights, empty_count


class ClassBalancedMixtureSampler(torch.utils.data.Sampler[int]):
    """Draw from the full dataset or a uniformly selected target-class pool."""

    def __init__(
        self,
        num_samples: int,
        class_candidates: Iterable[Iterable[int]],
        baseline_share: float,
        generator: torch.Generator,
    ) -> None:
        self.num_samples = int(num_samples)
        self.class_candidates = tuple(tuple(int(index) for index in values) for values in class_candidates)
        self.baseline_share = float(baseline_share)
        self.generator = generator
        if self.num_samples < 1:
            raise ValueError("Class-balanced sampling requires at least one training sample.")
        if not self.class_candidates or any(not values for values in self.class_candidates):
            raise ValueError("Class-balanced sampling requires non-empty target-class candidate pools.")
        if not 0.0 <= self.baseline_share <= 1.0:
            raise ValueError("Oversampling baseline share must be between zero and one.")

    def __iter__(self):
        for _ in range(self.num_samples):
            baseline = bool(torch.rand((), generator=self.generator).item() < self.baseline_share)
            if baseline:
                yield int(torch.randint(self.num_samples, (), generator=self.generator).item())
                continue
            class_index = int(torch.randint(len(self.class_candidates), (), generator=self.generator).item())
            candidates = self.class_candidates[class_index]
            candidate_index = int(torch.randint(len(candidates), (), generator=self.generator).item())
            yield candidates[candidate_index]

    def __len__(self) -> int:
        return self.num_samples

    def expected_probabilities(self) -> np.ndarray:
        """Return the exact marginal probability assigned to every image."""
        probabilities = np.full(self.num_samples, self.baseline_share / self.num_samples, dtype=np.float64)
        class_share = (1.0 - self.baseline_share) / len(self.class_candidates)
        for candidates in self.class_candidates:
            probabilities[list(candidates)] += class_share / len(candidates)
        return probabilities


class InputDataManager:
    """
    Collects supervised image paths and builds train/validation DataLoaders.

    Normalization statistics are calculated over training-partition pixels
    after deterministic preprocessing.
    """

    def __init__(self):
        """Initialize empty path lists and class registries."""
        self._datasrc: list[tuple[Path, Path, str]] = []
        self._all_classes: list[ImageClassificationClass] = []
        self._classes: list[ImageClassificationClass] = list()

    def add_data(
        self,
        image_paths: Iterable[Path],
        label_paths: Iterable[Path],
        group_ids: Iterable[str] | None = None,
    ) -> None:
        """
        Register paired image and label file paths.

        Parameters
        ----------
        image_paths, label_paths:
            Parallel iterables of paths; each pair must refer to images of the same size.
        group_ids:
            Optional split groups parallel to ``image_paths``. Samples sharing
            an identifier cannot be divided between training and validation.
        """
        ipaths = list(image_paths)
        lpaths = list(label_paths)
        if len(ipaths) != len(lpaths):
            raise ValueError("Data and label path counts differ; pass equal-length sequences to add_data.")
        if group_ids is None:
            offset = len(self._datasrc)
            groups = [f"sample:{offset + index}" for index in range(len(ipaths))]
        else:
            groups = [str(group) for group in group_ids]
            if len(groups) != len(ipaths):
                raise ValueError("Split-group and image path counts differ.")
        self._datasrc.extend(zip(ipaths, lpaths, groups, strict=True))

    def add_classes(self, classes: Iterable[ImageClassificationClass]) -> None:
        """Register output classes used for labeling and loss weighting.

        Parameters
        ----------
        classes:
            Class definitions to append to the manager.
        """
        registered = list(classes)
        self._all_classes.extend(registered)
        self._classes.extend(item for item in registered if not item.ignore)

    def create_bundle(
        self,
        cache_manager: DiskCacheManager | None = None,
        partitioning: Iterable[float] = (0.8, 0.2),
        batch_size: int = 8,
        num_workers: int = 1,
        for_train: bool = True,
        preprocessing: PreprocessingConfig | None = None,
        random_seed: int = 42,
        oversampling: OversamplingSetting | None = None,
    ) -> DatasetBundle:
        """
        Build :class:`~rootstats.ml.container.meta.InputSetting` and DataLoaders.

        Requires at least two image/label pairs and one registered class.
        Data are split 80% train / 20% validation by independent group.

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
        random_seed:
            Seed for deterministic group allocation.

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
        if len(self._classes) < 2:
            raise ValueError("Semantic-segmentation training requires at least two non-ignored classes.")

        partitioning = tuple(float(value) for value in partitioning)
        oversampling = oversampling or OversamplingSetting()
        active_values = {item.value for item in self._classes}
        targets = list(dict.fromkeys(int(value) for value in oversampling.target_class_values))
        if oversampling.enabled:
            if not targets:
                raise ValueError("Oversampling requires at least one target class.")
            unknown_targets = sorted(set(targets) - active_values)
            if unknown_targets:
                raise ValueError(f"Oversampling target classes are not active: {unknown_targets}")
            background_value = next((item.value for item in self._classes if item.value == 0), self._classes[0].value)
            if background_value in targets:
                raise ValueError("The background class cannot be an oversampling target.")
            if oversampling.saturation_ratio <= 0.0:
                raise ValueError("Oversampling saturation ratio must be positive.")
            if oversampling.maximum_multiplier < 1.0:
                raise ValueError("Oversampling maximum multiplier must be at least one.")
            if oversampling.strategy not in {"ratio", "class_balanced_mixture"}:
                raise ValueError(f"Unsupported oversampling strategy: {oversampling.strategy}")
            if not 0.0 <= oversampling.baseline_share <= 1.0:
                raise ValueError("Oversampling baseline share must be between zero and one.")
            if oversampling.minimum_target_pixels < 1:
                raise ValueError("Oversampling minimum target pixels must be at least one.")
        preprocessing_pipeline = ImagePreprocessingPipeline(preprocessing)

        def _load_pair(
            image_path: Path,
            label_path: Path,
            group_id: str,
        ) -> tuple[SupervisedMLData, np.ndarray, np.ndarray, int, np.ndarray, str]:
            """Load one pair and calculate deterministic channel moments.

            Parameters
            ----------
            image_path, label_path:
                Paired source image and color-label paths.
            group_id:
                Split group associated with the pair.

            Returns
            -------
            tuple
                Supervised data, per-channel sum, squared sum, pixel count,
                model-class pixel counts, and a decoded-content digest.
            """
            image = load_image(image_path, use_disk_cache, cache_manager)
            label = load_label(label_path, self._all_classes, use_disk_cache, cache_manager)
            processed = preprocessing_pipeline.apply(image.data)
            if processed.ndim == 3 and processed.shape[2] == 3:
                processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
            processed = processed.astype(np.float64) / 255.0
            if processed.ndim == 2:
                processed = processed[:, :, np.newaxis]
            channel_sum = np.sum(processed, axis=(0, 1), dtype=np.float64)
            channel_square_sum = np.sum(np.square(processed), axis=(0, 1), dtype=np.float64)
            valid_label = label.data[label.data != SEGMENTATION_IGNORE_INDEX]
            class_counts = np.bincount(valid_label.astype(np.int64), minlength=len(self._classes))
            content_digest = hashlib.sha256()
            for name, value in (
                (image_path.name, image.data),
                (label_path.name, label.data),
            ):
                contiguous = np.ascontiguousarray(value)
                content_digest.update(name.encode("utf-8"))
                content_digest.update(str(contiguous.shape).encode("ascii"))
                content_digest.update(contiguous.dtype.str.encode("ascii"))
                content_digest.update(contiguous.tobytes())
            content_digest.update(group_id.encode("utf-8"))
            return (
                SupervisedMLData(image, label),
                channel_sum,
                channel_square_sum,
                processed.shape[0] * processed.shape[1],
                class_counts,
                content_digest.hexdigest(),
            )

        use_disk_cache = cache_manager is not None
        loaded_results = exec_parallel(_load_pair, self._datasrc, max_workers=4)
        loaded = [loaded_results[index] for index in range(len(self._datasrc))]
        loaded_data = [item[0] for item in loaded]
        fingerprint = hashlib.sha256()
        fixed_input = {
            "classes": [
                {
                    "id": item.id,
                    "name": item.name,
                    "value": item.value,
                    "weight": item.weight,
                    "ignore": item.ignore,
                    "color": item.color,
                }
                for item in self._all_classes
            ],
            "preprocessing": preprocessing_pipeline.config,
            "partitioning": [float(value) for value in partitioning],
            "random_seed": int(random_seed),
            "pairs": [
                {
                    "image": source[0].name,
                    "label": source[1].name,
                    "group": source[2],
                    "content": item[5],
                }
                for source, item in zip(self._datasrc, loaded, strict=True)
            ],
        }
        if oversampling.enabled:
            fixed_input["oversampling"] = {
                "enabled": True,
                "target_class_values": targets,
                "saturation_ratio": float(oversampling.saturation_ratio),
                "maximum_multiplier": float(oversampling.maximum_multiplier),
            }
            if oversampling.strategy == "class_balanced_mixture":
                fixed_input["oversampling"].update(
                    strategy=oversampling.strategy,
                    baseline_share=float(oversampling.baseline_share),
                    minimum_target_pixels=int(oversampling.minimum_target_pixels),
                )
        fingerprint.update(
            json.dumps(fixed_input, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
        )
        partitions = _partition_indices_by_group(
            [source[2] for source in self._datasrc],
            partitioning,
            random_seed,
            [item[4] for item in loaded],
        )
        training_indices = partitions[0]
        pixel_count = sum(loaded[index][3] for index in training_indices)
        channel_sum = np.sum([loaded[index][1] for index in training_indices], axis=0)
        channel_square_sum = np.sum([loaded[index][2] for index in training_indices], axis=0)
        mean = channel_sum / pixel_count
        variance = np.maximum(channel_square_sum / pixel_count - np.square(mean), 0.0)
        std = np.maximum(np.sqrt(variance), 1e-6)

        image_meta = ImageMeta(str(self._datasrc[0][0]))
        label_meta = ImageMeta(str(self._datasrc[0][1]))
        training_transform = SemanticSegmentationTransform(
            image_meta.size,
            Normalization(mean, std),
            for_train,
            preprocessing_pipeline.config,
        )
        validation_transform = SemanticSegmentationTransform(
            image_meta.size,
            Normalization(mean, std),
            False,
            preprocessing_pipeline.config,
        )

        datasets = []
        partition_class_counts = []
        value_to_index = {item.value: index for index, item in enumerate(self._classes)}
        target_indices = [value_to_index[value] for value in targets]
        for partition_index, sample_indices in enumerate(partitions):
            transform = training_transform if partition_index == 0 and for_train else validation_transform
            subset = MLDataset([loaded_data[index] for index in sample_indices], transform)
            generator = torch.Generator().manual_seed(random_seed + partition_index)
            loader_kwargs = {
                "batch_size": batch_size,
                "num_workers": num_workers,
                "pin_memory": True,
                "generator": generator,
            }
            use_oversampling = bool(for_train and partition_index == 0 and oversampling.enabled)
            if use_oversampling:
                sample_counts = [loaded[sample_index][4] for sample_index in sample_indices]
                if oversampling.strategy == "class_balanced_mixture":
                    candidate_pools = []
                    active_targets = []
                    below_minimum_counts = []
                    for target_value, target_index in zip(targets, target_indices, strict=True):
                        candidates = [
                            index
                            for index, counts in enumerate(sample_counts)
                            if int(counts[target_index]) >= oversampling.minimum_target_pixels
                        ]
                        below_minimum = sum(
                            0 < int(counts[target_index]) < oversampling.minimum_target_pixels
                            for counts in sample_counts
                        )
                        if not candidates:
                            logger.warning("Oversampling target class %s has no eligible training images and was skipped.", target_value)
                            continue
                        active_targets.append(target_value)
                        candidate_pools.append(candidates)
                        below_minimum_counts.append(below_minimum)
                        logger.info(
                            "Oversampling target class %s: eligible_images=%d below_minimum=%d",
                            target_value,
                            len(candidates),
                            below_minimum,
                        )
                        if len(candidates) <= 2:
                            logger.warning(
                                "Oversampling target class %s has only %d eligible training images; repeated draws may overfit.",
                                target_value,
                                len(candidates),
                            )
                    if not candidate_pools:
                        raise ValueError("No training images satisfy the class-balanced oversampling criteria.")
                    planned_class_draws = (
                        len(sample_indices) * (1.0 - oversampling.baseline_share) / len(candidate_pools)
                    )
                    for target_value, candidates, below_minimum in zip(
                        active_targets, candidate_pools, below_minimum_counts, strict=True
                    ):
                        logger.info(
                            "Oversampling class allocation: class=%s eligible_images=%d below_minimum=%d planned_draws=%.2f",
                            target_value, len(candidates), below_minimum, planned_class_draws,
                        )
                    sampler = ClassBalancedMixtureSampler(
                        len(sample_indices), candidate_pools, oversampling.baseline_share, generator
                    )
                    loader_kwargs["sampler"] = sampler
                    expected = sampler.expected_probabilities() * len(sample_indices)
                    logger.info(
                        "Class-balanced oversampling: targets=%s baseline_share=%.3f samples=%d "
                        "baseline_draws=%.2f expected_draws[min/mean/max]=%.3f/%.3f/%.3f",
                        active_targets,
                        oversampling.baseline_share,
                        len(sample_indices),
                        len(sample_indices) * oversampling.baseline_share,
                        float(np.min(expected)),
                        float(np.mean(expected)),
                        float(np.max(expected)),
                    )
                else:
                    ratios, weights, empty_count = _calculate_oversampling_weights(
                        sample_counts, target_indices, oversampling
                    )
                    loader_kwargs["sampler"] = torch.utils.data.WeightedRandomSampler(
                        weights,
                        num_samples=len(sample_indices),
                        replacement=True,
                        generator=generator,
                    )
                    logger.info(
                        "Ratio oversampling: targets=%s saturation=%.6f maximum=%.3f samples=%d "
                        "ratio[min/mean/max]=%.6f/%.6f/%.6f weight[min/mean/max]=%.3f/%.3f/%.3f "
                        "saturated=%d empty=%d",
                        targets, oversampling.saturation_ratio, oversampling.maximum_multiplier,
                        len(sample_indices), min(ratios), float(np.mean(ratios)), max(ratios),
                        min(weights), float(np.mean(weights)), max(weights),
                        sum(value >= oversampling.saturation_ratio for value in ratios), empty_count,
                    )
                    if empty_count:
                        logger.warning("%d training labels contain no valid pixels; their oversampling weight is 1.", empty_count)
            else:
                loader_kwargs["shuffle"] = bool(for_train and partition_index == 0)
            if num_workers > 0:
                loader_kwargs["persistent_workers"] = True
            loader = torch.utils.data.DataLoader(subset, **loader_kwargs)
            datasets.append(loader)
            partition_class_counts.append(
                np.sum([loaded[index][4] for index in sample_indices], axis=0, dtype=np.int64)
            )

        input_setting = InputSetting(
            input_data=ImageInput(len(self._datasrc), image_meta.size, image_meta.channels, image_meta.color_space, image_meta.dpi),
            supervisor_data=ImageInput(len(self._datasrc), label_meta.size, label_meta.channels, label_meta.color_space, label_meta.dpi),
            batch_size=batch_size,
            classes=self._classes,
            stats=ImageStatistics(
                [float(value) for value in mean],
                [float(value) for value in std],
            ),
            preprocessing=preprocessing_pipeline.config,
            dataset_fingerprint=fingerprint.hexdigest(),
        )

        return DatasetBundle(
            datasets,
            training_transform,
            validation_transform,
            input_setting,
            tuple(partition_class_counts),
        )


def _training_lineage(
    source: str | bytes | os.PathLike[str] | CheckPoint,
    checkpoint: CheckPoint,
    mode: TrainingStartMode,
) -> TrainingLineage:
    """Build portable parent-checkpoint provenance.

    Parameters
    ----------
    source:
        Parent checkpoint path or loaded object.
    checkpoint:
        Loaded parent checkpoint.
    mode:
        Continuation mode for the new run.

    Returns
    -------
    TrainingLineage
        Parent file name, digest, and completed epoch.
    """
    parent_name: str | None = None
    parent_digest: str | None = None
    if not isinstance(source, CheckPoint):
        source_path = Path(os.fsdecode(source))
        parent_name = source_path.name
        parent_digest = checkpoint_sha256(source_path)
    elif checkpoint.meta.result is not None:
        parent_name = Path(checkpoint.meta.result.save_as).name
    parent_epoch = checkpoint.meta.result.end_epoch if checkpoint.meta.result is not None else None
    return TrainingLineage(mode, parent_name, parent_digest, parent_epoch)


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
        self.resume_warnings: list[str] = []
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
        checkpoint_save_policy: CheckpointSavePolicy | str = CheckpointSavePolicy.best,
        checkpoint_monitor: TrainingMonitorMetric | str = TrainingMonitorMetric.mean_iou,
        checkpoint_class_value: int | None = None,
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
        checkpoint_save_policy, checkpoint_monitor, checkpoint_class_value:
            Checkpoint persistence and model-selection configuration.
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
        checkpoint_setting = CheckpointSetting(
            CheckpointSavePolicy(checkpoint_save_policy),
            TrainingMonitorMetric(checkpoint_monitor),
            checkpoint_class_value,
        )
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
                parameters=ParameterSetting(
                    optimizer=optimizer_setting,
                    lossfun=loss_setting,
                    early_stop=early_stop_setting,
                    checkpoint=checkpoint_setting,
                ),
                result=None,
                last_update_time=datetime.now(),
                lineage=TrainingLineage(TrainingStartMode.new),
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
        resume_gpu_ids = gpu_ids
        if resume_gpu_ids is None and str(resume_device).lower().startswith("cuda:"):
            try:
                resume_gpu_ids = [int(str(resume_device).split(":", 1)[1])]
            except ValueError:
                resume_gpu_ids = None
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
            gpu_ids=resume_gpu_ids,
        )
        return instance

    @classmethod
    def resume_exact(
        cls,
        out_dir: Path,
        source: str | bytes | os.PathLike[str] | CheckPoint,
        report_subscribers: Iterable[DataSubscriber] | None = None,
        *,
        device: str | None = None,
        gpu_ids: Iterable[int] | None = None,
        batch_size: int | None = None,
    ) -> TrainingConfig:
        """Restore a complete training run at a completed epoch boundary.

        Parameters
        ----------
        out_dir:
            New directory receiving continued-run outputs.
        source:
            ``resume_latest.zip`` path or a loaded checkpoint containing runtime
            state.
        report_subscribers:
            Progress subscribers for the continued run.
        device, gpu_ids, batch_size:
            Runtime-only overrides allowed during exact continuation.

        Returns
        -------
        TrainingConfig
            Strict exact-continuation configuration.

        Raises
        ------
        ValueError
            If runtime state, completed results, input metadata, or a resumable
            stop condition is missing.
        """
        if isinstance(source, CheckPoint):
            checkpoint = source
        else:
            inspection = CheckPoint.inspect(os.fsdecode(source))
            if not inspection.exact_resume_available:
                raise ValueError(f"Checkpoint cannot resume exactly: {inspection.exact_resume_reason}")
            checkpoint = CheckPoint.load_from(
                source,
                device="cpu",
                load_training_state=True,
            )
        runtime_state = checkpoint.training_state
        if runtime_state is None:
            raise ValueError("The checkpoint does not contain exact-continuation runtime state.")
        if checkpoint.meta.result is None:
            raise ValueError("The checkpoint does not contain a completed epoch.")
        if runtime_state.stop_reason == "early_stopping":
            raise ValueError("A run that reached early stopping must use weights-only additional training.")
        if checkpoint.meta.input is None or checkpoint.meta.input.options is None:
            raise ValueError("The checkpoint does not contain complete input settings.")
        if checkpoint.meta.input.dataset_fingerprint is None:
            raise ValueError("The checkpoint does not contain a dataset fingerprint.")
        if runtime_state.dataset_fingerprint != checkpoint.meta.input.dataset_fingerprint:
            raise ValueError("Checkpoint runtime state and metadata use different dataset fingerprints.")
        if runtime_state.completed_epoch != checkpoint.meta.result.end_epoch:
            raise ValueError("Checkpoint runtime state and metadata use different completed epochs.")

        meta = deepcopy(checkpoint.meta)
        resume_device = meta.device if device is None else device
        meta.device = str(resume_device)
        resume_gpu_ids = gpu_ids
        if resume_gpu_ids is None and str(resume_device).lower().startswith("cuda:"):
            try:
                resume_gpu_ids = [int(str(resume_device).split(":", 1)[1])]
            except ValueError:
                resume_gpu_ids = None
        if batch_size is not None:
            meta.input.batch_size = int(batch_size)
        meta.lineage = _training_lineage(source, checkpoint, TrainingStartMode.exact_resume)
        meta.last_update_time = datetime.now()
        admin = TrainingCheckpointAdmin(
            out_dir,
            device=str(resume_device),
            training_type=meta.type,
            training_genre=meta.task,
        )
        admin.load_for_resume(checkpoint, require_runtime_state=True)
        return cls(
            meta,
            admin,
            report_subscribers=report_subscribers,
            gpu_ids=resume_gpu_ids,
        )

    @classmethod
    def create_from_checkpoint(
        cls,
        out_dir: Path,
        source: str | bytes | os.PathLike[str] | CheckPoint,
        report_subscribers: Iterable[DataSubscriber] | None = None,
        *,
        device: str | None = None,
        gpu_ids: Iterable[int] | None = None,
        batch_size: int | None = None,
    ) -> TrainingConfig:
        """Create a new run initialized from checkpoint model weights.

        Optimizer, scheduler, selection, early-stopping, epoch, and random states
        are not restored. The caller may replace non-architectural training
        settings before creating a runner.

        Parameters
        ----------
        out_dir:
            Directory receiving the new run.
        source:
            Model checkpoint path or loaded object.
        report_subscribers:
            Progress subscribers for the new run.
        device, gpu_ids, batch_size:
            Optional runtime overrides.

        Returns
        -------
        TrainingConfig
            Weights-only warm-start configuration with epoch numbering reset.
        """
        checkpoint = (
            source
            if isinstance(source, CheckPoint)
            else CheckPoint.load_from(source, device="cpu")
        )
        if checkpoint.meta.input is None or checkpoint.meta.input.options is None:
            raise ValueError("The checkpoint does not contain complete input settings.")
        meta = deepcopy(checkpoint.meta)
        warm_device = meta.device if device is None else device
        meta.device = str(warm_device)
        warm_gpu_ids = gpu_ids
        if warm_gpu_ids is None and str(warm_device).lower().startswith("cuda:"):
            try:
                warm_gpu_ids = [int(str(warm_device).split(":", 1)[1])]
            except ValueError:
                warm_gpu_ids = None
        if batch_size is not None:
            meta.input.batch_size = int(batch_size)
        meta.result = None
        meta.resume = None
        meta.lineage = _training_lineage(source, checkpoint, TrainingStartMode.warm_start)
        meta.last_update_time = datetime.now()
        admin = TrainingCheckpointAdmin(
            out_dir,
            device=str(warm_device),
            training_type=meta.type,
            training_genre=meta.task,
        )
        admin.load_weights(checkpoint)
        return cls(
            meta,
            admin,
            report_subscribers=report_subscribers,
            gpu_ids=warm_gpu_ids,
        )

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

    def set_checkpoint_setting(
        self,
        save_policy: CheckpointSavePolicy | str = CheckpointSavePolicy.best,
        monitor: TrainingMonitorMetric | str = TrainingMonitorMetric.mean_iou,
        class_value: int | None = None,
    ) -> None:
        """Replace checkpoint persistence and model-selection settings.

        Parameters
        ----------
        save_policy:
            Save every epoch or only newly best epochs.
        monitor:
            Validation value used for ranking and early stopping.
        class_value:
            Project class value required by class-specific monitors.
        """
        self.meta.parameters.checkpoint = CheckpointSetting(
            CheckpointSavePolicy(save_policy),
            TrainingMonitorMetric(monitor),
            class_value,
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
    expected_input = config.meta.input
    if expected_input is None:
        raise ValueError("Training input settings are missing.")
    input_options = expected_input.options
    if input_options is None:
        raise ValueError("Training input options are missing.")
    start_mode = config.meta.lineage.start_mode
    expected_fingerprint = expected_input.dataset_fingerprint
    expected_class_values = [item.value for item in expected_input.classes or []]
    np.random.seed(input_options.split_seed)
    torch.manual_seed(input_options.split_seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(input_options.split_seed)
    cache_manager = DiskCacheManager(input_options.cache_dir, True) if input_options.use_cache else None
    bundle = input_.create_bundle(
        cache_manager=cache_manager,
        partitioning=[1.0 - input_options.validation_ratio, input_options.validation_ratio],
        batch_size=config.meta.input.batch_size,
        num_workers=input_options.num_loader_workers,
        for_train=True,
        preprocessing=config.meta.input.preprocessing,
        random_seed=input_options.split_seed,
        oversampling=input_options.oversampling,
    )
    bundle.setting.options = input_options
    if start_mode is TrainingStartMode.exact_resume:
        runtime_state = config.checkpoint_admin.runtime_state
        if runtime_state is None:
            raise ValueError("Exact continuation requires a loaded runtime state.")
        if expected_fingerprint is None or bundle.setting.dataset_fingerprint != expected_fingerprint:
            raise ValueError(
                "The current images, labels, classes, preprocessing, or split settings differ from the continuation checkpoint."
            )
        if runtime_state.dataset_fingerprint != bundle.setting.dataset_fingerprint:
            raise ValueError("Runtime-state dataset fingerprint does not match the current training input.")
    elif start_mode is TrainingStartMode.warm_start:
        current_class_values = [item.value for item in bundle.setting.classes or []]
        if current_class_values != expected_class_values:
            raise ValueError(
                "Warm-start training requires the same ordered active class values as the checkpoint."
            )
    config.meta.input = bundle.setting

    checkpoint_setting = config.meta.parameters.checkpoint
    if checkpoint_setting.monitor in (TrainingMonitorMetric.class_iou, TrainingMonitorMetric.class_f1):
        class_index = next(
            (
                index
                for index, item in enumerate(config.meta.input.classes)
                if item.value == checkpoint_setting.class_value
            ),
            None,
        )
        if class_index is None:
            raise ValueError("The selected checkpoint-monitor class is not an active training class.")
        if int(bundle.partition_class_counts[1][class_index]) <= 0:
            raise ValueError(
                f"Class {checkpoint_setting.class_value} is not present in the validation data."
            )

    device = resolve_compute_device(config.meta.device, config.gpu_ids)
    config.meta.device = str(device)
    construction_setting = config.meta.model
    if config.checkpoint_admin.weight_source is not None and construction_setting.architecture.get("pretrained_backbone", False):
        construction_architecture = dict(construction_setting.architecture)
        construction_architecture["pretrained_backbone"] = False
        construction_setting = ModelSetting(construction_setting.model, construction_architecture)
    model = _create_model(construction_setting, config.meta.input, str(device))
    if len(config.gpu_ids) > 1 and device.type == "cuda":
        model = nn.DataParallel(model, device_ids=list(config.gpu_ids), output_device=device.index)
    optimizer = _create_optimizer(config.meta.parameters.optimizer, model)
    scheduler = _create_scheduler(config.meta.parameters.optimizer.scheduler, optimizer)
    lossfn = _create_lossfn(config.meta.parameters.lossfun, config.meta.device)

    preserve_constructor_weights = (
        config.meta.model.architecture.get("backbone_type") != "xception"
        and bool(config.meta.model.architecture.get("pretrained_backbone", False))
    )
    _load_model(config.checkpoint_admin, model, initialize=not preserve_constructor_weights)

    trainer = ImageClassificationTrainer()
    trainer.setup(model, lossfn, optimizer, scheduler, device=device)
    runtime_state = config.checkpoint_admin.runtime_state
    if start_mode is TrainingStartMode.exact_resume:
        assert runtime_state is not None
        config.resume_warnings = restore_training_runtime_state(
            runtime_state,
            trainer,
            bundle.datasets,
        )
    hooks = StandardTrainingTrainerHooks(
        config.checkpoint_admin,
        config.publisher,
        config.meta.input.classes,
        training_meta=config.meta,
        dataloaders=bundle.datasets,
    )
    hooks.attach(trainer)
    runner_cnf = TrainingRunnerConfig(
        trainer=trainer,
        training_dataloader=bundle.datasets[0],
        validation_dataloader=bundle.datasets[1],
        stop_token=StopToken(),
        early_stop_setting=config.meta.parameters.early_stop,
        validation_evaluator=hooks.evaluate_validation,
        monitor_mode=hooks.monitor_mode,
        initial_best_score=hooks.initial_best_score,
        initial_adviser_state=(runtime_state.adviser_state if start_mode is TrainingStartMode.exact_resume else None),
    )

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
        Model factory identifier: ``"deeplabv3+"``, ``"unet"``, or ``"vit"``.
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
            backbone_type=str(architecture.get("backbone_type", "xception")),
            mid_layers=int(architecture.get("mid_layer_num", 16)),
            mid_stride=int(architecture.get("mid_layer_scale", 16)),
            normalization=str(architecture.get("normalization", "group")),
            activation=str(architecture.get("activation", "relu")),
            pretrained_backbone=bool(architecture.get("pretrained_backbone", False)),
            context_module=str(architecture.get("context_module", "aspp")),
        )
    if model_name == "unet":
        return UNet(
            num_classes=num_classes,
            base_channels=int(architecture["base_channels"]),
            depth=int(architecture["depth"]),
            normalization=str(architecture["normalization"]),
            activation=str(architecture["activation"]),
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
        completed.setdefault("backbone_type", "xception")
        completed.setdefault("pretrained_backbone", False)
        if completed["backbone_type"] == "xception":
            completed["pretrained_backbone"] = False
        completed.setdefault("normalization", "group")
        completed.setdefault("activation", "relu")
        completed.setdefault("context_module", "aspp")
        completed["context_module"] = str(completed["context_module"]).lower()
        if completed["context_module"] not in {"aspp", "ksaspp"}:
            raise ValueError(f"Unsupported DeepLabV3+ context module: {completed['context_module']}")
    elif model_name == "vit":
        completed.setdefault("image_size", 224)
    elif model_name == "unet":
        completed.setdefault("base_channels", 64)
        completed.setdefault("depth", 4)
        completed.setdefault("normalization", "none")
        completed.setdefault("activation", "relu")
        completed["base_channels"] = int(completed["base_channels"])
        completed["depth"] = int(completed["depth"])
        completed["normalization"] = str(completed["normalization"]).lower()
        completed["activation"] = str(completed["activation"]).lower()
        if not 1 <= completed["base_channels"] <= 512:
            raise ValueError("U-Net base_channels must be between one and 512.")
        if not 2 <= completed["depth"] <= 5:
            raise ValueError("U-Net depth must be between two and five.")
        if completed["normalization"] not in {"none", "batch", "group", "instance"}:
            raise ValueError(f"Unsupported U-Net normalization: {completed['normalization']}")
        if completed["activation"] not in {"relu", "leaky_relu", "gelu", "prelu", "tanh", "tanhexp"}:
            raise ValueError(f"Unsupported U-Net activation: {completed['activation']}")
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


def recommended_semantic_segmentation_training_settings(model_name: str = "deeplabv3+") -> dict[str, Any]:
    """Return UI-independent recommended settings for a new training run.

    Parameters
    ----------
    model_name:
        Supported segmentation architecture identifier.

    Returns
    -------
    dict[str, Any]
        Architecture, preprocessing, runtime, optimizer, scheduler, and
        early-stopping settings accepted by :class:`TrainingConfig`.
    """
    gpu_ids = [index for index, _name in available_gpu_devices()]
    return {
        "model_name": model_name,
        "architecture": complete_model_architecture(model_name, {}),
        "preprocessing": recommended_preprocessing_config(),
        "batch_size": 4,
        "num_workers": 0,
        "validation_ratio": 0.2,
        "split_seed": 42,
        "oversampling": {
            "enabled": False,
            "strategy": "class_balanced_mixture",
            "target_class_values": [],
            "saturation_ratio": 0.05,
            "maximum_multiplier": 3.0,
            "baseline_share": 0.5,
            "minimum_target_pixels": 1,
        },
        "device": "cuda" if gpu_ids else "cpu",
        "gpu_ids": gpu_ids[:1],
        "optimizer_method": "AdamW",
        "optimizer_options": {"lr": 3e-4, "weight_decay": 1e-4},
        "scheduler_method": "CosineAnnealingLR",
        "scheduler_options": {"T_max": 50},
        "enable_earlystop": True,
        "earlystop_patience": 10,
        "earlystop_delta": 0.0,
        "checkpoint_save_policy": CheckpointSavePolicy.best.value,
        "checkpoint_monitor": TrainingMonitorMetric.mean_iou.value,
        "checkpoint_class_value": None,
    }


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

    Supported ``config.model`` values: ``"deeplabv3+"``, ``"unet"``, ``"vit"``.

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
                        "weight_decay": config.options.get("weight_decay", 1e-4),
                    },
                ],
                lr=config.options.get("lr", 3e-4),
                weight_decay=config.options.get("weight_decay", 1e-4),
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
            lossfn = nn.CrossEntropyLoss(
                weight=torch.tensor(config.weight, device=device, dtype=torch.float32),
                ignore_index=SEGMENTATION_IGNORE_INDEX,
            )

        case _:
            raise ValueError(f"Unsupported loss function: {loss_name}")

    return lossfn


def _load_model(
    checkpoint_admin: TrainingCheckpointAdmin,
    model: nn.Module,
    *,
    initialize: bool = True,
) -> None:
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
    initialize:
        Whether to apply RootStats initialization when no resume checkpoint is
        present. Disable this to preserve pretrained constructor weights.
    """
    if checkpoint_admin.weight_source:
        target = model.module if isinstance(model, nn.DataParallel) else model
        target.load_state_dict(checkpoint_admin.weight_source.params, strict=True, assign=False)
    elif initialize:
        init_weight(model)
