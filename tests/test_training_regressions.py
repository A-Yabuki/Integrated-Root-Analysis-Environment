from pathlib import Path

import numpy as np
import torch

from rootstats.ml.container.data import (
    SEGMENTATION_IGNORE_INDEX,
    ImageClassificationClass,
    Normalization,
    SemanticSegmentationTransform,
)
from rootstats.ml.run.builder import _partition_indices_by_group, load_label
from rootstats.ml.run.trainer import Trainer


def test_group_partition_is_deterministic_and_keeps_groups_together() -> None:
    groups = ["plant-a", "plant-a", "plant-b", "plant-b", "plant-c", "plant-d"]

    first = _partition_indices_by_group(groups, (0.8, 0.2), random_seed=42)
    second = _partition_indices_by_group(groups, (0.8, 0.2), random_seed=42)

    assert first == second
    assert sorted(first[0] + first[1]) == list(range(len(groups)))
    for group in set(groups):
        locations = {
            partition_index
            for partition_index, indices in enumerate(first)
            if any(groups[index] == group for index in indices)
        }
        assert len(locations) == 1


def test_group_partition_spreads_rare_classes_when_groups_allow_it() -> None:
    groups = [f"plant-{index}" for index in range(6)]
    class_counts = [
        [100, 10],
        [100, 10],
        [100, 0],
        [100, 0],
        [100, 0],
        [100, 0],
    ]

    partitions = _partition_indices_by_group(
        groups,
        (0.8, 0.2),
        random_seed=42,
        sample_class_counts=class_counts,
    )

    assert all(any(class_counts[index][1] > 0 for index in partition) for partition in partitions)


def test_label_loader_maps_active_classes_to_contiguous_indices(monkeypatch) -> None:
    raw = np.zeros((2, 3, 3), dtype=np.uint8)
    raw[:, 0] = (0, 0, 255)
    raw[:, 1] = (0, 255, 0)
    raw[:, 2] = (255, 0, 0)
    monkeypatch.setattr("rootstats.ml.run.builder.cv2ext.imread", lambda *_args, **_kwargs: raw)
    classes = [
        ImageClassificationClass(1, "background", 10, 1, False, "#ff0000"),
        ImageClassificationClass(2, "ignored", 20, 1, True, "#00ff00"),
        ImageClassificationClass(3, "root", 99, 1, False, "#0000ff"),
    ]

    label = load_label(Path("unused.png"), classes, use_disk_cache=False).data

    np.testing.assert_array_equal(
        label,
        np.asarray(
            [
                [0, SEGMENTATION_IGNORE_INDEX, 1],
                [0, SEGMENTATION_IGNORE_INDEX, 1],
            ]
        ),
    )


def test_validation_transform_uses_height_width_order_and_is_deterministic() -> None:
    image = np.zeros((4, 6, 3), dtype=np.uint8)
    image[:, :3] = 255
    label = np.zeros((4, 6), dtype=np.int64)
    label[:, 3:] = 1
    transform = SemanticSegmentationTransform(
        (5, 2),
        Normalization(np.zeros(3), np.ones(3)),
        train=False,
    )

    first_image, first_label = transform.transform(image, label)
    second_image, second_label = transform.transform(image, label)

    assert first_image.shape == (3, 2, 5)
    assert first_label.shape == (2, 5)
    assert torch.equal(first_image, second_image)
    assert torch.equal(first_label, second_label)


def test_adviser_respects_minimum_improvement_delta() -> None:
    adviser = Trainer.Adviser(patience=2, delta=0.05)

    adviser(1.0, 1.0, torch.nn.Identity())
    adviser(1.0, 0.98, torch.nn.Identity())

    assert adviser.best_score_updated is False
    assert adviser.counter == 1
