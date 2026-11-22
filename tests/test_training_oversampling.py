import cv2
import numpy as np
import torch

from rootstats.ml.container.data import ImageClassificationClass
from rootstats.ml.container.meta import OversamplingSetting
from rootstats.ml.run.builder import (
    ClassBalancedMixtureSampler,
    InputDataManager,
    _calculate_oversampling_weights,
)


def test_oversampling_weights_use_sum_of_selected_classes_and_cap():
    setting = OversamplingSetting(True, [1, 2], 0.05, 3.0)
    counts = [
        np.array([100, 0, 0]),
        np.array([95, 2, 3]),
        np.array([90, 5, 5]),
        np.array([0, 0, 0]),
    ]

    ratios, weights, empty_count = _calculate_oversampling_weights(counts, [1, 2], setting)

    assert ratios == [0.0, 0.05, 0.1, 0.0]
    assert weights == [1.0, 3.0, 3.0, 1.0]
    assert empty_count == 1


def test_oversampling_weight_interpolates_linearly():
    setting = OversamplingSetting(True, [1], 0.05, 3.0)

    _ratios, weights, _empty_count = _calculate_oversampling_weights(
        [np.array([975, 25])], [1], setting
    )

    assert weights == [2.0]


def test_weighted_sampler_keeps_epoch_length_and_is_deterministic():
    weights = [1.0, 2.0, 3.0]
    first = torch.utils.data.WeightedRandomSampler(
        weights, num_samples=3, replacement=True, generator=torch.Generator().manual_seed(42)
    )
    second = torch.utils.data.WeightedRandomSampler(
        weights, num_samples=3, replacement=True, generator=torch.Generator().manual_seed(42)
    )

    assert list(first) == list(second)
    assert len(first) == 3


def test_class_balanced_mixture_has_uniform_class_slots_and_baseline():
    sampler = ClassBalancedMixtureSampler(
        100,
        [range(50), range(50, 60), range(60, 62)],
        0.5,
        torch.Generator().manual_seed(1),
    )

    probabilities = sampler.expected_probabilities()

    assert np.isclose(probabilities.sum(), 1.0)
    assert np.isclose(probabilities[:50].sum() - 0.25, 1 / 6)
    assert np.isclose(probabilities[50:60].sum() - 0.05, 1 / 6)
    assert np.isclose(probabilities[60:62].sum() - 0.01, 1 / 6)
    assert probabilities[60] > 1 / 100


def test_class_balanced_mixture_is_deterministic_and_keeps_epoch_length():
    first = ClassBalancedMixtureSampler(20, [[0, 1], [2]], 0.5, torch.Generator().manual_seed(42))
    second = ClassBalancedMixtureSampler(20, [[0, 1], [2]], 0.5, torch.Generator().manual_seed(42))

    assert list(first) == list(second)
    assert len(first) == 20


def test_class_balanced_mixture_continues_from_restored_generator_state():
    generator = torch.Generator().manual_seed(91)
    first = ClassBalancedMixtureSampler(8, [[0, 1], [2]], 0.5, generator)
    list(first)
    saved_state = generator.get_state()
    expected = list(ClassBalancedMixtureSampler(8, [[0, 1], [2]], 0.5, generator))

    restored_generator = torch.Generator()
    restored_generator.set_state(saved_state)
    actual = list(ClassBalancedMixtureSampler(8, [[0, 1], [2]], 0.5, restored_generator))

    assert actual == expected


def test_oversampling_is_applied_only_to_training_partition(tmp_path):
    image_paths = []
    label_paths = []
    for index in range(4):
        image_path = tmp_path / f"image_{index}.png"
        label_path = tmp_path / f"label_{index}.png"
        image = np.full((10, 10, 3), index * 10, dtype=np.uint8)
        label = np.zeros((10, 10, 3), dtype=np.uint8)
        label[: index + 1] = (0, 0, 255)
        assert cv2.imwrite(str(image_path), image)
        assert cv2.imwrite(str(label_path), label)
        image_paths.append(image_path)
        label_paths.append(label_path)

    manager = InputDataManager()
    manager.add_data(image_paths, label_paths)
    manager.add_classes(
        [
            ImageClassificationClass(0, "background", 0, 1.0, False, "#000000"),
            ImageClassificationClass(1, "target", 1, 1.0, False, "#FF0000"),
        ]
    )
    bundle = manager.create_bundle(
        partitioning=(0.75, 0.25),
        num_workers=0,
        random_seed=7,
        oversampling=OversamplingSetting(True, [1], 0.05, 3.0),
    )

    assert isinstance(bundle.datasets[0].sampler, torch.utils.data.WeightedRandomSampler)
    assert len(bundle.datasets[0].sampler) == len(bundle.datasets[0].dataset)
    assert isinstance(bundle.datasets[1].sampler, torch.utils.data.SequentialSampler)


def test_class_balanced_strategy_uses_only_images_meeting_minimum_pixels(tmp_path):
    image_paths = []
    label_paths = []
    for index, rows in enumerate((0, 1, 2, 3, 4, 5)):
        image_path = tmp_path / f"balanced_image_{index}.png"
        label_path = tmp_path / f"balanced_label_{index}.png"
        image = np.full((10, 10, 3), index * 10, dtype=np.uint8)
        label = np.zeros((10, 10, 3), dtype=np.uint8)
        label[:rows] = (0, 0, 255)
        assert cv2.imwrite(str(image_path), image)
        assert cv2.imwrite(str(label_path), label)
        image_paths.append(image_path)
        label_paths.append(label_path)

    manager = InputDataManager()
    manager.add_data(image_paths, label_paths)
    manager.add_classes(
        [
            ImageClassificationClass(0, "background", 0, 1.0, False, "#000000"),
            ImageClassificationClass(1, "target", 1, 1.0, False, "#FF0000"),
        ]
    )
    setting = OversamplingSetting(
        enabled=True,
        target_class_values=[1],
        strategy="class_balanced_mixture",
        baseline_share=0.5,
        minimum_target_pixels=30,
    )
    bundle = manager.create_bundle(
        partitioning=(5 / 6, 1 / 6), num_workers=0, random_seed=3, oversampling=setting
    )

    sampler = bundle.datasets[0].sampler
    assert isinstance(sampler, ClassBalancedMixtureSampler)
    assert all(len(pool) > 0 for pool in sampler.class_candidates)
    assert len(sampler) == len(bundle.datasets[0].dataset)
