from __future__ import annotations

import numpy as np

from tools.clean_segmentation_labels import (
    clean_label_array,
    nearest_color_labels,
    remove_small_components,
    restore_missing_green_outline,
)


def test_nearest_color_mapping_corrects_jpg_like_color_drift() -> None:
    colors = ((0, 0, 0), (255, 0, 0), (0, 0, 255), (0, 255, 0), (255, 255, 255))
    image = np.array([[(8, 4, 3), (248, 12, 9), (7, 5, 245), (4, 249, 8), (247, 246, 250)]], dtype=np.uint8)
    assert np.array_equal(nearest_color_labels(image, colors), [[0, 1, 2, 3, 4]])


def test_components_of_eight_or_fewer_are_removed_with_eight_connectivity() -> None:
    labels = np.zeros((7, 9), dtype=np.uint8)
    labels[0:2, 0:4] = 1  # 8 pixels: removed
    labels[3:6, 3:7] = 2  # 12 pixels: retained
    labels[6, 8] = 3       # one pixel: removed
    labels[1, 7] = 4
    labels[2, 8] = 4       # diagonal connection: 2 pixels, removed as one component
    cleaned = remove_small_components(labels)
    assert cleaned[0, 0] == 0
    assert cleaned[4, 4] == 2
    assert cleaned[6, 8] == 0
    assert cleaned[1, 7] == 0 and cleaned[2, 8] == 0


def test_component_area_combines_touching_foreground_classes() -> None:
    labels = np.zeros((5, 6), dtype=np.uint8)
    labels[1:4, 1:3] = 1
    labels[1:4, 3:5] = 2
    # Twelve connected foreground pixels are retained as one component.
    cleaned = remove_small_components(labels)
    assert np.array_equal(cleaned[2, 1:5], [1, 1, 2, 2])

    labels = np.zeros((4, 5), dtype=np.uint8)
    labels[1, 1:3] = 1
    labels[1, 3] = 2
    # The three-pixel mixed-color component is removed together.
    cleaned = remove_small_components(labels)
    assert not np.any(cleaned[1, 1:4])


def test_missing_green_gets_red_outline_replacement() -> None:
    labels = np.zeros((7, 7), dtype=np.uint8)
    labels[2:5, 2:5] = 1
    repaired = restore_missing_green_outline(labels)
    expected = np.zeros_like(labels)
    expected[2:5, 2:5] = [[3, 3, 3], [3, 1, 3], [3, 3, 3]]
    assert np.array_equal(repaired, expected)


def test_existing_green_disables_outline_repair_and_red_edge_is_outline() -> None:
    labels = np.zeros((3, 4), dtype=np.uint8)
    labels[0:2, 0:2] = 1
    repaired = restore_missing_green_outline(labels)
    assert repaired[0, 0] == 1
    assert repaired[0, 1] == 3
    labels[2, 3] = 3
    assert np.array_equal(restore_missing_green_outline(labels), labels)


def test_clean_label_array_quantizes_before_filtering() -> None:
    image = np.zeros((6, 7, 3), dtype=np.uint8)
    image[:, :] = (250, 3, 5)
    image[0, 0] = (0, 0, 0)
    result = clean_label_array(image)
    assert result[0, 0] == 0
    assert result[3, 3] == 1
    assert result[1, 1] == 3
    assert result.dtype == np.uint8
