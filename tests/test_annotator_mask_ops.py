import numpy as np

from annotator.mask_ops import paint_disk, paint_line


def test_paint_disk_preserves_discrete_class_values() -> None:
    mask = np.zeros((31, 31), dtype=np.uint8)

    paint_disk(mask, center=(15, 15), radius=8, value=2)

    assert set(np.unique(mask)) == {0, 2}


def test_paint_line_preserves_discrete_class_values() -> None:
    mask = np.zeros((31, 31), dtype=np.uint8)

    paint_line(mask, start=(3, 3), end=(27, 27), radius=4, value=3)

    assert set(np.unique(mask)) == {0, 3}
