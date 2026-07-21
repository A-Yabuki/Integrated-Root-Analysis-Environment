from pathlib import Path

import cv2
import numpy as np
import pytest

from rootstats.ml.run.prediction_export import export_segmentation_predictions


def _read_png(path: Path, flags: int) -> np.ndarray:
    return cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)


def test_export_predictions_writes_color_and_class_id_subdirectories(tmp_path: Path) -> None:
    mask = np.array([[0, 2], [2, 0]], dtype=np.uint8)

    result = export_segmentation_predictions(
        [("sample.jpg", mask)],
        tmp_path,
        image_format="both",
        class_colors={0: (0, 0, 0), 2: (10, 20, 30)},
    )

    assert result.image_count == 1
    assert result.files == (tmp_path / "class_id" / "sample.png", tmp_path / "color" / "sample.png")
    assert np.array_equal(_read_png(result.files[0], cv2.IMREAD_UNCHANGED), mask)
    assert np.array_equal(
        _read_png(result.files[1], cv2.IMREAD_COLOR),
        np.array([[[0, 0, 0], [10, 20, 30]], [[10, 20, 30], [0, 0, 0]]], dtype=np.uint8),
    )


def test_export_predictions_does_not_overwrite_by_default(tmp_path: Path) -> None:
    prediction = [("sample.jpg", np.zeros((2, 2), dtype=np.uint8))]
    colors = {0: (0, 0, 0)}
    export_segmentation_predictions(prediction, tmp_path, class_colors=colors)

    with pytest.raises(FileExistsError, match="already exists"):
        export_segmentation_predictions(prediction, tmp_path, class_colors=colors)


def test_export_predictions_can_overwrite_explicitly(tmp_path: Path) -> None:
    colors = {0: (0, 0, 0), 1: (255, 255, 255)}
    export_segmentation_predictions([("sample.jpg", np.zeros((2, 2), dtype=np.uint8))], tmp_path, class_colors=colors)

    export_segmentation_predictions(
        [("sample.jpg", np.ones((2, 2), dtype=np.uint8))],
        tmp_path,
        class_colors=colors,
        overwrite=True,
    )

    output = _read_png(tmp_path / "color" / "sample.png", cv2.IMREAD_COLOR)
    assert np.all(output == 255)
