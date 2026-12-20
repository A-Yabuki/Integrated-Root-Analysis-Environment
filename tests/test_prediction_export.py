import json
from pathlib import Path

import cv2
import numpy as np
import pytest

from rootstats.ml.run.inference import SegmentationInferenceResult
from rootstats.ml.run.prediction_export import export_segmentation_predictions, export_segmentation_probabilities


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


def _probability_result() -> SegmentationInferenceResult:
    probabilities = np.array(
        [
            [[0.75, 0.25], [0.5, 0.0]],
            [[0.25, 0.75], [0.5, 1.0]],
        ],
        dtype=np.float32,
    )
    return SegmentationInferenceResult(
        prediction=np.array([[0, 4], [0, 4]], dtype=np.uint8),
        probabilities=probabilities,
        class_values=(0, 4),
        source_shape=(2, 2),
    )


def test_export_probabilities_writes_npz_png16_and_manifest(tmp_path: Path) -> None:
    result = export_segmentation_probabilities(
        [("sample.jpg", _probability_result())],
        tmp_path,
        output_format="both",
        class_names={0: "background", 4: "root"},
        model_name="model.zip",
    )

    npz_path = tmp_path / "npz" / "sample.npz"
    png_path = tmp_path / "png16" / "class_4" / "sample.png"
    with np.load(npz_path) as archive:
        assert archive["probabilities"].dtype == np.float32
        assert np.array_equal(archive["class_values"], np.array([0, 4]))
        assert np.allclose(archive["probabilities"], _probability_result().probability_maps())
    expected_png = np.rint(_probability_result().probability_map(4) * 65535.0).astype(np.uint16)
    assert np.array_equal(_read_png(png_path, cv2.IMREAD_UNCHANGED), expected_png)
    manifest = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    assert manifest["model"] == "model.zip"
    assert manifest["probability"] == "softmax_uncalibrated"
    assert manifest["classes"] == [{"value": 0, "name": "background"}, {"value": 4, "name": "root"}]
    assert result.image_count == 1


def test_export_probabilities_can_select_one_class(tmp_path: Path) -> None:
    export_segmentation_probabilities(
        [("sample.jpg", _probability_result())],
        tmp_path,
        class_values=[4],
        output_format="npz",
    )

    with np.load(tmp_path / "npz" / "sample.npz") as archive:
        assert archive["probabilities"].shape == (1, 2, 2)
        assert np.array_equal(archive["class_values"], np.array([4]))


def test_export_probabilities_does_not_overwrite_manifest_by_default(tmp_path: Path) -> None:
    predictions = [("sample.jpg", _probability_result())]
    export_segmentation_probabilities(predictions, tmp_path, output_format="npz")

    with pytest.raises(FileExistsError, match="already exists"):
        export_segmentation_probabilities(predictions, tmp_path, output_format="npz")
