import cv2
import numpy as np

from rootstats.img.colour import clahe
from rootstats.img.preprocessing import (
    ImagePreprocessingPipeline,
    apply_preprocessing,
    recommended_preprocessing_config,
)


def _color_gradient() -> np.ndarray:
    """Create a low-contrast color image suitable for preprocessing tests."""
    horizontal = np.linspace(70, 150, 96, dtype=np.uint8)
    base = np.tile(horizontal, (64, 1))
    return np.dstack(
        (
            np.clip(base + 20, 0, 255),
            base,
            np.clip(base - 20, 0, 255),
        )
    ).astype(np.uint8)


def test_clahe_changes_luminance_without_processing_bgr_channels_independently() -> None:
    source = _color_gradient()

    result = clahe(source, clip_limit=2.0, tile_grid_size=(8, 8))

    source_lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB).astype(np.int16)
    result_lab = cv2.cvtColor(result, cv2.COLOR_BGR2LAB).astype(np.int16)
    assert result.shape == source.shape
    assert result.dtype == np.uint8
    assert np.array_equal(source, _color_gradient())
    assert not np.array_equal(result_lab[:, :, 0], source_lab[:, :, 0])
    assert np.mean(np.abs(result_lab[:, :, 1:] - source_lab[:, :, 1:])) < 2.0


def test_pipeline_applies_enabled_steps_in_order_and_does_not_mutate_source() -> None:
    source = _color_gradient()
    original = source.copy()
    config = [
        {
            "name": "brightness_contrast",
            "enabled": True,
            "options": {"contrast": 1.1, "brightness": 8},
        },
        {"name": "gamma", "enabled": False, "options": {"gamma": 0.5}},
        {"name": "gaussian_blur", "enabled": True, "options": {"kernel_size": 3, "sigma": 0.0}},
    ]

    expected_adjusted = np.clip(source.astype(np.float32) * 1.1 + 8, 0, 255).astype(np.uint8)
    expected = cv2.GaussianBlur(expected_adjusted, (3, 3), 0.0)
    result = apply_preprocessing(source, config)

    assert np.array_equal(result, expected)
    assert np.array_equal(source, original)


def test_pipeline_configuration_is_validated_and_detached() -> None:
    config = recommended_preprocessing_config()
    pipeline = ImagePreprocessingPipeline(config)

    config[0]["options"]["clip_limit"] = 10.0
    exported = pipeline.config
    exported[0]["enabled"] = False

    assert pipeline.config[0]["name"] == "clahe"
    assert pipeline.config[0]["enabled"] is True
    assert pipeline.config[0]["options"]["clip_limit"] == 2.0
