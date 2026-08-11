"""Tests for seeded probability-field segmentation refinement."""

from __future__ import annotations

import numpy as np

from rootstats.analysis.core import SpatialCalibration
from rootstats.ml.run.inference import SegmentationInferenceResult
from rootstats.ml.run.probability_refinement import (
    ClassProbabilityRefinementSetting,
    ProbabilityFieldRefinementSettings,
    RefinementTuningSample,
    probability_refinement_digest,
    propose_probability_refinement_settings,
    refine_segmentation_probabilities,
)


def _binary_result(foreground: np.ndarray) -> SegmentationInferenceResult:
    foreground = np.asarray(foreground, dtype=np.float32)
    probabilities = np.stack((1.0 - foreground, foreground))
    prediction = np.where(foreground >= 0.5, 4, 0).astype(np.uint8)
    return SegmentationInferenceResult(
        prediction=prediction,
        probabilities=probabilities,
        class_values=(0, 4),
        source_shape=foreground.shape,
    )


def _settings(**overrides) -> ProbabilityFieldRefinementSettings:
    values = {
        "class_value": 4,
        "enabled": True,
        "high_threshold": 0.80,
        "grow_threshold": 0.50,
        "absolute_floor": 0.20,
        "local_k": 0.0,
        "competition_tolerance": 0.20,
        "local_radius_px": 3.0,
        "minimum_component_pixels": 1,
    }
    values.update(overrides)
    setting = ClassProbabilityRefinementSetting(**values)
    return ProbabilityFieldRefinementSettings(classes=(setting,), background_value=0)


def test_seeded_growth_keeps_connected_weak_pixels_and_rejects_isolated_particle() -> None:
    foreground = np.full((7, 9), 0.05, dtype=np.float32)
    foreground[3, 1] = 0.95
    foreground[3, 2:6] = 0.45
    foreground[1, 7] = 0.45
    inference = _binary_result(foreground)

    refined = refine_segmentation_probabilities(inference, _settings())

    assert np.all(refined.prediction[3, 1:6] == 4)
    assert refined.prediction[1, 7] == 0
    assert inference.prediction[3, 2] == 0
    assert refined.diagnostics[0].added_pixels == 4
    assert refined.diagnostics[0].seed_pixels == 1


def test_minimum_component_area_removes_even_a_high_probability_particle() -> None:
    foreground = np.full((5, 5), 0.05, dtype=np.float32)
    foreground[2, 2] = 0.95
    inference = _binary_result(foreground)

    refined = refine_segmentation_probabilities(
        inference,
        _settings(minimum_component_pixels=2),
    )

    assert not np.any(refined.prediction == 4)
    assert refined.diagnostics[0].removed_components == 1
    assert refined.diagnostics[0].removed_pixels == 1


def test_class_competition_selects_highest_supported_probability_and_protects_ignore() -> None:
    probabilities = np.full((4, 5, 7), 0.02, dtype=np.float32)
    probabilities[0] = 0.10
    probabilities[1, 2, 0] = 0.86
    probabilities[1, 2, 1:4] = (0.55, 0.48, 0.45)
    probabilities[2, 2, 6] = 0.86
    probabilities[2, 2, 3:6] = (0.40, 0.48, 0.55)
    probabilities[3, 0, 0] = 0.90
    probabilities /= probabilities.sum(axis=0, keepdims=True)
    class_values = np.array([0, 2, 5, 9], dtype=np.uint8)
    raw = class_values[probabilities.argmax(axis=0)]
    inference = SegmentationInferenceResult(raw, probabilities, (0, 2, 5, 9), raw.shape)
    class_settings = (
        ClassProbabilityRefinementSetting(
            2,
            True,
            high_threshold=0.70,
            grow_threshold=0.30,
            absolute_floor=0.10,
            local_k=0.0,
            competition_tolerance=0.20,
            local_radius_px=2.0,
            minimum_component_pixels=1,
        ),
        ClassProbabilityRefinementSetting(
            5,
            True,
            high_threshold=0.70,
            grow_threshold=0.30,
            absolute_floor=0.10,
            local_k=0.0,
            competition_tolerance=0.20,
            local_radius_px=2.0,
            minimum_component_pixels=1,
        ),
    )
    settings = ProbabilityFieldRefinementSettings(class_settings, background_value=0, ignore_values=(9,))

    refined = refine_segmentation_probabilities(inference, settings)

    assert refined.prediction[2, 3] == 2
    assert refined.prediction[0, 0] == 9


def test_verified_physical_area_takes_precedence_over_pixel_fallback() -> None:
    foreground = np.full((5, 5), 0.05, dtype=np.float32)
    foreground[2, 2] = 0.95
    inference = _binary_result(foreground)
    setting = ClassProbabilityRefinementSetting(
        4,
        True,
        high_threshold=0.80,
        grow_threshold=0.50,
        absolute_floor=0.20,
        local_k=0.0,
        competition_tolerance=0.20,
        local_radius_px=3.0,
        local_radius_mm=0.5,
        minimum_component_pixels=0,
        minimum_component_area_mm2=0.02,
    )
    settings = ProbabilityFieldRefinementSettings((setting,), background_value=0)

    uncalibrated = refine_segmentation_probabilities(inference, settings)
    calibrated = refine_segmentation_probabilities(
        inference,
        settings,
        SpatialCalibration(pixel_size_x_mm=0.1, pixel_size_y_mm=0.1),
    )

    assert uncalibrated.prediction[2, 2] == 4
    assert calibrated.prediction[2, 2] == 0
    assert uncalibrated.settings_digest != calibrated.settings_digest


def test_refinement_preserves_raw_mask_and_probability_arrays() -> None:
    foreground = np.full((4, 6), 0.05, dtype=np.float32)
    foreground[2, 1] = 0.95
    foreground[2, 2:5] = 0.45
    inference = _binary_result(foreground)
    raw_before = inference.prediction.copy()
    probability_before = inference.probabilities.copy()

    refined = refine_segmentation_probabilities(inference, _settings())

    assert np.array_equal(inference.prediction, raw_before)
    assert np.array_equal(inference.probabilities, probability_before)
    assert not np.array_equal(refined.prediction, inference.prediction)
    assert refined.seed_mask(4).shape == inference.source_shape
    assert refined.grown_mask(4).shape == inference.source_shape


def test_settings_digest_and_parameter_suggestion_are_deterministic() -> None:
    foreground = np.full((5, 7), 0.05, dtype=np.float32)
    foreground[2, 1] = 0.95
    foreground[2, 2:5] = 0.45
    inference = _binary_result(foreground)
    target = np.zeros(foreground.shape, dtype=np.uint8)
    target[2, 1:5] = 4
    base = _settings().classes[0]
    settings = ProbabilityFieldRefinementSettings((base,), background_value=0)
    sample = RefinementTuningSample(inference, target)

    first = propose_probability_refinement_settings((sample,), settings)
    second = propose_probability_refinement_settings((sample,), settings)
    digest = probability_refinement_digest(settings, None, inference.source_shape, foreground.shape)

    assert first == second
    assert first.suggestions[0].refined_iou > first.suggestions[0].raw_iou
    assert first.settings.classes[0].enabled is True
    assert len(digest) == 24
