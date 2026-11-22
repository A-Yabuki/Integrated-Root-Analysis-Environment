"""Behavioral checks for adaptive, directed probability refinement."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from probability_refinement_cases import adaptive_setting, binary_result, comparison_cases, settings_for
from rootstats.analysis.core import SpatialCalibration
from rootstats.ml.run.probability_growth import LocalProbabilityFeatures, adaptive_fields, budgeted_growth
from rootstats.ml.run.probability_refinement import (
    ClassProbabilityRefinementSetting,
    ProbabilityFieldRefinementSettings,
    RefinementTuningSample,
    probability_refinement_digest,
    probability_refinement_maps,
    propose_probability_refinement_settings,
    refine_segmentation_probabilities,
)


def test_identical_response_faces_stricter_threshold_in_strong_field():
    features = LocalProbabilityFeatures(np.array([[0.10, 0.55]]), np.array([[0.10, 0.15]]), None, None, 8, 8)
    strength, threshold, tolerance = adaptive_fields(features, adaptive_setting())
    assert tuple(strength[0]) == (0, 1)
    assert threshold[0, 0] < 0.45 < threshold[0, 1]
    assert tolerance[0, 0] > tolerance[0, 1]


def test_equal_grow_high_and_zero_variance_are_finite():
    field = np.full((4, 7), 0.4, dtype=np.float32)
    maps = probability_refinement_maps(binary_result(field), adaptive_setting(grow_threshold=0.7))
    assert all(np.isfinite(value).all() for value in maps.values())
    assert not maps["gradient"].any()
    same = probability_refinement_maps(binary_result(field), adaptive_setting(grow_threshold=0.7, high_threshold=0.7))
    assert set(np.unique(same["strength"])) <= {0, 1}


def test_weak_supported_structure_survives_without_strong_seed_but_particle_does_not():
    field = comparison_cases()["No strong seeds / particles"].copy()
    field[8, 18] = 0.04
    inference = binary_result(field)
    settings = settings_for(local_k=0.5)
    refined = refine_segmentation_probabilities(inference, settings)
    legacy = refine_segmentation_probabilities(inference, settings_for(replace(settings.classes[0], method="legacy")))
    assert not legacy.prediction.any()
    assert np.all(refined.prediction[24, 12:63] == 4)
    assert refined.prediction[8, 8] == 0
    assert refined.diagnostics[0].seed_pixels == 0
    assert refined.diagnostics[0].weak_seed_pixels > 0
    disabled = refine_segmentation_probabilities(inference, settings_for(weak_seed_enabled=False))
    assert not disabled.prediction.any()


def test_uniform_ambiguous_background_does_not_start_growth():
    inference = binary_result(np.full((24, 24), 0.43))
    result = refine_segmentation_probabilities(inference, settings_for())
    assert not result.prediction.any()
    assert not result.weak_seed_mask(4).any()


def _path(values, *, seed_index=0, limit=0.5, budget=2, cost=1):
    values = np.array([values], dtype=np.float32)
    seeds = np.zeros(values.shape, dtype=bool)
    seeds[0, seed_index] = True
    return budgeted_growth(np.ones_like(seeds), seeds, values, np.full(values.shape, cost),
                           np.full(values.shape, budget), (4, 4), limit)[0]


def test_directed_slope_stops_abrupt_descent_but_allows_ascent_and_gradual_descent():
    assert _path([0.9, 0.4, 0.4]).tolist() == [True, False, False]
    assert _path([0.4, 0.9, 0.9]).all()
    assert _path([0.9, 0.8, 0.7, 0.6, 0.5, 0.4]).all()


def test_budget_bounds_flat_growth_and_charges_competitor_deficit():
    assert _path([0.4] * 20, budget=1).sum() == 5
    assert _path([0.4] * 20, budget=1, cost=2).sum() == 3


def test_parallel_growth_along_thin_line_does_not_cross_steep_sides():
    probability = np.full((5, 12), 0.4, dtype=np.float32)
    probability[2] = 0.9
    seed = np.zeros_like(probability, dtype=bool)
    seed[2, 1] = True
    result = budgeted_growth(np.ones_like(seed), seed, probability, np.ones_like(probability),
                             np.full_like(probability, 4), (4, 4), 0.5)
    assert result[2].all()
    assert not result[[0, 1, 3, 4]].any()


def test_elongation_filter_is_optional_only_for_weak_seeds_and_fine_root_profile():
    field = comparison_cases()["Curved / branched / round"]
    inference = binary_result(field)
    settings = settings_for(shape_constraint="elongated", local_k=0.5, competition_tolerance=0.2)
    generic = refine_segmentation_probabilities(inference, settings)
    roots = refine_segmentation_probabilities(inference, settings, analysis_profile="fine_root")
    assert generic.prediction[24, 61] == 4
    assert roots.prediction[24, 61] == 0
    assert np.count_nonzero(roots.prediction[:, :42] == 4) > 50
    assert roots.diagnostics[0].shape_constraint_applied
    field = field.copy()
    field[22:27, 59:64] = 0.9
    strong = refine_segmentation_probabilities(binary_result(field), settings, analysis_profile="fine_root")
    assert strong.prediction[24, 61] == 4


def test_legacy_load_and_native_raw_arrays_are_preserved():
    legacy = ClassProbabilityRefinementSetting.from_dict({"class_value": 4, "enabled": True})
    assert legacy.method == "legacy"
    field = comparison_cases()["No strong seeds / particles"]
    inference = binary_result(field, (96, 160))
    before = inference.probabilities.copy(), inference.prediction.copy()
    first = refine_segmentation_probabilities(inference, settings_for(legacy))
    second = refine_segmentation_probabilities(inference, ProbabilityFieldRefinementSettings.from_dict(settings_for(legacy).to_dict()))
    adaptive = refine_segmentation_probabilities(inference, settings_for())
    assert np.array_equal(first.prediction, second.prediction)
    assert np.array_equal(before[0], inference.probabilities)
    assert np.array_equal(before[1], inference.prediction)
    assert adaptive.weak_seed_mask(4).shape == (96, 160)
    assert set(np.unique(adaptive.prediction)) <= {0, 4}


def test_physical_weak_core_area_and_anisotropic_radii():
    field = np.full((20, 30), 0.04, dtype=np.float32)
    field[10, 10:16] = 0.43
    inference = binary_result(field)
    setting = adaptive_setting(local_radius_mm=0.8, weak_seed_minimum_area_mm2=10.0)
    calibration = SpatialCalibration(0.1, 0.2)
    uncalibrated = refine_segmentation_probabilities(inference, settings_for(setting))
    calibrated = refine_segmentation_probabilities(inference, settings_for(setting), calibration)
    assert uncalibrated.prediction.any()
    assert not calibrated.prediction.any()
    by_mm = probability_refinement_maps(inference, setting, SpatialCalibration(0.1, 0.1))
    by_px = probability_refinement_maps(inference, replace(setting, local_radius_mm=None))
    assert all(np.allclose(by_mm[key], by_px[key]) for key in by_mm)
    anisotropic = probability_refinement_maps(inference, setting, calibration)
    assert not np.allclose(anisotropic["gradient"], by_px["gradient"])


def test_profile_and_settings_are_in_digest_and_settings_round_trip():
    settings = settings_for(shape_constraint="elongated", weak_seed_minimum_area_mm2=0.02)
    assert ProbabilityFieldRefinementSettings.from_dict(settings.to_dict()) == settings
    generic = probability_refinement_digest(settings, None, (20, 20), (10, 10))
    roots = probability_refinement_digest(settings, None, (20, 20), (10, 10), analysis_profile="fine_root")
    assert generic != roots
    changed = probability_refinement_digest(settings_for(growth_budget=2), None, (20, 20), (10, 10))
    assert generic != changed


@pytest.mark.parametrize("overrides", [{"gradient_limit": float("nan")}, {"growth_budget": 0},
                                       {"method": "unknown"}, {"weak_seed_prominence": 0},
                                       {"weak_competition_tolerance": 0.01}])
def test_invalid_adaptive_settings_fail_before_growth(overrides):
    with pytest.raises(ValueError):
        adaptive_setting(**overrides)


def test_tuning_is_deterministic_and_reports_actual_joint_predictions():
    field = np.full((9, 16), 0.04, dtype=np.float32)
    field[4, 3:13] = 0.43
    inference = binary_result(field)
    target = np.where(field > 0.4, 4, 0).astype(np.uint8)
    sample = RefinementTuningSample(inference, target)
    first = propose_probability_refinement_settings((sample,), settings_for(), analysis_profile="fine_root")
    second = propose_probability_refinement_settings((sample,), settings_for(), analysis_profile="fine_root")
    assert first == second
    assert first.settings.classes[0].method == "adaptive_gradient"
    prediction = refine_segmentation_probabilities(inference, first.settings, analysis_profile="fine_root").prediction
    expected_iou = np.count_nonzero((prediction == 4) & (target == 4)) / np.count_nonzero((prediction == 4) | (target == 4))
    assert first.suggestions[0].refined_iou == expected_iou
    assert expected_iou > 0.9
