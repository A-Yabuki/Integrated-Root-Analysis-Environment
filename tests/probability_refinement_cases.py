"""Deterministic probability fields shared by tests and documentation figures."""

from __future__ import annotations

from dataclasses import replace

import cv2
import numpy as np

from rootstats.ml.run.inference import SegmentationInferenceResult
from rootstats.ml.run.probability_refinement import ClassProbabilityRefinementSetting, ProbabilityFieldRefinementSettings


def binary_result(field: np.ndarray, source_shape=None) -> SegmentationInferenceResult:
    field = np.asarray(field, dtype=np.float32)
    probabilities = np.stack((1 - field, field))
    source_shape = tuple(source_shape or field.shape)
    raw = np.asarray((0, 4), dtype=np.uint8)[probabilities.argmax(axis=0)]
    raw = cv2.resize(raw, source_shape[::-1], interpolation=cv2.INTER_NEAREST)
    return SegmentationInferenceResult(raw, probabilities, (0, 4), source_shape)


def adaptive_setting(**overrides) -> ClassProbabilityRefinementSetting:
    return replace(ClassProbabilityRefinementSetting(4, enabled=True, method="adaptive_gradient"), **overrides)


def settings_for(setting=None, **overrides) -> ProbabilityFieldRefinementSettings:
    return ProbabilityFieldRefinementSettings((setting or adaptive_setting(**overrides),), background_value=0)


def comparison_cases() -> dict[str, np.ndarray]:
    """Contain sharp/gradual edges, seedless structures, curves, branches and speckles."""
    sharp = np.full((48, 80), 0.04, dtype=np.float32)
    sharp[20:28, 10:30] = 0.90
    sharp[20:28, 30:65] = 0.46
    gradual = sharp.copy()
    gradual[20:28, 30:46] = np.linspace(0.86, 0.46, 16)
    weak = np.full_like(sharp, 0.04)
    weak[23:26, 10:65] = 0.43
    weak[8, 8] = 0.43
    weak[8, 18] = 0.95
    shapes = np.full_like(sharp, 0.04)
    cv2.polylines(shapes, [np.array([[6, 30], [14, 19], [24, 14], [34, 20], [39, 28]])], False, 0.43, 2)
    cv2.line(shapes, (24, 14), (30, 5), 0.43, 2)
    cv2.circle(shapes, (61, 24), 4, 0.43, -1)
    return {"Sharp boundary": sharp, "Gradual boundary": gradual, "No strong seeds / particles": weak,
            "Curved / branched / round": shapes}
