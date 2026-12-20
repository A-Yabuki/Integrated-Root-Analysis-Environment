"""Probability-field refinement for semantic-segmentation predictions.

The raw softmax probabilities and argmax mask remain unchanged. This module
derives an optional mask by propagating strong class seeds through locally
adaptive weak-probability regions.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict
from dataclasses import asdict, dataclass, replace
from math import ceil
from typing import Iterable, Sequence

import cv2
import numpy as np
import numpy.typing as npt

from rootstats.analysis.core import SpatialCalibration
from rootstats.ml.run.inference import SegmentationInferenceResult
from rootstats.ml.run.probability_growth import adaptive_fields, adaptive_support, local_features

REFINEMENT_ALGORITHM_VERSION = "2.0"


@dataclass(frozen=True)
class ClassProbabilityRefinementSetting:
    """Control probability-field refinement for one semantic class.

    Parameters
    ----------
    class_value:
        Project mask value represented by this setting.
    enabled:
        Whether the class participates in refinement.
    high_threshold:
        Minimum softmax probability for strong seed pixels.
    grow_threshold:
        Upper bound of the locally adaptive weak-candidate threshold.
    absolute_floor:
        Lowest probability that can ever become a weak candidate.
    local_k:
        Number of local standard deviations added to the local mean.
    competition_tolerance:
        Maximum amount by which another class may exceed this class while the
        pixel remains a growth candidate.
    local_radius_px, local_radius_mm:
        Local Gaussian radius in source pixels and optional physical units.
        The physical value takes precedence when calibration is available.
    minimum_component_pixels, minimum_component_area_mm2:
        Minimum retained component area in source pixels and optional physical
        units. The physical value takes precedence when calibration is
        available.
    """

    class_value: int
    enabled: bool = False
    high_threshold: float = 0.70
    grow_threshold: float = 0.35
    absolute_floor: float = 0.10
    local_k: float = 1.0
    competition_tolerance: float = 0.10
    local_radius_px: float = 8.0
    local_radius_mm: float | None = None
    minimum_component_pixels: int = 4
    minimum_component_area_mm2: float | None = None
    method: str = "legacy"
    adaptation_strength: float = 0.5
    weak_competition_tolerance: float | None = None
    gradient_limit: float = 0.5
    growth_budget: float = 1.0
    weak_seed_enabled: bool = True
    weak_seed_threshold: float | None = None
    weak_seed_prominence: float = 0.03
    weak_seed_minimum_pixels: int = 4
    weak_seed_minimum_area_mm2: float | None = None
    shape_constraint: str = "none"
    minimum_elongation: float = 4.0

    def __post_init__(self) -> None:
        if self.weak_competition_tolerance is None:
            object.__setattr__(self, "weak_competition_tolerance", max(self.competition_tolerance, 0.30))
        if self.weak_seed_threshold is None:
            object.__setattr__(self, "weak_seed_threshold", float(np.clip(0.40, self.absolute_floor, self.high_threshold)))
        for name, value in asdict(self).items():
            if isinstance(value, (int, float)) and not np.isfinite(value):
                raise ValueError(f"Refinement setting {name} must be finite.")
        if self.method not in {"legacy", "adaptive_gradient"}:
            raise ValueError(f"Unsupported refinement method: {self.method}")
        if self.shape_constraint not in {"none", "elongated"}:
            raise ValueError(f"Unsupported shape constraint: {self.shape_constraint}")
        if not 0 <= self.adaptation_strength <= 1:
            raise ValueError("Adaptation strength must be between zero and one.")
        if not 0 <= self.weak_competition_tolerance <= 1:
            raise ValueError("Weak competition tolerance must be between zero and one.")
        if not 0 <= self.weak_seed_threshold <= 1 or not 0 < self.weak_seed_prominence <= 1:
            raise ValueError("Weak seed threshold must be in [0, 1] and prominence in (0, 1].")
        if self.gradient_limit <= 0 or self.growth_budget <= 0 or self.minimum_elongation <= 0:
            raise ValueError("Gradient limit, growth budget and elongation must be positive.")
        if self.weak_seed_minimum_pixels < 0:
            raise ValueError("Weak seed area cannot be negative.")
        if self.weak_seed_minimum_area_mm2 is not None and self.weak_seed_minimum_area_mm2 < 0:
            raise ValueError("Weak seed physical area cannot be negative.")
        if self.method == "adaptive_gradient":
            if self.weak_competition_tolerance < self.competition_tolerance:
                raise ValueError("Weak competition tolerance must be at least the strong-field tolerance.")
            if self.weak_seed_enabled and not self.absolute_floor <= self.weak_seed_threshold <= self.high_threshold:
                raise ValueError("Weak seed threshold must lie between the floor and strong seed threshold.")
        if not 0.0 <= self.absolute_floor <= self.grow_threshold <= self.high_threshold <= 1.0:
            raise ValueError("Refinement thresholds must satisfy 0 <= floor <= grow <= high <= 1.")
        if self.local_k < 0:
            raise ValueError("The local standard-deviation factor cannot be negative.")
        if not 0.0 <= self.competition_tolerance <= 1.0:
            raise ValueError("The class competition tolerance must be between zero and one.")
        if self.local_radius_px <= 0:
            raise ValueError("The local pixel radius must be positive.")
        if self.local_radius_mm is not None and self.local_radius_mm <= 0:
            raise ValueError("The local physical radius must be positive when specified.")
        if self.minimum_component_pixels < 0:
            raise ValueError("The minimum component size cannot be negative.")
        if self.minimum_component_area_mm2 is not None and self.minimum_component_area_mm2 < 0:
            raise ValueError("The minimum physical component area cannot be negative.")

    def to_dict(self) -> dict[str, object]:
        """Serialize the class setting.

        Returns
        -------
        dict[str, object]
            JSON-compatible setting values.
        """
        return asdict(self)

    @classmethod
    def from_dict(cls, payload: dict[str, object]) -> ClassProbabilityRefinementSetting:
        """Deserialize a class setting with stable defaults.

        Parameters
        ----------
        payload:
            Persisted JSON-compatible mapping.

        Returns
        -------
        ClassProbabilityRefinementSetting
            Validated class setting.
        """
        radius_mm = payload.get("local_radius_mm")
        area_mm2 = payload.get("minimum_component_area_mm2")
        return cls(
            class_value=int(payload["class_value"]),
            enabled=bool(payload.get("enabled", False)),
            high_threshold=float(payload.get("high_threshold", 0.70)),
            grow_threshold=float(payload.get("grow_threshold", 0.35)),
            absolute_floor=float(payload.get("absolute_floor", 0.10)),
            local_k=float(payload.get("local_k", 1.0)),
            competition_tolerance=float(payload.get("competition_tolerance", 0.10)),
            local_radius_px=float(payload.get("local_radius_px", 8.0)),
            local_radius_mm=None if radius_mm is None else float(radius_mm),
            minimum_component_pixels=int(payload.get("minimum_component_pixels", 4)),
            minimum_component_area_mm2=None if area_mm2 is None else float(area_mm2),
            method=str(payload.get("method", "legacy")),
            adaptation_strength=float(payload.get("adaptation_strength", 0.5)),
            weak_competition_tolerance=(None if payload.get("weak_competition_tolerance") is None
                                        else float(payload["weak_competition_tolerance"])),
            gradient_limit=float(payload.get("gradient_limit", 0.5)),
            growth_budget=float(payload.get("growth_budget", 1.0)),
            weak_seed_enabled=bool(payload.get("weak_seed_enabled", True)),
            weak_seed_threshold=None if payload.get("weak_seed_threshold") is None else float(payload["weak_seed_threshold"]),
            weak_seed_prominence=float(payload.get("weak_seed_prominence", 0.03)),
            weak_seed_minimum_pixels=int(payload.get("weak_seed_minimum_pixels", 4)),
            weak_seed_minimum_area_mm2=(None if payload.get("weak_seed_minimum_area_mm2") is None
                                      else float(payload["weak_seed_minimum_area_mm2"])),
            shape_constraint=str(payload.get("shape_constraint", "none")),
            minimum_elongation=float(payload.get("minimum_elongation", 4.0)),
        )


@dataclass(frozen=True)
class ProbabilityFieldRefinementSettings:
    """Project-level collection of class refinement settings.

    Parameters
    ----------
    classes:
        Per-class settings. Background and Ignore values may be represented but
        cannot be enabled.
    background_value:
        Project background mask value.
    ignore_values:
        Class values protected from refinement.
    """

    classes: tuple[ClassProbabilityRefinementSetting, ...] = ()
    background_value: int = 0
    ignore_values: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        values = [setting.class_value for setting in self.classes]
        if len(values) != len(set(values)):
            raise ValueError("Probability refinement settings contain duplicate class values.")
        protected = {self.background_value, *self.ignore_values}
        invalid = [setting.class_value for setting in self.classes if setting.enabled and setting.class_value in protected]
        if invalid:
            raise ValueError(f"Background or Ignore classes cannot be refined: {invalid}")

    @property
    def enabled_classes(self) -> tuple[ClassProbabilityRefinementSetting, ...]:
        """Return enabled non-protected class settings.

        Returns
        -------
        tuple[ClassProbabilityRefinementSetting, ...]
            Enabled settings in persisted order.
        """
        protected = {self.background_value, *self.ignore_values}
        return tuple(setting for setting in self.classes if setting.enabled and setting.class_value not in protected)

    def setting_for(self, class_value: int) -> ClassProbabilityRefinementSetting | None:
        """Return the setting for a class value.

        Parameters
        ----------
        class_value:
            Project mask value to find.

        Returns
        -------
        ClassProbabilityRefinementSetting | None
            Matching setting, if present.
        """
        return next((setting for setting in self.classes if setting.class_value == int(class_value)), None)

    def to_dict(self) -> dict[str, object]:
        """Serialize project-level refinement settings.

        Returns
        -------
        dict[str, object]
            JSON-compatible setting values.
        """
        return {
            "algorithm_version": REFINEMENT_ALGORITHM_VERSION,
            "background_value": self.background_value,
            "ignore_values": list(self.ignore_values),
            "classes": [setting.to_dict() for setting in self.classes],
        }

    @classmethod
    def from_dict(cls, payload: dict[str, object] | None) -> ProbabilityFieldRefinementSettings:
        """Deserialize project-level settings.

        Parameters
        ----------
        payload:
            Persisted mapping, or ``None`` for disabled refinement.

        Returns
        -------
        ProbabilityFieldRefinementSettings
            Validated settings.
        """
        if payload is None:
            return cls()
        raw_classes = payload.get("classes", [])
        if not isinstance(raw_classes, list):
            raise ValueError("Probability refinement classes must be a list.")
        return cls(
            classes=tuple(ClassProbabilityRefinementSetting.from_dict(item) for item in raw_classes if isinstance(item, dict)),
            background_value=int(payload.get("background_value", 0)),
            ignore_values=tuple(int(value) for value in payload.get("ignore_values", [])),
        )


@dataclass(frozen=True)
class ClassRefinementDiagnostics:
    """Per-class diagnostic counts for one refined image.

    Parameters
    ----------
    class_value:
        Project class value.
    seed_pixels, candidate_pixels, grown_pixels:
        Source-resolution mask counts at each refinement stage.
    added_pixels, removed_pixels:
        Differences from the raw argmax mask.
    retained_components, removed_components:
        Connected-component counts after and during size filtering.
    """

    class_value: int
    seed_pixels: int
    candidate_pixels: int
    grown_pixels: int
    added_pixels: int
    removed_pixels: int
    retained_components: int
    removed_components: int
    weak_seed_pixels: int = 0
    method: str = "legacy"
    shape_constraint_applied: bool = False


@dataclass(frozen=True)
class SegmentationRefinementResult:
    """Derived segmentation mask and reusable refinement overlays.

    Parameters
    ----------
    prediction:
        Refined class-value mask at source resolution.
    class_values:
        Refined class values corresponding to ``seed_masks`` and
        ``grown_masks`` channels.
    seed_masks, grown_masks:
        Source-resolution boolean masks with shape ``[classes, height, width]``.
    diagnostics:
        Per-class diagnostic counts.
    algorithm_version:
        Stable algorithm identifier used for reproducibility.
    settings_digest:
        Hash of settings, calibration, and array dimensions.
    """

    prediction: np.ndarray
    class_values: tuple[int, ...]
    seed_masks: np.ndarray
    grown_masks: np.ndarray
    diagnostics: tuple[ClassRefinementDiagnostics, ...]
    algorithm_version: str
    settings_digest: str
    weak_seed_masks: np.ndarray | None = None
    analysis_profile: str = "generic"

    def weak_seed_mask(self, class_value: int) -> np.ndarray:
        """Return retained weak seeds, distinct from the strong-seed overlay."""
        channel = self._channel(class_value)
        if self.weak_seed_masks is None:
            return np.zeros(self.prediction.shape, dtype=bool)
        return self.weak_seed_masks[channel]

    def seed_mask(self, class_value: int) -> np.ndarray:
        """Return the source-aligned strong-seed mask for one class.

        Parameters
        ----------
        class_value:
            Refined project class value.

        Returns
        -------
        numpy.ndarray
            Boolean source-resolution mask.
        """
        return self.seed_masks[self._channel(class_value)]

    def grown_mask(self, class_value: int) -> np.ndarray:
        """Return the source-aligned grown support for one class.

        Parameters
        ----------
        class_value:
            Refined project class value.

        Returns
        -------
        numpy.ndarray
            Boolean source-resolution mask.
        """
        return self.grown_masks[self._channel(class_value)]

    def _channel(self, class_value: int) -> int:
        try:
            return self.class_values.index(int(class_value))
        except ValueError as exc:
            raise ValueError(f"Class value was not refined: {class_value}") from exc


@dataclass(frozen=True)
class RefinementTuningSample:
    """One labeled probability result used for parameter suggestion.

    Parameters
    ----------
    inference:
        Cached raw mask and class probabilities.
    target:
        Manual class-value label at source resolution.
    calibration:
        Optional verified spatial calibration.
    """

    inference: SegmentationInferenceResult
    target: np.ndarray
    calibration: SpatialCalibration | None = None


@dataclass(frozen=True)
class ClassRefinementSuggestion:
    """Suggested setting and its tuning-set metrics.

    Parameters
    ----------
    class_value:
        Suggested project class value.
    setting:
        Suggested class setting, disabled when refinement did not improve IoU.
    raw_iou, refined_iou, refined_precision:
        Aggregate tuning-set metrics.
    false_positive_components:
        Number of refined components with no manual-label overlap.
    """

    class_value: int
    setting: ClassProbabilityRefinementSetting
    raw_iou: float
    refined_iou: float
    refined_precision: float
    false_positive_components: int


@dataclass(frozen=True)
class RefinementSuggestionResult:
    """Deterministic class suggestions from a labeled tuning subset."""

    settings: ProbabilityFieldRefinementSettings
    suggestions: tuple[ClassRefinementSuggestion, ...]
    tuning_image_count: int


def default_probability_refinement_settings(
    class_values: Iterable[int],
    background_value: int,
    ignore_values: Iterable[int] = (),
) -> ProbabilityFieldRefinementSettings:
    """Create disabled defaults for all project classes.

    Parameters
    ----------
    class_values:
        Project class values in display order.
    background_value:
        Project background value.
    ignore_values:
        Protected Ignore values.

    Returns
    -------
    ProbabilityFieldRefinementSettings
        Disabled class settings ready for project persistence.
    """
    ignored = tuple(int(value) for value in ignore_values)
    return ProbabilityFieldRefinementSettings(
        classes=tuple(ClassProbabilityRefinementSetting(int(value)) for value in class_values),
        background_value=int(background_value),
        ignore_values=ignored,
    )


def reconcile_probability_refinement_settings(
    settings: ProbabilityFieldRefinementSettings,
    class_values: Iterable[int],
    background_value: int,
    ignore_values: Iterable[int] = (),
) -> ProbabilityFieldRefinementSettings:
    """Preserve matching settings while synchronizing project classes.

    Parameters
    ----------
    settings:
        Existing project settings.
    class_values:
        Current project class values in display order.
    background_value:
        Current background value.
    ignore_values:
        Current protected values.

    Returns
    -------
    ProbabilityFieldRefinementSettings
        Settings containing exactly the current project classes.
    """
    existing = {setting.class_value: setting for setting in settings.classes}
    protected = {int(background_value), *(int(value) for value in ignore_values)}
    reconciled = []
    for value in (int(item) for item in class_values):
        setting = existing.get(value, ClassProbabilityRefinementSetting(value))
        if value in protected and setting.enabled:
            setting = replace(setting, enabled=False)
        reconciled.append(setting)
    return ProbabilityFieldRefinementSettings(
        classes=tuple(reconciled),
        background_value=int(background_value),
        ignore_values=tuple(sorted(protected - {int(background_value)})),
    )


def probability_refinement_digest(
    settings: ProbabilityFieldRefinementSettings,
    calibration: SpatialCalibration | None,
    source_shape: tuple[int, int],
    probability_shape: tuple[int, int],
    *,
    analysis_profile: str = "generic",
) -> str:
    """Return a stable digest for derived-result caching.

    Parameters
    ----------
    settings:
        Project refinement settings.
    calibration:
        Verified calibration, if available.
    source_shape, probability_shape:
        Source and native probability dimensions.

    Returns
    -------
    str
        First 24 hexadecimal characters of a SHA-256 digest.
    """
    _validate_analysis_profile(analysis_profile)
    payload = settings.to_dict()
    payload["analysis_profile"] = analysis_profile
    payload["calibration"] = (
        None
        if calibration is None
        else {
            "pixel_size_x_mm": calibration.pixel_size_x_mm,
            "pixel_size_y_mm": calibration.pixel_size_y_mm,
        }
    )
    payload["source_shape"] = list(source_shape)
    payload["probability_shape"] = list(probability_shape)
    encoded = json.dumps(payload, ensure_ascii=True, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def probability_refinement_settings_digest(settings: ProbabilityFieldRefinementSettings) -> str:
    """Return a stable digest containing project refinement settings only.

    Parameters
    ----------
    settings:
        Project refinement settings.

    Returns
    -------
    str
        First 24 hexadecimal characters of a SHA-256 digest.
    """
    encoded = json.dumps(
        settings.to_dict(),
        ensure_ascii=True,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()[:24]


def refine_segmentation_probabilities(
    inference: SegmentationInferenceResult,
    settings: ProbabilityFieldRefinementSettings,
    calibration: SpatialCalibration | None = None,
    *,
    analysis_profile: str = "generic",
) -> SegmentationRefinementResult:
    """Derive a class mask from softmax fields using seeded hysteresis growth.

    Parameters
    ----------
    inference:
        Raw source-aligned argmax mask and native-resolution probabilities.
    settings:
        Per-class refinement settings.
    calibration:
        Verified source-pixel calibration. Physical settings take precedence
        only when this value is supplied.

    Returns
    -------
    SegmentationRefinementResult
        Refined mask, overlays, diagnostics, and reproducibility metadata.

    Raises
    ------
    ValueError
        If probability dimensions, source dimensions, or class values are
        incompatible with the settings.
    """
    return _refine(inference, settings, calibration, analysis_profile, OrderedDict())


def _validate_analysis_profile(profile: str) -> None:
    if profile not in {"generic", "fine_root"}:
        raise ValueError(f"Unsupported analysis profile: {profile}")


def _refine(inference, settings, calibration, analysis_profile, feature_cache) -> SegmentationRefinementResult:
    _validate_analysis_profile(analysis_profile)
    probabilities = np.asarray(inference.probabilities, dtype=np.float32)
    raw_source = np.asarray(inference.prediction)
    if probabilities.ndim != 3 or probabilities.shape[0] != len(inference.class_values):
        raise ValueError("Segmentation probabilities must have shape [classes, height, width].")
    if min(probabilities.shape) < 1 or min(inference.source_shape) < 1:
        raise ValueError("Probability and source dimensions must be positive.")
    if not np.all(np.isfinite(probabilities)) or np.any((probabilities < 0) | (probabilities > 1)):
        raise ValueError("Probabilities must be finite values in [0, 1].")
    if raw_source.shape != inference.source_shape:
        raise ValueError("The raw prediction must match the declared source shape.")

    enabled = settings.enabled_classes
    channel_by_value = {value: index for index, value in enumerate(inference.class_values)}
    missing = [setting.class_value for setting in enabled if setting.class_value not in channel_by_value]
    if missing:
        raise ValueError(f"Refinement classes are not emitted by the model: {missing}")

    native_shape = (int(probabilities.shape[1]), int(probabilities.shape[2]))
    digest = probability_refinement_digest(
        settings, calibration, inference.source_shape, native_shape, analysis_profile=analysis_profile
    )
    if not enabled:
        empty = np.empty((0, *inference.source_shape), dtype=bool)
        return SegmentationRefinementResult(
            prediction=raw_source.copy(),
            class_values=(),
            seed_masks=empty,
            grown_masks=empty.copy(),
            diagnostics=(),
            algorithm_version=REFINEMENT_ALGORITHM_VERSION,
            settings_digest=digest,
            weak_seed_masks=empty.copy(),
            analysis_profile=analysis_profile,
        )

    raw_indices = probabilities.argmax(axis=0)
    protected_native = np.isin(raw_indices, [channel_by_value[value] for value in settings.ignore_values if value in channel_by_value])
    supports: list[np.ndarray] = []
    seeds: list[np.ndarray] = []
    weak_seeds: list[np.ndarray] = []
    candidates: list[np.ndarray] = []
    removed_component_counts: list[int] = []
    retained_component_counts: list[int] = []

    for setting in enabled:
        channel = channel_by_value[setting.class_value]
        probability = probabilities[channel]
        other_channels = np.delete(probabilities, channel, axis=0)
        other_probability = np.max(other_channels, axis=0) if other_channels.size else np.zeros_like(probability)
        features = _features_for(inference, setting, calibration, feature_cache)
        mean, local_std = features.mean, features.std
        local_threshold = np.clip(
            mean + setting.local_k * local_std,
            setting.absolute_floor,
            setting.grow_threshold,
        )
        seed = (probability >= setting.high_threshold) & (probability >= other_probability) & ~protected_native
        tolerance = setting.competition_tolerance
        if setting.method == "adaptive_gradient":
            strength, local_threshold, tolerance = adaptive_fields(features, setting)
        candidate = (
            (probability >= local_threshold)
            & (probability >= other_probability - tolerance)
            & ~protected_native
        )
        weak_seed = np.zeros_like(seed)
        if setting.method == "adaptive_gradient":
            support, weak_seed = adaptive_support(
                probability, other_probability, candidate, seed, features, strength, tolerance,
                setting, inference.source_shape, calibration, analysis_profile,
            )
        else:
            support = _retain_seeded_components(candidate, seed)
        minimum_pixels = _native_minimum_component_pixels(setting, inference.source_shape, native_shape, calibration)
        support, retained_count, removed_count = _filter_components(support, minimum_pixels)
        seed &= support
        weak_seed &= support
        supports.append(support)
        seeds.append(seed)
        weak_seeds.append(weak_seed)
        candidates.append(candidate)
        removed_component_counts.append(removed_count)
        retained_component_counts.append(retained_count)

    enabled_channels = [channel_by_value[setting.class_value] for setting in enabled]
    available_scores = probabilities.copy()
    for support, channel in zip(supports, enabled_channels, strict=True):
        available_scores[channel, ~support] = -np.inf
    refined_indices = available_scores.argmax(axis=0)

    claim_scores = np.full_like(probabilities, -np.inf)
    for support, channel in zip(supports, enabled_channels, strict=True):
        claim_scores[channel, support] = probabilities[channel, support]
    claimed = np.any(np.isfinite(claim_scores), axis=0)
    best_claim = claim_scores.argmax(axis=0)
    refined_indices[claimed] = best_claim[claimed]
    refined_indices[protected_native] = raw_indices[protected_native]

    class_values_array = np.asarray(inference.class_values)
    refined_native = class_values_array[refined_indices].astype(np.int32, copy=False)
    refined_source = cv2.resize(
        refined_native,
        inference.source_shape[::-1],
        interpolation=cv2.INTER_NEAREST,
    ).astype(raw_source.dtype, copy=False)
    protected_source = np.isin(raw_source, settings.ignore_values)
    refined_source[protected_source] = raw_source[protected_source]

    source_seeds = np.stack([_resize_bool(mask, inference.source_shape) for mask in seeds])
    source_weak_seeds = np.stack([_resize_bool(mask, inference.source_shape) for mask in weak_seeds])
    source_supports = np.stack([_resize_bool(mask, inference.source_shape) for mask in supports])
    source_candidates = [_resize_bool(mask, inference.source_shape) for mask in candidates]
    diagnostics = []
    for index, setting in enumerate(enabled):
        raw_class = raw_source == setting.class_value
        refined_class = refined_source == setting.class_value
        diagnostics.append(
            ClassRefinementDiagnostics(
                class_value=setting.class_value,
                seed_pixels=int(np.count_nonzero(source_seeds[index])),
                candidate_pixels=int(np.count_nonzero(source_candidates[index])),
                grown_pixels=int(np.count_nonzero(source_supports[index])),
                added_pixels=int(np.count_nonzero(refined_class & ~raw_class)),
                removed_pixels=int(np.count_nonzero(raw_class & ~refined_class)),
                retained_components=retained_component_counts[index],
                removed_components=removed_component_counts[index],
                weak_seed_pixels=int(np.count_nonzero(source_weak_seeds[index])),
                method=setting.method,
                shape_constraint_applied=(setting.method == "adaptive_gradient"
                                          and setting.shape_constraint == "elongated" and analysis_profile == "fine_root"),
            )
        )

    return SegmentationRefinementResult(
        prediction=refined_source,
        class_values=tuple(setting.class_value for setting in enabled),
        seed_masks=source_seeds,
        grown_masks=source_supports,
        diagnostics=tuple(diagnostics),
        algorithm_version=REFINEMENT_ALGORITHM_VERSION,
        settings_digest=digest,
        weak_seed_masks=source_weak_seeds,
        analysis_profile=analysis_profile,
    )


def _features_for(inference, setting, calibration, cache):
    """Cache only local fields, with a bounded lifetime inside one tuning call."""
    radii = _native_radii(setting, inference.source_shape, inference.probabilities.shape[1:], calibration)
    key = (id(inference), setting.class_value, radii, setting.method == "adaptive_gradient")
    if key not in cache:
        channel = inference.class_values.index(setting.class_value)
        cache[key] = local_features(inference.probabilities[channel], radii, gradient=setting.method == "adaptive_gradient")
        while len(cache) > 8:
            cache.popitem(last=False)
    cache.move_to_end(key)
    return cache[key]


def probability_refinement_maps(
    inference: SegmentationInferenceResult,
    setting: ClassProbabilityRefinementSetting,
    calibration: SpatialCalibration | None = None,
) -> dict[str, np.ndarray]:
    """Compute native-resolution scalar diagnostics on demand, never altering probabilities.

    ``gradient`` is the maximum downhill slope over the same eight directed
    edges used for growth, in probability change per local radius.
    """
    channel = inference.class_values.index(setting.class_value)
    radii = _native_radii(setting, inference.source_shape, inference.probabilities.shape[1:], calibration)
    features = local_features(inference.probabilities[channel], radii, gradient=True)
    strength, threshold, tolerance = adaptive_fields(features, setting)
    if setting.method == "legacy":
        threshold = np.clip(features.mean + setting.local_k * features.std, setting.absolute_floor, setting.grow_threshold)
        tolerance = np.full_like(threshold, setting.competition_tolerance)
    return {"strength": strength, "gradient": features.gradient, "threshold": threshold, "tolerance": tolerance}


def propose_probability_refinement_settings(
    samples: Sequence[RefinementTuningSample],
    settings: ProbabilityFieldRefinementSettings,
    *,
    analysis_profile: str = "generic",
) -> RefinementSuggestionResult:
    """Suggest class settings from a separate labeled tuning subset.

    The search is deterministic and uses cached probabilities only. Class IoU
    is the primary objective, followed by precision and fewer false-positive
    components. A class remains disabled when refinement does not improve IoU.

    Parameters
    ----------
    samples:
        Labeled probability results reserved for tuning.
    settings:
        Manual starting settings and protected class values.

    Returns
    -------
    RefinementSuggestionResult
        Suggested project settings and per-class tuning diagnostics.

    Raises
    ------
    ValueError
        If no tuning samples are supplied or target shapes do not match source
        image dimensions.
    """
    _validate_analysis_profile(analysis_profile)
    if not samples:
        raise ValueError("At least one labeled tuning image is required.")
    for sample in samples:
        if np.asarray(sample.target).shape != sample.inference.source_shape:
            raise ValueError("Every tuning label must match its inference source shape.")

    protected = {settings.background_value, *settings.ignore_values}
    proposed: list[ClassProbabilityRefinementSetting] = []
    suggestions: list[ClassRefinementSuggestion] = []
    feature_cache = OrderedDict()

    def score_candidate(candidate):
        return _score_candidate(samples, settings, candidate, analysis_profile=analysis_profile, feature_cache=feature_cache)

    for base in settings.classes:
        if base.class_value in protected:
            proposed.append(replace(base, enabled=False))
            continue
        if any(base.class_value not in sample.inference.class_values for sample in samples):
            proposed.append(replace(base, enabled=False))
            continue
        raw_score = _score_class_predictions(
            samples,
            base.class_value,
            [sample.inference.prediction for sample in samples],
        )
        initial = replace(base, enabled=True, method="legacy", minimum_component_pixels=0, minimum_component_area_mm2=None)
        best = initial
        best_score = score_candidate(best)

        high_values = sorted({base.high_threshold, 0.55, 0.65, 0.75, 0.85})
        grow_values = sorted({base.grow_threshold, 0.20, 0.30, 0.40, 0.50})
        floor_values = sorted({base.absolute_floor, 0.05, 0.10, 0.15})
        tolerance_values = sorted({base.competition_tolerance, 0.0, 0.05, 0.10})
        for high in high_values:
            for grow in grow_values:
                if grow > high:
                    continue
                for floor in floor_values:
                    if floor > grow:
                        continue
                    for tolerance in tolerance_values:
                        candidate = replace(
                            initial,
                            high_threshold=high,
                            grow_threshold=grow,
                            absolute_floor=floor,
                            competition_tolerance=tolerance,
                        )
                        score = score_candidate(candidate)
                        if score > best_score:
                            best, best_score = candidate, score

        radius_values = sorted({max(1.0, base.local_radius_px * factor) for factor in (0.5, 1.0, 2.0)})
        k_values = sorted({base.local_k, 0.5, 1.0, 1.5})
        minimum_values = _minimum_component_candidates(samples, best.class_value)
        for radius in radius_values:
            for local_k in k_values:
                for minimum in minimum_values:
                    candidate = replace(
                        best,
                        local_radius_px=radius,
                        local_k=local_k,
                        minimum_component_pixels=minimum,
                    )
                    score = score_candidate(candidate)
                    if score > best_score:
                        best, best_score = candidate, score

        if base.method == "adaptive_gradient":
            adaptive_best, adaptive_score = _tune_adaptive(base, best, score_candidate, analysis_profile)
            if adaptive_score > best_score:
                best, best_score = adaptive_best, adaptive_score

        improved = best_score[0] > raw_score[0] + 1e-9
        selected = best if improved else replace(base, enabled=False)
        proposed.append(selected)
        suggestions.append(
            ClassRefinementSuggestion(
                class_value=base.class_value,
                setting=selected,
                raw_iou=raw_score[0],
                refined_iou=best_score[0] if improved else raw_score[0],
                refined_precision=best_score[1] if improved else raw_score[1],
                false_positive_components=-best_score[2] if improved else -raw_score[2],
            )
        )

    def joint_predictions():
        joint_settings = ProbabilityFieldRefinementSettings(
            classes=tuple(proposed),
            background_value=settings.background_value,
            ignore_values=settings.ignore_values,
        )
        predictions = [_refine(sample.inference, joint_settings, sample.calibration, analysis_profile, feature_cache).prediction
                       for sample in samples]
        return joint_settings, predictions

    # Independent class optima can conflict at the final multiclass assignment.
    # Remove non-improving proposals together and repeat until stable (<= C rounds).
    raw_scores = {item.class_value: item.raw_iou for item in suggestions}
    while True:
        joint_settings, predictions = joint_predictions()
        rejected = {item.class_value for item in proposed if item.enabled
                    and _score_class_predictions(samples, item.class_value, predictions)[0] <= raw_scores[item.class_value] + 1e-9}
        if not rejected:
            break
        proposed = [replace(item, enabled=False) if item.class_value in rejected else item for item in proposed]
    final_suggestions = []
    for item in suggestions:
        score = _score_class_predictions(samples, item.class_value, predictions)
        final_suggestions.append(replace(
            item, setting=joint_settings.setting_for(item.class_value), refined_iou=score[0],
            refined_precision=score[1], false_positive_components=-score[2],
        ))
    return RefinementSuggestionResult(
        settings=joint_settings,
        suggestions=tuple(final_suggestions),
        tuning_image_count=len(samples),
    )


def _tune_adaptive(base, legacy_best, score_candidate, analysis_profile):
    """Two bounded coordinate passes, keeping the legacy optimum as comparator."""
    initial = replace(base, enabled=True)
    converted = replace(
        legacy_best, method="adaptive_gradient",
        weak_seed_threshold=float(np.clip(base.weak_seed_threshold, legacy_best.absolute_floor, legacy_best.high_threshold)),
        weak_competition_tolerance=max(base.weak_competition_tolerance, legacy_best.competition_tolerance),
    )
    best, best_score = initial, score_candidate(initial)
    converted_score = score_candidate(converted)
    if converted_score > best_score:
        best, best_score = converted, converted_score
    options = {
        "high_threshold": (0.55, 0.70, 0.85),
        "grow_threshold": (0.25, 0.35, 0.50),
        "absolute_floor": (0.05, 0.10, 0.20),
        "adaptation_strength": (0.0, 0.25, 0.5, 0.75),
        "gradient_limit": (0.25, 0.5, 1.0),
        "growth_budget": (0.5, 1.0, 2.0),
        "competition_tolerance": (0.0, 0.1, 0.2),
        "weak_competition_tolerance": (0.1, 0.2, 0.3, 0.4),
        "weak_seed_enabled": (False, True),
        "weak_seed_threshold": (0.3, 0.4, 0.5),
        "weak_seed_prominence": (0.02, 0.03, 0.06),
        "weak_seed_minimum_pixels": (2, 4, 8),
        "local_k": (0.5, 1.0, 1.5),
        "local_radius_px": tuple(max(1.0, base.local_radius_px * factor) for factor in (0.5, 1.0, 2.0)),
        "minimum_component_pixels": (0, 4, base.minimum_component_pixels),
    }
    if base.local_radius_mm is not None:
        options["local_radius_mm"] = tuple(base.local_radius_mm * factor for factor in (0.5, 1.0, 2.0))
    if base.weak_seed_minimum_area_mm2 is not None:
        options["weak_seed_minimum_area_mm2"] = tuple(base.weak_seed_minimum_area_mm2 * factor for factor in (0.5, 1.0, 2.0))
    if base.minimum_component_area_mm2 is not None:
        options["minimum_component_area_mm2"] = (0.0, base.minimum_component_area_mm2, 2 * base.minimum_component_area_mm2)
    if base.shape_constraint == "elongated" and analysis_profile == "fine_root":
        options["minimum_elongation"] = (3.0, 4.0, 6.0)
    for _ in range(2):
        previous = best
        for name, values in options.items():
            for value in sorted(set(values) | {getattr(base, name)}):
                try:
                    candidate = replace(best, **{name: value})
                except ValueError:
                    continue
                score = score_candidate(candidate)
                if score > best_score:
                    best, best_score = candidate, score
        if best == previous:
            break
    return best, best_score


def _native_gaussian_sigmas(
    setting: ClassProbabilityRefinementSetting,
    source_shape: tuple[int, int],
    native_shape: tuple[int, int],
    calibration: SpatialCalibration | None,
) -> tuple[float, float]:
    radius_x, radius_y = _native_radii(setting, source_shape, native_shape, calibration)
    return max(0.5, radius_x / 3.0), max(0.5, radius_y / 3.0)


def _native_radii(setting, source_shape, native_shape, calibration) -> tuple[float, float]:
    source_height, source_width = source_shape
    native_height, native_width = native_shape
    if calibration is not None and setting.local_radius_mm is not None:
        radius_source_x = setting.local_radius_mm / calibration.pixel_size_x_mm
        radius_source_y = setting.local_radius_mm / calibration.pixel_size_y_mm
    else:
        radius_source_x = radius_source_y = setting.local_radius_px
    radius_native_x = radius_source_x * native_width / max(1, source_width)
    radius_native_y = radius_source_y * native_height / max(1, source_height)
    return radius_native_x, radius_native_y


def _native_minimum_component_pixels(
    setting: ClassProbabilityRefinementSetting,
    source_shape: tuple[int, int],
    native_shape: tuple[int, int],
    calibration: SpatialCalibration | None,
) -> int:
    source_area = max(1, source_shape[0] * source_shape[1])
    native_area = max(1, native_shape[0] * native_shape[1])
    if calibration is not None and setting.minimum_component_area_mm2 is not None:
        source_pixels = setting.minimum_component_area_mm2 / calibration.pixel_area_mm2
    else:
        source_pixels = float(setting.minimum_component_pixels)
    if source_pixels <= 0:
        return 0
    return max(1, ceil(source_pixels * native_area / source_area))


def _retain_seeded_components(candidate: np.ndarray, seed: np.ndarray) -> np.ndarray:
    count, labels = cv2.connectedComponents(candidate.astype(np.uint8), connectivity=8)
    if count <= 1 or not np.any(seed):
        return np.zeros_like(candidate, dtype=bool)
    seeded_labels = np.unique(labels[seed])
    seeded_labels = seeded_labels[seeded_labels != 0]
    return np.isin(labels, seeded_labels)


def _filter_components(binary: np.ndarray, minimum_pixels: int) -> tuple[np.ndarray, int, int]:
    count, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary.astype(np.uint8), connectivity=8)
    if count <= 1:
        return np.zeros_like(binary, dtype=bool), 0, 0
    sizes = stats[1:, cv2.CC_STAT_AREA]
    keep_labels = np.flatnonzero(sizes >= max(1, minimum_pixels)) + 1 if minimum_pixels > 0 else np.arange(1, count)
    filtered = np.isin(labels, keep_labels)
    return filtered, int(len(keep_labels)), int((count - 1) - len(keep_labels))


def _resize_bool(mask: np.ndarray, source_shape: tuple[int, int]) -> np.ndarray:
    if mask.shape == source_shape:
        return mask.astype(bool, copy=True)
    return cv2.resize(mask.astype(np.uint8), source_shape[::-1], interpolation=cv2.INTER_NEAREST).astype(bool)


def _score_candidate(
    samples: Sequence[RefinementTuningSample],
    project_settings: ProbabilityFieldRefinementSettings,
    class_setting: ClassProbabilityRefinementSetting,
    *,
    analysis_profile: str = "generic",
    feature_cache: OrderedDict | None = None,
) -> tuple[float, float, int, float]:
    candidate_settings = ProbabilityFieldRefinementSettings(
        classes=(class_setting,),
        background_value=project_settings.background_value,
        ignore_values=project_settings.ignore_values,
    )
    if feature_cache is None:
        feature_cache = OrderedDict()
    predictions = [
        _refine(sample.inference, candidate_settings, sample.calibration, analysis_profile, feature_cache).prediction
        for sample in samples
    ]
    score = _score_class_predictions(samples, class_setting.class_value, predictions)
    distance = (
        abs(class_setting.high_threshold - 0.70)
        + abs(class_setting.grow_threshold - 0.35)
        + abs(class_setting.absolute_floor - 0.10)
        + abs(class_setting.local_k - 1.0) * 0.1
        + abs(class_setting.competition_tolerance - 0.10)
    )
    return score[0], score[1], score[2], -distance


def _score_class_predictions(
    samples: Sequence[RefinementTuningSample],
    class_value: int,
    predictions: Sequence[npt.ArrayLike],
) -> tuple[float, float, int, float]:
    true_positive = false_positive = false_negative = 0
    false_components = 0
    for sample, prediction in zip(samples, predictions, strict=True):
        target = np.asarray(sample.target) == class_value
        predicted = np.asarray(prediction) == class_value
        true_positive += int(np.count_nonzero(target & predicted))
        false_positive += int(np.count_nonzero(~target & predicted))
        false_negative += int(np.count_nonzero(target & ~predicted))
        count, labels = cv2.connectedComponents(predicted.astype(np.uint8), connectivity=8)
        for component in range(1, count):
            if not np.any(target[labels == component]):
                false_components += 1
    union = true_positive + false_positive + false_negative
    iou = true_positive / union if union else 1.0
    precision_denominator = true_positive + false_positive
    precision = true_positive / precision_denominator if precision_denominator else 1.0
    return float(iou), float(precision), -int(false_components), 0.0


def _minimum_component_candidates(samples: Sequence[RefinementTuningSample], class_value: int) -> tuple[int, ...]:
    true_sizes: list[int] = []
    false_positive_sizes: list[int] = []
    for sample in samples:
        target_bool = np.asarray(sample.target) == class_value
        target = target_bool.astype(np.uint8)
        count, _labels, stats, _centroids = cv2.connectedComponentsWithStats(target, connectivity=8)
        true_sizes.extend(int(value) for value in stats[1:count, cv2.CC_STAT_AREA])
        raw = (np.asarray(sample.inference.prediction) == class_value).astype(np.uint8)
        raw_count, raw_labels, raw_stats, _raw_centroids = cv2.connectedComponentsWithStats(raw, connectivity=8)
        for component in range(1, raw_count):
            if not np.any(target_bool[raw_labels == component]):
                false_positive_sizes.append(int(raw_stats[component, cv2.CC_STAT_AREA]))
    if not true_sizes:
        return (0, 4)
    upper = max(0, min(true_sizes))
    candidates = {0, min(4, upper)}
    if false_positive_sizes:
        for percentile in (25, 50, 75, 100):
            cutoff = int(np.percentile(false_positive_sizes, percentile)) + 1
            candidates.add(min(max(1, cutoff), upper))
    return tuple(sorted(candidates))
