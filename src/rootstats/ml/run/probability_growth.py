"""Local probability features and deterministic directed, budgeted growth.

This module operates entirely on model-output pixels. Source/physical scales
enter through native radii and the weak-core size/shape measurements.
"""

from __future__ import annotations

from dataclasses import dataclass
from heapq import heapify, heappop, heappush
from math import ceil, hypot
from typing import TYPE_CHECKING

import cv2
import numpy as np

if TYPE_CHECKING:
    from rootstats.analysis.core import SpatialCalibration
    from rootstats.ml.run.probability_refinement import ClassProbabilityRefinementSetting


@dataclass(frozen=True)
class LocalProbabilityFeatures:
    """Reusable native-resolution fields, independent of threshold choices."""

    mean: np.ndarray
    std: np.ndarray
    smoothed: np.ndarray | None
    gradient: np.ndarray | None
    radius_x: float
    radius_y: float


def _blur(probability: np.ndarray, sigma_x: float, sigma_y: float) -> np.ndarray:
    return cv2.GaussianBlur(
        probability, (0, 0), sigmaX=max(0.5, sigma_x), sigmaY=max(0.5, sigma_y), borderType=cv2.BORDER_REFLECT_101
    )


def _directions(radius_x: float, radius_y: float):
    for dy in (-1, 0, 1):
        for dx in (-1, 0, 1):
            if dx or dy:
                yield dy, dx, hypot(dx / radius_x, dy / radius_y)


def local_features(probability: np.ndarray, radii: tuple[float, float], *, gradient: bool) -> LocalProbabilityFeatures:
    """Compute the unchanged legacy moments and optional directional slopes."""
    probability = np.asarray(probability, dtype=np.float32)
    rx, ry = radii
    mean = _blur(probability, rx / 3, ry / 3)
    mean_square = _blur(probability * probability, rx / 3, ry / 3)
    std = np.sqrt(np.maximum(mean_square - mean * mean, 0.0))
    smoothed = slope = None
    if gradient:
        smoothed = _blur(probability, rx / 6, ry / 6)
        slope = np.zeros_like(probability)
        height, width = probability.shape
        for dy, dx, length in _directions(rx, ry):
            ys = slice(max(0, -dy), min(height, height - dy))
            xs = slice(max(0, -dx), min(width, width - dx))
            yt = slice(max(0, dy), min(height, height + dy))
            xt = slice(max(0, dx), min(width, width + dx))
            slope[ys, xs] = np.maximum(slope[ys, xs], (smoothed[ys, xs] - smoothed[yt, xt]) / length)
    return LocalProbabilityFeatures(mean, std, smoothed, slope, rx, ry)


def adaptive_fields(features: LocalProbabilityFeatures, setting: ClassProbabilityRefinementSetting):
    """Return strength, probability threshold and competitor tolerance."""
    mean, std = features.mean, features.std
    high, grow, floor = setting.high_threshold, setting.grow_threshold, setting.absolute_floor
    representative = np.clip(mean + 2 * std, 0, 1)
    if high == grow:
        strength = (representative >= high).astype(np.float32)
    else:
        strength = np.clip((representative - grow) / (high - grow), 0, 1)
    amount = setting.adaptation_strength
    weak_ceiling = grow - amount * (grow - floor)
    strong_ceiling = grow + amount * (high - grow)
    ceiling = (1 - strength) * weak_ceiling + strength * strong_ceiling
    local_k = setting.local_k * (1 + amount * (2 * strength - 1))
    threshold = np.clip(mean + local_k * std, floor, ceiling)
    tolerance = strength * setting.competition_tolerance + (1 - strength) * setting.weak_competition_tolerance
    return strength, threshold, tolerance


def _weak_core(
    probability, candidate, strong_seed, features, setting, source_shape, calibration, analysis_profile
) -> np.ndarray:
    weak = np.zeros_like(candidate)
    if not setting.weak_seed_enabled:
        return weak
    core = (
        candidate
        & (probability >= setting.weak_seed_threshold)
        & (probability >= features.mean + setting.local_k * features.std)
        & (features.smoothed - features.mean >= setting.weak_seed_prominence)
    )
    native_height, native_width = probability.shape
    source_pixel_area = source_shape[0] * source_shape[1] / (native_height * native_width)
    source_minimum = float(setting.weak_seed_minimum_pixels)
    if calibration is not None and setting.weak_seed_minimum_area_mm2 is not None:
        source_minimum = setting.weak_seed_minimum_area_mm2 / calibration.pixel_area_mm2
    minimum = max(2, ceil(source_minimum / source_pixel_area))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(core.astype(np.uint8), connectivity=8)
    accepted = stats[:, cv2.CC_STAT_AREA] >= minimum
    accepted[0] = False
    if setting.shape_constraint == "elongated" and analysis_profile == "fine_root":
        from rootstats.analysis.core import SpatialCalibration
        from rootstats.analysis.fine_root import measure_skeleton_length, skeletonize_mask

        # Without calibration these are source-pixel coordinates; L²/A is unitless.
        pixel_x = source_shape[1] / native_width * (calibration.pixel_size_x_mm if calibration else 1.0)
        pixel_y = source_shape[0] / native_height * (calibration.pixel_size_y_mm if calibration else 1.0)
        native_calibration = SpatialCalibration(pixel_x, pixel_y)
        for label in range(1, count):
            if not accepted[label]:
                continue
            x, y, width, height, area = stats[label]
            region = labels[y:y + height, x:x + width] == label
            # Padding avoids making a bounding-box edge an artificial skeleton boundary.
            skeleton = skeletonize_mask(np.pad(region, 1))
            length = measure_skeleton_length(skeleton, native_calibration)
            accepted[label] = length * length / (area * pixel_x * pixel_y) >= setting.minimum_elongation
    return accepted[labels] & ~strong_seed


def budgeted_growth(
    candidate: np.ndarray,
    seeds: np.ndarray,
    smoothed: np.ndarray,
    destination_cost: np.ndarray,
    budgets: np.ndarray,
    radii: tuple[float, float],
    gradient_limit: float,
) -> np.ndarray:
    """Solve directed multisource shortest paths with per-seed initial budgets.

    Only finite nonnegative edge costs are used. The negative initial distances
    encode each seed's allowance; a pixel is reached exactly when its minimum
    distance is <= 0. Newly reached pixels never replenish the allowance.
    """
    if not np.any(seeds):
        return np.zeros_like(candidate)
    height, width = candidate.shape
    size = height * width
    distances = np.full(size, np.inf, dtype=np.float64)
    indices = np.flatnonzero(seeds)
    distances[indices] = -budgets.ravel()[indices]
    heap = [(float(distances[index]), int(index)) for index in indices]
    heapify(heap)
    distance = memoryview(distances)
    allowed = memoryview(np.ascontiguousarray(candidate).ravel())
    values = memoryview(np.ascontiguousarray(smoothed, dtype=np.float64).ravel())
    costs = memoryview(np.ascontiguousarray(destination_cost, dtype=np.float64).ravel())
    directions = tuple(_directions(*radii))
    while heap:
        current, index = heappop(heap)
        if current != distance[index]:
            continue
        y, x = divmod(index, width)
        value = values[index]
        for dy, dx, step in directions:
            ny, nx = y + dy, x + dx
            if not (0 <= ny < height and 0 <= nx < width):
                continue
            neighbor = ny * width + nx
            if not allowed[neighbor] or value - values[neighbor] > gradient_limit * step + 1e-7:
                continue
            updated = current + step * costs[neighbor]
            if updated <= 1e-12 and updated < distance[neighbor]:
                distance[neighbor] = updated
                heappush(heap, (updated, neighbor))
    return (distances <= 1e-12).reshape(candidate.shape)


def adaptive_support(
    probability: np.ndarray,
    other_probability: np.ndarray,
    candidate: np.ndarray,
    seed: np.ndarray,
    features: LocalProbabilityFeatures,
    strength: np.ndarray,
    tolerance: np.ndarray,
    setting: ClassProbabilityRefinementSetting,
    source_shape: tuple[int, int],
    calibration: SpatialCalibration | None,
    analysis_profile: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Freeze accepted weak cores, then grow from both kinds of seeds."""
    weak_seed = _weak_core(probability, candidate, seed, features, setting, source_shape, calibration, analysis_profile)
    cost = 1 + np.maximum(other_probability - probability, 0) / np.maximum(tolerance, 1e-6)
    budgets = setting.growth_budget * (1 + setting.adaptation_strength * (1 - 2 * strength))
    support = budgeted_growth(
        candidate, seed | weak_seed, features.smoothed, cost, budgets,
        (features.radius_x, features.radius_y), setting.gradient_limit,
    )
    return support, weak_seed
