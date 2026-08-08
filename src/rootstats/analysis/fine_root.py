"""Fine-root morphology and time-series measurements from segmentation masks."""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from datetime import datetime
from math import hypot
from typing import Iterable, Sequence

import numpy as np
import numpy.typing as npt

from rootstats.analysis.core import AnalysisRecord, SpatialCalibration


@dataclass(frozen=True)
class FineRootImageMetrics:
    """Fine-root measurements for one image.

    Parameters
    ----------
    image_name, group, captured_at:
        Observation identity and optional series metadata.
    root_pixels, component_count:
        Retained foreground pixels and connected components.
    projected_area_mm2, area_ratio:
        Physical projected area and fraction of the observation image.
    root_length_mm, length_density_mm_per_cm2:
        Skeleton length and length per square centimetre of observation area.
    trend_root_length_mm, trend_projected_area_mm2:
        Smoothed values within the observation group.
    """

    image_name: str
    group: str
    captured_at: datetime | None
    root_pixels: int
    component_count: int
    projected_area_mm2: float
    area_ratio: float
    root_length_mm: float
    length_density_mm_per_cm2: float
    trend_root_length_mm: float
    trend_projected_area_mm2: float


@dataclass(frozen=True)
class FineRootAnalysisResult:
    """Fine-root image metrics and aggregate means.

    Parameters
    ----------
    records:
        Per-image metrics in group and observation order.
    mean_root_length_mm, mean_projected_area_mm2, mean_area_ratio:
        Arithmetic means across analyzed images.
    """

    records: tuple[FineRootImageMetrics, ...]
    mean_root_length_mm: float
    mean_projected_area_mm2: float
    mean_area_ratio: float


def parse_capture_time(name: str, pattern: str = "", datetime_format: str = "%Y%m%d") -> datetime | None:
    """Extract an observation time from an image name.

    Parameters
    ----------
    name:
        Image filename or identifier.
    pattern:
        Regular expression whose first capture group, or complete match, is
        parsed. An empty pattern disables extraction.
    datetime_format:
        ``datetime.strptime`` format applied to the matched text.

    Returns
    -------
    datetime or None
        Parsed observation time, or ``None`` when no pattern matches.

    Raises
    ------
    ValueError
        If a matched value does not conform to ``datetime_format``.
    """
    if not pattern:
        return None
    match = re.search(pattern, name)
    if match is None:
        return None
    value = match.group(1) if match.lastindex else match.group(0)
    return datetime.strptime(value, datetime_format)


def parse_group(name: str, pattern: str = "") -> str:
    """Extract a series group from an image name.

    Parameters
    ----------
    name:
        Image filename or identifier.
    pattern:
        Regular expression whose first capture group, or complete match,
        identifies the series. An empty or unmatched pattern returns
        ``"default"``.

    Returns
    -------
    str
        Extracted series identifier.
    """
    if not pattern:
        return "default"
    match = re.search(pattern, name)
    if match is None:
        return "default"
    return match.group(1) if match.lastindex else match.group(0)


def class_mask(mask: npt.ArrayLike, class_values: Iterable[int]) -> npt.NDArray[np.bool_]:
    """Convert a class-value mask to a combined binary target mask.

    Parameters
    ----------
    mask:
        Two-dimensional class-value mask.
    class_values:
        Values treated as the target structure.

    Returns
    -------
    numpy.ndarray
        Boolean target mask.

    Raises
    ------
    ValueError
        If the mask is not two-dimensional or no class values are supplied.
    """
    source = np.asarray(mask)
    values = tuple(int(value) for value in class_values)
    if source.ndim != 2:
        raise ValueError("Fine-root analysis requires a two-dimensional mask.")
    if not values:
        raise ValueError("At least one root class value is required.")
    return np.isin(source, values)


def filter_small_components(binary: npt.ArrayLike, minimum_pixels: int) -> tuple[npt.NDArray[np.bool_], int]:
    """Remove connected components below a pixel threshold.

    Parameters
    ----------
    binary:
        Two-dimensional foreground mask.
    minimum_pixels:
        Minimum retained component area in pixels.

    Returns
    -------
    tuple[numpy.ndarray, int]
        Filtered mask and retained component count.
    """
    from scipy import ndimage

    source = np.asarray(binary, dtype=bool)
    labels, count = ndimage.label(source, structure=np.ones((3, 3), dtype=np.uint8))
    if count == 0:
        return source, 0
    sizes = np.bincount(labels.reshape(-1))
    keep = sizes >= max(1, int(minimum_pixels))
    keep[0] = False
    filtered = keep[labels]
    return filtered, int(np.count_nonzero(keep))


def skeletonize_mask(binary: npt.ArrayLike) -> npt.NDArray[np.bool_]:
    """Reduce a binary structure to a one-pixel-wide skeleton.

    Parameters
    ----------
    binary:
        Two-dimensional foreground mask.

    Returns
    -------
    numpy.ndarray
        Boolean skeleton.
    """
    from skimage.morphology import skeletonize

    return np.asarray(skeletonize(np.asarray(binary, dtype=bool)), dtype=bool)


def measure_skeleton_length(skeleton: npt.ArrayLike, calibration: SpatialCalibration) -> float:
    """Measure skeleton graph length using physical horizontal and vertical scales.

    Diagonal links are counted only when no orthogonal bridge exists. This
    avoids triangular over-counting around corners and branch junctions.

    Parameters
    ----------
    skeleton:
        Two-dimensional one-pixel-wide skeleton.
    calibration:
        Horizontal and vertical pixel dimensions.

    Returns
    -------
    float
        Total skeleton length in millimetres.
    """
    source = np.asarray(skeleton, dtype=bool)
    horizontal = np.count_nonzero(source[:, :-1] & source[:, 1:])
    vertical = np.count_nonzero(source[:-1, :] & source[1:, :])

    down_right = source[:-1, :-1] & source[1:, 1:]
    down_right &= ~(source[:-1, 1:] | source[1:, :-1])
    down_left = source[:-1, 1:] & source[1:, :-1]
    down_left &= ~(source[:-1, :-1] | source[1:, 1:])
    diagonal = np.count_nonzero(down_right) + np.count_nonzero(down_left)

    return float(
        horizontal * calibration.pixel_size_x_mm
        + vertical * calibration.pixel_size_y_mm
        + diagonal * hypot(calibration.pixel_size_x_mm, calibration.pixel_size_y_mm)
    )


def smooth_series(values: Sequence[float], method: str = "moving_average", window: int = 3) -> npt.NDArray[np.float64]:
    """Extract a display trend from an ordered numeric series.

    Parameters
    ----------
    values:
        Ordered observations.
    method:
        ``"moving_average"`` or ``"none"``.
    window:
        Centred moving-average window. Even values are increased by one.

    Returns
    -------
    numpy.ndarray
        Smoothed values with the same length as the input.

    Raises
    ------
    ValueError
        If the trend method is unsupported.
    """
    source = np.asarray(values, dtype=np.float64)
    if method == "none" or source.size < 2:
        return source.copy()
    if method != "moving_average":
        raise ValueError(f"Unsupported trend method: {method}")
    window = max(1, int(window))
    if window % 2 == 0:
        window += 1
    radius = window // 2
    return np.asarray([np.mean(source[max(0, index - radius) : min(source.size, index + radius + 1)]) for index in range(source.size)])


def analyze_fine_root_records(
    records: Sequence[AnalysisRecord],
    *,
    root_class_values: Iterable[int],
    calibration: SpatialCalibration,
    minimum_component_area_mm2: float = 0.0,
    trend_method: str = "moving_average",
    trend_window: int = 3,
) -> FineRootAnalysisResult:
    """Measure fine-root morphology and extract trends for mask records.

    Parameters
    ----------
    records:
        Segmentation masks with optional observation times and group IDs.
    root_class_values:
        Class values combined into the root foreground.
    calibration:
        Physical dimensions of one pixel.
    minimum_component_area_mm2:
        Components smaller than this projected area are treated as noise.
    trend_method, trend_window:
        Trend extraction method and centred window size.

    Returns
    -------
    FineRootAnalysisResult
        Per-image physical metrics and aggregate means.
    """
    values = tuple(int(value) for value in root_class_values)
    minimum_pixels = int(np.ceil(max(0.0, minimum_component_area_mm2) / calibration.pixel_area_mm2))
    measured: list[FineRootImageMetrics] = []
    for record in records:
        source = np.asarray(record.mask)
        valid = np.ones(source.shape, dtype=bool) if record.valid_mask is None else np.asarray(record.valid_mask, dtype=bool)
        if valid.shape != source.shape:
            raise ValueError("The valid-region mask must have the same shape as the class-value mask.")
        binary, component_count = filter_small_components(class_mask(source, values) & valid, minimum_pixels)
        root_pixels = int(np.count_nonzero(binary))
        image_pixels = int(np.count_nonzero(valid))
        image_area_mm2 = image_pixels * calibration.pixel_area_mm2
        projected_area_mm2 = root_pixels * calibration.pixel_area_mm2
        root_length_mm = measure_skeleton_length(skeletonize_mask(binary), calibration)
        measured.append(
            FineRootImageMetrics(
                image_name=record.name,
                group=record.group,
                captured_at=record.captured_at,
                root_pixels=root_pixels,
                component_count=component_count,
                projected_area_mm2=projected_area_mm2,
                area_ratio=projected_area_mm2 / image_area_mm2 if image_area_mm2 else 0.0,
                root_length_mm=root_length_mm,
                length_density_mm_per_cm2=root_length_mm / (image_area_mm2 / 100.0) if image_area_mm2 else 0.0,
                trend_root_length_mm=root_length_mm,
                trend_projected_area_mm2=projected_area_mm2,
            )
        )

    ordered: list[FineRootImageMetrics] = []
    for group in sorted({item.group for item in measured}):
        group_records = [item for item in measured if item.group == group]
        group_records.sort(key=lambda item: (item.captured_at is None, item.captured_at or datetime.max, item.image_name.casefold()))
        length_trend = smooth_series([item.root_length_mm for item in group_records], trend_method, trend_window)
        area_trend = smooth_series([item.projected_area_mm2 for item in group_records], trend_method, trend_window)
        ordered.extend(
            replace(item, trend_root_length_mm=float(length_trend[index]), trend_projected_area_mm2=float(area_trend[index]))
            for index, item in enumerate(group_records)
        )

    if not ordered:
        return FineRootAnalysisResult((), 0.0, 0.0, 0.0)
    return FineRootAnalysisResult(
        tuple(ordered),
        float(np.mean([item.root_length_mm for item in ordered])),
        float(np.mean([item.projected_area_mm2 for item in ordered])),
        float(np.mean([item.area_ratio for item in ordered])),
    )


class FineRootAnalysisProvider:
    """Registry-compatible provider for :func:`analyze_fine_root_records`."""

    id = "fine_root"

    def analyze(self, records: Sequence[AnalysisRecord], **options) -> FineRootAnalysisResult:
        """Analyze records using fine-root options.

        Parameters
        ----------
        records:
            Input masks and series metadata.
        **options:
            Arguments forwarded to :func:`analyze_fine_root_records`.

        Returns
        -------
        FineRootAnalysisResult
            Physical root metrics and trends.
        """
        return analyze_fine_root_records(records, **options)
