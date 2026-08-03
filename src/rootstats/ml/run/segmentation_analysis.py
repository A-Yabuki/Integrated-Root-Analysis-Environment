"""Evaluation and descriptive statistics for semantic-segmentation predictions."""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Mapping, Sequence

import numpy as np
import numpy.typing as npt


@dataclass(frozen=True)
class SegmentationClassMetrics:
    """Metrics accumulated for one semantic-segmentation class.

    Parameters
    ----------
    class_value:
        Project class value.
    support, predicted_pixels:
        Manual and predicted pixel counts.
    precision, recall, f1_score, iou:
        Class-specific quality metrics in the range ``[0, 1]``.
    """

    class_value: int
    support: int
    predicted_pixels: int
    precision: float
    recall: float
    f1_score: float
    iou: float


@dataclass(frozen=True)
class SegmentationEvaluationResult:
    """Aggregate comparison between manual masks and model predictions.

    Parameters
    ----------
    image_count, evaluated_pixels:
        Number of compared images and valid pixels.
    accuracy, mean_iou, mean_f1_score:
        Aggregate quality metrics in the range ``[0, 1]``.
    classes:
        Per-class metrics, excluding ignored classes.
    confusion_matrix:
        Manual-by-predicted class count matrix.
    """

    image_count: int
    evaluated_pixels: int
    accuracy: float
    mean_iou: float
    mean_f1_score: float
    classes: tuple[SegmentationClassMetrics, ...]
    confusion_matrix: npt.NDArray[np.int64]


@dataclass(frozen=True)
class SegmentationArea:
    """Pixel-area statistics for one class in one image.

    Parameters
    ----------
    image_name:
        Source image identifier.
    class_value:
        Project class value.
    pixels:
        Number of matching pixels.
    ratio:
        Matching pixels divided by total image pixels.
    """

    image_name: str
    class_value: int
    pixels: int
    ratio: float


@dataclass(frozen=True)
class SegmentationClassAreaSummary:
    """Pixel-area statistics accumulated across multiple images.

    Parameters
    ----------
    class_value:
        Project class value.
    pixels, ratio:
        Aggregate pixel count and dataset area ratio.
    images_present:
        Number of images containing the class.
    """

    class_value: int
    pixels: int
    ratio: float
    images_present: int


@dataclass(frozen=True)
class SegmentationStatisticsResult:
    """Per-image and aggregate area statistics for masks.

    Parameters
    ----------
    image_count, total_pixels:
        Number of analyzed images and pixels.
    image_areas:
        Per-image, per-class area records.
    classes:
        Aggregate per-class summaries.
    """

    image_count: int
    total_pixels: int
    image_areas: tuple[SegmentationArea, ...]
    classes: tuple[SegmentationClassAreaSummary, ...]


def evaluate_segmentation_pairs(
    pairs: Iterable[tuple[npt.ArrayLike, npt.ArrayLike]],
    class_values: Sequence[int],
    *,
    ignored_values: Iterable[int] = (),
) -> SegmentationEvaluationResult:
    """Evaluate prediction masks against manually prepared masks.

    Parameters
    ----------
    pairs:
        Iterable of ``(manual_mask, predicted_mask)`` pairs.
    class_values:
        Ordered unique values represented by the confusion matrix.
    ignored_values:
        Manual class values excluded from metrics.

    Returns
    -------
    SegmentationEvaluationResult
        Aggregate metrics, class metrics, and confusion matrix.

    Raises
    ------
    ValueError
        If class values are invalid or paired mask shapes differ.
    """
    values = tuple(int(value) for value in class_values)
    if not values or len(set(values)) != len(values):
        raise ValueError("class_values must contain unique values.")
    value_to_index = {value: index for index, value in enumerate(values)}
    minimum_value = min(values)
    value_lookup = np.full(max(values) - minimum_value + 1, -1, dtype=np.int64)
    for value, index in value_to_index.items():
        value_lookup[value - minimum_value] = index
    ignored = {int(value) for value in ignored_values}
    matrix = np.zeros((len(values), len(values)), dtype=np.int64)
    image_count = 0

    for teacher, prediction in pairs:
        expected = np.asarray(teacher).reshape(-1)
        actual = np.asarray(prediction).reshape(-1)
        if expected.shape != actual.shape:
            raise ValueError("Manual and predicted masks must have the same shape.")
        valid = np.isin(expected, values) & np.isin(actual, values) & ~np.isin(expected, tuple(ignored))
        if np.any(valid):
            expected_indices = value_lookup[expected[valid].astype(np.int64) - minimum_value]
            actual_indices = value_lookup[actual[valid].astype(np.int64) - minimum_value]
            np.add.at(matrix, (expected_indices, actual_indices), 1)
        image_count += 1

    evaluated_pixels = int(matrix.sum())
    accuracy = _safe_divide(float(np.trace(matrix)), evaluated_pixels)
    class_metrics = []
    for class_value, index in value_to_index.items():
        if class_value in ignored:
            continue
        true_positive = int(matrix[index, index])
        support = int(matrix[index, :].sum())
        predicted = int(matrix[:, index].sum())
        false_positive = predicted - true_positive
        false_negative = support - true_positive
        precision = _safe_divide(true_positive, true_positive + false_positive)
        recall = _safe_divide(true_positive, true_positive + false_negative)
        class_metrics.append(
            SegmentationClassMetrics(
                class_value,
                support,
                predicted,
                precision,
                recall,
                _safe_divide(2 * precision * recall, precision + recall),
                _safe_divide(true_positive, true_positive + false_positive + false_negative),
            )
        )

    present = [item for item in class_metrics if item.support > 0]
    mean_iou = float(np.mean([item.iou for item in present])) if present else 0.0
    mean_f1 = float(np.mean([item.f1_score for item in present])) if present else 0.0
    return SegmentationEvaluationResult(
        image_count,
        evaluated_pixels,
        accuracy,
        mean_iou,
        mean_f1,
        tuple(class_metrics),
        matrix,
    )


def evaluate_indexed_segmentation_pairs(
    pairs: Iterable[tuple[npt.ArrayLike, npt.ArrayLike]],
    class_values: Sequence[int],
) -> SegmentationEvaluationResult:
    """Evaluate masks encoded with contiguous model-output indices.

    Training labels and predictions use ``0..N-1`` internally, while reports
    and checkpoints must retain project class values. This helper calculates
    metrics in the encoded space and maps each class metric back to the
    corresponding project value. Values outside the encoded range, including
    the segmentation ignore index, are excluded by
    :func:`evaluate_segmentation_pairs`.

    Parameters
    ----------
    pairs:
        Iterable of ``(manual_index_mask, predicted_index_mask)`` pairs.
    class_values:
        Project class values in model-output-channel order.

    Returns
    -------
    SegmentationEvaluationResult
        Aggregate metrics and project-value class metrics.

    Raises
    ------
    ValueError
        If ``class_values`` is empty or contains duplicates.
    """
    values = tuple(int(value) for value in class_values)
    if not values or len(set(values)) != len(values):
        raise ValueError("class_values must contain unique values.")
    indexed = evaluate_segmentation_pairs(pairs, tuple(range(len(values))))
    classes = tuple(
        SegmentationClassMetrics(
            values[item.class_value],
            item.support,
            item.predicted_pixels,
            item.precision,
            item.recall,
            item.f1_score,
            item.iou,
        )
        for item in indexed.classes
    )
    return SegmentationEvaluationResult(
        indexed.image_count,
        indexed.evaluated_pixels,
        indexed.accuracy,
        indexed.mean_iou,
        indexed.mean_f1_score,
        classes,
        indexed.confusion_matrix,
    )


def summarize_segmentation_masks(
    masks: Iterable[tuple[str, npt.ArrayLike]],
    class_values: Sequence[int],
    *,
    valid_masks: Iterable[npt.ArrayLike | None] | None = None,
) -> SegmentationStatisticsResult:
    """Calculate per-image and aggregate class areas for masks.

    Parameters
    ----------
    masks:
        Iterable of ``(image_name, class_value_mask)`` pairs.
    class_values:
        Class values included in the output.
    valid_masks:
        Optional valid-region masks corresponding one-to-one with ``masks``.
        Pixels outside each valid region are excluded from counts and ratios.

    Returns
    -------
    SegmentationStatisticsResult
        Per-image areas and aggregate class summaries.
    """
    values = tuple(int(value) for value in class_values)
    total_counts = {value: 0 for value in values}
    images_present = {value: 0 for value in values}
    image_areas: list[SegmentationArea] = []
    total_pixels = 0
    image_count = 0

    regions = iter(valid_masks) if valid_masks is not None else None
    missing = object()
    for image_name, source in masks:
        mask = np.asarray(source)
        region = None if regions is None else next(regions, missing)
        if region is missing:
            raise ValueError("valid_masks must contain one region for every class-value mask.")
        if region is None:
            valid = np.ones(mask.shape, dtype=bool)
        else:
            valid = np.asarray(region, dtype=bool)
            if valid.shape != mask.shape:
                raise ValueError("Each valid-region mask must match its class-value mask.")
        pixels_in_image = int(np.count_nonzero(valid))
        total_pixels += pixels_in_image
        image_count += 1
        for class_value in values:
            pixels = int(np.count_nonzero((mask == class_value) & valid))
            total_counts[class_value] += pixels
            if pixels:
                images_present[class_value] += 1
            image_areas.append(SegmentationArea(image_name, class_value, pixels, _safe_divide(pixels, pixels_in_image)))
    if regions is not None and next(regions, missing) is not missing:
        raise ValueError("valid_masks contains more regions than class-value masks.")

    summaries = tuple(
        SegmentationClassAreaSummary(
            class_value,
            total_counts[class_value],
            _safe_divide(total_counts[class_value], total_pixels),
            images_present[class_value],
        )
        for class_value in values
    )
    return SegmentationStatisticsResult(image_count, total_pixels, tuple(image_areas), summaries)


def write_csv_records(path: str | Path, records: Iterable[Mapping[str, object]]) -> None:
    """Write mapping records using the first record as the CSV schema.

    Parameters
    ----------
    path:
        Destination CSV path.
    records:
        Ordered mapping records with compatible keys.

    Raises
    ------
    ValueError
        If no records are supplied.
    """
    rows = [dict(record) for record in records]
    if not rows:
        raise ValueError("No records are available for CSV output.")
    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _safe_divide(numerator: float, denominator: float) -> float:
    """Divide two values while treating a zero denominator as zero.

    Parameters
    ----------
    numerator, denominator:
        Values to divide.

    Returns
    -------
    float
        Quotient, or ``0.0`` when ``denominator`` is zero.
    """
    return float(numerator / denominator) if denominator else 0.0
