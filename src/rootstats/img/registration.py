"""Time-series image registration and common valid-region calculation."""

from __future__ import annotations

import csv
import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TypeVar

import cv2
import numpy as np
import numpy.typing as npt

from rootstats.img import cv2ext
from rootstats.img.transforms import PyramidEccRegistration, compose_affine

_Item = TypeVar("_Item")
ProgressCallback = Callable[[int, int, str], None]
CancelCallback = Callable[[], bool]


class RegistrationCancelled(RuntimeError):
    """Raised when a caller cancels time-series registration."""


@dataclass(frozen=True)
class TimeSeriesRegistrationSettings:
    """Configuration for time-series image registration.

    Parameters
    ----------
    strategy:
        ``"sequential"`` aligns each image with the last accepted image.
        ``"fixed"`` aligns every image directly with the first image.
    failure_policy:
        ``"exclude"`` omits failed or low-quality frames. ``"stop"`` raises
        an exception as soon as a frame fails quality checks.
    bidirectional_check:
        Whether to estimate a reverse transform and measure round-trip error.
    max_level, gamma, min_ecc_score, max_translation_px:
        Parameters forwarded to :class:`PyramidEccRegistration`.
    max_bidirectional_error_px:
        Maximum accepted corner displacement after a forward/reverse
        round-trip.
    """

    strategy: str = "sequential"
    failure_policy: str = "exclude"
    bidirectional_check: bool = True
    max_level: int = 4
    gamma: float = 2.2
    min_ecc_score: float = 0.8
    max_translation_px: float = 50.0
    max_bidirectional_error_px: float = 3.0

    def __post_init__(self) -> None:
        if self.strategy not in {"sequential", "fixed"}:
            raise ValueError(f"Unsupported registration strategy: {self.strategy}")
        if self.failure_policy not in {"exclude", "stop"}:
            raise ValueError(f"Unsupported registration failure policy: {self.failure_policy}")
        if self.max_bidirectional_error_px < 0:
            raise ValueError("max_bidirectional_error_px cannot be negative.")

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-compatible settings mapping.

        Returns
        -------
        dict[str, object]
            Registration settings.
        """
        return {
            "strategy": self.strategy,
            "failure_policy": self.failure_policy,
            "bidirectional_check": self.bidirectional_check,
            "max_level": self.max_level,
            "gamma": self.gamma,
            "min_ecc_score": self.min_ecc_score,
            "max_translation_px": self.max_translation_px,
            "max_bidirectional_error_px": self.max_bidirectional_error_px,
        }


@dataclass(frozen=True)
class RegisteredFrame:
    """Transform and quality measurements for one time-series frame.

    Parameters
    ----------
    index, name:
        Frame position and user-visible identifier.
    reference_index:
        Frame used to estimate the pairwise transform.
    included:
        Whether this frame contributes to analysis and the common region.
    pair_matrix:
        Sampling transform from reference coordinates to this frame.
    cumulative_matrix:
        Sampling transform from the first frame's coordinates to this frame.
    ecc_score:
        Forward ECC score.
    translation_x, translation_y, rotation_degrees, scale_x, scale_y:
        Pairwise affine measurements.
    bidirectional_error_px:
        Maximum corner displacement after forward/reverse composition.
    is_error, error_detail, low_correlation, large_drift:
        Registration and quality status.
    """

    index: int
    name: str
    reference_index: int
    included: bool
    pair_matrix: npt.NDArray[np.float32]
    cumulative_matrix: npt.NDArray[np.float32]
    ecc_score: float
    translation_x: float
    translation_y: float
    rotation_degrees: float
    scale_x: float
    scale_y: float
    bidirectional_error_px: float
    is_error: bool
    error_detail: str
    low_correlation: bool
    large_drift: bool

    @property
    def has_quality_warning(self) -> bool:
        """Return whether any quality check rejected the frame.

        Returns
        -------
        bool
            ``True`` for registration errors or failed quality thresholds.
        """
        return self.index > 0 and not self.included


@dataclass(frozen=True)
class TimeSeriesRegistrationResult:
    """Transforms, valid masks, and common region for one image series.

    Parameters
    ----------
    frames:
        Per-frame transforms and quality information.
    valid_masks:
        Per-frame masks indicating pixels sampled from the original image.
        Excluded frames contain an all-false mask.
    common_valid_mask:
        Logical intersection of valid masks for all included frames.
    image_shape:
        Shared ``(height, width)`` of the sequence.
    settings:
        Settings used to calculate the result.
    """

    frames: tuple[RegisteredFrame, ...]
    valid_masks: tuple[npt.NDArray[np.bool_], ...]
    common_valid_mask: npt.NDArray[np.bool_]
    image_shape: tuple[int, int]
    settings: TimeSeriesRegistrationSettings

    @property
    def included_indices(self) -> tuple[int, ...]:
        """Return indices of frames retained for analysis.

        Returns
        -------
        tuple[int, ...]
            Included frame indices.
        """
        return tuple(frame.index for frame in self.frames if frame.included)

    @property
    def common_area_ratio(self) -> float:
        """Return the common valid region as a fraction of image area.

        Returns
        -------
        float
            Common valid fraction in the range ``[0, 1]``.
        """
        return float(np.count_nonzero(self.common_valid_mask) / self.common_valid_mask.size)

    def warp_image(self, image: npt.ArrayLike, index: int) -> npt.NDArray:
        """Warp one source image into the first-frame coordinate system.

        Parameters
        ----------
        image:
            Original grayscale or color image.
        index:
            Frame index whose cumulative matrix is applied.

        Returns
        -------
        numpy.ndarray
            Linearly interpolated aligned image.
        """
        return _warp(image, self.frames[index].cumulative_matrix, self.image_shape, cv2.INTER_LINEAR)

    def warp_mask(self, mask: npt.ArrayLike, index: int, *, border_value: int = 0) -> npt.NDArray:
        """Warp a class-value mask without interpolating class IDs.

        Parameters
        ----------
        mask:
            Original two-dimensional class-value mask.
        index:
            Frame index whose cumulative matrix is applied.
        border_value:
            Value assigned outside the source image.

        Returns
        -------
        numpy.ndarray
            Nearest-neighbour aligned mask.
        """
        return _warp(mask, self.frames[index].cumulative_matrix, self.image_shape, cv2.INTER_NEAREST, border_value)

    def quality_records(self) -> list[dict[str, object]]:
        """Return serializable per-frame quality records.

        Returns
        -------
        list[dict[str, object]]
            Records suitable for CSV or JSON output.
        """
        return [
            {
                "index": frame.index,
                "name": frame.name,
                "reference_index": frame.reference_index,
                "included": frame.included,
                "ecc_score": frame.ecc_score,
                "translation_x_px": frame.translation_x,
                "translation_y_px": frame.translation_y,
                "rotation_degrees": frame.rotation_degrees,
                "scale_x": frame.scale_x,
                "scale_y": frame.scale_y,
                "bidirectional_error_px": frame.bidirectional_error_px,
                "is_error": frame.is_error,
                "low_correlation": frame.low_correlation,
                "large_drift": frame.large_drift,
                "error_detail": frame.error_detail,
                "pair_matrix": frame.pair_matrix.tolist(),
                "cumulative_matrix": frame.cumulative_matrix.tolist(),
            }
            for frame in self.frames
        ]


@dataclass(frozen=True)
class RegistrationExportResult:
    """Files written for an exported registration series.

    Parameters
    ----------
    output_dir:
        Root directory of the exported series.
    files:
        All image, mask, CSV, and JSON paths written by the export.
    """

    output_dir: Path
    files: tuple[Path, ...]


def export_registration_result(
    result: TimeSeriesRegistrationResult,
    image_paths: Sequence[str | Path],
    output_dir: str | Path,
    *,
    overwrite: bool = False,
) -> RegistrationExportResult:
    """Export aligned images, valid regions, and registration metadata.

    Only frames retained by quality checks are exported as aligned images.
    Excluded-frame diagnostics remain available in CSV and JSON.

    Parameters
    ----------
    result:
        Completed registration result.
    image_paths:
        Original image paths corresponding one-to-one with result frames.
    output_dir:
        Destination series directory.
    overwrite:
        Whether existing output files may be replaced.

    Returns
    -------
    RegistrationExportResult
        Export root and written paths.

    Raises
    ------
    ValueError
        If the number of paths differs from the number of frames.
    FileExistsError
        If an output exists and ``overwrite`` is false.
    """
    paths = tuple(Path(path) for path in image_paths)
    if len(paths) != len(result.frames):
        raise ValueError("image_paths must correspond one-to-one with registration frames.")
    destination = Path(output_dir)
    image_dir = destination / "aligned_images"
    valid_dir = destination / "valid_masks"
    targets: list[Path] = [destination / "common_valid_mask.png", destination / "quality.csv", destination / "registration.json"]
    for frame, path in zip(result.frames, paths, strict=True):
        if not frame.included:
            continue
        filename = f"{frame.index:04d}_{path.stem}.png"
        targets.extend((image_dir / filename, valid_dir / filename))
    if not overwrite:
        existing = next((path for path in targets if path.exists()), None)
        if existing is not None:
            raise FileExistsError(existing)

    image_dir.mkdir(parents=True, exist_ok=True)
    valid_dir.mkdir(parents=True, exist_ok=True)
    written: list[Path] = []
    for frame, path, valid_mask in zip(result.frames, paths, result.valid_masks, strict=True):
        if not frame.included:
            continue
        source = cv2ext.imread(str(path), cv2.IMREAD_COLOR)
        if source is None:
            raise OSError(f"Could not read registration image: {path}")
        filename = f"{frame.index:04d}_{path.stem}.png"
        aligned_path = image_dir / filename
        valid_path = valid_dir / filename
        cv2ext.imwrite(str(aligned_path), result.warp_image(source, frame.index))
        cv2ext.imwrite(str(valid_path), valid_mask.astype(np.uint8) * 255)
        written.extend((aligned_path, valid_path))

    common_path = destination / "common_valid_mask.png"
    cv2ext.imwrite(str(common_path), result.common_valid_mask.astype(np.uint8) * 255)
    written.append(common_path)
    quality_records = result.quality_records()
    csv_path = destination / "quality.csv"
    destination.mkdir(parents=True, exist_ok=True)
    csv_fields = tuple(key for key in quality_records[0] if key not in {"pair_matrix", "cumulative_matrix"})
    with csv_path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=csv_fields)
        writer.writeheader()
        writer.writerows({key: record[key] for key in csv_fields} for record in quality_records)
    written.append(csv_path)
    json_path = destination / "registration.json"
    with json_path.open("w", encoding="utf-8") as stream:
        json.dump(
            {
                "schema_version": 1,
                "settings": result.settings.to_dict(),
                "image_shape": list(result.image_shape),
                "common_area_ratio": result.common_area_ratio,
                "frames": quality_records,
            },
            stream,
            indent=2,
            ensure_ascii=False,
        )
    written.append(json_path)
    return RegistrationExportResult(destination, tuple(written))


def group_time_series_paths(
    paths: Sequence[str | Path],
    *,
    group_pattern: str = "",
    timestamp_pattern: str = "",
    timestamp_format: str = "%Y%m%d",
) -> dict[str, tuple[Path, ...]]:
    """Group and chronologically order image paths for registration.

    Parameters
    ----------
    paths:
        Image paths participating in registration.
    group_pattern:
        Optional regular expression whose first capture group, or complete
        match, identifies a series.
    timestamp_pattern:
        Optional regular expression whose first capture group, or complete
        match, extracts a timestamp from each filename.
    timestamp_format:
        ``datetime.strptime`` format for extracted timestamps.

    Returns
    -------
    dict[str, tuple[pathlib.Path, ...]]
        Series in ascending name order, with each series ordered by timestamp
        and then filename.

    Raises
    ------
    re.error
        If either regular expression is invalid.
    ValueError
        If an extracted timestamp does not match ``timestamp_format``.
    """
    group_regex = re.compile(group_pattern) if group_pattern else None
    timestamp_regex = re.compile(timestamp_pattern) if timestamp_pattern else None
    grouped: dict[str, list[tuple[datetime | None, Path]]] = {}
    for value in paths:
        path = Path(value)
        group = "default"
        if group_regex is not None and (match := group_regex.search(path.name)) is not None:
            group = match.group(1) if match.lastindex else match.group(0)
        captured_at = None
        if timestamp_regex is not None and (match := timestamp_regex.search(path.name)) is not None:
            timestamp_text = match.group(1) if match.lastindex else match.group(0)
            captured_at = datetime.strptime(timestamp_text, timestamp_format)
        grouped.setdefault(group, []).append((captured_at, path))
    return {
        group: tuple(
            path
            for _captured_at, path in sorted(
                items,
                key=lambda item: (
                    item[0] is None,
                    item[0] or datetime.max,
                    item[1].name.casefold(),
                    str(item[1]).casefold(),
                ),
            )
        )
        for group, items in sorted(grouped.items(), key=lambda item: item[0].casefold())
    }


def register_time_series(
    images: Sequence[npt.ArrayLike],
    *,
    names: Sequence[str] | None = None,
    settings: TimeSeriesRegistrationSettings | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> TimeSeriesRegistrationResult:
    """Register an in-memory image sequence.

    Parameters
    ----------
    images:
        Time-ordered source images.
    names:
        Optional identifiers corresponding to ``images``.
    settings:
        Registration and quality settings.
    progress_callback:
        Optional callback receiving completed count, total count, and name.
    cancel_callback:
        Optional callback returning ``True`` when processing should stop.

    Returns
    -------
    TimeSeriesRegistrationResult
        Composed transforms and common valid region.
    """
    frame_names = list(names) if names is not None else [str(index) for index in range(len(images))]
    return _register_items(
        images,
        frame_names,
        lambda image: np.asarray(image),
        settings or TimeSeriesRegistrationSettings(),
        progress_callback,
        cancel_callback,
    )


def register_image_paths(
    paths: Sequence[str | Path],
    *,
    settings: TimeSeriesRegistrationSettings | None = None,
    progress_callback: ProgressCallback | None = None,
    cancel_callback: CancelCallback | None = None,
) -> TimeSeriesRegistrationResult:
    """Register a sequence loaded incrementally from image paths.

    Parameters
    ----------
    paths:
        Time-ordered image paths.
    settings:
        Registration and quality settings.
    progress_callback:
        Optional callback receiving completed count, total count, and name.
    cancel_callback:
        Optional callback returning ``True`` when processing should stop.

    Returns
    -------
    TimeSeriesRegistrationResult
        Composed transforms and common valid region.
    """
    normalized = [Path(path) for path in paths]

    def load(path: Path) -> npt.NDArray[np.uint8]:
        image = cv2ext.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise OSError(f"Could not read registration image: {path}")
        return image

    return _register_items(
        normalized,
        [path.name for path in normalized],
        load,
        settings or TimeSeriesRegistrationSettings(),
        progress_callback,
        cancel_callback,
    )


def _register_items(
    items: Sequence[_Item],
    names: Sequence[str],
    loader: Callable[[_Item], npt.NDArray],
    settings: TimeSeriesRegistrationSettings,
    progress_callback: ProgressCallback | None,
    cancel_callback: CancelCallback | None,
) -> TimeSeriesRegistrationResult:
    """Register a generic sequence through a caller-provided image loader.

    Parameters
    ----------
    items:
        Time-ordered objects understood by ``loader``.
    names:
        User-visible frame identifiers.
    loader:
        Function loading one image array from an item.
    settings:
        Registration and quality settings.
    progress_callback:
        Optional progress notification callback.
    cancel_callback:
        Optional cancellation-state callback.

    Returns
    -------
    TimeSeriesRegistrationResult
        Composed transforms and valid regions.
    """
    if not items:
        raise ValueError("At least one image is required for registration.")
    if len(names) != len(items):
        raise ValueError("names and images must have the same length.")

    registration = PyramidEccRegistration(
        max_level=settings.max_level,
        gamma=settings.gamma,
        min_ecc_score=settings.min_ecc_score,
        max_drift_threshold=settings.max_translation_px,
    )
    first = loader(items[0])
    shape = tuple(int(value) for value in first.shape[:2])
    identity = np.eye(2, 3, dtype=np.float32)
    first_frame = RegisteredFrame(
        0,
        names[0],
        0,
        True,
        identity.copy(),
        identity.copy(),
        1.0,
        0.0,
        0.0,
        0.0,
        1.0,
        1.0,
        0.0,
        False,
        "",
        False,
        False,
    )
    frames = [first_frame]
    valid_masks = [np.ones(shape, dtype=bool)]
    fixed_image = first
    reference_image = first
    reference_index = 0
    reference_cumulative = identity
    if progress_callback is not None:
        progress_callback(1, len(items), names[0])

    for index in range(1, len(items)):
        if cancel_callback is not None and cancel_callback():
            raise RegistrationCancelled("Image registration was cancelled.")
        moving = loader(items[index])
        if moving.shape[:2] != shape:
            raise ValueError("All registration images must have the same dimensions.")
        if settings.strategy == "fixed":
            reference_image = fixed_image
            reference_index = 0
            reference_cumulative = identity

        pair = registration.align_pair(reference_image, moving)
        bidirectional_error = 0.0
        reverse_error = ""
        if settings.bidirectional_check and not pair.is_error:
            reverse = registration.align_pair(moving, reference_image)
            if reverse.is_error:
                bidirectional_error = float("inf")
                reverse_error = reverse.error_detail
            else:
                bidirectional_error = _round_trip_error(pair.matrix, reverse.matrix, shape)

        quality_failed = pair.is_error or pair.low_correlation or pair.large_drift or bidirectional_error > settings.max_bidirectional_error_px
        if quality_failed and settings.failure_policy == "stop":
            detail = pair.error_detail or reverse_error or f"Registration quality check failed for {names[index]}."
            raise RuntimeError(detail)

        included = not quality_failed
        cumulative = (
            compose_affine(pair.matrix, reference_cumulative) if not pair.is_error else np.asarray(reference_cumulative, dtype=np.float32).copy()
        )
        frames.append(
            RegisteredFrame(
                index,
                names[index],
                reference_index,
                included,
                np.asarray(pair.matrix, dtype=np.float32),
                cumulative,
                pair.ecc_score,
                pair.translation_x,
                pair.translation_y,
                pair.rotation_degrees,
                pair.scale_x,
                pair.scale_y,
                bidirectional_error,
                pair.is_error,
                pair.error_detail or reverse_error,
                pair.low_correlation,
                pair.large_drift,
            )
        )
        valid_masks.append(_valid_mask(cumulative, shape) if included else np.zeros(shape, dtype=bool))
        if included and settings.strategy == "sequential":
            reference_image = moving
            reference_index = index
            reference_cumulative = cumulative
        if progress_callback is not None:
            progress_callback(index + 1, len(items), names[index])

    included_masks = [mask for frame, mask in zip(frames, valid_masks, strict=True) if frame.included]
    common = np.logical_and.reduce(included_masks) if included_masks else np.zeros(shape, dtype=bool)
    return TimeSeriesRegistrationResult(tuple(frames), tuple(valid_masks), common, shape, settings)


def _round_trip_error(
    forward: npt.ArrayLike,
    reverse: npt.ArrayLike,
    shape: tuple[int, int],
) -> float:
    """Measure maximum displacement after forward/reverse composition.

    Parameters
    ----------
    forward:
        Sampling transform from fixed to moving coordinates.
    reverse:
        Sampling transform from moving to fixed coordinates.
    shape:
        Shared image height and width.

    Returns
    -------
    float
        Maximum round-trip displacement among the four image corners.
    """
    height, width = shape
    corners = np.asarray(((0, 0), (width - 1, 0), (0, height - 1), (width - 1, height - 1)), dtype=np.float64)
    homogeneous = np.column_stack((corners, np.ones(len(corners), dtype=np.float64)))
    round_trip = compose_affine(reverse, forward)
    transformed = (np.asarray(round_trip, dtype=np.float64) @ homogeneous.T).T
    return float(np.max(np.linalg.norm(transformed - corners, axis=1)))


def _valid_mask(matrix: npt.ArrayLike, shape: tuple[int, int]) -> npt.NDArray[np.bool_]:
    """Warp an all-valid source mask into the common coordinate system.

    Parameters
    ----------
    matrix:
        Cumulative sampling transform.
    shape:
        Shared image height and width.

    Returns
    -------
    numpy.ndarray
        Boolean mask of pixels backed by the source image.
    """
    source = np.ones(shape, dtype=np.uint8)
    return _warp(source, matrix, shape, cv2.INTER_NEAREST).astype(bool)


def _warp(
    source: npt.ArrayLike,
    matrix: npt.ArrayLike,
    shape: tuple[int, int],
    interpolation: int,
    border_value: int = 0,
) -> npt.NDArray:
    """Apply one cumulative sampling transform.

    Parameters
    ----------
    source:
        Original image or class-value mask.
    matrix:
        Cumulative sampling transform.
    shape:
        Output image height and width.
    interpolation:
        OpenCV interpolation flag.
    border_value:
        Constant value used outside the source image.

    Returns
    -------
    numpy.ndarray
        Warped source array.
    """
    height, width = shape
    return cv2.warpAffine(
        np.asarray(source),
        np.asarray(matrix, dtype=np.float32),
        (width, height),
        flags=interpolation | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=border_value,
    )
