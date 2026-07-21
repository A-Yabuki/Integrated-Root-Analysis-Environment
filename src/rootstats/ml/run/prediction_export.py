"""UI-independent persistence for semantic-segmentation predictions."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Mapping

import cv2
import numpy as np
import numpy.typing as npt

PredictionImageFormat = Literal["color", "class_id", "both"]


@dataclass(frozen=True)
class PredictionExportResult:
    """Summary of one prediction-image export.

    Parameters
    ----------
    image_count:
        Number of source predictions processed.
    files:
        PNG files created by the export.
    output_dir:
        Root output directory containing format-specific subdirectories.
    """

    image_count: int
    files: tuple[Path, ...]
    output_dir: Path


def export_segmentation_predictions(
    predictions: Iterable[tuple[str, npt.ArrayLike]],
    output_dir: str | Path,
    *,
    image_format: PredictionImageFormat = "color",
    class_colors: Mapping[int, tuple[int, int, int]] | None = None,
    overwrite: bool = False,
) -> PredictionExportResult:
    """Export class-value prediction masks without modifying training labels.

    Colorized images are written below ``color`` and class-ID masks below
    ``class_id``. Both use lossless PNG encoding and retain the source stem.

    Parameters
    ----------
    predictions:
        Iterable of source image names and two-dimensional integer class masks.
    output_dir:
        Root directory receiving exported prediction images.
    image_format:
        ``"color"``, ``"class_id"``, or ``"both"``.
    class_colors:
        Mapping from class values to BGR colors. Required when color output is
        requested.
    overwrite:
        Whether existing output files may be replaced.

    Returns
    -------
    PredictionExportResult
        Number of processed predictions and paths of all written files.

    Raises
    ------
    ValueError
        If the format, mask, class values, or color mapping is invalid.
    FileExistsError
        If an output exists and ``overwrite`` is false.
    """
    if image_format not in {"color", "class_id", "both"}:
        raise ValueError(f"Unsupported prediction image format: {image_format}")
    if image_format in {"color", "both"} and not class_colors:
        raise ValueError("Class colors are required for color prediction output.")

    root = Path(output_dir)
    files: list[Path] = []
    source_stems: set[str] = set()
    image_count = 0
    for source_name, source_mask in predictions:
        stem = Path(source_name).stem
        if not stem:
            raise ValueError("Prediction source names must have a filename stem.")
        if stem in source_stems:
            raise ValueError(f"Duplicate prediction filename stem: {stem}")
        source_stems.add(stem)
        mask = _validated_class_mask(source_mask)

        if image_format in {"class_id", "both"}:
            class_path = root / "class_id" / f"{stem}.png"
            _write_png(class_path, _class_id_image(mask), overwrite=overwrite)
            files.append(class_path)
        if image_format in {"color", "both"}:
            color_path = root / "color" / f"{stem}.png"
            _write_png(color_path, _colorize_mask(mask, class_colors or {}), overwrite=overwrite)
            files.append(color_path)
        image_count += 1

    return PredictionExportResult(image_count, tuple(files), root)


def _validated_class_mask(mask: npt.ArrayLike) -> npt.NDArray[np.integer]:
    """Validate and normalize one class-value mask.

    Parameters
    ----------
    mask:
        Candidate two-dimensional integer mask.

    Returns
    -------
    numpy.ndarray
        Validated integer mask.
    """
    array = np.asarray(mask)
    if array.ndim != 2 or not np.issubdtype(array.dtype, np.integer):
        raise ValueError("Prediction masks must be two-dimensional integer arrays.")
    if array.size and (int(array.min()) < 0 or int(array.max()) > 65535):
        raise ValueError("Prediction class values must be between 0 and 65535.")
    return array


def _class_id_image(mask: npt.NDArray[np.integer]) -> npt.NDArray[np.uint8] | npt.NDArray[np.uint16]:
    """Convert a class mask to a lossless PNG-compatible integer image.

    Parameters
    ----------
    mask:
        Validated class-value mask.

    Returns
    -------
    numpy.ndarray
        Unsigned 8-bit or 16-bit image selected from the maximum class value.
    """
    maximum = int(mask.max()) if mask.size else 0
    return mask.astype(np.uint8 if maximum <= 255 else np.uint16, copy=False)


def _colorize_mask(
    mask: npt.NDArray[np.integer],
    class_colors: Mapping[int, tuple[int, int, int]],
) -> npt.NDArray[np.uint8]:
    """Convert class values to a BGR visualization image.

    Parameters
    ----------
    mask:
        Validated class-value mask.
    class_colors:
        Mapping from every mask value to a BGR color.

    Returns
    -------
    numpy.ndarray
        Three-channel uint8 BGR image.
    """
    unknown = set(int(value) for value in np.unique(mask)) - set(class_colors)
    if unknown:
        raise ValueError(f"No colors are defined for prediction class values: {sorted(unknown)}")
    color = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for value, bgr in class_colors.items():
        if len(bgr) != 3 or any(channel < 0 or channel > 255 for channel in bgr):
            raise ValueError(f"Invalid BGR color for class value {value}: {bgr}")
        color[mask == value] = bgr
    return color


def _write_png(path: Path, image: npt.NDArray[np.generic], *, overwrite: bool) -> None:
    """Encode an image to a Unicode-safe PNG path.

    Parameters
    ----------
    path:
        Destination PNG path.
    image:
        OpenCV-compatible image array.
    overwrite:
        Whether an existing path may be replaced.

    Raises
    ------
    FileExistsError
        If the path exists and overwrite is disabled.
    ValueError
        If OpenCV cannot encode the image.
    """
    if path.exists() and not overwrite:
        raise FileExistsError(f"Prediction output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError(f"Failed to encode prediction image: {path}")
    encoded.tofile(str(path))
