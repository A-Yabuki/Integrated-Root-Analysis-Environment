"""UI-independent persistence for semantic-segmentation predictions."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Literal, Mapping

import cv2
import numpy as np
import numpy.typing as npt

from rootstats.ml.run.inference import SegmentationInferenceResult

PredictionImageFormat = Literal["color", "class_id", "both"]
ProbabilityOutputFormat = Literal["npz", "png16", "both"]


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


@dataclass(frozen=True)
class ProbabilityExportResult:
    """Summary of one class-probability export.

    Parameters
    ----------
    image_count:
        Number of source predictions processed.
    files:
        Probability data files and images created by the export.
    output_dir:
        Root output directory.
    manifest_path:
        JSON manifest describing classes, scaling, and generated files.
    """

    image_count: int
    files: tuple[Path, ...]
    output_dir: Path
    manifest_path: Path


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


def export_segmentation_probabilities(
    predictions: Iterable[tuple[str, SegmentationInferenceResult]],
    output_dir: str | Path,
    *,
    class_values: Iterable[int] | None = None,
    output_format: ProbabilityOutputFormat = "both",
    class_names: Mapping[int, str] | None = None,
    model_name: str = "",
    overwrite: bool = False,
) -> ProbabilityExportResult:
    """Export source-aligned semantic-segmentation class probabilities.

    Compressed NPZ files contain float32 probabilities with shape
    ``[classes, source_height, source_width]``. PNG files contain one unsigned
    16-bit grayscale image per class, scaled by 65535. A JSON manifest records
    the class mapping, source dimensions, model name, and generated files.

    Parameters
    ----------
    predictions:
        Iterable of source image names and reusable segmentation results.
    output_dir:
        Root directory receiving probability outputs.
    class_values:
        Class values to export, or ``None`` to export every model class.
    output_format:
        ``"npz"``, ``"png16"``, or ``"both"``.
    class_names:
        Optional mapping from class values to display names for the manifest.
    model_name:
        Model identifier written to the manifest.
    overwrite:
        Whether existing probability outputs may be replaced.

    Returns
    -------
    ProbabilityExportResult
        Number of images, generated files, output directory, and manifest.

    Raises
    ------
    ValueError
        If the output format, class selection, or probability data is invalid.
    FileExistsError
        If an output exists and overwrite is disabled.
    """
    if output_format not in {"npz", "png16", "both"}:
        raise ValueError(f"Unsupported probability output format: {output_format}")
    selected_values = None if class_values is None else tuple(int(value) for value in class_values)
    if selected_values is not None and not selected_values:
        raise ValueError("At least one probability class must be selected.")
    if selected_values is not None and len(set(selected_values)) != len(selected_values):
        raise ValueError("Probability class values must be unique.")

    root = Path(output_dir)
    manifest_path = root / "probability_manifest.json"
    if manifest_path.exists() and not overwrite:
        raise FileExistsError(f"Probability output already exists: {manifest_path}")

    files: list[Path] = []
    source_stems: set[str] = set()
    manifest_images: list[dict[str, object]] = []
    exported_values: tuple[int, ...] | None = selected_values
    for source_name, result in predictions:
        stem = Path(source_name).stem
        if not stem:
            raise ValueError("Probability source names must have a filename stem.")
        if stem in source_stems:
            raise ValueError(f"Duplicate probability filename stem: {stem}")
        source_stems.add(stem)

        values = result.class_values if selected_values is None else selected_values
        missing = set(values) - set(result.class_values)
        if missing:
            raise ValueError(f"Prediction does not contain class values: {sorted(missing)}")
        if exported_values is None:
            exported_values = tuple(values)
        elif tuple(values) != exported_values:
            raise ValueError("Every probability result must use the same exported class values.")
        probabilities = _validated_probability_maps(result.probability_maps(values), result.source_shape)
        image_files: list[str] = []

        if output_format in {"npz", "both"}:
            npz_path = root / "npz" / f"{stem}.npz"
            _write_probability_npz(npz_path, probabilities, values, source_name, overwrite=overwrite)
            files.append(npz_path)
            image_files.append(npz_path.relative_to(root).as_posix())
        if output_format in {"png16", "both"}:
            for channel, class_value in enumerate(values):
                png_path = root / "png16" / f"class_{class_value}" / f"{stem}.png"
                probability_u16 = np.rint(probabilities[channel] * 65535.0).astype(np.uint16)
                _write_png(png_path, probability_u16, overwrite=overwrite)
                files.append(png_path)
                image_files.append(png_path.relative_to(root).as_posix())

        manifest_images.append(
            {
                "source_name": source_name,
                "source_shape": [int(result.source_shape[0]), int(result.source_shape[1])],
                "files": image_files,
            }
        )

    exported_values = exported_values or ()
    manifest = {
        "schema_version": 1,
        "model": model_name,
        "probability": "softmax_uncalibrated",
        "output_format": output_format,
        "png16_scale": 65535,
        "classes": [
            {"value": value, "name": (class_names or {}).get(value, str(value))} for value in exported_values
        ],
        "images": manifest_images,
    }
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    return ProbabilityExportResult(len(manifest_images), tuple(files), root, manifest_path)


def _validated_probability_maps(probabilities: npt.ArrayLike, source_shape: tuple[int, int]) -> npt.NDArray[np.float32]:
    """Validate source-aligned probability maps.

    Parameters
    ----------
    probabilities:
        Candidate class-first probability array.
    source_shape:
        Expected ``(height, width)`` dimensions.

    Returns
    -------
    numpy.ndarray
        Validated float32 probabilities.
    """
    array = np.asarray(probabilities, dtype=np.float32)
    if array.ndim != 3 or tuple(array.shape[1:]) != tuple(source_shape):
        raise ValueError("Probability arrays must have shape [classes, source_height, source_width].")
    if not np.isfinite(array).all() or (array < 0.0).any() or (array > 1.0).any():
        raise ValueError("Probability values must be finite and between zero and one.")
    return array


def _write_probability_npz(
    path: Path,
    probabilities: npt.NDArray[np.float32],
    class_values: Iterable[int],
    source_name: str,
    *,
    overwrite: bool,
) -> None:
    """Write one compressed probability archive.

    Parameters
    ----------
    path:
        Destination NPZ path.
    probabilities:
        Source-aligned class-first float32 probabilities.
    class_values:
        Class values corresponding to probability channels.
    source_name:
        Original image filename.
    overwrite:
        Whether an existing path may be replaced.
    """
    if path.exists() and not overwrite:
        raise FileExistsError(f"Probability output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        probabilities=probabilities,
        class_values=np.asarray(tuple(class_values), dtype=np.int64),
        source_name=np.asarray(source_name),
        source_shape=np.asarray(probabilities.shape[1:], dtype=np.int64),
    )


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
