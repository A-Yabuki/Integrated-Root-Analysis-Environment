"""Preview IRAE's training preprocessing and augmentation pipeline.

This is a standalone development script. It is not imported by the GUI,
RootStats, or ``irae-cli``.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import torch
from torchvision import tv_tensors

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SOURCE_ROOT = PROJECT_ROOT / "src"
if str(SOURCE_ROOT) not in sys.path:
    sys.path.insert(0, str(SOURCE_ROOT))

from annotator.classes import ClassDefinition, load_classes  # noqa: E402
from rootstats.img.preprocessing import recommended_preprocessing_config  # noqa: E402
from rootstats.ml.container.data import (  # noqa: E402
    SEGMENTATION_IGNORE_INDEX,
    Normalization,
    SemanticSegmentationTransform,
)
from rootstats.ml.input import SegmentationInputPipeline  # noqa: E402


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed preview settings.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", type=Path, required=True, help="Source image path.")
    parser.add_argument("--label", type=Path, help="Optional color label or single-channel class-ID mask.")
    parser.add_argument("--classes", type=Path, help="Class-definition JSON required for color labels.")
    parser.add_argument(
        "--preprocessing-json",
        type=Path,
        help="JSON list, or an object containing a 'preprocessing' list. The default is recommended CLAHE.",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("preview_output"), help="Output directory.")
    parser.add_argument("--samples", type=int, default=8, help="Number of independently augmented samples.")
    parser.add_argument("--seed", type=int, default=42, help="Base random seed.")
    parser.add_argument("--width", type=int, help="Model input width. The source width is used by default.")
    parser.add_argument("--height", type=int, help="Model input height. The source height is used by default.")
    return parser.parse_args()


def read_image(path: Path, flags: int) -> np.ndarray:
    """Read an image from a Unicode-safe path.

    Parameters
    ----------
    path:
        Source path.
    flags:
        OpenCV decode flags.

    Returns
    -------
    numpy.ndarray
        Decoded image.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    image = cv2.imdecode(np.fromfile(str(path), dtype=np.uint8), flags)
    if image is None:
        raise ValueError(f"Could not decode image: {path}")
    return image


def write_png(path: Path, image: np.ndarray) -> None:
    """Write a PNG image to a Unicode-safe path.

    Parameters
    ----------
    path:
        Destination path.
    image:
        OpenCV-compatible image.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    success, encoded = cv2.imencode(".png", image)
    if not success:
        raise ValueError(f"Could not encode PNG: {path}")
    encoded.tofile(str(path))


def load_preprocessing(path: Path | None) -> list[dict[str, Any]]:
    """Load preprocessing configuration or return IRAE recommendations.

    Parameters
    ----------
    path:
        Optional JSON configuration path.

    Returns
    -------
    list[dict[str, Any]]
        Ordered deterministic preprocessing steps.
    """
    if path is None:
        return recommended_preprocessing_config()
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        payload = payload.get("preprocessing")
    if not isinstance(payload, list):
        raise ValueError("Preprocessing JSON must be a list or contain a 'preprocessing' list.")
    return payload


def color_label_to_model_indices(label_bgr: np.ndarray, classes: list[ClassDefinition]) -> tuple[np.ndarray, dict[int, tuple[int, int, int]]]:
    """Convert an IRAE color label to contiguous training indices.

    This reproduces ``rootstats.ml.run.builder.load_label``: ignored and
    unknown colors become ``SEGMENTATION_IGNORE_INDEX``.

    Parameters
    ----------
    label_bgr:
        Three-channel color label.
    classes:
        Project class definitions in model-channel order.

    Returns
    -------
    tuple[numpy.ndarray, dict[int, tuple[int, int, int]]]
        Contiguous model-index mask and BGR visualization palette.
    """
    mask = np.full(label_bgr.shape[:2], SEGMENTATION_IGNORE_INDEX, dtype=np.int32)
    palette: dict[int, tuple[int, int, int]] = {}
    model_index = 0
    for class_definition in classes:
        hit = cv2.inRange(
            label_bgr,
            np.asarray(class_definition.bgr, dtype=np.uint8),
            np.asarray(class_definition.bgr, dtype=np.uint8),
        ).astype(bool)
        if class_definition.ignore:
            continue
        mask[hit] = model_index
        palette[model_index] = class_definition.bgr
        model_index += 1
    return mask, palette


def grayscale_label_to_model_indices(label: np.ndarray, classes: list[ClassDefinition] | None) -> tuple[np.ndarray, dict[int, tuple[int, int, int]]]:
    """Normalize a grayscale class-value mask for training preview.

    Parameters
    ----------
    label:
        Single-channel integer label.
    classes:
        Optional project class definitions. When supplied, persisted class
        values are mapped to contiguous model indices.

    Returns
    -------
    tuple[numpy.ndarray, dict[int, tuple[int, int, int]]]
        Model-index mask and BGR visualization palette.
    """
    source = np.asarray(label)
    if not np.issubdtype(source.dtype, np.integer):
        raise ValueError("A grayscale label must contain integer class IDs.")
    if classes is None:
        mask = source.astype(np.int64, copy=True)
        values = sorted(int(value) for value in np.unique(mask) if int(value) != SEGMENTATION_IGNORE_INDEX)
        return mask, generated_palette(values)

    mask = np.full(source.shape, SEGMENTATION_IGNORE_INDEX, dtype=np.int64)
    palette: dict[int, tuple[int, int, int]] = {}
    model_index = 0
    for class_definition in classes:
        if class_definition.ignore:
            continue
        mask[source == class_definition.value] = model_index
        palette[model_index] = class_definition.bgr
        model_index += 1
    return mask, palette


def load_mask(
    path: Path | None,
    classes_path: Path | None,
    expected_shape: tuple[int, int],
) -> tuple[np.ndarray | None, dict[int, tuple[int, int, int]]]:
    """Load an optional color or class-ID training label.

    Parameters
    ----------
    path:
        Optional label path.
    classes_path:
        Optional class-definition JSON.
    expected_shape:
        Required label height and width.

    Returns
    -------
    tuple[numpy.ndarray or None, dict[int, tuple[int, int, int]]]
        Model-index mask and display palette.
    """
    if path is None:
        return None, {}
    label = read_image(path, cv2.IMREAD_UNCHANGED)
    if label.shape[:2] != expected_shape:
        raise ValueError(f"Image and label dimensions differ: {expected_shape} != {label.shape[:2]}")
    classes = load_classes(classes_path) if classes_path is not None else None
    if label.ndim == 3:
        if label.shape[2] == 4:
            label = label[:, :, :3]
        if classes is None:
            raise ValueError("--classes is required when --label is a color image.")
        return color_label_to_model_indices(label, classes)
    if label.ndim != 2:
        raise ValueError("Label must be a color image or a single-channel class-ID mask.")
    return grayscale_label_to_model_indices(label, classes)


def generated_palette(values: list[int]) -> dict[int, tuple[int, int, int]]:
    """Generate distinct BGR colors for masks without class definitions.

    Parameters
    ----------
    values:
        Class IDs requiring colors.

    Returns
    -------
    dict[int, tuple[int, int, int]]
        Class-ID to BGR mapping.
    """
    palette = {}
    count = max(1, len(values))
    for index, value in enumerate(values):
        hsv = np.uint8([[[round(index * 179 / count), 220, 255]]])
        bgr = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0]
        palette[value] = tuple(int(channel) for channel in bgr)
    return palette


def tensor_image_to_bgr(image: torch.Tensor) -> np.ndarray:
    """Convert a channel-first RGB tensor to a BGR preview image.

    Parameters
    ----------
    image:
        Uint8 or floating-point RGB tensor.

    Returns
    -------
    numpy.ndarray
        Three-channel uint8 BGR image.
    """
    source = image.detach().cpu().as_subclass(torch.Tensor)
    if source.dtype.is_floating_point:
        source = source.clamp(0.0, 1.0).mul(255.0).round().to(torch.uint8)
    else:
        source = source.to(torch.uint8)
    rgb = source.permute(1, 2, 0).numpy()
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)


def colorize_mask(mask: np.ndarray, palette: dict[int, tuple[int, int, int]]) -> np.ndarray:
    """Colorize a model-index mask while leaving ignored pixels magenta.

    Parameters
    ----------
    mask:
        Two-dimensional class-index mask.
    palette:
        BGR class colors.

    Returns
    -------
    numpy.ndarray
        BGR visualization.
    """
    source = np.asarray(mask)
    color = np.zeros((*source.shape, 3), dtype=np.uint8)
    for value, bgr in palette.items():
        color[source == value] = bgr
    color[source == SEGMENTATION_IGNORE_INDEX] = (255, 0, 255)
    return color


def overlay_mask(image: np.ndarray, mask: np.ndarray | None, palette: dict[int, tuple[int, int, int]]) -> np.ndarray:
    """Blend a mask visualization over an image.

    Parameters
    ----------
    image:
        BGR source image.
    mask:
        Optional model-index mask.
    palette:
        BGR class colors.

    Returns
    -------
    numpy.ndarray
        BGR overlay, or an image copy when no mask is supplied.
    """
    if mask is None:
        return image.copy()
    colored = colorize_mask(mask, palette)
    valid = np.asarray(mask) != SEGMENTATION_IGNORE_INDEX
    result = image.copy()
    result[valid] = cv2.addWeighted(image, 0.55, colored, 0.45, 0.0)[valid]
    result[~valid] = (255, 0, 255)
    return result


def make_tile(image: np.ndarray, mask: np.ndarray | None, palette: dict[int, tuple[int, int, int]], title: str) -> np.ndarray:
    """Create a labeled grid tile containing image and optional overlay.

    Parameters
    ----------
    image:
        BGR preview image.
    mask:
        Optional model-index mask.
    palette:
        BGR class colors.
    title:
        ASCII title rendered by OpenCV.

    Returns
    -------
    numpy.ndarray
        Labeled BGR tile.
    """
    preview_width = min(420, image.shape[1])
    scale = preview_width / image.shape[1]
    preview_height = max(1, round(image.shape[0] * scale))
    resized_image = cv2.resize(image, (preview_width, preview_height), interpolation=cv2.INTER_AREA)
    body = resized_image
    if mask is not None:
        resized_mask = cv2.resize(mask.astype(np.uint16), (preview_width, preview_height), interpolation=cv2.INTER_NEAREST)
        body = np.vstack((resized_image, overlay_mask(resized_image, resized_mask, palette)))
    header = np.full((34, body.shape[1], 3), 32, dtype=np.uint8)
    cv2.putText(header, title, (8, 23), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return np.vstack((header, body))


def write_grid(path: Path, tiles: list[np.ndarray], columns: int = 3) -> None:
    """Write equally sized tiles as a contact sheet.

    Parameters
    ----------
    path:
        Destination PNG path.
    tiles:
        BGR tiles.
    columns:
        Number of grid columns.
    """
    maximum_height = max(tile.shape[0] for tile in tiles)
    maximum_width = max(tile.shape[1] for tile in tiles)
    normalized = []
    for tile in tiles:
        canvas = np.full((maximum_height, maximum_width, 3), 24, dtype=np.uint8)
        canvas[: tile.shape[0], : tile.shape[1]] = tile
        normalized.append(canvas)
    blank = np.full((maximum_height, maximum_width, 3), 24, dtype=np.uint8)
    while len(normalized) % columns:
        normalized.append(blank.copy())
    rows = [np.hstack(normalized[index : index + columns]) for index in range(0, len(normalized), columns)]
    write_png(path, np.vstack(rows))


def main() -> None:
    """Generate deterministic-preprocessing and random-augmentation previews."""
    args = parse_args()
    if args.samples < 1:
        raise ValueError("--samples must be at least one.")
    image = read_image(args.image, cv2.IMREAD_COLOR)
    height = args.height if args.height is not None else image.shape[0]
    width = args.width if args.width is not None else image.shape[1]
    if width <= 0 or height <= 0:
        raise ValueError("--width and --height must be positive.")

    preprocessing = load_preprocessing(args.preprocessing_json)
    mask, palette = load_mask(args.label, args.classes, image.shape[:2])
    input_size = (width, height)
    neutral_norm = Normalization(np.zeros(3, dtype=np.float32), np.ones(3, dtype=np.float32))
    pipeline = SegmentationInputPipeline(input_size, neutral_norm.mean, neutral_norm.std, preprocessing)
    transform = SemanticSegmentationTransform(input_size, neutral_norm, train=True, preprocessing=preprocessing)

    prepared = pipeline.prepare(image)
    if mask is None:
        prepared_resized = pipeline.resize(prepared)
        assert isinstance(prepared_resized, tv_tensors.Image)
        preprocessed_image = tensor_image_to_bgr(prepared_resized)
        preprocessed_mask = None
    else:
        resized = pipeline.resize(prepared, tv_tensors.Mask(torch.as_tensor(mask, dtype=torch.long)))
        assert isinstance(resized, tuple)
        prepared_resized, preprocessed_mask_tensor = resized
        preprocessed_image = tensor_image_to_bgr(prepared_resized)
        preprocessed_mask = preprocessed_mask_tensor.as_subclass(torch.Tensor).cpu().numpy()

    original_resized = cv2.resize(image, input_size, interpolation=cv2.INTER_AREA)
    original_mask = (
        None
        if mask is None
        else cv2.resize(mask.astype(np.uint16), input_size, interpolation=cv2.INTER_NEAREST)
    )
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    write_png(output_dir / "00_original_resized.png", original_resized)
    write_png(output_dir / "01_preprocessed_resized.png", preprocessed_image)
    if preprocessed_mask is not None:
        write_png(output_dir / "01_preprocessed_mask.png", colorize_mask(preprocessed_mask, palette))

    tiles = [
        make_tile(original_resized, original_mask, palette, "Original + resized"),
        make_tile(preprocessed_image, preprocessed_mask, palette, "Preprocessed + resized"),
    ]
    for index in range(args.samples):
        sample_seed = args.seed + index
        random.seed(sample_seed)
        np.random.seed(sample_seed)
        torch.manual_seed(sample_seed)
        if mask is None:
            augmented_image = tensor_image_to_bgr(transform.transform(image))
            augmented_mask = None
        else:
            transformed_image, transformed_mask = transform.transform(image, mask)
            augmented_image = tensor_image_to_bgr(transformed_image)
            augmented_mask = transformed_mask.cpu().numpy()

        sample_name = f"sample_{index + 1:03d}"
        write_png(output_dir / f"{sample_name}_image.png", augmented_image)
        if augmented_mask is not None:
            write_png(output_dir / f"{sample_name}_mask.png", colorize_mask(augmented_mask, palette))
            write_png(output_dir / f"{sample_name}_overlay.png", overlay_mask(augmented_image, augmented_mask, palette))
        tiles.append(make_tile(augmented_image, augmented_mask, palette, f"Augmented {index + 1} (seed={sample_seed})"))

    grid_path = output_dir / "preview_grid.png"
    write_grid(grid_path, tiles)
    settings = {
        "image": str(args.image.resolve()),
        "label": str(args.label.resolve()) if args.label is not None else None,
        "classes": str(args.classes.resolve()) if args.classes is not None else None,
        "input_size": [width, height],
        "samples": args.samples,
        "base_seed": args.seed,
        "preprocessing": pipeline.preprocessing_config,
    }
    (output_dir / "settings.json").write_text(json.dumps(settings, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Preview grid: {grid_path}")
    print(f"Individual images: {output_dir}")


if __name__ == "__main__":
    main()
