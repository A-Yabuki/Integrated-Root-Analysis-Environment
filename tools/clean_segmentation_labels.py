"""Clean five-color semantic-segmentation PNG labels.

The tool maps every RGB pixel to the nearest configured class color, then
removes foreground 8-connected components of eight pixels or fewer. Original
files are never overwritten; cleaned PNGs are written to the output folder.

Example
-------
``python tools/clean_segmentation_labels.py --input-dir labels --output-dir cleaned``
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Sequence

import cv2
import numpy as np

DEFAULT_COLORS: tuple[tuple[int, int, int], ...] = (
    (0, 0, 0),       # background
    (255, 0, 0),     # red
    (0, 0, 255),     # blue
    (0, 255, 0),     # green
    (255, 255, 255), # white
)
RED_CLASS = 1
GREEN_CLASS = 3


def nearest_color_labels(rgb: np.ndarray, colors: np.ndarray) -> np.ndarray:
    """Return the nearest color index for every RGB pixel."""
    pixels = np.asarray(rgb, dtype=np.int32)
    palette = np.asarray(colors, dtype=np.int32)
    if pixels.ndim != 3 or pixels.shape[2] != 3:
        raise ValueError("RGB input must have shape (height, width, 3).")
    if palette.ndim != 2 or palette.shape[1] != 3 or len(palette) == 0:
        raise ValueError("Colors must have shape (classes, 3) and contain a class.")
    distances = ((pixels[:, :, None, :] - palette[None, None, :, :]) ** 2).sum(axis=3)
    return distances.argmin(axis=2).astype(np.uint8)


def remove_small_components(labels: np.ndarray, *, minimum_size: int = 8, background: int = 0) -> np.ndarray:
    """Replace combined foreground components of ``minimum_size`` or less.

    All non-background classes share one connectivity mask. A component that
    contains multiple class colors is therefore measured and removed as one
    object instead of being split by class.
    """
    if minimum_size < 0:
        raise ValueError("minimum_size must be non-negative.")
    source = np.asarray(labels)
    if source.ndim != 2:
        raise ValueError("Labels must be a two-dimensional array.")
    cleaned = source.copy()
    foreground = (source != background).astype(np.uint8)
    count, component_labels, stats, _ = cv2.connectedComponentsWithStats(foreground, connectivity=8)
    for component in range(1, count):
        if int(stats[component, cv2.CC_STAT_AREA]) <= minimum_size:
            cleaned[component_labels == component] = background
    return cleaned


def restore_missing_green_outline(
    labels: np.ndarray,
    *,
    red_class: int = RED_CLASS,
    green_class: int = GREEN_CLASS,
) -> np.ndarray:
    """Turn the 8-neighbor outline of red into green when green is absent.

    The repair is deliberately image-level: it runs only when at least one red
    pixel exists and no green pixel exists anywhere in the label. The outline
    includes red pixels touching the image edge.
    """
    source = np.asarray(labels)
    if source.ndim != 2:
        raise ValueError("Labels must be a two-dimensional array.")
    repaired = source.copy()
    red = source == red_class
    if not np.any(red) or np.any(source == green_class):
        return repaired
    eroded = cv2.erode(red.astype(np.uint8), np.ones((3, 3), dtype=np.uint8), borderType=cv2.BORDER_CONSTANT)
    repaired[red & (eroded == 0)] = green_class
    return repaired


def clean_label_array(
    rgb: np.ndarray,
    *,
    colors: Sequence[Sequence[int]] = DEFAULT_COLORS,
    minimum_size: int = 8,
) -> np.ndarray:
    """Quantize an RGB label and remove small non-background components."""
    palette = np.asarray(colors, dtype=np.int32)
    if np.any(palette < 0) or np.any(palette > 255):
        raise ValueError("Class colors must be between 0 and 255.")
    labels = nearest_color_labels(rgb, palette)
    labels = restore_missing_green_outline(labels)
    return remove_small_components(labels, minimum_size=minimum_size, background=0)


def clean_label_file(source: Path, destination: Path, *, colors=DEFAULT_COLORS, minimum_size: int = 8) -> None:
    """Read one image, clean it, and write a true-color PNG."""
    image = cv2.imread(str(source), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"Could not read image: {source}")
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    labels = clean_label_array(rgb, colors=colors, minimum_size=minimum_size)
    palette = np.asarray(colors, dtype=np.uint8)
    output_rgb = palette[labels]
    output_bgr = cv2.cvtColor(output_rgb, cv2.COLOR_RGB2BGR)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(destination), output_bgr):
        raise OSError(f"Could not write image: {destination}")


def _parse_colors(value: str) -> tuple[tuple[int, int, int], ...]:
    """Parse ``R,G,B;R,G,B;...`` palette text."""
    colors: list[tuple[int, int, int]] = []
    for item in value.split(";"):
        channels = tuple(int(channel.strip()) for channel in item.split(","))
        if len(channels) != 3 or any(channel < 0 or channel > 255 for channel in channels):
            raise argparse.ArgumentTypeError("Each color must be three integers between 0 and 255.")
        colors.append(channels)
    if not colors or colors[0] != (0, 0, 0):
        raise argparse.ArgumentTypeError("The first color must be black, the background class.")
    return tuple(colors)


def build_parser() -> argparse.ArgumentParser:
    """Build the Windows-friendly command-line parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-dir", type=Path, required=True, help="Folder containing label PNG files.")
    parser.add_argument("--output-dir", type=Path, required=True, help="Folder for cleaned PNG files.")
    parser.add_argument("--minimum-size", type=int, default=8, help="Remove components with area <= this value (default: 8).")
    parser.add_argument(
        "--colors",
        type=_parse_colors,
        default=DEFAULT_COLORS,
        metavar="R,G,B;R,G,B;...",
        help="RGB palette in class order; first color must be black.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Clean all PNG files in the input folder."""
    args = build_parser().parse_args(argv)
    if not args.input_dir.is_dir():
        raise SystemExit(f"Input folder does not exist: {args.input_dir}")
    if args.minimum_size < 0:
        raise SystemExit("--minimum-size must be non-negative.")
    files = sorted(args.input_dir.glob("*.png"))
    if not files:
        raise SystemExit(f"No PNG files found in: {args.input_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for source in files:
        destination = args.output_dir / source.name
        clean_label_file(source, destination, colors=args.colors, minimum_size=args.minimum_size)
        print(f"cleaned: {source.name} -> {destination}")
    print(f"Completed {len(files)} file(s).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
