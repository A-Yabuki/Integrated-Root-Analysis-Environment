"""Image-metadata helpers for physical analysis calibration."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from pathlib import Path

from rootstats.analysis.core import SpatialCalibration
from rootstats.img.meta import ImageMeta, get_dpi


@dataclass(frozen=True)
class ImageDpiCalibration:
    """Physical calibration calculated from image resolution metadata.

    Parameters
    ----------
    image_path:
        Image whose metadata supplied the resolution.
    dpi_x, dpi_y:
        Horizontal and vertical dots per inch.
    calibration:
        Corresponding physical pixel dimensions.
    """

    image_path: Path
    dpi_x: float
    dpi_y: float
    calibration: SpatialCalibration


def calibration_from_dpi(dpi_x: float, dpi_y: float | None = None) -> SpatialCalibration:
    """Convert dots per inch to millimetres per pixel.

    Parameters
    ----------
    dpi_x:
        Horizontal dots per inch.
    dpi_y:
        Vertical dots per inch. When omitted, ``dpi_x`` is used.

    Returns
    -------
    SpatialCalibration
        Horizontal and vertical physical pixel dimensions.

    Raises
    ------
    ValueError
        If either DPI value is non-finite, zero, or negative.
    """
    resolved_y = dpi_x if dpi_y is None else dpi_y
    if not isfinite(dpi_x) or not isfinite(resolved_y) or dpi_x <= 0 or resolved_y <= 0:
        raise ValueError("DPI values must be positive and finite.")
    return SpatialCalibration(pixel_size_x_mm=25.4 / dpi_x, pixel_size_y_mm=25.4 / resolved_y)


def calibration_from_image_dpi(image_path: str | Path) -> ImageDpiCalibration | None:
    """Read image resolution metadata and convert it to pixel dimensions.

    Parameters
    ----------
    image_path:
        Source image path.

    Returns
    -------
    ImageDpiCalibration or None
        Normalized DPI values and calculated calibration, or ``None`` when the
        image has neither usable DPI nor X/YResolution with a physical unit.
    """
    path = Path(image_path)
    metadata = ImageMeta(str(path))
    dpi_x, dpi_y = metadata.dpi
    if dpi_x is None or dpi_y is None:
        dpi_x, dpi_y = get_dpi(
            metadata.x_resolution,
            metadata.y_resolution,
            metadata.resolution_unit,
        )
    if dpi_x is None or dpi_y is None:
        return None
    calibration = calibration_from_dpi(float(dpi_x), float(dpi_y))
    return ImageDpiCalibration(path, float(dpi_x), float(dpi_y), calibration)
