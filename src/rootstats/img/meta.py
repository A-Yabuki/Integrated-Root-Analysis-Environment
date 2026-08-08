from enum import IntEnum
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from PIL import ExifTags, Image

_KEY_ORIENTATION = "Image Orientation"
_KEY_XRESOLUTION = "Image XResolution"
_KEY_YRESOLUTION = "Image YResolution"
_KEY_RESOLUTION_UNIT = "Image Resolution Unit"
_KEY_DPI = "Image DPI"
_KEY_SIZE = "Image Size"
_KEY_HEIGHT = "Image Height"
_KEY_WIDTH = "Image Width"
_KEY_CHANNELS = "Image Channels"
_KEY_COLOR_SPACE = "Image ColorSpace"
_KEY_FORMAT = "Image Format"


class Orientation(IntEnum):
    Original = 1
    Mirror = 2
    Rotate180 = 3
    MirrorAndRotate180 = 4
    MirrorAndRotate270 = 5
    Rotate90 = 6
    MirrorAndRotate90 = 7
    Rotate270 = 8


class ResolutionUnit(IntEnum):
    Inches = 2
    Centimeters = 3


_orientation_dict = {
    # original
    Orientation.Original: lambda img: img,
    # Right & Left Reversal
    Orientation.Mirror: lambda img: cv2.flip(img, 1),
    # Rotate 180°
    Orientation.Rotate180: lambda img: cv2.rotate(img, cv2.ROTATE_180),
    # Upside down
    Orientation.MirrorAndRotate180: lambda img: cv2.flip(img, 0),
    # Right & Left Reversal & Counter clock wise 90°
    Orientation.MirrorAndRotate270: lambda img: cv2.rotate(cv2.flip(img, 1), cv2.ROTATE_90_COUNTERCLOCKWISE),
    # Rotate 90°
    Orientation.Rotate90: lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
    # Right & Left Reversal & Clock wise 90°
    Orientation.MirrorAndRotate90: lambda img: cv2.rotate(cv2.flip(img, 1), cv2.ROTATE_90_CLOCKWISE),
    # Counter clock sie 90°
    Orientation.Rotate270: lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
}


def get_dpi(
    x_res: float | None,
    y_res: float | None,
    unit: ResolutionUnit | None,
) -> tuple[float, float] | tuple[None, None]:
    """Convert image resolution metadata to dots per inch.

    Parameters
    ----------
    x_res, y_res:
        Horizontal and vertical resolution values from image metadata.
    unit:
        Unit used by the resolution values.

    Returns
    -------
    tuple[float, float] or tuple[None, None]
        Horizontal and vertical DPI, or two ``None`` values when either
        resolution value is unavailable.
    """
    if x_res is None or y_res is None or unit is None:
        return None, None
    scale = 1.0
    match unit:
        case ResolutionUnit.Centimeters:
            # pixels/cm -> pixels/inch
            scale = 2.54
        case ResolutionUnit.Inches:
            # pixels/inch needs no conversion.
            pass
        case _:
            return None, None

    x_dpi = x_res * scale
    y_dpi = y_res * scale

    return x_dpi, y_dpi


def _dpi_from_pillow_info(value: Any) -> tuple[float, float] | tuple[None, None]:
    """Normalize Pillow's format-specific ``dpi`` metadata.

    Parameters
    ----------
    value:
        Value stored in ``PIL.Image.info['dpi']``.

    Returns
    -------
    tuple[float, float] or tuple[None, None]
        Positive horizontal and vertical DPI values when available.
    """
    if not isinstance(value, (tuple, list)) or len(value) < 2:
        return None, None
    try:
        x_dpi = float(value[0])
        y_dpi = float(value[1])
    except TypeError, ValueError, ZeroDivisionError:
        return None, None
    if x_dpi <= 0 or y_dpi <= 0:
        return None, None
    return x_dpi, y_dpi


def read_meta(img_path: str) -> dict[str, Any]:
    """Read metadata of an image using Pillow.

    Parameters
    ----------
    img_path : str
        the path of an image

    Returns
    -------
    dict[str, typing.Any]
        Normalized image metadata.
    """
    with Image.open(img_path) as img:
        exif_data = img.getexif() or {}
        raw_orientation = exif_data.get(ExifTags.Base.Orientation)
        raw_x_resolution = exif_data.get(ExifTags.Base.XResolution)
        raw_y_resolution = exif_data.get(ExifTags.Base.YResolution)
        raw_resolution_unit = exif_data.get(ExifTags.Base.ResolutionUnit)

        try:
            orientation = Orientation(raw_orientation)
        except TypeError, ValueError:
            orientation = Orientation.Original

        try:
            resolution_unit = ResolutionUnit(raw_resolution_unit)
        except TypeError, ValueError:
            resolution_unit = None

        # Data type of EXIF value in PIL is Rational or IFD Rational, so convert to float
        x_resolution = float(raw_x_resolution) if raw_x_resolution is not None else None
        y_resolution = float(raw_y_resolution) if raw_y_resolution is not None else None

        # Prefer an explicit format-level DPI value, then derive it from EXIF
        # X/YResolution when a physical ResolutionUnit is available.
        dpi = _dpi_from_pillow_info(img.info.get("dpi"))
        if dpi == (None, None):
            dpi = get_dpi(x_resolution, y_resolution, resolution_unit)

        meta = {
            _KEY_ORIENTATION: orientation,
            _KEY_XRESOLUTION: x_resolution,
            _KEY_YRESOLUTION: y_resolution,
            _KEY_RESOLUTION_UNIT: resolution_unit,
            _KEY_DPI: dpi,
            # Size/Color space/format derive directly from the decoded image to avoid stale EXIF values.
            _KEY_SIZE: img.size,
            _KEY_HEIGHT: img.height,
            _KEY_WIDTH: img.width,
            _KEY_CHANNELS: len(img.split()),
            _KEY_COLOR_SPACE: img.mode,
            _KEY_FORMAT: img.format,
        }

    return meta


def rotate_to_original_orientation(img: npt.NDArray[np.uint8], orientation: Orientation) -> npt.NDArray[np.uint8]:
    """
    Rotate an image.

    Parameters
    ----------
    img : np.ndarray[np.uint8] 2D, 3D

    orientation : output image orientation

    Returns
    -------
    rotated image : np.ndarray[np.uint8] 2D, 3D
    """
    if orientation not in _orientation_dict:
        raise KeyError("Given orientation is invalid. The value 'orientation' must be between 1 and 8")

    img = _orientation_dict[orientation](img)
    return img


class ImageMeta:
    key_orientation = _KEY_ORIENTATION
    key_xresolution = _KEY_XRESOLUTION
    key_yresolution = _KEY_YRESOLUTION
    key_resolution_unit = _KEY_RESOLUTION_UNIT
    key_dpi = _KEY_DPI
    key_size = _KEY_SIZE
    key_height = _KEY_HEIGHT
    key_width = _KEY_WIDTH
    key_channels = _KEY_CHANNELS
    key_color_space = _KEY_COLOR_SPACE
    key_format = _KEY_FORMAT

    def __init__(self, filepath: str) -> None:
        """
        This class offers bellow functions.
        * extracts meta infos from an image file.
        * manipulates an image using meta.

        Parameters
        ----------
        filepath: str
            file path
        """
        self._filepath = filepath
        self._meta: dict[str, Any] = read_meta(filepath)

    def rotate_to_original_orientation(self, img: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
        """
        Rotate an image.

        Parameters
        ----------
        img : np.ndarray[np.uint8] 2D, 3D

        Returns
        -------
        rotated image : np.ndarray[np.uint8] 2D, 3D
        """

        return rotate_to_original_orientation(img, self.orientation)

    @property
    def filepath(self) -> str:
        return self._filepath

    @property
    def orientation(self) -> Orientation:
        orientation_value = self._meta.get(self.__class__.key_orientation)
        return orientation_value

    @property
    def x_resolution(self) -> float | None:
        x_resolution = self._meta.get(self.__class__.key_xresolution, None)
        return x_resolution

    @property
    def y_resolution(self) -> float | None:
        y_resolution = self._meta.get(self.__class__.key_yresolution, None)
        return y_resolution

    @property
    def resolution_unit(self) -> ResolutionUnit | None:
        unit = self._meta.get(self.__class__.key_resolution_unit, None)
        return unit

    @property
    def dpi(self) -> tuple[float, float] | tuple[None, None]:
        dpi_value = self._meta.get(self.__class__.key_dpi)
        return dpi_value

    @property
    def size(self) -> tuple[int, int]:
        size = self._meta.get(self.__class__.key_size)
        return size

    @property
    def height(self) -> int:
        height = self._meta.get(self.__class__.key_height)
        return height

    @property
    def width(self) -> int:
        width = self._meta.get(self.__class__.key_width)
        return width

    @property
    def channels(self) -> int:
        channels = self._meta.get(self.__class__.key_channels)
        return channels

    @property
    def color_space(self) -> str:
        color_space = self._meta.get(self.__class__.key_color_space)
        return color_space

    @property
    def file_format(self) -> str:
        file_format = self._meta.get(self.__class__.key_format)
        return file_format
