from enum import IntEnum
from typing import Any

import cv2
import numpy as np
import numpy.typing as npt
from PIL import ExifTags, Image

_KEY_ORIENTATION = "Image Orientation"
_KEY_RESOLUTION = "Image XResolution"
_KEY_SIZE = "Image Size"
_KEY_HEIGHT = "Image Height"
_KEY_WIDTH = "Image Width"
_KEY_CHANNELS = "Image Channels"
_KEY_COLOR_SPACE = "Image ColorSpace"
_KEY_FORMAT = "Image Format"


class Orientation(IntEnum):
    Original = (1,)
    Mirror = (2,)
    Rotate180 = (3,)
    MirrorAndRotate180 = (4,)
    MirrorAndRotate270 = (5,)
    Rotate90 = (6,)
    MirrorAndRotate90 = (7,)
    Rotate270 = (8,)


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


def _read_meta(img_path: str) -> dict[str, Any]:
    """
    Read metadata of an image using Pillow.

    Parameters
    ----------
    img_path : str
        the path of an image

    Returns
    -------
    meta : dict[str, typing.Any]
    """
    with Image.open(img_path) as img:
        exif_data = img.getexif() or {}
        tag_map = {ExifTags.TAGS.get(tag_id, tag_id): value for tag_id, value in exif_data.items()}

        orientation = tag_map.get("Orientation")
        x_resolution = tag_map.get("XResolution")
        dpi_value: int | None = None

        if x_resolution is not None:
            try:
                dpi_value = int(x_resolution)
            except TypeError, ZeroDivisionError:
                if isinstance(x_resolution, tuple) and len(x_resolution) == 2:
                    numerator, denominator = x_resolution
                    if denominator not in (0, None):
                        dpi_value = int(numerator / denominator)
        if dpi_value is None:
            dpi = img.info.get("dpi")
            if dpi and len(dpi) > 0:
                dpi_value = int(dpi[0])

        meta = {
            _KEY_ORIENTATION: orientation,
            _KEY_RESOLUTION: dpi_value,
            # Size/Color space/format derive directly from the decoded image to avoid stale EXIF values.
            _KEY_SIZE: img.size,
            _KEY_HEIGHT: img.height,
            _KEY_WIDTH: img.width,
            _KEY_CHANNELS: len(img.split()),
            _KEY_COLOR_SPACE: img.mode,
            _KEY_FORMAT: img.format,
        }

    return meta


def _rotate_to_original_orientation(img: npt.NDArray[np.uint8], orientation: Orientation) -> npt.NDArray[np.uint8]:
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
    key_resolution = _KEY_RESOLUTION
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
        self._meta: dict[str, Any] = _read_meta(filepath)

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

        return _rotate_to_original_orientation(img, self.orientation)

    @property
    def filepath(self) -> str:
        return self._filepath

    @property
    def orientation(self) -> Orientation:
        orientation_value = self._meta.get(self.__class__.key_orientation)
        if orientation_value is None:
            return Orientation.Original

        try:
            return Orientation(int(orientation_value))
        except KeyError, ValueError:
            return Orientation.Original

    @property
    def dpi(self) -> int:
        dpi_value = self._meta.get(self.__class__.key_resolution)
        if dpi_value is None:
            raise KeyError("DPI metadata is unavailable for this image.")
        return int(dpi_value)

    @property
    def size(self) -> tuple[int, int]:
        size = self._meta.get(self.__class__.key_size)
        if size is None:
            raise KeyError("Image size metadata is unavailable for this image.")
        return size

    @property
    def height(self) -> int:
        height = self._meta.get(self.__class__.key_height)
        if height is None:
            raise KeyError("Image height metadata is unavailable for this image.")
        return height

    @property
    def width(self) -> int:
        width = self._meta.get(self.__class__.key_width)
        if width is None:
            raise KeyError("Image width metadata is unavailable for this image.")
        return width

    @property
    def channels(self) -> int:
        channels = self._meta.get(self.__class__.key_channels)
        if channels is None:
            raise KeyError("Image channels metadata is unavailable for this image.")
        return channels

    @property
    def color_space(self) -> str:
        color_space = self._meta.get(self.__class__.key_color_space)
        if color_space is None:
            raise KeyError("Color space metadata is unavailable for this image.")
        return color_space

    @property
    def file_format(self) -> str:
        file_format = self._meta.get(self.__class__.key_format)
        if file_format is None:
            raise KeyError("File format metadata is unavailable for this image.")
        return file_format
