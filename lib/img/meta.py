import cv2
import exifread
import numpy as np
import numpy.typing as npt
import typing
from enum import IntEnum


class _Orientation(IntEnum):
    Original = 1,
    Mirror = 2,
    Rotate180 = 3,
    MirrorAndRotate180 = 4,
    MirrorAndRotate270 = 5,
    Rotate90 = 6,
    MirrorAndRotate90 = 7,
    Rotate270 = 8,


_orientation_dict = {
    # original
    _Orientation.Original           : lambda img: img,
    # Right & Left Reversal
    _Orientation.Mirror             : lambda img: cv2.flip(img, 1),
    # Rotate 180°
    _Orientation.Rotate180          : lambda img: cv2.rotate(img, cv2.ROTATE_180),
    # Upside down
    _Orientation.MirrorAndRotate180 : lambda img: cv2.flip(img, 0),
    # Right & Left Reversal & Counter clock wise 90°
    _Orientation.MirrorAndRotate270 : lambda img: cv2.rotate(cv2.flip(img, 1), cv2.ROTATE_90_COUNTERCLOCKWISE),
    # Rotate 90°
    _Orientation.Rotate90           : lambda img: cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE),
    # Right & Left Reversal & Clock wise 90°
    _Orientation.MirrorAndRotate90  : lambda img: cv2.rotate(cv2.flip(img, 1), cv2.ROTATE_90_CLOCKWISE),
    # Counter clock sie 90°
    _Orientation.Rotate270          : lambda img: cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE),
}


def _read_meta(img_path: str) -> dict[str, typing.Any]:
    """
    Read meta of an image.

    Parameters
    ----------
    img_path : str
        the path of an image

    Returns
    -------
    meta : ImageMeta
    """
    with open(img_path, 'rb') as f:
        tags = exifread.process_file(f, details=False)

    return tags


def _rotate_to_original_orientation(img: npt.NDArray[np.uint8], orientation: _Orientation) -> npt.NDArray[np.uint8]:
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
        raise KeyError(f"Given orientation is invalid. The value 'orientation' must be between 1 and 8")

    img = _orientation_dict[orientation](img)
    return img


class ImageMeta:
    key_orientation = "Image Orientation"
    key_resolution = "Image XResolution"
    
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
        self._meta: dict[str, typing.Any] = _read_meta(filepath)
    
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
    def orientation(self) -> _Orientation:
        return self._meta[self.__class__.key_orientation].values[0]
    
    @property
    def dpi(self) -> int:
        return int(str(self._meta[self.__class__.key_resolution].values[0]))
