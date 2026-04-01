from enum import StrEnum

import cv2
import numpy as np
import numpy.typing as npt


class ColorSpace(StrEnum):
    RGB = "RGB" #Red, Green, Blue
    HSV = "HSV" # Hue, Saturation, Value
    HLS = "HLS" # Hue, Lightness, Saturation
    LAB = "LAB"
    YCrCb= "YCrCb"
    XYZ = "XYZ"


def change_gamma(img: npt.NDArray[np.uint8], gamma: float) -> npt.NDArray[np.uint8]:
    """
    Change gamma of a given image.

    Parameters
    ----------
    img: 'np.ndarray[np.uint8] (H, W, 3)'
        Image

    gamma: float
        gamma value
    
    Returns
    -------
    gamma-changed-image: 'np.ndarray[np.uint8] (H, W, 3)'
    """

    lut_g = np.zeros((256, 1), dtype=np.uint8)
    for i in range(256):
        lut_g[i, :] = 255 * pow(float(i) / 255, 1.0 / gamma)

    gamma_img = cv2.LUT(img.astype(np.uint8), lut_g.astype(np.uint8))    
    return gamma_img


def enhance_contrast(img: npt.NDArray[np.uint8], min_table: int, max_table: int) -> npt.NDArray[np.uint8]:
    """
    Enhance contrast of a given image.
    
    Parameters
    ----------
    img: 'np.ndarray[np.uint8] (H, W, 3)'
        Image

    min_table: int
        must be between 0 and 255. all value less than min_table are rounded down to zero.

    max_table: int
        must be between 0 and 255. all value more than or equal to max_table are rounded up to 255.

    Returns
    -------
    image: 'np.ndarray[np.uint8] (H, W, 3)'
        high contrast image
    
    """

    lut_hc = np.zeros((256, 1), dtype=np.uint8)
    diff_table = max_table - min_table
    
    # create high contrast LUT
    for i in range(0, min_table):
        lut_hc[i, :] = 0
    for i in range(min_table, max_table):
        lut_hc[i, :] = 255 * (i - min_table) / diff_table
    for i in range(max_table, 256):
        lut_hc[i, :] = 255

    # apply
    high_cont_img = cv2.LUT(img.astype(np.uint8), lut_hc.astype(np.uint8))
    return high_cont_img


def reduce_contrast(img: npt.NDArray[np.uint8], min_table: int, max_table: int) -> npt.NDArray[np.uint8]:
    """
    Reduce contrast of a given image.
    
    Parameters
    ----------
    img: 'np.ndarray[np.uint8] (H, W, 3)'
        Image

    min_table: int
        must be between 0 and 255. Minimum RGB value.

    max_table: int
        must be between 0 and 255. Maximum RGB value.

    Returns
    -------
    image: 'np.ndarray[np.uint8] (H, W, 3)'
        low contrast image
    """

    lut_lc = np.zeros((256, 1), dtype=np.uint8)
    
    diff_table = max_table - min_table
    # create low contrast LUT
    for i in range(256):
        lut_lc[i, :] = min_table + i * diff_table / 255

    # apply
    low_cont_img = cv2.LUT(img.astype(np.uint8), lut_lc.astype(np.uint8))
    return low_cont_img 


def clahe(
        img: npt.NDArray[np.uint8],
        clip_limit: float=2.0,
        tile_grid_size: tuple[int, int]=(8, 8)
) -> npt.NDArray[np.uint8]:
    """
    Apply CLAHE (Contrast Limited Adaptive Histogram Equalization) to a given image.
    
    Parameters
    ----------
    img: 'np.ndarray[np.uint8] (H, W, 3)'
    clip_limit: float
        the contrast limit for localized changes in contrast.

    tile_grid_size: tuple(int, int)
        tile size of each splitted region.

    Returns
    -------
    image: npt.NDArray[np.uint8]
    """
    img = np.asarray(img, dtype=np.uint8)
    clahed = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    for ch in range(3):
        img[:, :, ch] = clahed.apply(img[:, :, ch])

    return img


def binarize(
        src: npt.NDArray[np.uint8],
        lower_thresh: int | tuple[int, int, int],
        upper_thresh: int | tuple[int, int, int]
) -> npt.NDArray[np.uint8]:
    """
    set to 255 (all 1 -bits) if src is within the specified 1D, 2D, 3D, ... box and 0 otherwise.
    Parameters
    ----------
    src: array 2D or 3D
        first input array.
    lower_thresh: int | tuple[int, int, int]
        inclusive lower boundary array or a scalar.
    upper_thresh: int | tuple[int, int, int]
        inclusive upper boundary array or a scalar.

    Returns
    -------
    dst: npt.NDArray[np.uint8]
        Binary mask where pixels within threshold are 255 and others are 0
    """
    dst = cv2.inRange(src, lower_thresh, upper_thresh)
    return dst


def unique_colors(src: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """
    Extract unique colors in the image.
    
    Parameters
    ----------
    src: np.ndarray[np.uint8] 2D or 3D
    
    Returns
    -------
    dst: npt.NDArray[np.uint8]
        unique colors.
    """
    color_ch = 1
    if src.ndim == 3:
        color_ch = src.shape[2]
    
    flatten = src.reshape(-1, color_ch)
    return np.unique(flatten, axis=0)


def color_to_bgr(color: str) -> tuple[int, int, int]:
    """
    Convert a color string to a tuple of RGB values.

    Parameters
    ----------
    color: str
        color string
        format: #RRGGBB

    Returns
    -------
    bgr: tuple[int, int, int]
        BGR values
    """
    return tuple(int(color[i:i+2], 16) for i in (5, 3, 1))


def bgr_to_color(bgr: tuple[int, int, int]) -> str:
    """
    Convert a tuple of BGR values to a color string.

    Parameters
    ----------
    bgr: tuple[int, int, int]
        BGR values

    Returns
    -------
    color: str
        color string
        format: #RRGGBB
    """
    return f"#{bgr[2]:02X}{bgr[1]:02X}{bgr[0]:02X}"
