from enum import StrEnum

import cv2
import numpy as np
import numpy.typing as npt


class ColorSpace(StrEnum):
    RGB = "RGB"  # Red, Green, Blue
    HSV = "HSV"  # Hue, Saturation, Value
    HLS = "HLS"  # Hue, Lightness, Saturation
    LAB = "LAB"
    YCrCb = "YCrCb"
    XYZ = "XYZ"


def apply_gamma(img: npt.NDArray[np.uint8], gamma: float) -> npt.NDArray[np.uint8]:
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
    return (cv2.pow(img / 255.0, 1 / gamma) * 255.0).astype(np.uint8)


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



def correct_illumination(image: npt.NDArray[np.uint8], sigma: float) -> npt.NDArray[np.uint8]:
    """Remove low-frequency luminance variation.

    Parameters
    ----------
    image:
        Grayscale or BGR source image.
    sigma:
        Standard deviation used to estimate the illumination field.

    Returns
    -------
    numpy.ndarray
        Illumination-corrected ``uint8`` image.
    """
    if image.ndim == 2:
        background = cv2.GaussianBlur(image, (0, 0), sigma)
        return np.clip(image.astype(np.float32) - background.astype(np.float32) + 128.0, 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    luminance, channel_a, channel_b = cv2.split(lab)
    background = cv2.GaussianBlur(luminance, (0, 0), sigma)
    corrected = np.clip(luminance.astype(np.float32) - background.astype(np.float32) + 128.0, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((corrected, channel_a, channel_b)), cv2.COLOR_LAB2BGR)


def gray_world_white_balance(image: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """Apply Gray-World white balance to a BGR image.

    Gray World Algorithm is a white balance method based on the assumption that the average color of any scene is gray,
    meaning the average intensities of the RGB channels are equal.

    Parameters
    ----------
    image:
        Grayscale or BGR source image.

    Returns
    -------
    numpy.ndarray
        White-balanced image, or a grayscale copy when no color channels exist.
    """
    if image.ndim == 2:
        return image.copy()
    channel_means = np.mean(image, axis=(0, 1), dtype=np.float64)
    target = float(np.mean(channel_means))

    # correction coefficient = target / average of each channel
    scale = np.divide(target, channel_means, out=np.ones_like(channel_means), where=channel_means > 0)
    return np.clip(image.astype(np.float32) * scale.reshape(1, 1, 3), 0, 255).astype(np.uint8)


def clahe(
    img: npt.NDArray[np.uint8],
    clip_limit: float = 2.0,
    tile_grid_size: tuple[int, int] = (8, 8),
) -> npt.NDArray[np.uint8]:
    """Apply CLAHE without independently distorting color channels.

    Grayscale images are processed directly. BGR images are converted to Lab
    and CLAHE is applied only to the luminance channel before conversion back
    to BGR.

    Parameters
    ----------
    img:
        Two-dimensional grayscale or three-channel BGR image.
    clip_limit:
        Contrast-limiting threshold used by OpenCV CLAHE.
    tile_grid_size:
        Number of tiles in the horizontal and vertical directions.

    Returns
    -------
    numpy.ndarray
        Contrast-enhanced image with the same shape and ``uint8`` dtype.

    Raises
    ------
    ValueError
        If the image is neither grayscale nor three-channel BGR.
    """
    source = np.asarray(img, dtype=np.uint8)
    if clip_limit <= 0:
        raise ValueError("clip_limit must be positive.")
    if len(tile_grid_size) != 2 or min(tile_grid_size) < 1:
        raise ValueError("tile_grid_size values must be at least one.")
    operator = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=tuple(int(value) for value in tile_grid_size))
    if source.ndim == 2:
        return operator.apply(source)
    if source.ndim != 3 or source.shape[2] != 3:
        raise ValueError("CLAHE requires a grayscale or three-channel BGR image.")
    lab = cv2.cvtColor(source, cv2.COLOR_BGR2LAB)
    luminance, channel_a, channel_b = cv2.split(lab)
    adjusted = cv2.merge((operator.apply(luminance), channel_a, channel_b))
    return cv2.cvtColor(adjusted, cv2.COLOR_LAB2BGR)


def binarize(
    src: npt.NDArray[np.uint8],
    lower_thresh: int | tuple[int, int, int],
    upper_thresh: int | tuple[int, int, int],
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
    return tuple(int(color[i : i + 2], 16) for i in (5, 3, 1))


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
