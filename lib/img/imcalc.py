import numpy as np
import numpy.typing as npt
import cv2

from . import morphology


def calc_area(src: npt.NDArray[np.uint8], color: npt.NDArray[np.uint8] | tuple[int, int, int]) -> float:
    """
    Parameters
    ----------
    src: 'np.ndarray[np.uint8] (H, W, 3)'
        Image

    color: 'np.ndarray[np.uint8] (3,))'
        Color of the object.
    
    Returns
    -------
    Area: float
        The number of pixels of the specified color
    """

    bin_src = (src == color).all(axis=2)    
    area = np.count_nonzero(bin_src) 
    return area


def calc_length(src: npt.NDArray[np.uint8], color: npt.NDArray[np.uint8] | tuple[int, int, int]) -> float:
    """
    Measure total length of the skeletonized specified colorthe area of the specified color
    
    Parameters
    ----------
    src: 'np.ndarray[np.uint8] (H, W, 3)'
        The image containing the objects to be skeletonized.

        Each connected component in the image is reduced to a single-pixel wide skeleton.
    
    color: 'np.ndarray[np.uint8] (3,))'
        Color of the object.
    
    Returns
    -------
    length: float
        The number of pixels belonging to skeletons 
    """
    
    bin_src = (src == color).all(axis=2)    
    skeletons = morphology.skeletonize(bin_src)
    length = np.sum(skeletons)
    return length


def calc_sharpness(gray: npt.NDArray[np.uint8]) -> float:
    """
    Calculate sharpness with Laplacian filter
    Parameters
    ----------
    src: np.ndarray[np.uint8]  2D gray-scaled image (h, w) or (w, h)
        a source image

    Returns
    -------
    dst: float
        global sharpness
    """

    # Calculate sharpness with Laplacian filter
    return cv2.Laplacian(gray, cv2.CV_64F).var()


def is_foggy(gray: npt.NDArray[np.uint8], threshold: int = 100) -> bool:
    """
    If sharpness is less than the threshold given by the argument, it is considered foggy.
    The threshold is the variance of the Laplacian filter.

    Parameters
    ----------
    src: np.ndarray[np.uint8]  2D gray-scaled image (h, w) or (w, h)
        a source image
    threshold: int
        sharpness variation threshold (>=0)

    Returns
    -------
    dst: bool
        foggy or not
    """

    # Calculate sharpness with Laplacian filter
    laplacian = calc_sharpness(gray)
    return laplacian < threshold
