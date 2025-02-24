import cv2
import math
import numpy as np
import numpy.typing as npt
import scipy


def median(src: npt.NDArray[np.uint8], ksize: int) -> npt.NDArray[np.uint8]:
    """
    apply median filter

    Parameters
    ----------
    src : np.ndarray[np.uint8] 2D, 3D
    ksize: int

    Returns
    -------
    dst : np.ndarray[np.uint8] 2D, 3D
    """
    return cv2.medianBlur(src, ksize)


def mean(src: npt.NDArray[np.uint8], ksize: int) -> npt.NDArray[np.uint8]:
    """
    apply mean filter

    Parameters
    ----------
    src : np.ndarray[np.uint8] 2D, 3D
    ksize: int

    Returns
    -------
    dst : np.ndarray[np.uint8] 2D, 3D
    """
    return cv2.blur(src, ksize)


def gauss(src: npt.NDArray[np.uint8], ksize: int, xsigma: float, ysigma: float) -> npt.NDArray[np.uint8]:
    """
    apply gaussian filter

    Parameters
    ----------
    src : np.ndarray[np.uint8] 2D, 3D
    ksize: int
    xsigma: float
    ysigma: float

    Returns
    -------
    dst : np.ndarray[np.uint8] 2D, 3D
    """
    return cv2.GaussianBlur(src, ksize, sigmaX=xsigma, sigmaY=ysigma)


def blur(src: npt.NDArray[np.uint8], *args: float) -> npt.NDArray[np.uint8]:
    """
    apply multiple normalized box filters to the given image.

    Parameters
    ----------
    src : np.ndarray[np.uint8] 2D, 3D

    args : iterator[float]
        scales of normalized box filters.

    Returns
    -------
    dst : np.ndarray[np.uint8] 2D, 3D
    """
    blurred = np.array([cv2.blur(src, (scale, scale)) for scale in args]).astype(np.int32)
    return np.mean(blurred, axis=0).astype(np.uint8)


def sharpen(src: npt.NDArray[np.uint8], ksize: int = 3, k: float = 2.0) -> npt.NDArray[np.uint8]:
    """
    Apply unsharp masking.

    unsharp mask = equal filter - {(equal filter - smoothing filter) * k}
    
    let ksize = 3, unsharp mask is as follows
        [[0,0,0]]   [[1/9,1/9,1/9]]
        [[0,1,0]] - [[1/9,1/9,1/9]]
        [[0,0,0]]   [[1/9,1/9,1/9]]
    
    Parameters
    ----------
    src : np.ndarray[np.uint8] 2D, 3D
    
    ksize: int
        kernel size
    
    k : float
        coefficient (default = 2.0)
    
    Returns
    -------
    dst : np.ndarray[np.uint8] 2D, 3D
    """
    if ksize % 2 == 0:
        raise ValueError("Assertion failed: ksize is odd")
    
    msize = ksize ** 2
    
    # unsharp mask
    sharp_operator = np.ones((ksize, ksize), dtype=np.float64) * (-k / msize)
    
    ycenter = xcenter = math.ceil(ksize/2)
    sharp_operator[ycenter, xcenter] = ((msize - 1) * k / msize)
    
    # apply unsharp mask to the given image.
    filtered = cv2.filter2D(src, -1, sharp_operator)
    dst = cv2.convertScaleAbs(filtered)
    
    return dst


def b_spline(src: npt.NDArray[np.uint8], order:int = 3) -> npt.NDArray[np.uint8]:
    """
    Apply B-spline filter
    Parameters
    ----------
    src: np.ndarray[np.uint8]  2D gray-scaled image (h, w) or (w, h)
        a source image
    order: int
        the order of B-spline.

    Returns
    -------
    dst: np.ndarray[np.uint8]  2D gray-scaled image (h, w) or (w, h)
        a filtered image
    """
    return scipy.ndimage.spline_filter(src, order=order)
