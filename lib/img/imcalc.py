import numpy as np
import numpy.typing as npt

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
