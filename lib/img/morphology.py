import numpy as np
import numpy.typing as npt
import skimage


def skeletonize(src: "ndarray of bool or int", method: str = 'zhang') \
        -> npt.NDArray[np.bool]:
    """
    Compute the skeleton of a binary image.

    Parameters
    ----------
    src: ndarray of bool or int 2D or 3D
        An image containing the objects to be skeletonized.
        Zeros represent background, nonzero values are foreground.
    method: str
        Which algorithm to use. Only 'zhang' and 'lee' are supported. default = 'zhang'
    Returns
    -------
    dst: npt.NDArray[np.bool]
    """
    return skimage.morphology.skeletonize(src, method=method)
