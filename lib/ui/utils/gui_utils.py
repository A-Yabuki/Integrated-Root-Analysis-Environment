"""
GUI utils

This module provides utilities for GUI.
"""

import numpy as np
import numpy.typing as npt
from PySide6 import QtGui as Qtg


def qimage_to_numpy_array(
        qimage: Qtg.QImage, f: "Qtg.QImage.Format" = Qtg.QImage.Format_RGB888) -> npt.NDArray[np.uint8]:
    """
    Convert QImage to numpy array (h, w, RGB)

    Parameters
    ----------
    qimage: QImage
    f: QImage.Format
        default... QImage.Format_RGB888

    Returns
    -------
    dst: npt.NDArray[np.uint8]
    """
    qimage: Qtg.QImage = qimage.convertToFormat(f)
    height = qimage.height()
    width = qimage.width()

    # Pitch, or stride, refers to how many bytes each row of image data occupies in memory.
    # Normally, image pixels are stored continuously in memory,
    # but padding may be added at the end of each row.
    # This padding may cause each row to be aligned to a fixed byte boundary (e.g., it may be aligned to 4-byte units).
    # Thus, the memory size occupied by each row may not simply be width * channels (e.g., width * 3),
    # and the actual number of bytes in memory (pitch) may be larger.
    stride = qimage.bytesPerLine()
    total_size = qimage.sizeInBytes()
    ch = stride // width

    # get pointer to raw data
    ptr = qimage.bits()

    # set pointer size
    ptr.setsize(total_size)

    # convert to numpy array
    arr = np.array(ptr).reshape(height, stride)
    dst = arr[:, : width * ch].reshape(height, width, ch)

    return np.uint8(dst)
