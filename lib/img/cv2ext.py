from __future__ import annotations
import os

import aiofiles
import cv2
import numpy as np
import numpy.typing as npt


def imread(filepath: str, flags: int = cv2.IMREAD_UNCHANGED) -> npt.NDArray[np.uint8]:
    """
    Read an image at given path.

    This function is an extension of "cv2.imread" to 
    be able to handle the path encoded by any character code.

    Parameters
    ----------
    filepath: str
        Path to the image file
    
    flags: int
        Flags for reading the image. See cv2.IMREAD_* for options.
        Default is cv2.IMREAD_UNCHANGED.

    Returns
    -------
    image : ndarray, 2D or 3D
        The image.
    """
    
    if filepath.isascii():
        return cv2.imread(filepath, flags)
    
    stream = open(filepath, 'rb')
    barr = bytearray(stream.read())
    narr = np.asarray(barr, dtype=np.uint8)
    return cv2.imdecode(narr, flags)


async def imread_async(filepath: str, flags: int = cv2.IMREAD_UNCHANGED) -> npt.NDArray[np.uint8]:
    """
    Read an image at given path asynchronously.

    Parameters
    ----------
    filepath: str
        Path to the image file
    
    flags: int
        Flags for reading the image. See cv2.IMREAD_* for options.
        Default is cv2.IMREAD_UNCHANGED.
    """
    async with aiofiles.open(filepath, 'rb') as f:
        bdata = await f.read()
        barr = bytearray(bdata)
        narr = np.frombuffer(barr, dtype=np.uint8)
        return cv2.imdecode(narr, flags)


def imwrite(filepath: str, image: npt.NDArray[np.uint8]) -> None:
    """
    Write an image to given path.

    This function is an extension of "cv2.imwrite" to 
    be able to handle the path encoded by any character code.

    Parameters
    ----------
    filepath : string
    image :  np.ndarray, 2D, 3D 
    """
        
    if filepath.isascii():
        cv2.imwrite(filepath, image)
        return

    is_success, im_buf_arr = cv2.imencode(os.path.splitext(filepath)[1], image)
    if not is_success:
        raise IOError(f"Failed to save image. Path: {filepath}")
    
    im_buf_arr.tofile(filepath)


def imshow(src: str | npt.NDArray[np.uint8], winname: str = 'i', wait_sec: int = 0) -> None:
    """
    Show an image on the window until any key pushed.
    
    Parameters
    ----------
    src : str | npt.NDArray[np.uint8]
        image file path or image array
    winname :  str
        window name to show the image. default = "i" 
    wait_sec: int
        Specifies the number of seconds the window is displayed.
        After the specified number of seconds, the window closes.
        If 0 is assigned, the window is not closed until pushing any keys.
        default: 0
    """
    img = imread(src, cv2.IMREAD_UNCHANGED) if isinstance(src, str) else src
    cv2.imshow(winname, img.astype(np.uint8))
    cv2.waitKey(wait_sec * 1000)

    # Window has already been destroyed, but just in case.
    cv2.destroyAllWindows()


def rescale(img: npt.NDArray[np.uint8], in_dpi: int, out_dpi: int) -> npt.NDArray[np.uint8]:
    """
    Resize an image.

    Parameters
    ----------
    img : np.ndarray[np.uint8] 2D, 3D
        image
    
    in_dpi : int
        input dpi
    
    out_dpi : int
        output dpi

    Returns
    -------
    rescaled image : np.ndarray[np.uint8] 2D, 3D
    """
    img = cv2.resize(img, None, fx=out_dpi/in_dpi, fy=out_dpi/in_dpi, interpolation=cv2.INTER_CUBIC)        
    return img


def remove_particles(bin_src: npt.NDArray[np.uint8], perimeter_threshold: int = 50) -> npt.NDArray[np.uint8]:
    """
    remove particles in a grayscale image.
    
    Parameters
    ----------
    bin_src: np.ndarray[np.uint8] 2D
        grayscale image

    perimeter_threshold: int
        particles whose perimeter is shorter than this argument is removed.

    Returns
    -------
    image: np.ndarray[np.uint8] 2D
    """

    dst = np.copy(bin_src.astype(np.uint8))
    cnts, hierarchy = cv2.findContours(bin_src.astype(np.uint8), cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)

    if hierarchy is None:
        return bin_src

    small_cnts = []
    small_cnts_append = small_cnts.append

    for i, floor_ in enumerate(hierarchy[0]):
        if floor_[3] == -1:
            if len(cnts[i]) <= perimeter_threshold:
                small_cnts_append(cnts[i])

    cv2.drawContours(dst, small_cnts, -1, 0, -1)
    return dst
