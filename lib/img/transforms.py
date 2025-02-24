import cv2
import itertools
import numpy as np
import numpy.typing as npt
import scipy
import typing

from . import feature


def affine(src: npt.NDArray[np.uint8], angle: int, scale: float):
    """
    Affine transform
    Parameters
    ----------
    src: npt.NDArray[np.uint8]
    angle: int
        angle (degree)
    scale: float
        scale
    Returns
    -------
    dst : np.ndarray[np.uint8] 2D, 3D
    """
    # central coordinate of image
    oy, ox = int(src.shape[0] / 2), int(src.shape[1] / 2)

    # get rotation matrix
    mat = cv2.getRotationMatrix2D((ox, oy), angle, scale)

    # affine transformation
    dst = cv2.warpAffine(src, mat, src.shape[:2], flags=cv2.INTER_CUBIC)

    return dst


def fit(src: npt.NDArray[np.uint8], base: npt.NDArray[np.uint8]) \
        -> tuple[npt.NDArray[np.uint8], tuple[int, int]]:
    """
    Using the Phase Only Correlation method,
    apply affine transforms so that the coordinates of the subject in the image are the same.

    Parameters
    ----------
    src: npt.NDArray[np.uint8]
    base: npt.NDArray[np.uint8]

    Returns
    -------
    dst: npt.NDArray[np.uint8]
    distance: tuple[int, int]
    """
    gray_src = cv2.cvtColor(src, cv2.COLOR_BGR2GRAY)
    gray_base = cv2.cvtColor(base, cv2.COLOR_BGR2GRAY)

    h_base, w_base = gray_base.shape
    h_src, w_src = gray_src.shape

    if h_base != h_src or w_base != w_src:
        raise ValueError("Assertion failed: src.size == base.size")

    distance, _ = cv2.phaseCorrelate(gray_src, gray_base)
    dy, dx = distance
    mat = np.float32([[1, 0, dy], [0, 1, dx]])
    dst = cv2.warpAffine(src, mat, (w_base, h_base))

    return dst, (int(dy), int(dx))


def crop(src: npt.NDArray[np.uint8], crop_height: int, crop_width: int) -> list[npt.NDArray[np.uint8]]:
    """
    Subdivide an image to a specified size

    Parameters
    ----------
    src: npt.NDArray[np.uint8] 2D or 3D
    crop_height: int
        Height of each subdivided image.
    crop_width: int
        Width of each subdivided image.

    Returns
    -------
    dst: list(npt.NDArray[np.uint8])
    """

    height, width = src.shape[:2]
    crop_pos_vertical = range(crop_height, height, crop_height)
    crop_pos_horizontal = range(crop_width, width, crop_width)
    cropped_srcs = np.split(src, crop_pos_vertical, axis=0)
    dst = itertools.chain.from_iterable(
        [np.split(cropped_image, crop_pos_horizontal, axis=1) for cropped_image in cropped_srcs])
    return dst


def b_spline_transform(src: npt.NDArray[np.uint8], displacement_field: npt.NDArray[np.uint8], order:int = 3) \
        -> npt.NDArray[np.uint8]:
    """
    Map the input array to new coordinates by B-Spline interpolation

    Parameters
    ----------
    src: npt.NDArray[np.uint8]
        grayscale image

    displacement_field: npt.NDArray[np.uint8]
        displacement field

    order: int
        the order of B-spline.

    Returns
    -------
    dst: npt.NDArray[np.uint8]
        result
    """
    # create coordinates for the output image.
    coordinates = np.meshgrid(*[np.arange(size) for size in src.shape], indexing='ij')

    # apply displacement filed
    coordinates = np.array(coordinates) + displacement_field

    # apply transform
    transformed = scipy.ndimage.map_coordinates(src, coordinates, order=order, mode='reflect', prefilter=True)

    return transformed


def elastic_linear_registration(fixed: npt.NDArray[np.uint8], moving: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """
    Execute elastic image registration by affine transform.
    Parameters
    ----------
    fixed: npt.NDArray[np.uint8]
        fixed image
    moving: npt.NDArray[np.uint8]
        moving image
    Returns
    -------
    warped: npt.NDArray[np.uint8]
        warped 'moving'
    """
    fixed_kps, fixed_fds = feature.detect_kps_and_compute_fds(fixed, 'akaze')
    moving_kps, moving_fds = feature.detect_kps_and_compute_fds(moving, 'akaze')

    # Brute Force matching
    # crossCheck...
    # > In the same way that trainDescriptors is searched for the closest feature points to queryDescriptors,
    # > trainDescriptors is searched for the closest feature points to queryDescriptors,
    # > and matching is determined only if the results are consistent between the two.
    # > If there are multiple features with the same distance, the queryDescriptors will be used.
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)#, crossCheck=True)

    # apply k-nearest neighbor algorithm
    # DMatch...
    # > distance: the distance between feature descriptors.
    # > queryIdx: query descriptors (when give arguments as match(desc1, desc2), this is the index of desc1)
    # > trainIdx: train descriptors (when give arguments as match(desc1, desc2), this is the index of desc2)
    matches: typing.Sequence[typing.Sequence[cv2.DMatch]] \
        = bf.knnMatch(fixed_fds, moving_fds, k=2)

    # ratio test
    # > When matching by 2 nearest neighbor search,
    # > only matching results with a ratio of the nearest distance to the second-nearest distance
    # > greater than a threshold value are retained.
    thresh = 0.75
    good_matches = []
    for m, n in matches:
        if m.distance < thresh * n.distance:
            good_matches.append([m])

    # select kps
    fixed_matched_kps = np.float32(
        [fixed_kps[m[0].queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    moving_matched_kps = np.float32(
        [moving_kps[m[0].trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # calculate homography
    H, status = cv2.findHomography(
        fixed_matched_kps, moving_matched_kps, cv2.RANSAC, 5.0)

    # warp transform
    warped = cv2.warpPerspective(
        moving, H, (moving.shape[1], moving.shape[0]))

    return warped