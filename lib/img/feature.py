import cv2
import numpy as np
import numpy.typing as npt

from . import cv2ext


def detect_edges(gray: npt.NDArray[np.uint8]) -> npt.NDArray[np.uint8]:
    """
    Detects image edges using the Canny algorithm.

    See url below for details on Canny Edge Detector:
        https://en.wikipedia.org/wiki/Canny_edge_detector

    Parameters
    ----------
    gray: 1 dimension NDArray[np.uint8]
        gray-scaled image

    Returns
    -------
    edges: 1 dimension NDArray[np.uint8]
        detected edges
    """
    edges = cv2.Canny(gray, 150, 300, L2gradient=True)
    return edges


def detect_lines(
        gray: npt.NDArray[np.uint8],
        min_line_length: int,
        max_line_gap: int) -> npt.NDArray[int]:
    """
    Detect lines from a gray-scaled image with the Hough Line Transform.
    See url below for details on Hough Line Transforms:
        https://docs.opencv.org/3.4/d9/db0/tutorial_hough_lines.html

    Parameters
    ----------
    gray: 1 dimension NDArray[np.uint8]
        gray-scaled image

    min_line_length: int
        Minimum line length. Line segments shorter than this are rejected.

    max_line_gap: int
        The maximum distance allowed when two points are considered to be on the same line segment.

    Returns
    -------
    line_segment_coordinates: list[tuple[int, int, int, int]]
        each element in returned list means start and end point of a line segment.
        = list[(x1, y1, x2, y2)]
    """

    edges = detect_edges(gray)
    cv2ext.imshow(edges, "w")
    lines = cv2.HoughLinesP(
        edges,
        1,
        np.pi/180,
        threshold=70,
        minLineLength=min_line_length,
        maxLineGap=max_line_gap
    )

    if lines is not None:
        lines = lines.squeeze(axis=1) # (N, 1, 4) → (N, 4)

    return lines


def draw_detected_lines(
        src: npt.NDArray[np.uint8],
        lines: list[tuple[int, int, int, int]],
        line_color: np.uint8 | tuple[np.uint8, np.uint8, np.uint8],
        thickness: int
    ) -> npt.NDArray[np.uint8]:
    """

    Parameters
    ----------
    src: NDArray[np.uint8]
        an image to draw lines.

    lines: list[tuple[int, int, int, int]]
        list of start and end point of a line segment

    line_color: np.uint8 | tuple[np.uint8, np.uint8, np.uint8]
        line color

    thickness: int
        line thickness

    Returns
    -------
        dst: npt.NDArray[np.tuint8]
    """

    dst = src
    if lines is not None:
        for x1, y1, x2, y2 in lines:
            cv2.line(dst, (x1, y1), (x2, y2), line_color, thickness)

    return dst


def detect_kps_and_compute_fds(src: npt.NDArray[np.uint8], method: str='akaze') \
        -> tuple[cv2.KeyPoint, npt.NDArray[np.uint8]]:
    """
    detect key points and compute feature descriptors.
    Parameters
    ----------
    src: npt.NDArray[np.uint8]
        source image

    method: str
        supported: brisk, orb, kaze, akaze

    Returns
    -------
    keypoints, feature_descriptors: tuple[cv2.KeyPoint, npt.NDArray[np.uint8]]
        KeyPoints and Feature Descriptors detected in a given image.
    """
    match method:
        case 'brisk':
            feature = cv2.BRISK_create()

        case 'orb':
            feature = cv2.ORB_create()

        case 'kaze':
            feature = cv2.KAZE_create()

        case 'akaze':
            feature = cv2.AKAZE_create()

        case _:
            raise ValueError(f"Given method [{method}] is not supported.")

    keypoints, feature_descriptors = feature.detectAndCompute(src, None)
    return keypoints, feature_descriptors
