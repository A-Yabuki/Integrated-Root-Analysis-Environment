import itertools
import os
import typing
from dataclasses import dataclass
from math import atan2, degrees, hypot

import cv2
import numpy as np
import numpy.typing as npt
import scipy

from rootstats.img import colour, cv2ext, feature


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


def fit(src: npt.NDArray[np.uint8], base: npt.NDArray[np.uint8]) -> tuple[npt.NDArray[np.uint8], tuple[int, int]]:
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


def chunk(
    src: npt.NDArray,
    height: int,
    width: int,
    *,
    padding: bool = True,
) -> npt.NDArray:
    """Split an image into fixed-size chunks.

    With padding enabled, reflection padding is added symmetrically so that
    every source pixel is covered by non-overlapping chunks. Without padding,
    the final chunk on each axis is aligned to the image edge. This preserves
    the requested chunk size by overlapping only the trailing region.

    Parameters
    ----------
    src:
        Input image with height and width as its first two dimensions.
    height:
        Height of each chunk in pixels.
    width:
        Width of each chunk in pixels.
    padding:
        Whether to reflect-pad dimensions that are not evenly divisible by
        the chunk size. When ``False``, trailing chunks overlap earlier ones.

    Returns
    -------
    numpy.ndarray
        Chunk grid with shape ``[rows, columns, height, width, ...]``.

    Raises
    ------
    ValueError
        If dimensions are invalid, or a chunk is larger than the source while
        padding is disabled.
    """
    source = np.asarray(src)
    if source.ndim < 2 or source.shape[0] < 1 or source.shape[1] < 1:
        raise ValueError("src must have non-empty height and width dimensions")
    if height < 1 or width < 1:
        raise ValueError("Chunk height and width must be at least one.")

    image_height, image_width = source.shape[:2]
    if padding:
        pad_height = (height - (image_height % height)) % height
        pad_width = (width - (image_width % width)) % width
        if pad_height or pad_width:
            top = pad_height // 2
            bottom = pad_height - top
            left = pad_width // 2
            right = pad_width - left
            source = cv2.copyMakeBorder(source, top, bottom, left, right, borderType=cv2.BORDER_REFLECT)
        vertical_positions = range(0, source.shape[0], height)
        horizontal_positions = range(0, source.shape[1], width)
    else:
        if image_height < height or image_width < width:
            raise ValueError("Chunk size cannot exceed the source image size when padding is disabled.")
        vertical_positions = _trailing_overlap_positions(image_height, height)
        horizontal_positions = _trailing_overlap_positions(image_width, width)

    rows = [
        np.stack([source[y : y + height, x : x + width] for x in horizontal_positions], axis=0)
        for y in vertical_positions
    ]
    return np.stack(rows, axis=0)


def _trailing_overlap_positions(length: int, chunk_size: int) -> list[int]:
    """Return fixed-size crop origins including an edge-aligned final origin.

    Parameters
    ----------
    length:
        Source length along one image axis.
    chunk_size:
        Requested crop length along that axis.

    Returns
    -------
    list[int]
        Increasing origins. The final origin is always
        ``length - chunk_size`` and is added only when needed.
    """
    positions = list(range(0, length - chunk_size + 1, chunk_size))
    trailing_position = length - chunk_size
    if positions[-1] != trailing_position:
        positions.append(trailing_position)
    return positions


def b_spline_transform(src: npt.NDArray[np.uint8], displacement_field: npt.NDArray[np.uint8], order: int = 3) -> npt.NDArray[np.uint8]:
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
    coordinates = np.meshgrid(*[np.arange(size) for size in src.shape], indexing="ij")

    # apply displacement filed
    coordinates = np.array(coordinates) + displacement_field

    # apply transform
    transformed = scipy.ndimage.map_coordinates(src, coordinates, order=order, mode="reflect", prefilter=True)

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
    fixed_kps, fixed_fds = feature.detect_kps_and_compute_fds(fixed, "akaze")
    moving_kps, moving_fds = feature.detect_kps_and_compute_fds(moving, "akaze")

    # Brute Force matching
    # crossCheck...
    # > In the same way that trainDescriptors is searched for the closest feature points to queryDescriptors,
    # > trainDescriptors is searched for the closest feature points to queryDescriptors,
    # > and matching is determined only if the results are consistent between the two.
    # > If there are multiple features with the same distance, the queryDescriptors will be used.
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)  # , crossCheck=True)

    # apply k-nearest neighbor algorithm
    # DMatch...
    # > distance: the distance between feature descriptors.
    # > queryIdx: query descriptors (when give arguments as match(desc1, desc2), this is the index of desc1)
    # > trainIdx: train descriptors (when give arguments as match(desc1, desc2), this is the index of desc2)
    matches: typing.Sequence[typing.Sequence[cv2.DMatch]] = bf.knnMatch(fixed_fds, moving_fds, k=2)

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
    fixed_matched_kps = np.float32([fixed_kps[m[0].queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    moving_matched_kps = np.float32([moving_kps[m[0].trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

    # calculate homography
    H, status = cv2.findHomography(fixed_matched_kps, moving_matched_kps, cv2.RANSAC, 5.0)

    # warp transform
    warped = cv2.warpPerspective(moving, H, (moving.shape[1], moving.shape[0]))

    return warped


class PyramidEccRegistration:
    """Estimate affine registration with coarse-to-fine ECC optimization.

    Parameters
    ----------
    max_level:
        Maximum Gaussian-pyramid level. Level zero is the original image.
    gamma:
        Gamma value applied before gradient-based phase correlation.
    min_ecc_score:
        ECC scores below this value are reported as low correlation.
    max_drift_threshold:
        Pairwise translations above this number of pixels are reported as
        large drift.
    """

    @dataclass
    class AlignmentResult:
        """Quality information and transform estimated for one image pair.

        Parameters
        ----------
        is_error:
            Whether registration failed.
        error_detail:
            Diagnostic message for a failed registration.
        large_drift:
            Whether pairwise translation exceeded the configured threshold.
        low_correlation:
            Whether the final ECC score was below the configured threshold.
        matrix:
            Affine sampling matrix from fixed-image coordinates to
            moving-image coordinates. Use ``cv2.WARP_INVERSE_MAP`` when
            warping the moving image into the fixed coordinate system.
        ecc_score:
            Final enhanced-correlation-coefficient score.
        translation_x, translation_y:
            Pairwise translation components in pixels.
        rotation_degrees:
            Approximate in-plane rotation extracted from the affine matrix.
        scale_x, scale_y:
            Approximate horizontal and vertical affine scales.
        """

        is_error: bool
        error_detail: str
        large_drift: bool
        low_correlation: bool
        matrix: npt.NDArray
        ecc_score: float = 0.0
        translation_x: float = 0.0
        translation_y: float = 0.0
        rotation_degrees: float = 0.0
        scale_x: float = 1.0
        scale_y: float = 1.0

    def __init__(self, max_level: int = 4, gamma: float = 2.2, min_ecc_score: float = 0.8, max_drift_threshold: float = 50) -> None:
        if max_level < 0:
            raise ValueError("max_level must be zero or greater.")
        if gamma <= 0:
            raise ValueError("gamma must be positive.")
        if not 0.0 <= min_ecc_score <= 1.0:
            raise ValueError("min_ecc_score must be between zero and one.")
        if max_drift_threshold < 0:
            raise ValueError("max_drift_threshold cannot be negative.")
        self.max_level = int(max_level)
        self.gamma = float(gamma)
        self.min_ecc_score = float(min_ecc_score)
        self.max_drift_threshold = float(max_drift_threshold)

    def _build_pyramid(self, img: npt.NDArray) -> list[npt.NDArray]:
        """Build a Gaussian pyramid.

        Parameters
        ----------
        img:
            Two-dimensional source image.

        Returns
        -------
        list[numpy.ndarray]
            Images ordered from full resolution to the coarsest level.
        """
        current = img
        pyr = [current]
        for _ in range(self.max_level):
            current = cv2.pyrDown(current)
            pyr.append(current)
        return pyr

    def _get_gradient(self, gray: npt.NDArray) -> npt.NDArray[np.float32]:
        """Return gradient magnitude used for phase-correlation seeding.

        Parameters
        ----------
        gray:
            Two-dimensional grayscale image.

        Returns
        -------
        numpy.ndarray
            Single-precision gradient magnitude.
        """
        if self.gamma != 1.0:
            gray = colour.apply_gamma(gray, self.gamma)

        gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
        return cv2.magnitude(gx, gy)

    @staticmethod
    def _as_gray(image: npt.ArrayLike) -> npt.NDArray[np.uint8]:
        """Normalize a grayscale or BGR image for registration.

        Parameters
        ----------
        image:
            Two-dimensional grayscale or three-channel BGR image.

        Returns
        -------
        numpy.ndarray
            Contiguous 8-bit grayscale image.
        """
        source = np.asarray(image)
        if source.ndim == 2:
            gray = source
        elif source.ndim == 3 and source.shape[2] in {3, 4}:
            conversion = cv2.COLOR_BGRA2GRAY if source.shape[2] == 4 else cv2.COLOR_BGR2GRAY
            gray = cv2.cvtColor(source, conversion)
        else:
            raise ValueError("Registration images must be two-dimensional grayscale or BGR/BGRA arrays.")
        if gray.dtype != np.uint8:
            gray = cv2.normalize(gray, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
        return np.ascontiguousarray(gray)

    @staticmethod
    def _affine_details(matrix: npt.ArrayLike) -> tuple[float, float, float]:
        """Extract approximate rotation and scale values from an affine matrix.

        Parameters
        ----------
        matrix:
            Two-by-three affine matrix.

        Returns
        -------
        tuple[float, float, float]
            Rotation in degrees followed by horizontal and vertical scales.
        """
        affine_matrix = np.asarray(matrix, dtype=np.float64)
        scale_x = hypot(float(affine_matrix[0, 0]), float(affine_matrix[1, 0]))
        scale_y = hypot(float(affine_matrix[0, 1]), float(affine_matrix[1, 1]))
        rotation = degrees(atan2(float(affine_matrix[1, 0]), float(affine_matrix[0, 0])))
        return rotation, scale_x, scale_y

    def align_pair(self, fixed: npt.ArrayLike, moving: npt.ArrayLike) -> AlignmentResult:
        """Estimate the sampling transform between two adjacent images.

        Parameters
        ----------
        fixed:
            Reference image in the preceding time step.
        moving:
            Image to register to ``fixed``.

        Returns
        -------
        AlignmentResult
            Estimated affine matrix and quality measurements.

        Raises
        ------
        ValueError
            If input shapes differ or images have unsupported dimensions.
        """
        fixed_gray = self._as_gray(fixed)
        moving_gray = self._as_gray(moving)
        if fixed_gray.shape != moving_gray.shape:
            raise ValueError("Fixed and moving registration images must have the same shape.")

        fixed_pyr = self._build_pyramid(fixed_gray)
        moving_pyr = self._build_pyramid(moving_gray)
        coarse_fixed = self._get_gradient(fixed_pyr[-1])
        coarse_moving = self._get_gradient(moving_pyr[-1])
        shift, _response = cv2.phaseCorrelate(coarse_fixed, coarse_moving)
        warp_mat = np.eye(2, 3, dtype=np.float32)
        warp_mat[:, 2] = np.asarray(shift, dtype=np.float32)
        ecc_score = 0.0
        error_detail = ""

        for level in range(self.max_level, -1, -1):
            initial_warp = warp_mat.copy()
            try:
                cur_ref = fixed_pyr[level]
                cur_target = moving_pyr[level]
                criteria = (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 100, 1e-4)
                cc, warp_mat = cv2.findTransformECC(cur_ref, cur_target, warp_mat, cv2.MOTION_AFFINE, criteria)
            except cv2.error as affine_exc:
                # OpenCV may mutate the supplied matrix before reporting a
                # convergence failure. Restore the last valid estimate and
                # retry the level with a more stable translation-only model.
                warp_mat = initial_warp.copy()
                try:
                    cc, warp_mat = cv2.findTransformECC(
                        cur_ref,
                        cur_target,
                        warp_mat,
                        cv2.MOTION_TRANSLATION,
                        criteria,
                    )
                except cv2.error as translation_exc:
                    warp_mat = initial_warp.copy()
                    if level == 0:
                        error_detail = (
                            f"Image registration error (level {level}); "
                            f"affine: {affine_exc}; translation fallback: {translation_exc}"
                        )
                        break
            if level == 0:
                ecc_score = float(cc)
            if level > 0:
                warp_mat[:, 2] *= 2.0

        translation_x = float(warp_mat[0, 2])
        translation_y = float(warp_mat[1, 2])
        rotation, scale_x, scale_y = self._affine_details(warp_mat)
        return self.AlignmentResult(
            is_error=bool(error_detail),
            error_detail=error_detail,
            large_drift=hypot(translation_x, translation_y) > self.max_drift_threshold,
            low_correlation=not error_detail and ecc_score < self.min_ecc_score,
            matrix=np.asarray(warp_mat, dtype=np.float32),
            ecc_score=ecc_score,
            translation_x=translation_x,
            translation_y=translation_y,
            rotation_degrees=rotation,
            scale_x=scale_x,
            scale_y=scale_y,
        )

    def execute(
        self,
        frames_list: list[os.PathLike],
        out_dir: os.PathLike | None = None,
    ) -> list[AlignmentResult]:
        """Register a time series through adjacent original images.

        Pairwise matrices are composed into the first-image coordinate system.
        Each original image is warped only once, avoiding repeated
        interpolation. The returned ``matrix`` values are cumulative sampling
        transforms suitable for ``cv2.WARP_INVERSE_MAP``.

        Parameters
        ----------
        frames_list:
            Time-ordered image paths.
        out_dir:
            Optional directory receiving aligned PNG images.

        Returns
        -------
        list[AlignmentResult]
            Per-frame quality records. The first frame contains an identity
            transform and an ECC score of one.

        Raises
        ------
        ValueError
            If no images are supplied or image dimensions differ.
        OSError
            If an image cannot be read.
        """
        if not frames_list:
            raise ValueError("At least one frame is required for registration.")
        output_dir = os.fspath(out_dir) if out_dir is not None else None
        if output_dir is not None:
            os.makedirs(output_dir, exist_ok=True)

        first = cv2ext.imread(os.fspath(frames_list[0]), cv2.IMREAD_COLOR)
        if first is None:
            raise OSError(f"Could not read registration image: {frames_list[0]}")
        height, width = first.shape[:2]
        identity = np.eye(2, 3, dtype=np.float32)
        results = [self.AlignmentResult(False, "", False, False, identity.copy(), 1.0)]
        previous = first
        cumulative = identity.copy()

        if output_dir is not None:
            cv2ext.imwrite(os.path.join(output_dir, f"{os.path.basename(os.fspath(frames_list[0]))}.png"), first)

        for frame_path in frames_list[1:]:
            target = cv2ext.imread(os.fspath(frame_path), cv2.IMREAD_COLOR)
            if target is None:
                raise OSError(f"Could not read registration image: {frame_path}")
            if target.shape[:2] != (height, width):
                raise ValueError("All registration images must have the same dimensions.")
            pair_result = self.align_pair(previous, target)
            if pair_result.is_error:
                results.append(pair_result)
                continue
            cumulative = compose_affine(pair_result.matrix, cumulative)
            result = self.AlignmentResult(
                pair_result.is_error,
                pair_result.error_detail,
                pair_result.large_drift,
                pair_result.low_correlation,
                cumulative.copy(),
                pair_result.ecc_score,
                pair_result.translation_x,
                pair_result.translation_y,
                pair_result.rotation_degrees,
                pair_result.scale_x,
                pair_result.scale_y,
            )
            results.append(result)
            previous = target
            if output_dir is not None:
                aligned = cv2.warpAffine(
                    target,
                    cumulative,
                    (width, height),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderMode=cv2.BORDER_CONSTANT,
                )
                cv2ext.imwrite(os.path.join(output_dir, f"{os.path.basename(os.fspath(frame_path))}.png"), aligned)
        return results


def compose_affine(after: npt.ArrayLike, before: npt.ArrayLike) -> npt.NDArray[np.float32]:
    """Compose two affine sampling transforms.

    Parameters
    ----------
    after:
        Transform applied after ``before``.
    before:
        Transform applied first.

    Returns
    -------
    numpy.ndarray
        Two-by-three matrix equivalent to ``after @ before`` in homogeneous
        coordinates.
    """
    after_h = np.vstack((np.asarray(after, dtype=np.float64), (0.0, 0.0, 1.0)))
    before_h = np.vstack((np.asarray(before, dtype=np.float64), (0.0, 0.0, 1.0)))
    return np.asarray((after_h @ before_h)[:2], dtype=np.float32)
