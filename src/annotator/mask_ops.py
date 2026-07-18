from __future__ import annotations

from enum import Enum, auto

import cv2
import numpy as np


class ToolKind(Enum):
    BRUSH = auto()
    ERASER = auto()
    FLOOD_FILL = auto()
    SMART_SELECT = auto()
    GRABCUT = auto()


def paint_disk(mask: np.ndarray, center: tuple[int, int], radius: int, value: int) -> None:
    """Paint a solid class region without introducing interpolated label values."""
    cv2.circle(mask, center, radius, int(value), thickness=-1, lineType=cv2.LINE_8)


def paint_line(mask: np.ndarray, start: tuple[int, int], end: tuple[int, int], radius: int, value: int) -> None:
    """Paint a solid class stroke without introducing interpolated label values."""
    cv2.line(mask, start, end, int(value), thickness=max(1, radius * 2), lineType=cv2.LINE_8)


def flood_fill_mask(
    image_bgr: np.ndarray,
    mask: np.ndarray,
    seed: tuple[int, int],
    class_value: int,
    tolerance: int,
) -> None:
    h, w = mask.shape[:2]
    x, y = seed
    if not (0 <= x < w and 0 <= y < h):
        return

    work_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    flags = 4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8)
    work_image = image_bgr.copy()
    cv2.floodFill(
        work_image,
        work_mask,
        seed,
        (0, 0, 0),
        loDiff=(tolerance,) * 3,
        upDiff=(tolerance,) * 3,
        flags=flags,
    )
    region = work_mask[1:-1, 1:-1] > 0
    mask[region] = class_value


def smart_select_region(
    image_bgr: np.ndarray,
    seed: tuple[int, int],
    tolerance: int,
) -> np.ndarray:
    h, w = image_bgr.shape[:2]
    x, y = seed
    if not (0 <= x < w and 0 <= y < h):
        return np.zeros((h, w), dtype=bool)

    work_mask = np.zeros((h + 2, w + 2), dtype=np.uint8)
    work_image = image_bgr.copy()
    cv2.floodFill(
        work_image,
        work_mask,
        seed,
        (0, 0, 0),
        loDiff=(tolerance,) * 3,
        upDiff=(tolerance,) * 3,
        flags=4 | cv2.FLOODFILL_MASK_ONLY | (255 << 8),
    )
    return work_mask[1:-1, 1:-1] > 0


def apply_region(mask: np.ndarray, region: np.ndarray, class_value: int) -> None:
    mask[region] = class_value


def morph_mask(mask: np.ndarray, region: np.ndarray, operation: str, kernel_size: int) -> np.ndarray:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    local = np.zeros_like(mask, dtype=np.uint8)
    local[region] = 255
    op = cv2.MORPH_DILATE if operation == "dilate" else cv2.MORPH_ERODE
    morphed = cv2.morphologyEx(local, op, kernel)
    return morphed > 0


def run_grabcut(
    image_bgr: np.ndarray,
    rect: tuple[int, int, int, int],
    iterations: int = 3,
) -> np.ndarray:
    x, y, w, h = rect
    if w <= 1 or h <= 1:
        return np.zeros(image_bgr.shape[:2], dtype=bool)

    mask = np.zeros(image_bgr.shape[:2], np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)
    cv2.grabCut(image_bgr, mask, (x, y, w, h), bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)
    return np.isin(mask, (cv2.GC_FGD, cv2.GC_PR_FGD))


def copy_mask_from_previous(previous: np.ndarray | None, target_shape: tuple[int, int]) -> np.ndarray | None:
    if previous is None:
        return None
    h, w = target_shape
    if previous.shape[:2] == (h, w):
        return previous.copy()
    return cv2.resize(previous, (w, h), interpolation=cv2.INTER_NEAREST)


def overlay_mask(image_bgr: np.ndarray, mask: np.ndarray, color_lut: np.ndarray, alpha: float = 0.45) -> np.ndarray:
    colored = color_lut[np.clip(mask, 0, len(color_lut) - 1)]
    blended = cv2.addWeighted(image_bgr, 1.0 - alpha, colored, alpha, 0)
    return blended
