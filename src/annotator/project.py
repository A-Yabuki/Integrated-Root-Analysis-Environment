from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from annotator.classes import ClassDefinition

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


@dataclass
class ImageEntry:
    """Pair one source image with its expected label path.

    Parameters
    ----------
    image_path:
        Source image path.
    label_path:
        PNG label path associated with the image.
    """

    image_path: Path
    label_path: Path

    @property
    def stem(self) -> str:
        """Return the source filename without its extension.

        Returns
        -------
        str
            Source filename stem.
        """
        return self.image_path.stem

    @property
    def is_labeled(self) -> bool:
        """Return whether the corresponding label file exists.

        Returns
        -------
        bool
            ``True`` when ``label_path`` exists.
        """
        return self.label_path.exists()


class AnnotationProject:
    """Manage images, labels, and semantic classes for one project.

    Parameters
    ----------
    image_dir:
        Directory containing source images.
    label_dir:
        Directory containing or receiving PNG labels.
    classes:
        Semantic class definitions.
    class_config_path:
        Optional source path for externally managed class definitions.
    """

    def __init__(
        self,
        image_dir: Path,
        label_dir: Path,
        classes: list[ClassDefinition],
        *,
        class_config_path: Path | None = None,
    ) -> None:
        self.image_dir = image_dir
        self.label_dir = label_dir
        self.classes = classes
        self.class_config_path = class_config_path
        self.entries = self._scan_entries()
        self._value_to_class = {cls.value: cls for cls in classes}
        self._color_lut = self._build_color_lut(classes)

    def _scan_entries(self) -> list[ImageEntry]:
        """Scan supported images and pair each with a label path.

        Returns
        -------
        list[ImageEntry]
            Entries sorted by source path.
        """
        images = sorted(p for p in self.image_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS)
        self.label_dir.mkdir(parents=True, exist_ok=True)
        return [ImageEntry(image_path=img, label_path=self.label_dir / f"{img.stem}.png") for img in images]

    @staticmethod
    def _build_color_lut(classes: list[ClassDefinition]) -> np.ndarray:
        """Build a BGR lookup table indexed by class value.

        Parameters
        ----------
        classes:
            Semantic class definitions.

        Returns
        -------
        numpy.ndarray
            ``(256, 3)`` uint8 color table.
        """
        lut = np.zeros((256, 3), dtype=np.uint8)
        for cls in classes:
            if 0 <= cls.value < 256:
                lut[cls.value] = cls.bgr
        return lut

    def class_by_value(self, value: int) -> ClassDefinition | None:
        """Find a class by its stored mask value.

        Parameters
        ----------
        value:
            Integer mask value.

        Returns
        -------
        ClassDefinition or None
            Matching class, or ``None`` when undefined.
        """
        return self._value_to_class.get(value)

    def background_value(self) -> int:
        """Resolve the project's background class value.

        Returns
        -------
        int
            Value of the background class, or the first class as fallback.
        """
        for cls in self.classes:
            if cls.name.lower() == "background" or cls.value == 0:
                return cls.value
        return self.classes[0].value

    def label_to_mask(self, label_bgr: np.ndarray) -> np.ndarray:
        """Convert a color label image into class values.

        Parameters
        ----------
        label_bgr:
            Label image in OpenCV BGR channel order.

        Returns
        -------
        numpy.ndarray
            Two-dimensional uint8 class-value mask.
        """
        mask = np.full(label_bgr.shape[:2], self.background_value(), dtype=np.uint8)
        for cls in self.classes:
            if cls.ignore:
                continue
            lower = np.array(cls.bgr, dtype=np.uint8)
            upper = np.array(cls.bgr, dtype=np.uint8)
            hit = cv2.inRange(label_bgr, lower, upper) > 0
            mask[hit] = cls.value
        return mask

    def mask_to_label(self, mask: np.ndarray) -> np.ndarray:
        """Colorize a class-value mask for PNG persistence.

        Parameters
        ----------
        mask:
            Two-dimensional class-value mask.

        Returns
        -------
        numpy.ndarray
            BGR label image.
        """
        safe_mask = np.clip(mask, 0, len(self._color_lut) - 1)
        return self._color_lut[safe_mask]

    def load_image(self, entry: ImageEntry) -> np.ndarray:
        """Load one source image in BGR channel order.

        Parameters
        ----------
        entry:
            Project image entry.

        Returns
        -------
        numpy.ndarray
            Decoded BGR image.

        Raises
        ------
        ValueError
            If OpenCV cannot decode the image.
        """
        image = cv2.imdecode(np.fromfile(str(entry.image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to load image: {entry.image_path}")
        return image

    def load_mask(self, entry: ImageEntry) -> np.ndarray:
        """Load an entry's mask or create a background mask.

        Parameters
        ----------
        entry:
            Project image entry.

        Returns
        -------
        numpy.ndarray
            Two-dimensional class-value mask.
        """
        if entry.label_path.exists():
            label = cv2.imdecode(np.fromfile(str(entry.label_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if label is None:
                raise ValueError(f"Failed to load label: {entry.label_path}")
            return self.label_to_mask(label)
        height, width = self.load_image(entry).shape[:2]
        return np.full((height, width), self.background_value(), dtype=np.uint8)

    def save_mask(self, entry: ImageEntry, mask: np.ndarray) -> None:
        """Encode and save a class-value mask as a color PNG label.

        Parameters
        ----------
        entry:
            Project image entry receiving the label.
        mask:
            Two-dimensional class-value mask.

        Raises
        ------
        ValueError
            If PNG encoding fails.
        """
        label = self.mask_to_label(mask)
        entry.label_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", label)
        if not ok:
            raise ValueError("Failed to encode label image.")
        encoded.tofile(str(entry.label_path))

    def labeled_count(self) -> int:
        """Count entries with an existing label.

        Returns
        -------
        int
            Number of labeled entries.
        """
        return sum(1 for entry in self.entries if entry.is_labeled)

    def unlabeled_count(self) -> int:
        """Count entries without a label.

        Returns
        -------
        int
            Number of unlabeled entries.
        """
        return len(self.entries) - self.labeled_count()
