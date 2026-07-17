from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

from annotator.classes import ClassDefinition


IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


@dataclass
class ImageEntry:
    image_path: Path
    label_path: Path

    @property
    def stem(self) -> str:
        return self.image_path.stem

    @property
    def is_labeled(self) -> bool:
        return self.label_path.exists()


class AnnotationProject:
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
        images = sorted(
            p for p in self.image_dir.iterdir()
            if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
        )
        self.label_dir.mkdir(parents=True, exist_ok=True)
        return [
            ImageEntry(image_path=img, label_path=self.label_dir / f"{img.stem}.png")
            for img in images
        ]

    @staticmethod
    def _build_color_lut(classes: list[ClassDefinition]) -> np.ndarray:
        lut = np.zeros((256, 3), dtype=np.uint8)
        for cls in classes:
            if 0 <= cls.value < 256:
                lut[cls.value] = cls.bgr
        return lut

    def class_by_value(self, value: int) -> ClassDefinition | None:
        return self._value_to_class.get(value)

    def background_value(self) -> int:
        for cls in self.classes:
            if cls.name.lower() == "background" or cls.value == 0:
                return cls.value
        return self.classes[0].value

    def label_to_mask(self, label_bgr: np.ndarray) -> np.ndarray:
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
        safe_mask = np.clip(mask, 0, len(self._color_lut) - 1)
        return self._color_lut[safe_mask]

    def load_image(self, entry: ImageEntry) -> np.ndarray:
        image = cv2.imdecode(np.fromfile(str(entry.image_path), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Failed to load image: {entry.image_path}")
        return image

    def load_mask(self, entry: ImageEntry) -> np.ndarray:
        if entry.label_path.exists():
            label = cv2.imdecode(np.fromfile(str(entry.label_path), dtype=np.uint8), cv2.IMREAD_COLOR)
            if label is None:
                raise ValueError(f"Failed to load label: {entry.label_path}")
            return self.label_to_mask(label)
        height, width = self.load_image(entry).shape[:2]
        return np.full((height, width), self.background_value(), dtype=np.uint8)

    def save_mask(self, entry: ImageEntry, mask: np.ndarray) -> None:
        label = self.mask_to_label(mask)
        entry.label_path.parent.mkdir(parents=True, exist_ok=True)
        ok, encoded = cv2.imencode(".png", label)
        if not ok:
            raise ValueError("Failed to encode label image.")
        encoded.tofile(str(entry.label_path))

    def labeled_count(self) -> int:
        return sum(1 for entry in self.entries if entry.is_labeled)

    def unlabeled_count(self) -> int:
        return len(self.entries) - self.labeled_count()
