import cv2
import numpy as np
import torch
import typing

from .classinfo import ClassInfo
from .transform import SemanticSegmentationDataTransform, ImageClassificationDataTransform

from ...img import colour
from ...img import cv2ext
from ...utils.fileio import compress_mem_npz, decompress_mem_npz


class SemanticSegmentationDataset(torch.utils.data.dataloader.Dataset):
    def __init__(
        self,
        src_paths: typing.Iterable[tuple[str, str]],
        classes: typing.Iterable[ClassInfo],
        transforms: SemanticSegmentationDataTransform
    ) -> None:
        """
        Image dataset for Semantic segmentation tasks

        Parameters
        ----------
        src_paths: Iterable[tuple[str, str]]
            source paths. Iterable[(image path, label path)]
        classes: Iterable[ClassInfo]
            class information
        transforms: SemanticSegmentationDataTransform
            transforms applied to both of image and label.
        """
        self._src_paths = list(src_paths)
        self._srcs = []
        self._idx = 0
        self._classes = classes
        self._transforms = transforms
        self.initialize()
    
    def __len__(self):
        return len(self._src_paths)
    
    def __iter__(self):
        return self
    
    def __next__(self):
        if self._idx == len(self):
            raise StopIteration()
        
        value = self[self._idx]
        self._idx += 1
        return value
    
    def __getitem__(self, idx: int):
        img = decompress_mem_npz(self._srcs[idx][0])
        lbl = decompress_mem_npz(self._srcs[idx][1])
        img, lbl = self._transforms(img, lbl)
        return img, lbl

    def initialize(self) -> None:
        """
        Initialize dataset
        """
        self._srcs.clear()
        self._idx = 0

        for img_path, lbl_path in self._src_paths:
            img = cv2ext.imread(img_path, cv2.IMREAD_COLOR)
            lbl_orig = cv2ext.imread(lbl_path, cv2.IMREAD_COLOR)
            lbl = np.zeros(lbl_orig.shape[:2], dtype=np.uint8)

            # create classification label
            for class_ in self._classes:
                bin_lbl = colour.binarize(lbl_orig, class_.color, class_.color).astype(np.uint8)
                lbl[bin_lbl == 255] = class_.class_id

            self._srcs.append((compress_mem_npz(img), compress_mem_npz(lbl)))


class ImageClassificationDataset(torch.utils.data.dataloader.Dataset):
    def __init__(
        self,
        src_paths: typing.Iterable[tuple[str, int]],
        transforms: ImageClassificationDataTransform
    ) -> None:
        """
        Image dataset for Image classification tasks

        Parameters
        ----------
        src_paths: Iterable[tuple[str, int]]
            source paths. Iterable[(image path, class id)]
        transforms: ImageClassificationDataTransform
            transforms applied to image.
        """
        self._src_paths = list(src_paths)
        self._srcs = []
        self._idx = 0
        self._transforms = transforms
        self.initialize()
    
    def __len__(self):
        return len(self._src_paths)
    
    def __iter__(self):
        return self
    
    def __next__(self):
        if self._idx == len(self):
            raise StopIteration()
        
        value = self[self._idx]
        self._idx += 1
        return value
    
    def __getitem__(self, idx: int):
        img = decompress_mem_npz(self._srcs[idx][0])
        img = self._transforms(img)
        return img, self._srcs[idx][1]

    def initialize(self) -> None:
        """
        Initialize dataset
        """
        self._srcs.clear()
        self._idx = 0

        for img_path, class_id in self._src_paths:
            img = cv2ext.imread(img_path, cv2.IMREAD_COLOR)
            self._srcs.append((compress_mem_npz(img), class_id))
