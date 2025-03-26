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
        self._data: list[tuple[bytes, bytes]] = []
        self._idx: int = 0
        self._transforms: SemanticSegmentationDataTransform = transforms
    
    def __len__(self):
        return len(self._data)
    
    def __iter__(self):
        return self
    
    def __next__(self):
        if self._idx == len(self):
            raise StopIteration()
        
        value = self[self._idx]
        self._idx += 1
        return value
    
    def __getitem__(self, idx: int):
        img = decompress_mem_npz(self._data[idx][0])
        lbl = decompress_mem_npz(self._data[idx][1])
        img, lbl = self._transforms(img, lbl)
        return img, lbl

    def set_data(
        self, src_paths: typing.Iterable[tuple[str, str]], classes: typing.Iterable[ClassInfo]) -> None:
        """
        Set dataset
        
        Parameters
        ----------
        src_paths: Iterable[tuple[str, str]]
            source paths. Iterable[(image path, label path)]
        
        classes: Iterable[ClassInfo]
            class information
        """
        self.clear_data()

        for img_path, lbl_path in src_paths:
            img = cv2ext.imread(img_path, cv2.IMREAD_COLOR)
            lbl_orig = cv2ext.imread(lbl_path, cv2.IMREAD_COLOR)
            lbl = np.zeros(lbl_orig.shape[:2], dtype=np.uint8)

            # create classification label
            for class_ in classes:
                bin_lbl = colour.binarize(lbl_orig, class_.color, class_.color).astype(np.uint8)
                lbl[bin_lbl == 255] = class_.class_id

            self._data.append((compress_mem_npz(img), compress_mem_npz(lbl)))
    
    def clear_data(self) -> None:
        """
        Clear dataset
        """
        self._data.clear()
        self._idx = 0



class ImageClassificationDataset(torch.utils.data.dataloader.Dataset):
    def __init__(
        self,
        transforms: ImageClassificationDataTransform
    ) -> None:
        """
        Image dataset for Image classification tasks

        Parameters
        ----------
        transforms: ImageClassificationDataTransform
            transforms applied to image.
        """
        self._data: list[bytes] = []
        self._idx: int = 0
        self._transforms: ImageClassificationDataTransform = transforms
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
        img = decompress_mem_npz(self._data[idx][0])
        img = self._transforms(img)
        return img, self._data[idx][1]

    def set_data(
        self, src: typing.Iterable[tuple[str, int]]) -> None:
        """
        Set dataset
        
        Parameters
        ----------
        src: Iterable[tuple[str, int]]
            input data. Iterable[(image path, category id)]
        """
        self.clear_data()

        for img_path, class_id in src:
            img = cv2ext.imread(img_path, cv2.IMREAD_COLOR)
            self._data.append((compress_mem_npz(img), class_id))
    
    def clear_data(self) -> None:
        """
        Clear dataset
        """
        self._data.clear()
        self._idx = 0
