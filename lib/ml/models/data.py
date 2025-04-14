"""
Machine learning data classes
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence, override

import numpy as np
import numpy.typing as npt
import torch
import torchvision.transforms as tf
from torchvision.transforms import v2 as v2

from ...utils import fileio


class ICompressible(ABC):
    @abstractmethod
    def compress(self) -> None:
        """
        Compress data
        """
        pass

    @abstractmethod
    def decompress(self) -> None:
        """
        Decompress data
        """
        pass


class MLData(ICompressible):
    def __init__(self, data: Any) -> None:
        self._data = data

    @property
    def data(self) -> Any:
        return self._data


class IntMLData(MLData):
    def __init__(self, data: int) -> None:
        super().__init__(data)


    @override
    def compress(self) -> None:
        pass
    
    @override
    def decompress(self) -> None:
        pass


class MatMLData(MLData):
    def __init__(self, data: npt.NDarray[np.uint8]) -> None:
        super().__init__(data)
        self._compressed = False

    @override    
    def compress(self) -> None:
        if not self._compressed:
            self._data = fileio.compress_mem_npz(self._data)
            self._compressed = True
    
    @override
    def decompress(self) -> None:
        if self._compressed:
            self._data = fileio.decompress_mem_npz(self._data)
            self._compressed = False


class SupervisedMLData(MLData):
    def __init__(self, data: MLData, label: MLData) -> None:
        self._data = data
        self._label = label
    
    @property
    def data(self) -> Any:
        return self._data.data
    
    @property
    def label(self) -> Any:
        return self._label.data

    @override
    def compress(self) -> None:
        self._data.compress()
        self._label.compress()

    @override
    def decompress(self) -> None:
        self._data.decompress()
        self._label.decompress()


@dataclass
class Normalization:
    mean: npt.NDArray[np.floating]
    std: npt.NDArray[np.floating]


@dataclass
class MLInputData:
    dataset: Sequence[MLData]
    norm: Normalization
    batch_size: int
    data_size: int | tuple[int, int]
    classes: Sequence[MLClass]
    val_ratio: float


@dataclass
class MLClass:
    """
    Class data for machine learning.
    
    Members
    -------
    id: int
    name: str
    value: int
    weight: int
    ignore: bool
    """
    id: int
    name: str
    value: int
    weight: int
    ignore: bool


class SupervisedMLDataset(torch.utils.data.dataloader.Dataset):
    def __init__(
        self,
        dataset: Sequence[SupervisedMLData],
        transform: MLTransform
    ) -> None:
        """
        Image dataset for Supervised learning tasks

        Parameters
        ----------
        
        """
        self._data: Sequence[SupervisedMLData] = dataset
        self._idx: int = 0
        self._transform: MLTransform = transform
    
    def __len__(self) -> int:
        return len(self._data)
    
    def __iter__(self) -> SupervisedMLDataset:
        return self
    
    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._idx == len(self):
            raise StopIteration()
        
        value = self[self._idx]
        self._idx += 1
        return value
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        mldata = self._data[idx]
        mldata.decompress()
        data, label = self._transform.transform(mldata)
        mldata.compress()
        return data, label


class MLTransform(ABC):
    def __init__(self) -> None:
        pass
    
    @abstractmethod
    def transform(self, *args, **kwargs):
        pass


class SupervisedImageDataTransform:
    """
    Data transform for Supervised image learning task
    Parameters
    ----------
    input_size: int | Sequence[int]
        input image size
    norm: Normalization
        normalization parameters
    """

    def __init__(
            self,
            input_size: int | Sequence[int],
            norm: Normalization
        ) -> None:
        mean = torch.from_numpy(norm.mean)
        std = torch.from_numpy(norm.std)

        self._common_transforms = v2.Compose([
            v2.RandomRotation(
                degrees=(-5, 5),
                interpolation=tf.InterpolationMode.NEAREST,
                expand=False,
            ),
            v2.RandomHorizontalFlip(p=0.5),
            v2.RandomVerticalFlip(p=0.5),
            v2.RandomResizedCrop(
                size=input_size,
                scale=(0.75, 1.25),
                interpolation=tf.InterpolationMode.NEAREST,
                antialias=True,
            ),
        ])

        # v2.ToTensor will be deprecated,
        # so should use ToImage and ToDtype.
        self._image_transforms = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True),
            v2.Normalize(mean, std, inplace=False),
            v2.RandomEqualize(p=0.2),
            v2.ColorJitter(brightness=0.5, contrast=0.1, saturation=0.1, hue=0.1),
            v2.ElasticTransform(),
            v2.GaussianBlur(kernel_size=3, sigma=(0.1, 3)),
            v2.RandomAdjustSharpness(sharpness_factor=2.0, p=0.1),
        ])

        self._label_transforms = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.long, scale=False)  # must not scale class values.
        ])

    @override
    def transform(self, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Apply image transform
        Parameters
        ----------

        Returns
        -------
        """
        data = args[0]
        img, lbl = data.data, data.label
        img = self._image_transforms(img)

        if isinstance(lbl, np.ndarray) and lbl.ndim == 2:
            lbl = lbl[:, :, np.newaxis]
            lbl = self._label_transforms(data.label)
            img, lbl = self._common_transforms(img, lbl)
            lbl = torch.squeeze(lbl, (0, 1))
        
        else:
            lbl = torch.tensor(lbl)

        return img, lbl
