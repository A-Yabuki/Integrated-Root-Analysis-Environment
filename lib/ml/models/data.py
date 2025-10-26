"""
Machine learning data classes

This module contains classes and methods for handling machine learning data.
It includes base classes for data compression, supervised learning data handling,
and data transformation for image-based tasks.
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
    """
    Interface for compressible data.

    This abstract base class defines the interface for data that can be
    compressed and decompressed. Subclasses should implement the
    `compress` and `decompress` methods.
    """
    @abstractmethod
    def compress(self) -> None:
        """
        Compress the data.

        This method should be overridden by subclasses to implement
        specific compression logic.
        """
        pass

    @abstractmethod
    def decompress(self) -> None:
        """
        Decompress the data.

        This method should be overridden by subclasses to implement
        specific decompression logic.
        """
        pass


class MLData(ICompressible):
    """
    Base class for machine learning data.

    Parameters
    ----------
    data : Any
        The data to be processed.
    """
    def __init__(self, data: Any) -> None:
        self._data = data

    @property
    def data(self) -> Any:
        """
        Get the data.

        Returns
        -------
        Any
            The data stored in the object.
        """
        return self._data


class IntMLData(MLData):
    """
    Integer-based machine learning data.

    This class handles machine learning data that is represented as integers.
    """
    def __init__(self, data: int) -> None:
        super().__init__(data)

    @override
    def compress(self) -> None:
        """
        Compress the integer data.

        Currently, this method does not perform any operations.
        """
        pass
    
    @override
    def decompress(self) -> None:
        """
        Decompress the integer data.

        Currently, this method does not perform any operations.
        """
        pass


class MatMLData(MLData):
    """
    Matrix-based machine learning data.

    This class handles machine learning data that is represented as matrices.

    Parameters
    ----------
    data : npt.NDarray[np.number]
        The matrix data to be processed.
    """
    def __init__(self, data: npt.NDarray[np.number]) -> None:
        super().__init__(data)
        self._compressed = False

    @override    
    def compress(self) -> None:
        """
        Compress the matrix data.

        If the data is not already compressed, it will be compressed using
        the `fileio.compress_mem_npz` method.
        """
        if not self._compressed:
            self._data = fileio.compress_mem_npz(self._data)
            self._compressed = True
    
    @override
    def decompress(self) -> None:
        """
        Decompress the matrix data.

        If the data is compressed, it will be decompressed using
        the `fileio.decompress_mem_npz` method.
        """
        if self._compressed:
            self._data = fileio.decompress_mem_npz(self._data)
            self._compressed = False


class SupervisedMLData(MLData):
    """
    Supervised machine learning data.

    This class handles data and labels for supervised learning tasks.

    Parameters
    ----------
    data : MLData
        The input data for the learning task.
    label : MLData
        The labels corresponding to the input data.
    """
    def __init__(self, data: MLData, label: MLData) -> None:
        self._data = data
        self._label = label
    
    @property
    def data(self) -> Any:
        """
        Get the input data.

        Returns
        -------
        Any
            The input data stored in the object.
        """
        return self._data.data
    
    @property
    def label(self) -> Any:
        """
        Get the label data.

        Returns
        -------
        Any
            The label data stored in the object.
        """
        return self._label.data

    @override
    def compress(self) -> None:
        """
        Compress both data and labels.

        This method compresses both the input data and the labels.
        """
        self._data.compress()
        self._label.compress()

    @override
    def decompress(self) -> None:
        """
        Decompress both data and labels.

        This method decompresses both the input data and the labels.
        """
        self._data.decompress()
        self._label.decompress()


@dataclass
class Normalization:
    """
    Normalization parameters for data.

    Attributes
    ----------
    mean : npt.NDArray[np.floating]
        The mean values for normalization.
    std : npt.NDArray[np.floating]
        The standard deviation values for normalization.
    """
    mean: npt.NDArray[np.floating]
    std: npt.NDArray[np.floating]


@dataclass
class MLInputData:
    """
    Input data for machine learning tasks.

    Attributes
    ----------
    dataset : Sequence[MLData]
        The dataset containing machine learning data.
    norm : Normalization
        The normalization parameters.
    batch_size : int
        The size of data batches.
    data_size : int | tuple[int, int]
        The size of the data.
    classes : Sequence[MLClass]
        The classes involved in the learning task.
    val_ratio : float
        The ratio of validation data.
    """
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

    Attributes
    ----------
    id : int
        The identifier for the class.
    name : str
        The name of the class.
    value : int
        The value associated with the class.
    weight : int
        The weight of the class in learning tasks.
    ignore : bool
        Whether to ignore the class in learning tasks.
    """
    id: int
    name: str
    value: int
    weight: int
    ignore: bool


class SupervisedMLDataset(torch.utils.data.dataloader.Dataset):
    """
    Dataset for supervised machine learning tasks.

    This class provides an iterable dataset for supervised learning tasks,
    applying transformations to the data and labels.

    Parameters
    ----------
    dataset : Sequence[SupervisedMLData]
        The dataset containing supervised learning data.
    transform : MLTransform
        The transformation to apply to the data and labels.
    """
    def __init__(
        self,
        dataset: Sequence[SupervisedMLData],
        transform: MLTransform
    ) -> None:
        self._data: Sequence[SupervisedMLData] = dataset
        self._idx: int = 0
        self._transform: MLTransform = transform
    
    def __len__(self) -> int:
        """
        Get the number of data items.

        Returns
        -------
        int
            The number of items in the dataset.
        """
        return len(self._data)
    
    def __iter__(self) -> SupervisedMLDataset:
        """
        Return the iterator object.

        Returns
        -------
        SupervisedMLDataset
            The iterator object itself.
        """
        return self
    
    def __next__(self) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get the next data item.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The next data item and its label.

        Raises
        ------
        StopIteration
            If there are no more items to return.
        """
        if self._idx == len(self):
            raise StopIteration()
        
        value = self[self._idx]
        self._idx += 1
        return value
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get a data item by index.

        Parameters
        ----------
        idx : int
            The index of the data item to retrieve.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The data item and its label.
        """
        mldata = self._data[idx]
        mldata.decompress()
        data, label = self._transform.transform(mldata)
        mldata.compress()
        return data, label


class MLTransform(ABC):
    """
    Abstract base class for data transformations.

    This class defines the interface for data transformations, which
    should be implemented by subclasses.
    """
    def __init__(self) -> None:
        ...
    
    @abstractmethod
    def transform(self, *args, **kwargs):
        """
        Transform the data.

        This method should be overridden by subclasses to implement
        specific transformation logic.
        """
        ...


class NoopMLTransform(MLTransform):
    """
    No-operation data transformation.

    This class does not perform any transformations on the data.
    It is used as a placeholder when no transformation is needed.
    """
    def __init__(self) -> None:
        super().__init__()

    @override
    def transform(self, *args, **kwargs) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Return the input data and label without any transformation.

        Parameters
        ----------
        *args
            Positional arguments for the transformation.
        **kwargs
            Keyword arguments for the transformation.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The input data and label without any changes.
        """
        # v2.ToTensor will be deprecated,
        # so should use ToImage and ToDtype.
        self._image_transforms = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.float32, scale=True)
        ])

        self._label_transforms = v2.Compose([
            v2.ToImage(),
            v2.ToDtype(torch.long, scale=False)  # must not scale class values.
        ])
        data = args[0]
        img, lbl = data.data, data.label
        img = self._image_transforms(img)
        lbl = self._label_transforms(lbl)

        return img, lbl

class SupervisedImageDataTransform:
    """
    Data transform for supervised image learning tasks.

    This class applies a series of transformations to image data and
    labels for supervised learning tasks.

    Parameters
    ----------
    input_size : int | Sequence[int]
        The input image size.
    norm : Normalization
        The normalization parameters.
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
        Apply image transformations.

        This method applies a series of transformations to the image data
        and labels, including normalization and augmentation.

        Parameters
        ----------
        *args
            Positional arguments for the transformation.
        **kwargs
            Keyword arguments for the transformation.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The transformed image data and labels.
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
