"""
Machine learning data classes
"""
from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence, override
from cv2 import Mat
from lib.utils import fileio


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
    @property
    def data(self) -> Any:
        return self._data


class IntMLData(MLData):
    def __init__(self, data: int) -> None:
        self._data = data

    @override
    def compress(self) -> None:
        pass
    
    @override
    def decompress(self) -> None:
        pass


class MatMLData(MLData):
    def __init__(self, data: Mat) -> None:
        self._data = data

    @override    
    def compress(self) -> None:
        self._data = fileio.compress_mem_npz(self._data)
    
    @override
    def decompress(self) -> None:
        self._data = fileio.decompress_mem_npz(self._data)


class SupervisedMLData(MLData, ICompressible):
    def __init__(self, data: MLData, label: MLData) -> None:
        self._data = data
        self._label = label
    
    @property
    def data(self) -> MLData:
        return self._data.data
    
    @property
    def label(self) -> MLData:
        return self._label.data

    @override
    def compress(self) -> None:
        self._data.compress()
        self._label.compress()

    @override
    def decompress(self) -> None:
        self._data.compress()
        self._label.compress()


@dataclass
class Normalization:
    mean: float
    std: float


@dataclass
class MLDataset:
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
