"""
Machine learning data classes

This module contains classes and methods for handling machine learning data.
It includes base classes for data compression, supervised learning data handling,
and data transformation for image-based tasks.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, override

import cv2
import numpy as np
import numpy.typing as npt
import torch
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode
from torchvision.transforms import v2 as v2

from rootstats.img import cv2ext
from rootstats.img.colour import ColorSpace
from rootstats.img.meta import ImageMeta
from rootstats.img.preprocessing import ImagePreprocessingPipeline
from rootstats.utils import fileio
from rootstats.utils.cache import DiskCacheManager

# Global cache manager instance
_cache_manager = DiskCacheManager(cleanup_on_exit=True)

# PyTorch's default cross-entropy ignore value. Keeping it in the data module
# gives label loading, loss construction, and metrics one shared contract.
SEGMENTATION_IGNORE_INDEX = -100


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
        ...

    @abstractmethod
    def decompress(self) -> None:
        """
        Decompress the data.

        This method should be overridden by subclasses to implement
        specific decompression logic.
        """
        ...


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

@dataclass
class ImageClassificationClass(MLClass):
    color: str


class MLData(ICompressible):
    """
    Base class for machine learning data with disk caching support.

    Parameters
    ----------
    data : Any
        The data to be processed.
    use_disk_cache : bool, optional
        Whether to use disk caching for memory efficiency, by default True.
    cache_manager : DiskCacheManager | None, optional
        Cache manager instance. If None, uses global cache manager.
    """

    def __init__(self, data: Any, use_disk_cache: bool = True, cache_manager: DiskCacheManager | None = None) -> None:
        self._cache_manager = cache_manager or _cache_manager
        self._use_disk_cache = use_disk_cache
        self._data_hash: str | None = None
        self._data_in_memory: Any | None = None
        self._is_loaded = False

        if use_disk_cache:
            # Cache the data and store only the hash
            self._data_hash = self._cache_manager.cache_data(data)
        else:
            # Store data directly in memory
            self._data_in_memory = data
            self._is_loaded = True

    @property
    def data(self) -> Any:
        """
        Get the data, loading from cache if necessary.

        Returns
        -------
        Any
            The data stored in the object.
        """
        if not self._is_loaded:
            if self._use_disk_cache and self._data_hash is not None:
                self._data_in_memory = self._cache_manager.load_cached_data(self._data_hash)
            self._is_loaded = True

        return self._data_in_memory

    def unload_from_memory(self) -> None:
        """Unload data from memory to free up space."""
        if self._use_disk_cache and self._is_loaded:
            self._data_in_memory = None
            self._is_loaded = False


class IntMLData(MLData):
    """
    Integer-based machine learning data.

    This class handles machine learning data that is represented as integers.
    """

    def __init__(self, data: int, use_disk_cache: bool = True, cache_manager: DiskCacheManager | None = None) -> None:
        super().__init__(data, use_disk_cache, cache_manager)

    @override
    def compress(self) -> None:
        """
        Compress the integer data.

        For integers, this method unloads from memory to save space.
        """
        self.unload_from_memory()

    @override
    def decompress(self) -> None:
        """
        Decompress the integer data.

        For integers, this method loads data back into memory.
        """
        # Data will be loaded automatically when accessed via the data property
        ...


class MatMLData(MLData):
    """
    Matrix-based machine learning data.

    This class handles machine learning data that is represented as matrices.

    Parameters
    ----------
    data : npt.NDArray[np.number]
        The matrix data to be processed.
    use_disk_cache : bool, optional
        Whether to use disk caching for memory efficiency, by default True.
    cache_manager : DiskCacheManager | None, optional
        Cache manager instance. If None, uses global cache manager.
    """

    def __init__(
        self,
        data: npt.NDarray[np.number],
        use_disk_cache: bool = True,
        cache_manager: DiskCacheManager | None = None,
    ) -> None:
        super().__init__(data, use_disk_cache, cache_manager)
        self._compressed = False

    @override
    def compress(self) -> None:
        """
        Compress the matrix data.

        This method compresses the data using fileio.compress_mem_npz and
        unloads it from memory to save space.
        """
        if not self._compressed and self._is_loaded:
            # Load data if not already loaded
            current_data = self.data
            # Compress the data
            compressed_data = fileio.compress_mem_npz(current_data)
            # Update cache with compressed data
            if self._use_disk_cache and self._data_hash is not None:
                self._data_hash = self._cache_manager.cache_data(compressed_data)
            else:
                self._data_in_memory = compressed_data
            self._compressed = True

        # Unload from memory
        self.unload_from_memory()

    @override
    def decompress(self) -> None:
        """
        Decompress the matrix data.

        This method decompresses the data using fileio.decompress_mem_npz.
        """
        if self._compressed:
            # Load compressed data
            compressed_data = self.data
            # Decompress
            decompressed_data = fileio.decompress_mem_npz(compressed_data)
            # Update cache with decompressed data
            if self._use_disk_cache and self._data_hash is not None:
                self._data_hash = self._cache_manager.cache_data(decompressed_data)
            else:
                self._data_in_memory = decompressed_data
            self._compressed = False

        # Unload from memory
        self.unload_from_memory()


class ImageMLData(MatMLData):
    def __init__(
        self,
        data: npt.NDarray[np.number],
        meta: ImageMeta | None = None,
        use_disk_cache: bool = True,
        cache_manager: DiskCacheManager | None = None,
    ) -> None:
        super().__init__(data, use_disk_cache, cache_manager)
        self.meta = meta

    @classmethod
    def from_file(
        cls,
        filename: str | Path,
        use_disk_cache: bool = True,
        cache_manager: DiskCacheManager | None = None,
        convert_fn: Callable[..., npt.NDArray[npt.uint8]] | None = None,
    ) -> ImageMLData:
        meta = ImageMeta(str(filename))
        data = cv2ext.imread(str(filename), cv2.IMREAD_COLOR)
        if meta.color_space.startswith(ColorSpace.RGB):
            # Noop
            pass
        elif meta.color_space.startswith(ColorSpace.HSV):
            data = cv2.cvtColor(data, cv2.COLOR_HSV2BGR)
        elif meta.color_space.startswith(ColorSpace.HLS):
            data = cv2.cvtColor(data, cv2.COLOR_HLS2BGR)
        elif meta.color_space.startswith(ColorSpace.YCrCb):
            data = cv2.cvtColor(data, cv2.COLOR_YCrCb2BGR)
        elif meta.color_space.startswith(ColorSpace.XYZ):
            data = cv2.cvtColor(data, cv2.COLOR_XYZ2BGR)
        else:
            raise LookupError("Unsupported color space.")

        if convert_fn is not None:
            data = convert_fn(data)

        return cls(data, meta, use_disk_cache, cache_manager)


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

    def __init__(
        self,
        data: MLData,
        label: MLData
    ) -> None:
        self._data = data
        self._label = label

    @property
    def data(self) -> (Any, Any):
        """
        Get the input and label data.

        Returns
        -------
        Any
            The input data and its label data stored in the object.
        """
        return (self._data.data, self._label.data)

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

    def unload_from_memory(self) -> None:
        """Unload data from memory to free up space."""
        self._data.unload_from_memory()
        self._label.unload_from_memory()


class MLTransform(ABC):
    """
    Abstract base class for data transformations.

    This class defines the interface for data transformations, which
    should be implemented by subclasses.
    """

    def __init__(self) -> None: ...

    @abstractmethod
    def transform(self, *args, **kwargs):
        """
        Transform the data.

        This method should be overridden by subclasses to implement
        specific transformation logic.
        """
        ...


class SemanticSegmentationTransform(MLTransform):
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
    train: bool, optional
        For training or not, by default True.
    preprocessing:
        Ordered deterministic image operations applied before tensor
        conversion, normalization, and training-only augmentation.
    """

    def __init__(
        self,
        input_size: int | Sequence[int],
        norm: Normalization,
        train: bool = True,
        preprocessing: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self._preprocessing = ImagePreprocessingPipeline(preprocessing)
        self._train = train
        mean = torch.as_tensor(np.asarray(norm.mean), dtype=torch.float32)
        std = torch.as_tensor(np.asarray(norm.std), dtype=torch.float32).clamp_min(1e-6)
        if isinstance(input_size, int):
            output_size = (input_size, input_size)
        else:
            if len(input_size) != 2:
                raise ValueError("input_size must be an integer or a (width, height) pair.")
            width, height = (int(value) for value in input_size)
            output_size = (height, width)

        self._resize = v2.Resize(output_size, interpolation=InterpolationMode.BILINEAR, antialias=True)
        self._geometric_transforms = (
            v2.Compose(
                [
                    v2.RandomRotation(
                        degrees=(-5, 5),
                        interpolation=InterpolationMode.BILINEAR,
                        expand=False,
                        fill={tv_tensors.Mask: SEGMENTATION_IGNORE_INDEX, "others": 0},
                    ),
                    v2.RandomHorizontalFlip(p=0.5),
                    v2.RandomVerticalFlip(p=0.5),
                    v2.RandomResizedCrop(
                        size=output_size,
                        scale=(0.75, 1.0),
                        ratio=(0.9, 1.1),
                        interpolation=InterpolationMode.BILINEAR,
                        antialias=True,
                    ),
                    v2.RandomApply(
                        [
                            v2.ElasticTransform(
                                alpha=20.0,
                                sigma=5.0,
                                interpolation=InterpolationMode.BILINEAR,
                                fill={tv_tensors.Mask: SEGMENTATION_IGNORE_INDEX, "others": 0},
                            )
                        ],
                        p=0.2,
                    ),
                ]
            )
            if train
            else None
        )
        self._photometric_transforms = (
            v2.Compose(
                [
                    v2.RandomEqualize(p=0.1),
                    v2.ColorJitter(brightness=0.2, contrast=0.1, saturation=0.1, hue=0.05),
                    v2.RandomApply([v2.GaussianBlur(kernel_size=3, sigma=(0.1, 1.5))], p=0.2),
                    v2.RandomAdjustSharpness(sharpness_factor=2.0, p=0.1),
                ]
            )
            if train
            else None
        )
        self._to_normalized_tensor = v2.Compose(
            [
                v2.ToDtype(torch.float32, scale=True),
                v2.Normalize(mean, std, inplace=False),
            ]
        )

    @override
    def transform(self, *args, **kwargs) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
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
        torch.Tensor or tuple[torch.Tensor, torch.Tensor]
            The transformed image, plus a label tensor for supervised input.
        """

        image = None
        label = None

        if len(args) == 1:
            if isinstance(args[0], SupervisedMLData):
                image, label = args[0].data
            elif isinstance(args[0], ImageMLData):
                image = args[0].data
            elif isinstance(args[0], np.ndarray) and args[0].ndim == 3:
                image = args[0]
            else:
                raise ValueError(
                    "At least, first argument must be an instance of one of the following classes: "
                    "3D-NDArray (height, width, ch), ImageMLData, or SupervisedMLData."
                )

        elif len(args) == 2:
            if isinstance(args[0], np.ndarray) and args[0].ndim == 3:
                image = args[0]
            else:
                raise ValueError(
                    "At least, first argument must be an instance of one of the following classes: "
                    "3D-NDArray (height, width, ch), ImageMLData, or SupervisedMLData."
                )

            label = args[1]
        else:
            raise ValueError("SemanticSegmentationTransform accepts one supervised item or an image/label pair.")

        image = self._preprocessing.apply(image)
        if image.ndim == 3 and image.shape[2] == 3:
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        image = v2.ToImage()(image)

        if label is None:
            image = self._resize(image)
            if self._geometric_transforms is not None:
                image = self._geometric_transforms(image)
            if self._photometric_transforms is not None:
                image = self._photometric_transforms(image)
            return self._to_normalized_tensor(image)

        label_array = np.asarray(label)
        if label_array.ndim == 3 and label_array.shape[-1] == 1:
            label_array = label_array[:, :, 0]
        if label_array.ndim != 2:
            raise ValueError("Semantic-segmentation labels must be two-dimensional.")
        mask = tv_tensors.Mask(torch.as_tensor(label_array, dtype=torch.long))
        image, mask = self._resize(image, mask)
        if self._geometric_transforms is not None:
            image, mask = self._geometric_transforms(image, mask)
        if self._photometric_transforms is not None:
            image = self._photometric_transforms(image)
        image = self._to_normalized_tensor(image)
        return image, mask.as_subclass(torch.Tensor)


class MLDataset(torch.utils.data.dataloader.Dataset):
    """
    Memory-efficient dataset for machine learning tasks.

    This class provides an iterable dataset for supervised learning tasks,
    applying transformations to the data and labels. It uses lazy loading
    and disk caching to minimize memory usage.

    Parameters
    ----------
    dataset : Sequence[MLData]
        The dataset containing learning data.
    transform : MLTransform
        The transformation to apply to the data and labels.
    """

    def __init__(self, dataset: Sequence[MLData], transform: MLTransform) -> None:
        self._data: Sequence[MLData] = dataset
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

    def __iter__(self) -> MLDataset:
        """
        Return the iterator object.

        Returns
        -------
        SupervisedMLDataset
            The iterator object itself.
        """
        return self

    def __next__(self) -> Any:
        """
        Get the next data item.

        Returns
        -------
        Any
            The next data item.

        Raises
        ------
        StopIteration
            If there are no more items to return.
        """
        if self._idx >= len(self):
            self._idx = 0  # Reset for next iteration
            raise StopIteration()

        value = self[self._idx]
        self._idx += 1
        return value

    def __getitem__(self, idx: int) -> Any:
        """
        Get a data item by index with lazy loading.

        Parameters
        ----------
        idx : int
            The index of the data item to retrieve.

        Returns
        -------
        Any
            The data item.

        Raises
        ------
        IndexError
            If the index is out of range.
        """
        if not 0 <= idx < len(self):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self)}")

        mldata = self._data[idx]

        # Decompress data (loads from disk cache if needed)
        mldata.decompress()

        # Apply transformation
        data = self._transform.transform(mldata)

        # Compress data (unloads from memory)
        mldata.compress()

        return data

    def unload_all_from_memory(self) -> None:
        """Unload all data from memory to free up space."""
        for mldata in self._data:
            mldata.unload_from_memory()
