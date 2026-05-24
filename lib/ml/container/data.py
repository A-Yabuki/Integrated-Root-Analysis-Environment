"""
Machine learning data classes

This module contains classes and methods for handling machine learning data.
It includes base classes for data compression, supervised learning data handling,
and data transformation for image-based tasks.
"""

from __future__ import annotations
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, Sequence, override, Callable
from pathlib import Path

import numpy as np
import numpy.typing as npt
import cv2
import torch
import torchvision.transforms as tf
from torchvision.transforms import v2 as v2


from ...img.colour import ColorSpace, binarize, color_to_bgr
from ...img.meta import ImageMeta
from ...img import cv2ext

from ...utils import fileio
from ...utils.cache import DiskCacheManager

# Global cache manager instance
_cache_manager = DiskCacheManager(cleanup_on_exit=True)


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


class IDataLoader(ABC):
    """
    Interface for data loaders.

    This abstract base class defines the interface for classes that load
    supervised machine learning data from file paths. This interface is
    designed to work with PyTorch DataLoader when num_workers > 0, as
    it requires picklable classes rather than functions or methods.

    Implementations of this interface can store necessary information
    (such as class definitions, statistics, cache managers, etc.) in
    their constructor, allowing the load method to access this information
    when loading data.

    Note:
        When using DataLoader with num_workers > 0, you must use a class
        that implements this interface rather than a function or method,
        as local functions and methods cannot be pickled. The class instance
        must be picklable, meaning all its attributes must be picklable.

    Example:
        class MyDataLoader(IDataLoader):
            def __init__(self, classes, cache_manager):
                self.classes = classes
                self.cache_manager = cache_manager
            
            def load(self, data_path: Path, label_path: Path) -> SupervisedMLData:
                # Use self.classes and self.cache_manager here
                ...
    """
    @abstractmethod
    def load(self, data_path: Path, label_path: Path) -> MLData:
        """
        Load supervised machine learning data from file paths.

        Parameters
        ----------
        data_path : Path
            Path to the data file.
        label_path : Path
            Path to the label file.

        Returns
        -------
        SupervisedMLData
            The loaded supervised machine learning data.
        """
        ...


class SupervisedDataLoader(IDataLoader):
    def __init__(self, classes: list[MLClass], use_disk_cache: bool, cache_dir: Path):
        self._colors = [(cls.value, color_to_bgr(cls.color)) for cls in classes]
        self._use_disk_cache = use_disk_cache
        self._cache_manager = DiskCacheManager(cache_dir)

    def load(self, data_path: Path, label_path: Path) -> SupervisedMLData:
        img = cv2ext.imread(str(data_path), cv2.IMREAD_COLOR_BGR)
        label = cv2ext.imread(str(label_path), cv2.IMREAD_COLOR_BGR)
        l = np.zeros(label.shape[:2])
        for value, color in self._colors:
            tmp = binarize(label, color, color)
            l[tmp!=0] = value
        mlimg = MatMLData(img, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mllabel = MatMLData(l, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mldata = SupervisedMLData(mlimg, mllabel, use_disk_cache=self._use_disk_cache, cache_manager=self._cache_manager)
        mldata.compress()
        return mldata
    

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
        cache_manager: DiskCacheManager | None = None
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
        cache_manager: DiskCacheManager | None = None
    ) -> None:
        super().__init__(data, use_disk_cache, cache_manager)
        self.meta = meta

    @classmethod
    def from_file(
        cls,
        filename: str | Path,
        use_disk_cache: bool = True,
        cache_manager: DiskCacheManager | None = None,
        convert_fn: Callable[..., npt.NDArray[npt.uint8]] | None = None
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
    use_disk_cache : bool, optional
        Whether to use disk caching for memory efficiency, by default True.
    cache_manager : DiskCacheManager | None, optional
        Cache manager instance. If None, uses global cache manager.
    """
    def __init__(self, data: MLData, label: MLData, use_disk_cache: bool = True, cache_manager: DiskCacheManager | None = None) -> None:
        self._data = data
        self._label = label
        self._cache_manager = cache_manager or _cache_manager
        self._use_disk_cache = use_disk_cache
    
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
    
    def unload_from_memory(self) -> None:
        """Unload data from memory to free up space."""
        self._data.unload_from_memory()
        self._label.unload_from_memory()


class SupervisedMLDataset(torch.utils.data.dataloader.Dataset):
    """
    Memory-efficient dataset for supervised machine learning tasks.

    This class provides an iterable dataset for supervised learning tasks,
    applying transformations to the data and labels. It uses lazy loading
    and disk caching to minimize memory usage.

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
        if self._idx >= len(self):
            self._idx = 0  # Reset for next iteration
            raise StopIteration()
        
        value = self[self._idx]
        self._idx += 1
        return value
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get a data item by index with lazy loading.

        Parameters
        ----------
        idx : int
            The index of the data item to retrieve.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The data item and its label.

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
        data, label = self._transform.transform(mldata)

        # Compress data (unloads from memory)
        mldata.compress()
        
        return data, label
    
    def unload_all_from_memory(self) -> None:
        """Unload all data from memory to free up space."""
        for mldata in self._data:
            mldata.unload_from_memory()


class LazySupervisedMLDataset(torch.utils.data.dataloader.Dataset):
    """
    Lazy-loading dataset for supervised machine learning tasks.

    This class provides a memory-efficient dataset that loads data on-demand
    from file paths instead of keeping all data in memory.

    Parameters
    ----------
    data_paths : Sequence[tuple[Path, Path]]
        Sequence of (image_path, label_path) tuples.
    transform : MLTransform
        The transformation to apply to the data and labels.
    data_loader : IDataLoader
        Instance of a class that implements IDataLoader interface to load data
        from file paths. The instance can store necessary information (such as
        class definitions, statistics, cache managers, etc.) in its constructor,
        which will be accessible in the load method.

    Note:
        When using DataLoader with num_workers > 0, you must pass an instance
        of a class that implements IDataLoader interface. The instance must be
        picklable, meaning all its attributes must be picklable. Local functions,
        lambda functions, or instance methods cannot be pickled and will cause errors.

        The data_loader instance is stored and reused for each data loading operation,
        allowing it to maintain state and access pre-configured information.
    """
    def __init__(
        self,
        data_paths: Sequence[tuple[Path, Path]] | Sequence[list[Path]],
        transform: MLTransform,
        data_loader: IDataLoader
    ) -> None:
        self._data_paths = data_paths
        self._transform = transform
        self._data_loader = data_loader
        self._idx: int = 0
    
    def __len__(self) -> int:
        """
        Get the number of data items.

        Returns
        -------
        int
            The number of items in the dataset.
        """
        return len(self._data_paths)
    
    def __iter__(self) -> LazySupervisedMLDataset:
        """
        Return the iterator object.

        Returns
        -------
        LazySupervisedMLDataset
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
        if self._idx >= len(self):
            self._idx = 0  # Reset for next iteration
            raise StopIteration()
        
        value = self[self._idx]
        self._idx += 1
        return value
    
    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor]:
        """
        Get a data item by index with lazy loading.

        Parameters
        ----------
        idx : int
            The index of the data item to retrieve.

        Returns
        -------
        tuple[torch.Tensor, torch.Tensor]
            The data item and its label.

        Raises
        ------
        IndexError
            If the index is out of range.
        FileNotFoundError
            If the data files cannot be found.
        """
        if not 0 <= idx < len(self):
            raise IndexError(f"Index {idx} out of range for dataset of size {len(self)}")
                
        # Load data on-demand using the data loader instance
        mldata = self._data_loader.load(*self._data_paths[idx])
        
        # Decompress data (loads from disk cache if needed)
        mldata.decompress()

        # Apply transformation
        data = self._transform.transform(mldata)
        
        # Compress data (unloads from memory)
        mldata.compress()
        
        return data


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
        data = args[0]
        img, lbl = data.data, data.label
        img = self._image_transforms(img)
        lbl = self._label_transforms(lbl)

        return img, lbl


class SupervisedImageDataTransform(MLTransform):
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

        mean = torch.from_numpy(np.array(norm.mean)) # norm.mean may be floating
        std = torch.from_numpy(np.array(norm.std))   # norm.std may be also floating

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

        # Handle 2D label arrays (add channel dimension for transforms)
        if isinstance(lbl, np.ndarray) and lbl.ndim == 2:
            lbl_expanded = lbl[:, :, np.newaxis]
            lbl_tensor = self._label_transforms(lbl_expanded)
            img, lbl_tensor = self._common_transforms(img, lbl_tensor)
            lbl = torch.squeeze(lbl_tensor, dim=0)  # Remove channel dimension
        else:
            # For other label types, convert to tensor
            lbl = self._label_transforms(lbl)

        return img, lbl
