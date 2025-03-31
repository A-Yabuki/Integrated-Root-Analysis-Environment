"""
Data loading module for semantic segmentation tasks.

This module provides functionality for loading and preprocessing image data
for semantic segmentation training and validation.
"""

import aiofiles
import asyncio
import cv2
import math
import numpy as np
import numpy.typing as npt
import os
import torch
import typing
import dataclasses

from .classinfo import ClassInfo
from .dataset import SemanticSegmentationDataset, ImageClassificationDataset
from .transform import SemanticSegmentationDataTransform, ImageClassificationDataTransform


@dataclasses.dataclass
class DataLoaderConfig:
    """
    Configuration class containing data loaders and their associated normalization parameters.
    
    This class encapsulates both the data loaders for training/validation and the
    normalization parameters (mean and std) calculated from the training data.
    
    Attributes
    ----------
    mean : npt.NDArray[np.float16]
        Mean values for each channel, used for input normalization
    std : npt.NDArray[np.float16]
        Standard deviation values for each channel, used for input normalization
    train_loader : torch.utils.data.DataLoader
        DataLoader for training data
    val_loader : torch.utils.data.DataLoader
        DataLoader for validation data
    """
    mean: npt.NDArray[np.float16]
    std: npt.NDArray[np.float16]
    train_loader: torch.utils.data.DataLoader
    val_loader: torch.utils.data.DataLoader


def create_dataloaders_for_semanticsegmentation(
    srcs: typing.Sequence[tuple[str, str]],
    classes: typing.Iterable[ClassInfo],
    dsize: tuple[int, int],
    bsize: int = 1,
    val_ratio: float = 0.9
) -> DataLoaderConfig:
    """
    Create data loaders for training and validation with associated normalization parameters.
    
    Parameters
    ----------
    srcs : Sequence[tuple[str, str]]
        Sequence of tuples containing (input path, label path)
    classes : Iterable[ClassInfo]
        Class information for segmentation
    dsize : tuple[int, int]
        Input image size (height, width)
    bsize : int, optional
        Mini-batch size, by default 1
    val_ratio : float, optional
        Ratio of data used for validation, by default 0.9
        
    Returns
    -------
    DataLoaderConfig
        Configuration object containing data loaders and normalization parameters
    """
    mean, std = asyncio.run(_calc_rgb_mean_std([i[0] for i in srcs]))
    transform = SemanticSegmentationDataTransform(dsize, mean, std)

    data_for_train_num = math.floor(len(srcs) * (1 - val_ratio))
    data_for_train, data_for_val = srcs[:data_for_train_num], srcs[data_for_train_num:]
    dataset_for_train = SemanticSegmentationDataset(transform)
    dataset_for_train.set_data(data_for_train, classes)
    
    dataset_for_val = SemanticSegmentationDataset(transform)
    dataset_for_val.set_data(data_for_val, classes)

    # num_workers defines the number of cpu cores used.
    # pin_memory=True suppress paging.
    train_loader = torch.utils.data.DataLoader(
        dataset_for_train, shuffle=True, batch_size=bsize,
        num_workers=os.cpu_count(), pin_memory=True, persistent_workers=True)

    val_loader = torch.utils.data.DataLoader(
        dataset_for_val, shuffle=True, batch_size=bsize,
        num_workers=os.cpu_count(), pin_memory=True, persistent_workers=True)

    return DataLoaderConfig(
        mean=mean,
        std=std,
        train_loader=train_loader,
        val_loader=val_loader
    )

def create_dataloaders_for_imageclassification(
    srcs: typing.Sequence[tuple[str, int]],
    dsize: tuple[int, int],
    bsize: int = 1,
    val_ratio: float = 0.9
) -> DataLoaderConfig:
    """
    Create data loaders for training and validation with associated normalization parameters.
    
    Parameters
    ----------
    srcs : Sequence[tuple[str, int]]
        Sequence of image file paths
    dsize : tuple[int, int]
        Input image size (height, width)
    bsize : int, optional
        Mini-batch size, by default 1
    val_ratio : float, optional
        Ratio of data used for validation, by default 0.9
        
    Returns
    -------
    DataLoaderConfig
        Configuration object containing data loaders and normalization parameters
    """
    mean, std = asyncio.run(_calc_rgb_mean_std([i[0] for i in srcs]))
    transform = ImageClassificationDataTransform(dsize, mean, std)

    data_for_train_num = math.floor(len(srcs) * (1 - val_ratio))
    data_for_train, data_for_val = srcs[:data_for_train_num], srcs[data_for_train_num:]
    dataset_for_train = ImageClassificationDataset(transform)
    dataset_for_train.set_data(data_for_train)

    dataset_for_val = ImageClassificationDataset(transform)
    dataset_for_val.set_data(data_for_val)

    train_loader = torch.utils.data.DataLoader(
        dataset_for_train, shuffle=True, batch_size=bsize,
        num_workers=os.cpu_count(), pin_memory=True, persistent_workers=True)

    val_loader = torch.utils.data.DataLoader(
        dataset_for_val, shuffle=True, batch_size=bsize,
        num_workers=os.cpu_count(), pin_memory=True, persistent_workers=True)

    return DataLoaderConfig(
        mean=mean,
        std=std,
        train_loader=train_loader,
        val_loader=val_loader
    )


async def _open_img(filename: str) -> npt.NDArray[np.float32]:
    """
    Asynchronously open and read an image file.
    
    Parameters
    ----------
    filename : str
        Path to the image file
        
    Returns
    -------
    NDArray[np.float32]
        Normalized image array with values in [0, 1]
    """
    async with aiofiles.open(filename, 'rb') as f:
        bin_data = await f.read()
        bin_array = bytearray(bin_data)
        narr = np.frombuffer(bin_array, dtype=np.uint8)
        img = cv2.imdecode(narr, cv2.IMREAD_COLOR)
        return img.astype(np.float32) / 255


async def _calc_rgb_mean_std(filenames: typing.Sequence[str]) -> tuple[npt.NDArray[np.float16], npt.NDArray[np.float16]]:
    """
    Calculate mean and standard deviation of RGB channels across all images.
    
    Parameters
    ----------
    filenames : Sequence[str]
        List of image file paths
        
    Returns
    -------
    tuple[NDArray[np.float16], NDArray[np.float16]]
        Tuple of (mean, std) arrays for RGB channels
    """
    tasks = [_open_img(filename) for filename in filenames]
    results = await asyncio.gather(*tasks)
    filenum = len(filenames)
    mean, std = cv2.meanStdDev(np.sum(results, axis=0) / filenum)
    return mean[:, :, np.newaxis], std[:, :, np.newaxis]
