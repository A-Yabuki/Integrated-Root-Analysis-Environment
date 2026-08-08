"""Shared image-input preparation for segmentation training and inference."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence

import cv2
import numpy as np
import torch
from torchvision import tv_tensors
from torchvision.transforms import InterpolationMode, v2

from rootstats.img.preprocessing import ImagePreprocessingPipeline, PreprocessingConfig


class SegmentationInputPipeline:
    """Prepare BGR segmentation images with one deterministic contract.

    The pipeline owns every deterministic operation that must be identical for
    validation and inference: configured BGR preprocessing, RGB conversion,
    resizing, conversion to ``float32`` in ``[0, 1]``, and normalization.
    Training-only augmentation is intentionally left to the caller between
    :meth:`resize` and :meth:`normalize`.

    Parameters
    ----------
    input_size:
        Model input size as ``(width, height)``. ``None`` preserves the source
        image size.
    mean, std:
        Scalar or per-channel normalization statistics.
    preprocessing:
        Ordered deterministic preprocessing configuration.

    Raises
    ------
    ValueError
        If the input size or normalization statistics are invalid.
    """

    def __init__(
        self,
        input_size: int | Sequence[int] | None,
        mean: Iterable[float] | float,
        std: Iterable[float] | float,
        preprocessing: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        self._input_size = _normalize_input_size(input_size)
        self._preprocessing = ImagePreprocessingPipeline(preprocessing)
        self._mean = torch.as_tensor(np.asarray(mean), dtype=torch.float32).reshape(-1)
        self._std = torch.as_tensor(np.asarray(std), dtype=torch.float32).reshape(-1)
        if self._mean.numel() == 0 or self._std.numel() == 0:
            raise ValueError("Normalization statistics must not be empty.")
        if torch.any(self._std <= 0):
            raise ValueError("Normalization standard deviations must be positive.")
        if self._mean.numel() != self._std.numel():
            raise ValueError("Normalization mean and standard deviation must have the same number of channels.")

        self._resize = (
            v2.Resize(
                (self._input_size[1], self._input_size[0]),
                interpolation=InterpolationMode.BILINEAR,
                antialias=True,
            )
            if self._input_size is not None
            else None
        )
        self._to_float = v2.ToDtype(torch.float32, scale=True)
        self._normalize = v2.Normalize(self._mean, self._std, inplace=False)

    @property
    def input_size(self) -> tuple[int, int] | None:
        """Return the configured model input size.

        Returns
        -------
        tuple[int, int] or None
            Width and height, or ``None`` when resizing is disabled.
        """
        return self._input_size

    @property
    def preprocessing_config(self) -> PreprocessingConfig:
        """Return a detached preprocessing configuration.

        Returns
        -------
        list[dict[str, Any]]
            Validated operations in execution order.
        """
        return self._preprocessing.config

    @property
    def preprocessing_enabled(self) -> bool:
        """Return whether at least one deterministic operation is enabled.

        Returns
        -------
        bool
            ``True`` when preprocessing changes the source image.
        """
        return self._preprocessing.enabled

    @property
    def preprocessing(self) -> ImagePreprocessingPipeline:
        """Return the validated deterministic preprocessing pipeline.

        Returns
        -------
        ImagePreprocessingPipeline
            Read-only pipeline used by :meth:`prepare`.
        """
        return self._preprocessing

    @property
    def mean(self) -> np.ndarray:
        """Return normalization means as a detached NumPy array.

        Returns
        -------
        numpy.ndarray
            One-dimensional ``float32`` mean values.
        """
        return self._mean.detach().cpu().numpy().copy()

    @property
    def std(self) -> np.ndarray:
        """Return normalization standard deviations as a detached array.

        Returns
        -------
        numpy.ndarray
            One-dimensional ``float32`` standard deviations.
        """
        return self._std.detach().cpu().numpy().copy()

    def prepare(self, image_bgr: np.ndarray) -> tv_tensors.Image:
        """Apply deterministic preprocessing and convert BGR to RGB.

        Parameters
        ----------
        image_bgr:
            Grayscale or three-channel OpenCV image.

        Returns
        -------
        torchvision.tv_tensors.Image
            Unscaled image in RGB channel order for color input.
        """
        processed = self._preprocessing.apply(image_bgr)
        if processed.ndim == 3 and processed.shape[2] == 3:
            processed = cv2.cvtColor(processed, cv2.COLOR_BGR2RGB)
        return v2.ToImage()(processed)

    def resize(
        self,
        image: tv_tensors.Image,
        mask: tv_tensors.Mask | None = None,
    ) -> tv_tensors.Image | tuple[tv_tensors.Image, tv_tensors.Mask]:
        """Resize an image and optional mask with type-aware interpolation.

        Parameters
        ----------
        image:
            Prepared image tensor.
        mask:
            Optional segmentation mask. TorchVision applies nearest-neighbor
            interpolation to this typed tensor.

        Returns
        -------
        torchvision.tv_tensors.Image or tuple
            Resized image, or the resized image and mask pair.
        """
        if self._resize is None:
            return image if mask is None else (image, mask)
        if mask is None:
            return self._resize(image)
        resized_image, resized_mask = self._resize(image, mask)
        return resized_image, resized_mask

    def normalize(self, image: torch.Tensor) -> torch.Tensor:
        """Scale and normalize a prepared image.

        Parameters
        ----------
        image:
            Image tensor with channel-first layout.

        Returns
        -------
        torch.Tensor
            Normalized ``float32`` image tensor.

        Raises
        ------
        ValueError
            If the image channel count does not match the statistics.
        """
        channel_count = int(image.shape[-3])
        if self._mean.numel() not in (1, channel_count):
            raise ValueError(
                f"Normalization has {self._mean.numel()} channels, but image has {channel_count} channels."
            )
        return self._normalize(self._to_float(image))

    def transform(self, image_bgr: np.ndarray) -> torch.Tensor:
        """Prepare one BGR image as a normalized model input.

        Parameters
        ----------
        image_bgr:
            Grayscale or three-channel OpenCV image.

        Returns
        -------
        torch.Tensor
            Normalized channel-first image tensor without a batch dimension.
        """
        image = self.prepare(image_bgr)
        resized = self.resize(image)
        assert isinstance(resized, tv_tensors.Image)
        return self.normalize(resized)


def _normalize_input_size(input_size: int | Sequence[int] | None) -> tuple[int, int] | None:
    """Normalize a model input size to positive width and height.

    Parameters
    ----------
    input_size:
        Scalar square size, width-height pair, or ``None``.

    Returns
    -------
    tuple[int, int] or None
        Normalized width and height.

    Raises
    ------
    ValueError
        If the dimensions are missing or non-positive.
    """
    if input_size is None:
        return None
    if isinstance(input_size, int):
        size = (input_size, input_size)
    else:
        if len(input_size) != 2:
            raise ValueError("input_size must be an integer or a (width, height) pair.")
        size = tuple(int(value) for value in input_size)
    if size[0] <= 0 or size[1] <= 0:
        raise ValueError("input_size dimensions must be positive.")
    return size
