"""Inference utilities that restore the same settings used for training.

The preferred entry point is :class:`InferenceSession`.  It restores a
RootStats checkpoint's model architecture, output classes, and input
normalization statistics, then uses those values for every prediction.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as nnf

from rootstats.img.preprocessing import PreprocessingConfig
from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.container.meta import TrainingMeta
from rootstats.ml.input import SegmentationInputPipeline
from rootstats.ml.run.builder import create_segmentation_model


class TaskType(StrEnum):
    """Supported prediction tasks."""

    classification = "classification"
    semantic_segmentation = "semantic_segmentation"


@dataclass(frozen=True)
class InferenceResult:
    """Prediction output and logits for one image.

    Parameters
    ----------
    task:
        Prediction task that produced the result.
    prediction:
        Predicted class value or class-value segmentation mask.
    logits:
        Raw model output for the first item in the batch.
    probabilities:
        Softmax probabilities in output-channel order. Classification results
        use shape ``[classes]`` and segmentation results use shape
        ``[classes, height, width]``.
    """

    task: TaskType
    prediction: np.ndarray | int
    logits: np.ndarray
    probabilities: np.ndarray | None = None


@dataclass(frozen=True)
class SegmentationInferenceResult:
    """Original-size mask and native-resolution class probabilities.

    Parameters
    ----------
    prediction:
        Class-value mask restored to the source image dimensions.
    probabilities:
        Float32 softmax probabilities in model output-channel order with shape
        ``[classes, height, width]``.
    class_values:
        Project class values corresponding to probability channels.
    source_shape:
        Source image dimensions as ``(height, width)``.
    """

    prediction: np.ndarray
    probabilities: np.ndarray
    class_values: tuple[int, ...]
    source_shape: tuple[int, int]

    def probability_map(self, class_value: int) -> np.ndarray:
        """Return one class probability map aligned with the source image.

        Parameters
        ----------
        class_value:
            Project class value whose output channel should be returned.

        Returns
        -------
        numpy.ndarray
            Float32 probability map with the source image dimensions.

        Raises
        ------
        ValueError
            If ``class_value`` is not emitted by the model.
        """
        try:
            channel = self.class_values.index(int(class_value))
        except ValueError as exc:
            raise ValueError(f"Unknown segmentation class value: {class_value}") from exc
        probability = np.asarray(self.probabilities[channel], dtype=np.float32)
        if probability.shape != self.source_shape:
            probability = cv2.resize(probability, self.source_shape[::-1], interpolation=cv2.INTER_LINEAR)
        return np.clip(probability, 0.0, 1.0).astype(np.float32, copy=False)

    def probability_maps(self, class_values: Iterable[int] | None = None) -> np.ndarray:
        """Return source-aligned probability maps for selected classes.

        Parameters
        ----------
        class_values:
            Project class values to return in the requested order. ``None``
            selects every model output class.

        Returns
        -------
        numpy.ndarray
            Float32 array with shape ``[classes, source_height, source_width]``.
        """
        selected = self.class_values if class_values is None else tuple(int(value) for value in class_values)
        if not selected:
            return np.empty((0, *self.source_shape), dtype=np.float32)
        return np.stack([self.probability_map(value) for value in selected]).astype(np.float32, copy=False)


class InferenceSession:
    """Reusable inference session with training-compatible preprocessing.

    Input images are interpreted as HWC BGR arrays, just as images are loaded by
    :class:`rootstats.ml.container.data.ImageMLData` during training. After
    deterministic BGR preprocessing they are converted to RGB CHW tensors,
    scaled to ``[0, 1]``, and normalized using checkpoint statistics.

    Parameters
    ----------
    model:
        Initialized model whose parameters are ready for inference.
    task:
        Prediction task implemented by ``model``.
    class_values:
        Class values corresponding to model output indices. Required for
        semantic segmentation.
    mean, std:
        Per-channel normalization statistics used during training. Scalar
        values are broadcast to every channel.
    device:
        Torch device or ``"auto"`` to select CUDA when available.
    preprocessing:
        Deterministic image preprocessing restored from checkpoint metadata.
    input_size:
        Training input size as ``(width, height)``. Images are resized to this
        size before normalization.
    preprocessing_metadata_present:
        Whether the checkpoint explicitly recorded a preprocessing field.

    Raises
    ------
    ValueError
        If segmentation is requested without output class values or if a
        normalization standard deviation is not positive.
    """

    def __init__(
        self,
        model: nn.Module,
        task: TaskType | str,
        *,
        class_values: Iterable[int] | None = None,
        mean: Iterable[float] | float | None = None,
        std: Iterable[float] | float | None = None,
        device: str | torch.device = "auto",
        preprocessing: PreprocessingConfig | None = None,
        input_size: tuple[int, int] | None = None,
        preprocessing_metadata_present: bool = True,
    ) -> None:
        self.task = TaskType(task)
        self.device = _resolve_device(device)
        self.model = model.to(self.device).eval()
        self.class_values = tuple(int(value) for value in class_values) if class_values is not None else None
        self.input_pipeline = SegmentationInputPipeline(
            input_size,
            0.0 if mean is None else mean,
            1.0 if std is None else std,
            preprocessing,
        )
        self.mean = self.input_pipeline.mean
        self.std = self.input_pipeline.std
        self.preprocessing = self.input_pipeline.preprocessing
        self.input_size = self.input_pipeline.input_size
        self.preprocessing_metadata_present = bool(preprocessing_metadata_present)

        if self.task == TaskType.semantic_segmentation and not self.class_values:
            raise ValueError("Segmentation inference requires output class values.")

    @property
    def preprocessing_config(self) -> PreprocessingConfig:
        """Return the deterministic preprocessing restored for inference.

        Returns
        -------
        list[dict[str, Any]]
            Validated operations in execution order.
        """
        return self.input_pipeline.preprocessing_config

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "auto") -> InferenceSession:
        """Restore an inference session from a RootStats checkpoint archive.

        Parameters
        ----------
        path:
            Path to the checkpoint archive.
        device:
            Torch device or ``"auto"`` to select CUDA when available.

        Returns
        -------
        InferenceSession
            Session configured from the checkpoint metadata and parameters.

        Raises
        ------
        ValueError
            If required model, class, or normalization metadata is missing.
        """
        checkpoint = CheckPoint.load_from(path, device=str(_resolve_device(device)))
        return cls.from_checkpoint_data(checkpoint, device=device)

    @classmethod
    def from_checkpoint_data(cls, checkpoint: CheckPoint, device: str | torch.device = "auto") -> InferenceSession:
        """Restore an inference session from an already-loaded checkpoint.

        Parameters
        ----------
        checkpoint:
            Loaded checkpoint containing metadata and model parameters.
        device:
            Torch device or ``"auto"`` to select CUDA when available.

        Returns
        -------
        InferenceSession
            Session configured from ``checkpoint``.

        Raises
        ------
        ValueError
            If required class, normalization, or task metadata is missing.
        RuntimeError
            If checkpoint parameters do not strictly match the reconstructed
            model.
        """
        meta = checkpoint.meta
        task = _task_from_metadata(meta)
        if meta.input is None or not meta.input.classes or meta.input.stats is None:
            raise ValueError("Checkpoint is missing classes or normalization statistics.")

        model = build_model_from_metadata(meta)
        model.load_state_dict(checkpoint.params, strict=True)
        preprocessing = getattr(meta.input, "preprocessing", None)
        return cls(
            model,
            task,
            class_values=(item.value for item in meta.input.classes),
            mean=meta.input.stats.mean,
            std=meta.input.stats.std,
            device=device,
            preprocessing=preprocessing,
            input_size=meta.input.input_data.size if meta.input.input_data is not None else None,
            preprocessing_metadata_present=preprocessing is not None,
        )

    def predict(self, image: np.ndarray | torch.Tensor) -> InferenceResult:
        """Run a prediction with the training-compatible preprocessing.

        Parameters
        ----------
        image:
            BGR image in HWC layout, or a compatible Torch image tensor.

        Returns
        -------
        InferenceResult
            Task-specific prediction and raw model output.

        Raises
        ------
        TypeError
            If ``image`` is not a NumPy array or Torch tensor.
        ValueError
            If the input shape, normalization metadata, or model output shape
            is invalid.
        """
        tensor = self.prepare_image(image).to(self.device)
        with torch.inference_mode():
            output = self.model(tensor)
        return _result_from_output(output, self.task, self.class_values)

    def predict_segmentation_mask(self, image: np.ndarray | torch.Tensor) -> np.ndarray:
        """Return a class-value mask at the input image resolution.

        Parameters
        ----------
        image:
            BGR image in HWC layout, or a compatible Torch image tensor.

        Returns
        -------
        numpy.ndarray
            Two-dimensional class-value mask aligned with the input image.

        Raises
        ------
        ValueError
            If the session is not configured for semantic segmentation.
        """
        return self.predict_segmentation(image).prediction

    def predict_segmentation(self, image: np.ndarray | torch.Tensor) -> SegmentationInferenceResult:
        """Return a source-aligned mask and reusable class probabilities.

        Parameters
        ----------
        image:
            BGR image in HWC layout, or a compatible Torch image tensor.

        Returns
        -------
        SegmentationInferenceResult
            Class mask at source resolution and softmax probabilities at model
            output resolution.

        Raises
        ------
        ValueError
            If the session is not configured for semantic segmentation.
        """
        if self.task != TaskType.semantic_segmentation:
            raise ValueError("This inference session is not configured for semantic segmentation.")
        source_shape = tuple(image.shape[:2]) if isinstance(image, np.ndarray) else tuple(image.shape[-2:])
        result = self.predict(image)
        assert isinstance(result.prediction, np.ndarray)
        assert result.probabilities is not None
        prediction = result.prediction
        if prediction.shape != source_shape:
            prediction = cv2.resize(prediction, source_shape[::-1], interpolation=cv2.INTER_NEAREST)
        return SegmentationInferenceResult(
            prediction=prediction,
            probabilities=np.asarray(result.probabilities, dtype=np.float32),
            class_values=self.class_values or (),
            source_shape=(int(source_shape[0]), int(source_shape[1])),
        )

    def prepare_image(self, image: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Convert a BGR image to the normalized training input tensor.

        Parameters
        ----------
        image:
            HWC/BCHW image data as a NumPy array or Torch tensor.

        Returns
        -------
        torch.Tensor
            Float32 BCHW tensor normalized with checkpoint statistics.

        Raises
        ------
        TypeError
            If ``image`` has an unsupported type.
        ValueError
            If its dimensions or channel count are incompatible with the
            checkpoint normalization values.
        """
        if isinstance(image, np.ndarray):
            return self.input_pipeline.transform(image).unsqueeze(0)
        if self.input_pipeline.preprocessing_enabled:
            raise TypeError("Checkpoint preprocessing requires a NumPy BGR image.")
        tensor = _prepare_image_tensor(image)
        if self.input_size is not None and tuple(tensor.shape[-2:]) != self.input_size[::-1]:
            tensor = nnf.interpolate(
                tensor,
                size=self.input_size[::-1],
                mode="bilinear",
                align_corners=False,
                antialias=True,
            )
        return self.input_pipeline.normalize(tensor)


def build_model_from_metadata(meta: TrainingMeta) -> nn.Module:
    """Create the segmentation model specified in training metadata.

    This uses the same model factory as training so checkpoint inference cannot
    silently use a different network configuration.

    Parameters
    ----------
    meta:
        Training metadata containing model architecture and input classes.

    Returns
    -------
    torch.nn.Module
        Model reconstructed with the same factory used for training.

    Raises
    ------
    ValueError
        If output classes or required architecture metadata are unavailable.
    """
    if meta.input is None or not meta.input.classes:
        raise ValueError("Checkpoint does not define output classes.")

    architecture: dict[str, Any] = dict(meta.model.architecture)
    # Checkpoint parameters replace the complete state dict, so downloading
    # constructor-only pretrained weights would be redundant.
    architecture["pretrained_backbone"] = False
    image_size = architecture.get("image_size")
    if image_size is None and meta.input.input_data is not None:
        image_size = max(meta.input.input_data.size)
    return create_segmentation_model(
        meta.model.model,
        len(meta.input.classes),
        architecture,
        int(image_size or 224),
    )


def _result_from_output(output: torch.Tensor, task: TaskType, class_values: tuple[int, ...] | None) -> InferenceResult:
    """Convert a model output tensor into a task-specific result.

    Parameters
    ----------
    output:
        Batched classification or segmentation logits.
    task:
        Task that determines the expected tensor layout.
    class_values:
        Optional mapping from output indices to project class values.

    Returns
    -------
    InferenceResult
        Converted prediction, logits, and optional probabilities.

    Raises
    ------
    ValueError
        If the tensor shape or predicted class indices are invalid.
    """
    if task == TaskType.classification:
        if output.ndim != 2:
            raise ValueError("Classification output must have shape [B, num_classes].")
        logits = output[0].detach().cpu().numpy()
        probabilities = torch.softmax(output[0], dim=0).detach().cpu().numpy()
        index = int(np.argmax(logits))
        prediction = int(class_values[index]) if class_values is not None else index
        return InferenceResult(task, prediction, logits, probabilities)

    if output.ndim != 4:
        raise ValueError("Segmentation output must have shape [B, num_classes, H, W].")
    probabilities = torch.softmax(output[0], dim=0).detach().cpu().numpy()
    indices = output.argmax(dim=1)[0].detach().cpu().numpy()
    if class_values is None:
        prediction = indices.astype(np.uint8)
    else:
        values = np.asarray(class_values, dtype=np.uint8)
        if indices.max(initial=0) >= values.size:
            raise ValueError("Model output contains an unknown class index.")
        prediction = values[indices]
    return InferenceResult(task, prediction, output[0].detach().cpu().numpy(), probabilities)


def _prepare_image_tensor(image: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert HWC/CHW image data to a float32 BCHW tensor in ``[0, 1]``.

    Parameters
    ----------
    image:
        Two-, three-, or four-dimensional NumPy array or Torch tensor.

    Returns
    -------
    torch.Tensor
        Contiguous batch tensor suitable for model input.

    Raises
    ------
    TypeError
        If ``image`` has an unsupported type.
    ValueError
        If ``image`` does not have a supported number of dimensions.
    """
    if isinstance(image, torch.Tensor):
        tensor = image.detach().clone()
    elif isinstance(image, np.ndarray):
        tensor = torch.from_numpy(np.ascontiguousarray(image))
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 3:
            tensor = tensor.permute(2, 0, 1)
        elif tensor.ndim == 4:
            tensor = tensor.permute(0, 3, 1, 2)
        else:
            raise ValueError("image must be a 2D, 3D, or 4D tensor-like object")
    else:
        raise TypeError("image must be np.ndarray or torch.Tensor")

    if isinstance(image, torch.Tensor):
        if tensor.ndim == 2:
            tensor = tensor.unsqueeze(0)
        elif tensor.ndim == 3:
            if tensor.shape[0] not in (1, 3, 4):
                tensor = tensor.permute(2, 0, 1)
        elif tensor.ndim != 4:
            raise ValueError("image must be a 2D, 3D, or 4D tensor-like object")

    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)
    tensor = tensor.float()
    if torch.max(tensor) > 1.0:
        tensor = tensor / 255.0
    return tensor


def _normalization_arrays(
    mean: Iterable[float] | float | None,
    std: Iterable[float] | float | None,
) -> tuple[np.ndarray, np.ndarray]:
    """Convert normalization values to validated one-dimensional arrays.

    Parameters
    ----------
    mean, std:
        Scalar or per-channel normalization values. Missing values default to
        zero mean and unit standard deviation.

    Returns
    -------
    tuple[numpy.ndarray, numpy.ndarray]
        Float32 mean and standard-deviation arrays.

    Raises
    ------
    ValueError
        If any standard deviation is zero or negative.
    """
    mean_array = np.asarray(0.0 if mean is None else mean, dtype=np.float32).reshape(-1)
    std_array = np.asarray(1.0 if std is None else std, dtype=np.float32).reshape(-1)
    if np.any(std_array <= 0):
        raise ValueError("Normalization standard deviations must be positive.")
    return mean_array, std_array


def _resolve_device(device: str | torch.device) -> torch.device:
    """Resolve an explicit or automatic Torch device.

    Parameters
    ----------
    device:
        Device specification or ``"auto"``.

    Returns
    -------
    torch.device
        Resolved CUDA or CPU device.
    """
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _task_from_metadata(meta: TrainingMeta) -> TaskType:
    """Read and validate the inference task stored in metadata.

    Parameters
    ----------
    meta:
        Training metadata loaded from a checkpoint.

    Returns
    -------
    TaskType
        Supported inference task.

    Raises
    ------
    ValueError
        If the checkpoint task is unsupported.
    """
    try:
        return TaskType(meta.task.value)
    except ValueError as exc:
        raise ValueError(f"Unsupported checkpoint task: {meta.task}") from exc
