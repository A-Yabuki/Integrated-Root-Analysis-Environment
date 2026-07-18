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

from rootstats.logic.metrics import MultiClassConfusionMatrix, accuracy, f1_score, jaccard_coef, precision, recall
from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.container.meta import TrainingMeta
from rootstats.ml.modules.deeplabv3plus import DeepLabV3Plus
from rootstats.ml.modules.mobilenet import MobileNetV3Small
from rootstats.ml.modules.vit import ViTSegmentation
from rootstats.ml.utils.weights import load_weight


class TaskType(StrEnum):
    """Supported prediction tasks."""

    classification = "classification"
    semantic_segmentation = "semantic_segmentation"


@dataclass(frozen=True)
class InferenceResult:
    """Prediction output and logits for one image."""

    task: TaskType
    prediction: np.ndarray | int
    logits: np.ndarray
    probabilities: np.ndarray | None = None


class InferenceSession:
    """Reusable inference session with training-compatible preprocessing.

    Input images are interpreted as HWC BGR arrays, just as images are loaded by
    :class:`rootstats.ml.container.data.ImageMLData` during training.  They are
    converted to CHW tensors, scaled to ``[0, 1]``, and normalized using the
    checkpoint's stored statistics.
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
    ) -> None:
        self.task = TaskType(task)
        self.device = _resolve_device(device)
        self.model = model.to(self.device).eval()
        self.class_values = tuple(int(value) for value in class_values) if class_values is not None else None
        self.mean, self.std = _normalization_arrays(mean, std)

        if self.task == TaskType.semantic_segmentation and not self.class_values:
            raise ValueError("Segmentation inference requires output class values.")

    @classmethod
    def from_checkpoint(cls, path: str | Path, device: str | torch.device = "auto") -> InferenceSession:
        """Restore an inference session from a RootStats checkpoint archive."""
        checkpoint = CheckPoint.load_from(path, device=str(_resolve_device(device)))
        return cls.from_checkpoint_data(checkpoint, device=device)

    @classmethod
    def from_checkpoint_data(cls, checkpoint: CheckPoint, device: str | torch.device = "auto") -> InferenceSession:
        """Restore an inference session from an already-loaded checkpoint."""
        meta = checkpoint.meta
        task = _task_from_metadata(meta)
        if meta.input is None or not meta.input.classes or meta.input.stats is None:
            raise ValueError("Checkpoint is missing classes or normalization statistics.")

        model = build_model_from_metadata(meta)
        model.load_state_dict(checkpoint.params, strict=False)
        return cls(
            model,
            task,
            class_values=(item.value for item in meta.input.classes),
            mean=meta.input.stats.mean,
            std=meta.input.stats.std,
            device=device,
        )

    def predict(self, image: np.ndarray | torch.Tensor) -> InferenceResult:
        """Run a prediction using the session's model and preprocessing settings."""
        tensor = self.prepare_image(image).to(self.device)
        with torch.inference_mode():
            output = self.model(tensor)
        return _result_from_output(output, self.task, self.class_values)

    def predict_segmentation_mask(self, image: np.ndarray | torch.Tensor) -> np.ndarray:
        """Return a class-value segmentation mask at the input image resolution."""
        if self.task != TaskType.semantic_segmentation:
            raise ValueError("This inference session is not configured for semantic segmentation.")
        original_shape = tuple(image.shape[:2]) if isinstance(image, np.ndarray) else tuple(image.shape[-2:])
        prediction = self.predict(image).prediction
        assert isinstance(prediction, np.ndarray)
        if prediction.shape != original_shape:
            prediction = cv2.resize(prediction, original_shape[::-1], interpolation=cv2.INTER_NEAREST)
        return prediction

    def prepare_image(self, image: np.ndarray | torch.Tensor) -> torch.Tensor:
        """Convert a BGR image to the normalized batch tensor used during training."""
        tensor = _prepare_image_tensor(image)
        channel_count = tensor.shape[1]
        if self.mean.size not in (1, channel_count) or self.std.size not in (1, channel_count):
            raise ValueError(
                f"Normalization has {self.mean.size} channels, but image has {channel_count} channels."
            )
        mean = torch.as_tensor(self.mean, dtype=tensor.dtype).view(1, -1, 1, 1)
        std = torch.as_tensor(self.std, dtype=tensor.dtype).view(1, -1, 1, 1)
        return (tensor - mean) / std


def build_model_from_metadata(meta: TrainingMeta) -> nn.Module:
    """Create the segmentation model specified in training metadata.

    This mirrors ``rootstats.ml.run.builder._create_model`` so checkpoint
    inference cannot silently use a different network configuration.
    """
    if meta.input is None or not meta.input.classes:
        raise ValueError("Checkpoint does not define output classes.")

    num_classes = len(meta.input.classes)
    architecture: dict[str, Any] = meta.model.architecture
    match meta.model.model:
        case "deeplabv3+":
            return DeepLabV3Plus(
                num_class=num_classes,
                mid_layers=architecture.get("mid_layer_num", 16),
                mid_stride=architecture.get("mid_layer_scale", 16),
            )
        case "vit":
            image_size = architecture.get("image_size")
            if image_size is None and meta.input.input_data is not None:
                image_size = max(meta.input.input_data.size)
            return ViTSegmentation(num_classes=num_classes, image_size=int(image_size or 224))
        case model_name:
            raise ValueError(f"Unsupported checkpoint model: {model_name}")


def load_trained_model(model: nn.Module, weight_path: str | Path, device: str | torch.device = "cpu") -> nn.Module:
    """Load standalone parameters into a caller-created model."""
    torch_device = _resolve_device(device)
    load_weight(model, str(weight_path), str(torch_device))
    return model.to(torch_device).eval()


def run_inference(
    model: nn.Module,
    image: np.ndarray | torch.Tensor,
    task: TaskType | str,
    device: str | torch.device = "cpu",
    *,
    class_values: Iterable[int] | None = None,
    mean: Iterable[float] | float | None = None,
    std: Iterable[float] | float | None = None,
) -> InferenceResult:
    """Run one prediction with explicitly supplied preprocessing settings."""
    return InferenceSession(
        model,
        task,
        class_values=class_values,
        mean=mean,
        std=std,
        device=device,
    ).predict(image)


def evaluate_prediction(
    task: TaskType | str,
    teacher: np.ndarray | torch.Tensor | int,
    prediction: np.ndarray | torch.Tensor | int,
    class_ids: Iterable[int] | None = None,
) -> dict[str, Any]:
    """Evaluate a prediction against labels using the existing metric primitives."""
    task = TaskType(task)
    y_true = np.asarray(teacher, dtype=np.uint8).reshape(-1)
    y_pred = np.asarray(prediction, dtype=np.uint8).reshape(-1)
    if y_true.shape != y_pred.shape:
        raise ValueError("Teacher and prediction must have the same shape.")

    ids = [int(value) for value in class_ids] if class_ids is not None else sorted(set(y_true) | set(y_pred))
    matrix = MultiClassConfusionMatrix(ids)
    matrix.add(y_true, y_pred)
    micro = matrix.get_micro_average_confusion_matrix()
    per_class: dict[int, dict[str, float]] = {}
    for class_id in ids:
        class_matrix = matrix.get_class_confusion_matrix(class_id)
        per_class[class_id] = {
            "accuracy": float(class_matrix.accuracy),
            "precision": float(class_matrix.precision),
            "recall": float(recall(class_matrix)),
            "f1_score": float(f1_score(class_matrix)),
            "jaccard": float(jaccard_coef(class_matrix)),
        }
    return {
        "task": task.value,
        "num_samples": int(y_true.size),
        "class_ids": ids,
        "micro": {
            "accuracy": float(accuracy(micro)),
            "precision": float(precision(micro)),
            "recall": float(recall(micro)),
            "f1_score": float(f1_score(micro)),
            "jaccard": float(jaccard_coef(micro)),
        },
        "per_class": per_class,
    }


def infer_and_evaluate(
    model: nn.Module,
    image: np.ndarray | torch.Tensor,
    teacher: np.ndarray | torch.Tensor | int,
    task: TaskType | str,
    class_ids: Iterable[int] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[InferenceResult, dict[str, Any]]:
    """Run one inference and evaluate it against teacher labels."""
    inference = run_inference(model, image, task=task, device=device, class_values=class_ids)
    return inference, evaluate_prediction(task, teacher, inference.prediction, class_ids=class_ids)


def run_classification_from_files(
    image_path: str | Path,
    teacher_label: int,
    weight_path: str | Path,
    num_classes: int,
    class_ids: Iterable[int] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[InferenceResult, dict[str, Any]]:
    """Compatibility helper for standalone MobileNet image-classification weights."""
    image = _read_image(image_path)
    model = load_trained_model(MobileNetV3Small(num_classes=num_classes), weight_path, device=device)
    return infer_and_evaluate(model, image, teacher_label, TaskType.classification, class_ids, device)


def run_segmentation_from_files(
    image_path: str | Path,
    teacher_mask_path: str | Path,
    weight_path: str | Path,
    num_classes: int,
    class_ids: Iterable[int] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[InferenceResult, dict[str, Any]]:
    """Compatibility helper for standalone default DeepLabV3+ weights."""
    image = _read_image(image_path)
    teacher_mask = cv2.imread(str(teacher_mask_path), cv2.IMREAD_GRAYSCALE)
    if teacher_mask is None:
        raise FileNotFoundError(f"Teacher mask not found: {teacher_mask_path}")
    values = list(range(num_classes)) if class_ids is None else list(class_ids)
    model = load_trained_model(DeepLabV3Plus(num_class=num_classes), weight_path, device=device)
    return infer_and_evaluate(model, image, teacher_mask, TaskType.semantic_segmentation, values, device)


def _result_from_output(output: torch.Tensor, task: TaskType, class_values: tuple[int, ...] | None) -> InferenceResult:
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
    indices = output.argmax(dim=1)[0].detach().cpu().numpy()
    if class_values is None:
        prediction = indices.astype(np.uint8)
    else:
        values = np.asarray(class_values, dtype=np.uint8)
        if indices.max(initial=0) >= values.size:
            raise ValueError("Model output contains an unknown class index.")
        prediction = values[indices]
    return InferenceResult(task, prediction, output[0].detach().cpu().numpy())


def _prepare_image_tensor(image: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert HWC/CHW image data to a float32 BCHW tensor in ``[0, 1]``."""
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
    mean_array = np.asarray(0.0 if mean is None else mean, dtype=np.float32).reshape(-1)
    std_array = np.asarray(1.0 if std is None else std, dtype=np.float32).reshape(-1)
    if np.any(std_array <= 0):
        raise ValueError("Normalization standard deviations must be positive.")
    return mean_array, std_array


def _resolve_device(device: str | torch.device) -> torch.device:
    if str(device) == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _task_from_metadata(meta: TrainingMeta) -> TaskType:
    try:
        return TaskType(meta.task.value)
    except ValueError as exc:
        raise ValueError(f"Unsupported checkpoint task: {meta.task}") from exc


def _read_image(image_path: str | Path) -> np.ndarray:
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")
    return image
