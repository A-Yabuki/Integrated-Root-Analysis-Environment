"""
Utilities for running inference and post-hoc evaluation.

This module provides a lightweight runtime utility to:
- run a trained model on a single input image
- support both image classification and semantic segmentation
- evaluate predictions against teacher labels after inference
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

from rootstats.logic.metrics import (
    MultiClassConfusionMatrix,
    accuracy,
    f1_score,
    jaccard_coef,
    precision,
    recall,
)
from ..modules.deeplabv3plus import DeepLabV3Plus
from ..modules.mobilenet import MobileNetV3Small
from ..utils.weights import load_weight


class TaskType(StrEnum):
    classification = "classification"
    semantic_segmentation = "semantic_segmentation"


@dataclass
class InferenceResult:
    task: TaskType
    prediction: np.ndarray | int
    logits: np.ndarray
    probabilities: np.ndarray | None = None


def load_trained_model(
    model: nn.Module,
    weight_path: str,
    device: str | torch.device = "cpu",
) -> nn.Module:
    """
    Load trained parameters and move model to the target device.
    """
    torch_device = torch.device(device)
    load_weight(model, weight_path, str(torch_device))
    model.to(torch_device)
    model.eval()
    return model


def _prepare_image_tensor(image: np.ndarray | torch.Tensor) -> torch.Tensor:
    if isinstance(image, torch.Tensor):
        tensor = image.detach().clone()
    elif isinstance(image, np.ndarray):
        tensor = torch.from_numpy(image)
    else:
        raise TypeError("image must be np.ndarray or torch.Tensor")

    if tensor.ndim == 2:
        tensor = tensor.unsqueeze(0)
    elif tensor.ndim == 3:
        if tensor.shape[0] not in (1, 3):
            tensor = tensor.permute(2, 0, 1)
    elif tensor.ndim == 4:
        pass
    else:
        raise ValueError("image must be 2D/3D/4D tensor-like data")

    if tensor.ndim == 3:
        tensor = tensor.unsqueeze(0)

    if tensor.dtype in (torch.uint8, torch.int8, torch.int16, torch.int32, torch.int64):
        tensor = tensor.float()
        if torch.max(tensor) > 1.0:
            tensor = tensor / 255.0
    else:
        tensor = tensor.float()

    return tensor


def run_inference(
    model: nn.Module,
    image: np.ndarray | torch.Tensor,
    task: TaskType | str,
    device: str | torch.device = "cpu",
) -> InferenceResult:
    """
    Run inference for classification or semantic segmentation.
    """
    task = TaskType(task)
    torch_device = torch.device(device)

    model = model.to(torch_device)
    model.eval()
    x = _prepare_image_tensor(image).to(torch_device)

    with torch.no_grad():
        output = model(x)

    if task == TaskType.classification:
        if output.ndim != 2:
            raise ValueError("Classification output must have shape [B, num_classes].")
        logits = output[0].detach().cpu().numpy()
        probs = torch.softmax(output[0], dim=0).detach().cpu().numpy()
        pred = int(np.argmax(logits))
        return InferenceResult(
            task=task,
            prediction=pred,
            logits=logits,
            probabilities=probs,
        )

    if output.ndim != 4:
        raise ValueError("Segmentation output must have shape [B, num_classes, H, W].")
    pred_mask = output.argmax(dim=1)[0].detach().cpu().numpy().astype(np.uint8)
    logits = output[0].detach().cpu().numpy()
    return InferenceResult(
        task=task,
        prediction=pred_mask,
        logits=logits,
        probabilities=None,
    )


def _normalize_class_ids(
    class_ids: Iterable[int] | None,
    y_true: np.ndarray,
    y_pred: np.ndarray,
) -> list[int]:
    if class_ids is not None:
        return [int(v) for v in class_ids]

    ids = np.unique(np.concatenate([y_true.reshape(-1), y_pred.reshape(-1)]))
    return [int(v) for v in ids.tolist()]


def evaluate_prediction(
    task: TaskType | str,
    teacher: np.ndarray | torch.Tensor | int,
    prediction: np.ndarray | torch.Tensor | int,
    class_ids: Iterable[int] | None = None,
) -> dict[str, Any]:
    """
    Evaluate prediction against teacher data.

    Returns micro-averaged metrics and per-class metrics.
    """
    task = TaskType(task)

    y_true = np.asarray(teacher, dtype=np.uint8)
    y_pred = np.asarray(prediction, dtype=np.uint8)

    if task == TaskType.classification:
        y_true = y_true.reshape(-1)
        y_pred = y_pred.reshape(-1)
    else:
        if y_true.shape != y_pred.shape:
            raise ValueError("For segmentation, teacher and prediction must have same shape.")
        y_true = y_true.reshape(-1)
        y_pred = y_pred.reshape(-1)

    ids = _normalize_class_ids(class_ids, y_true, y_pred)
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
    """
    Run inference then evaluate with teacher data.
    """
    inference = run_inference(model, image, task=task, device=device)
    evaluation = evaluate_prediction(
        task=task,
        teacher=teacher,
        prediction=inference.prediction,
        class_ids=class_ids,
    )
    return inference, evaluation


def run_classification_from_files(
    image_path: str | Path,
    teacher_label: int,
    weight_path: str | Path,
    num_classes: int,
    class_ids: Iterable[int] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[InferenceResult, dict[str, Any]]:
    """
    Concrete runner for image classification.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    model = MobileNetV3Small(num_classes=num_classes)
    model = load_trained_model(model, str(weight_path), device=device)

    return infer_and_evaluate(
        model=model,
        image=image,
        teacher=int(teacher_label),
        task=TaskType.classification,
        class_ids=class_ids,
        device=device,
    )


def run_segmentation_from_files(
    image_path: str | Path,
    teacher_mask_path: str | Path,
    weight_path: str | Path,
    num_classes: int,
    class_ids: Iterable[int] | None = None,
    device: str | torch.device = "cpu",
) -> tuple[InferenceResult, dict[str, Any]]:
    """
    Concrete runner for semantic segmentation.
    """
    image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
    if image is None:
        raise FileNotFoundError(f"Image not found: {image_path}")

    teacher_mask = cv2.imread(str(teacher_mask_path), cv2.IMREAD_GRAYSCALE)
    if teacher_mask is None:
        raise FileNotFoundError(f"Teacher mask not found: {teacher_mask_path}")

    model = DeepLabV3Plus(num_class=num_classes)
    model = load_trained_model(model, str(weight_path), device=device)

    return infer_and_evaluate(
        model=model,
        image=image,
        teacher=teacher_mask,
        task=TaskType.semantic_segmentation,
        class_ids=class_ids,
        device=device,
    )


def demo_calls() -> None:
    """
    Example calls for both tasks.
    Replace paths with your project files before running.
    """
    # Classification example
    cls_infer, cls_eval = run_classification_from_files(
        image_path="path/to/classification_image.png",
        teacher_label=1,
        weight_path="path/to/classification_model.pt",
        num_classes=3,
        class_ids=[0, 1, 2],
        device="cpu",
    )
    print("Classification prediction:", cls_infer.prediction)
    print("Classification micro metrics:", cls_eval["micro"])

    # Segmentation example
    seg_infer, seg_eval = run_segmentation_from_files(
        image_path="path/to/segmentation_image.png",
        teacher_mask_path="path/to/segmentation_teacher_mask.png",
        weight_path="path/to/segmentation_model.pt",
        num_classes=3,
        class_ids=[0, 1, 2],
        device="cpu",
    )
    if isinstance(seg_infer.prediction, np.ndarray):
        print("Segmentation mask shape:", seg_infer.prediction.shape)
    print("Segmentation micro metrics:", seg_eval["micro"])
