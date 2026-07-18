"""Annotation-tool adapter for the RootStats inference session."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch

from annotator.classes import ClassDefinition
from rootstats.ml.modules.deeplabv3plus import DeepLabV3Plus
from rootstats.ml.run.inference import InferenceSession, TaskType


@dataclass(frozen=True)
class LoadedModelInfo:
    """Model details displayed by the annotation tool."""

    path: Path
    model_name: str
    class_values: tuple[int, ...]


class SegmentationInferenceAssistant:
    """Load a trained model and turn its output into annotation masks."""

    def __init__(self, session: InferenceSession, info: LoadedModelInfo) -> None:
        self._session = session
        self.info = info

    @classmethod
    def from_file(
        cls,
        path: Path,
        project_classes: Iterable[ClassDefinition],
        device: str = "auto",
    ) -> SegmentationInferenceAssistant:
        """Load a RootStats checkpoint or a standalone default DeepLabV3+ weight file."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)

        project_classes = list(project_classes)
        if path.suffix.lower() == ".zip":
            session = InferenceSession.from_checkpoint(path, device=device)
            if session.task != TaskType.semantic_segmentation:
                raise ValueError(f"Checkpoint task is not semantic segmentation: {session.task}")
            return cls(session, LoadedModelInfo(path, "checkpoint", session.class_values or ()))

        class_values = tuple(item.value for item in project_classes)
        model = DeepLabV3Plus(num_class=len(class_values))
        state = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=False)
        session = InferenceSession(
            model,
            TaskType.semantic_segmentation,
            class_values=class_values,
            device=device,
        )
        return cls(session, LoadedModelInfo(path, "deeplabv3+", class_values))

    def validate_project_classes(self, project_classes: Iterable[ClassDefinition]) -> None:
        """Verify that every class emitted by the model is defined by the project."""
        project_values = {item.value for item in project_classes}
        missing_values = set(self.info.class_values) - project_values
        if missing_values:
            raise ValueError(
                f"Model class values {sorted(self.info.class_values)} do not match "
                f"project class values {sorted(project_values)}."
            )

    def predict_mask(self, image_bgr: np.ndarray) -> np.ndarray:
        """Run model-assisted annotation for one BGR image."""
        return self._session.predict_segmentation_mask(image_bgr)
