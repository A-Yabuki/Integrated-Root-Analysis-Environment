"""Annotation-tool adapter for the RootStats inference session."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from annotator.classes import ClassDefinition
from annotator.i18n import tr
from rootstats.ml.container.checkpoint import CheckPoint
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
        """Build an inference session from a RootStats checkpoint's metadata."""
        path = Path(path)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.suffix.lower() != ".zip":
            raise ValueError(tr("checkpoint_required"))

        project_classes = list(project_classes)
        checkpoint = CheckPoint.load_from(path, device="cpu")
        session = InferenceSession.from_checkpoint_data(checkpoint, device=device)
        if session.task != TaskType.semantic_segmentation:
            raise ValueError(tr("checkpoint_task_mismatch", task=session.task))
        assistant = cls(
            session,
            LoadedModelInfo(
                path=path,
                model_name=checkpoint.meta.model.model,
                class_values=session.class_values or (),
            ),
        )
        assistant.validate_project_classes(project_classes)
        return assistant

    def validate_project_classes(self, project_classes: Iterable[ClassDefinition]) -> None:
        """Verify that every class emitted by the model is defined by the project."""
        project_values = {item.value for item in project_classes}
        missing_values = set(self.info.class_values) - project_values
        if missing_values:
            raise ValueError(
                tr(
                    "model_class_mismatch",
                    model_values=sorted(self.info.class_values),
                    project_values=sorted(project_values),
                )
            )

    def predict_mask(self, image_bgr: np.ndarray) -> np.ndarray:
        """Run model-assisted annotation for one BGR image."""
        return self._session.predict_segmentation_mask(image_bgr)
