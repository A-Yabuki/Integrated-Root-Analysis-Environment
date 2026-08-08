"""Annotation-tool adapter for the RootStats inference session."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from annotator.classes import ClassDefinition
from annotator.i18n import tr
from rootstats.img.preprocessing import PreprocessingConfig
from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.run.inference import InferenceSession, SegmentationInferenceResult, TaskType


@dataclass(frozen=True)
class LoadedModelInfo:
    """Model details displayed by the annotation tool.

    Parameters
    ----------
    path:
        Loaded checkpoint path.
    model_name:
        Architecture identifier read from checkpoint metadata.
    class_values:
        Mask values emitted by the model in output-channel order.
    input_size:
        Model input size as width and height.
    preprocessing_config:
        Deterministic preprocessing restored from checkpoint metadata.
    preprocessing_metadata_present:
        Whether the checkpoint explicitly recorded preprocessing metadata.
    """

    path: Path
    model_name: str
    class_values: tuple[int, ...]
    input_size: tuple[int, int] | None
    preprocessing_config: PreprocessingConfig
    preprocessing_metadata_present: bool


class SegmentationInferenceAssistant:
    """Turn checkpoint-backed model predictions into annotation masks.

    Parameters
    ----------
    session:
        Restored RootStats inference session.
    info:
        Metadata shown by the annotation application.
    """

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
        """Build an inference assistant from checkpoint metadata and weights.

        Parameters
        ----------
        path:
            RootStats ``.zip`` checkpoint path.
        project_classes:
            Classes defined by the active annotation project.
        device:
            Torch device or ``"auto"`` for automatic selection.

        Returns
        -------
        SegmentationInferenceAssistant
            Ready-to-use model assistant.

        Raises
        ------
        FileNotFoundError
            If ``path`` does not exist.
        ValueError
            If the file lacks metadata, has an incompatible task, or emits
            classes not defined by the project.
        """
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
                input_size=session.input_size,
                preprocessing_config=session.preprocessing_config,
                preprocessing_metadata_present=session.preprocessing_metadata_present,
            ),
        )
        assistant.validate_project_classes(project_classes)
        return assistant

    def validate_project_classes(self, project_classes: Iterable[ClassDefinition]) -> None:
        """Verify that every model class is defined by the project.

        Parameters
        ----------
        project_classes:
            Active project class definitions.

        Raises
        ------
        ValueError
            If the model emits an undefined class value.
        """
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
        """Predict a class-value mask for one BGR image.

        Parameters
        ----------
        image_bgr:
            Input image in OpenCV BGR channel order.

        Returns
        -------
        numpy.ndarray
            Two-dimensional mask containing project class values.
        """
        return self.predict_result(image_bgr).prediction

    def predict_result(self, image_bgr: np.ndarray) -> SegmentationInferenceResult:
        """Predict a class mask and reusable class probabilities.

        Parameters
        ----------
        image_bgr:
            Input image in OpenCV BGR channel order.

        Returns
        -------
        SegmentationInferenceResult
            Source-aligned mask and model-output-resolution probabilities.
        """
        return self._session.predict_segmentation(image_bgr)
