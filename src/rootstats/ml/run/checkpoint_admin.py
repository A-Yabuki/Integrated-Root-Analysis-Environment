"""
Checkpoint output directory management and ``TrainingMeta`` assembly for training runs.

Coordinates resume anchors, absolute epoch numbering across restarts, and zip
persistence via :class:`~rootstats.ml.container.checkpoint.CheckPoint`.
Used by :mod:`rootstats.ml.run.builder` and :mod:`rootstats.ml.run.training_hooks`.
"""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from torch import nn

from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.container.meta import (
    TaskKind,
    TrainingMeta,
    TrainingResult,
    TrainingResumeSummary,
    TrainingType,
)
from rootstats.ml.run.trainer import IntermediateTrainingResult, IntermediateValidationResult
from rootstats.ml.run.training_state import TrainingRuntimeState


class TrainingCheckpointAdmin:
    """Manage checkpoint paths, resume state, and training metadata updates for a session.

    The admin keeps track of the output directory, the device used for checkpoint
    loading, and the resume anchor checkpoint that should be used for continuing
    a previous run.

    Parameters
    ----------
    output_dir:
        Directory where ``checkpoint_<epoch>.zip`` files are written.
    device:
        Torch device string stored in metadata and used when loading checkpoints.
    training_type, training_genre:
        Task labels written into new ``TrainingMeta`` instances.
    """

    def __init__(
        self,
        output_dir: Path | str = ".",
        *,
        device: str = "cpu",
        training_type: TrainingType = TrainingType.classification,
        training_genre: TaskKind = TaskKind.semantic_segmentation,
    ) -> None:
        self._output_dir = Path(output_dir)
        self._device = device
        self._training_type = training_type
        self._training_genre = training_genre
        self._start_point: CheckPoint | None = None
        self._weight_source: CheckPoint | None = None

    @property
    def output_dir(self) -> Path:
        """Return the configured checkpoint directory.

        Returns
        -------
        Path
            Directory for checkpoint archives.
        """
        return self._output_dir

    def set_output_dir(self, output_dir: str | bytes | os.PathLike[str]) -> None:
        """Update the directory where checkpoint archives are written.

        Parameters
        ----------
        output_dir:
            New checkpoint output directory.
        """
        self._output_dir = Path(output_dir)

    @property
    def device(self) -> str:
        """Return the device used when loading checkpoint weights.

        Returns
        -------
        str
            Torch device specification.
        """
        return self._device

    def set_device(self, device: str) -> None:
        """Update the device used when loading checkpoint parameters.

        Parameters
        ----------
        device:
            Torch device specification.
        """
        self._device = device

    @property
    def start_point(self) -> CheckPoint | None:
        """
        Resume anchor checkpoint.

        When set, model weights are loaded from ``start_point.params`` and epoch
        numbering continues from ``start_point.meta.result.end_epoch``.

        Returns
        -------
        CheckPoint or None
            Current resume anchor.
        """
        return self._start_point

    @property
    def weight_source(self) -> CheckPoint | None:
        """Return the checkpoint supplying initial model parameters.

        Returns
        -------
        CheckPoint or None
            Exact-resume anchor or weights-only initialization source.
        """
        return self._weight_source

    @property
    def runtime_state(self) -> TrainingRuntimeState | None:
        """Return exact-continuation state loaded with the resume anchor.

        Returns
        -------
        TrainingRuntimeState or None
            Loaded runtime state.
        """
        return self._start_point.training_state if self._start_point is not None else None

    def clear_start_point(self) -> None:
        """Remove the resume anchor so the next run starts from scratch."""
        self._start_point = None
        self._weight_source = None

    def load_weights(self, source: str | bytes | os.PathLike[str] | CheckPoint) -> CheckPoint:
        """Register a checkpoint as a weights-only initialization source.

        Parameters
        ----------
        source:
            Checkpoint path or object.

        Returns
        -------
        CheckPoint
            Registered checkpoint.
        """
        checkpoint = source if isinstance(source, CheckPoint) else CheckPoint.load_from(source, self._device)
        self._weight_source = checkpoint
        self._start_point = None
        return checkpoint

    def load_for_resume(
        self,
        source: str | bytes | os.PathLike[str] | CheckPoint,
        *,
        require_runtime_state: bool = False,
    ) -> CheckPoint:
        """
        Register a checkpoint as the resume anchor.

        Parameters
        ----------
        source:
            Path to a checkpoint zip or an already-loaded :class:`CheckPoint`.
        require_runtime_state:
            Whether missing ``training_state.pt`` is an error.

        Returns
        -------
        CheckPoint
            The checkpoint that was registered.
        """
        if isinstance(source, CheckPoint):
            ckpt = source
        else:
            ckpt = CheckPoint.load_from(
                source,
                self._device,
                load_training_state=require_runtime_state,
            )
        if ckpt.meta.result is None:
            raise ValueError("A checkpoint without a training result cannot be used to resume training.")
        if require_runtime_state and ckpt.training_state is None:
            raise ValueError("The checkpoint does not contain exact-continuation runtime state.")
        self._start_point = ckpt
        self._weight_source = ckpt
        return ckpt

    def absolute_epoch_range(self, run_epoch_index: int) -> tuple[int, int]:
        """
        Map a run-relative epoch index to absolute ``(start_epoch, end_epoch)``.

        Parameters
        ----------
        run_epoch_index:
            One-based epoch counter within the current run.

        Returns
        -------
        tuple[int, int]
            ``(start_epoch, end_epoch)`` for :class:`~rootstats.ml.container.meta.TrainingResult`.
            Returns ``(0, run_epoch_index)`` when no resume anchor is set.
        """
        if self._start_point is None:
            return 0, run_epoch_index
        base = self._start_point.meta.result.end_epoch
        return base, base + run_epoch_index

    def build_training_result(
        self,
        *,
        run_epoch_index: int,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
        save_path: Path,
        checkpoint_reason: str = "",
        selection_class_value: int | None = None,
    ) -> TrainingResult:
        """
        Build a :class:`~rootstats.ml.container.meta.TrainingResult` from epoch metrics.

        Parameters
        ----------
        run_epoch_index:
            Epoch index within the current run.
        t_result, v_result:
            Latest training and validation intermediate results.
        save_path:
            Absolute or relative path of the checkpoint file being written.
        checkpoint_reason:
            Reason the checkpoint was selected for persistence.
        selection_class_value:
            Project class value for a class-specific monitor.

        Returns
        -------
        TrainingResult
        """
        start_epoch, end_epoch = self.absolute_epoch_range(run_epoch_index)
        metrics: dict[str, float] = {}
        if v_result.evaluation is not None:
            from rootstats.ml.run.training_hooks import segmentation_progress_metrics

            metrics = segmentation_progress_metrics(v_result.evaluation)
        return TrainingResult(
            save_as=str(save_path.absolute()),
            start_epoch=start_epoch,
            end_epoch=end_epoch,
            final_loss=float(t_result.loss),
            final_valloss=float(v_result.loss),
            metrics=metrics,
            selection_metric=v_result.monitor_name or "",
            selection_score=v_result.monitor_value,
            selection_class_value=selection_class_value,
            checkpoint_reason=checkpoint_reason,
        )

    def default_checkpoint_path(self, end_epoch: int) -> Path:
        """
        Default filename for a checkpoint at ``end_epoch``.

        Parameters
        ----------
        end_epoch:
            Absolute final epoch represented by the checkpoint.

        Returns
        -------
        Path
            ``<output_dir>/checkpoint_<end_epoch>.zip``
        """
        return self._output_dir.absolute() / f"checkpoint_{end_epoch}.zip"

    def save_checkpoint(
        self,
        *,
        model: nn.Module,
        run_epoch_index: int,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
        training_meta: TrainingMeta,
        save_path: Path | None = None,
        checkpoint_reason: str = "",
    ) -> Path:
        """
        Update ``training_meta`` and persist model weights to a zip checkpoint.

        Mutates ``training_meta.result`` and ``training_meta.last_update_time`` in place.

        Parameters
        ----------
        model:
            Model whose ``state_dict`` is saved.
        run_epoch_index:
            Epoch index within the current run.
        t_result, v_result:
            Latest training and validation intermediate results.
        training_meta:
            Live metadata object embedded in the checkpoint.
        save_path:
            Optional destination path. When omitted,
            :meth:`default_checkpoint_path` is used.
        checkpoint_reason:
            Reason this epoch is being persisted.

        Returns
        -------
        Path
            Path of the written checkpoint file.
        """
        _, end_epoch = self.absolute_epoch_range(run_epoch_index)
        path = save_path if save_path is not None else self.default_checkpoint_path(end_epoch)
        path.parent.mkdir(parents=True, exist_ok=True)

        training_result = self.build_training_result(
            run_epoch_index=run_epoch_index,
            t_result=t_result,
            v_result=v_result,
            save_path=path,
            checkpoint_reason=checkpoint_reason,
            selection_class_value=training_meta.parameters.checkpoint.class_value,
        )

        when = datetime.now()
        training_meta.result = training_result
        training_meta.resume = None
        training_meta.last_update_time = when
        CheckPoint(training_meta, model.state_dict()).save_to(path)
        return path

    def save_resume_checkpoint(
        self,
        *,
        model: nn.Module,
        run_epoch_index: int,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
        training_meta: TrainingMeta,
        runtime_state: TrainingRuntimeState,
        recommended_checkpoint: Path | None = None,
    ) -> Path:
        """Atomically overwrite the latest exact-continuation checkpoint.

        Parameters
        ----------
        model:
            Model at the completed epoch boundary.
        run_epoch_index:
            One-based epoch index in the active run.
        t_result, v_result:
            Latest training and validation results.
        training_meta:
            Live metadata embedded in the archive.
        runtime_state:
            Optimizer, scheduler, adviser, scaler, and RNG state.
        recommended_checkpoint:
            Best lightweight model checkpoint selected so far.

        Returns
        -------
        Path
            ``resume_latest.zip`` in the run output directory.
        """
        path = self._output_dir.absolute() / "resume_latest.zip"
        training_meta.result = self.build_training_result(
            run_epoch_index=run_epoch_index,
            t_result=t_result,
            v_result=v_result,
            save_path=path,
            checkpoint_reason="resume_latest",
            selection_class_value=training_meta.parameters.checkpoint.class_value,
        )
        training_meta.resume = TrainingResumeSummary(
            runtime_state.schema_version,
            runtime_state.completed_epoch,
            runtime_state.stop_reason,
            str(recommended_checkpoint.absolute()) if recommended_checkpoint is not None else None,
        )
        training_meta.last_update_time = datetime.now()
        CheckPoint(training_meta, model.state_dict(), runtime_state).save_to(path)
        return path
