"""
Persistence and resume checkpoint management for TrainingMeta / CheckPoint on a per-session basis.

This is a base implementation extracted from TrainingRunnerBuilder.
Extend file naming rules, metadata assembly, or types as needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import os
from pathlib import Path
from typing import Any

from torch import nn

from ..container.checkpoint import CheckPoint
from ..container.meta import (
    InputSetting,
    ModelSetting,
    TrainingGenre,
    TrainingMeta,
    TrainingResult,
    TrainingSetting,
    TrainingType,
    EarlyStopSetting,
    LossSetting,
    OptimizerSetting,
)
from .trainer import IntermediateTrainingResult, IntermediateValidationResult


@dataclass(frozen=True)
class ResumeSettings:
    """Minimal settings snapshot extracted from a checkpoint for resume use."""

    input_setting: InputSetting
    model_setting: ModelSetting
    optimizer_setting: OptimizerSetting
    loss_setting: LossSetting
    early_stop_setting: EarlyStopSetting


class TrainingCheckpointAdmin:
    """
    Handles output directory management, resume anchor tracking, and TrainingMeta assembly and persistence.

    Parameters
    ----------
    output_dir:
        Directory where checkpoint zip files are saved.
    device:
        Torch device string used during training (e.g. ``"cpu"``, ``"cuda"``).
        This value is passed to ``CheckPoint.load_from`` as ``map_location``.
    training_type, training_genre:
        Classification values for the stored ``TrainingMeta``.
    """

    def __init__(
        self,
        output_dir: Path | str = ".",
        *,
        device: str = "cpu",
        training_type: TrainingType = TrainingType.classification,
        training_genre: TrainingGenre = TrainingGenre.semantic_segmentation,
    ) -> None:
        self._output_dir = Path(output_dir)
        self._device = device
        self._training_type = training_type
        self._training_genre = training_genre
        self._start_point: CheckPoint | None = None

    @property
    def output_dir(self) -> Path:
        """Return the configured checkpoint output directory."""
        return self._output_dir

    def set_output_dir(self, output_dir: str | bytes | os.PathLike[str]) -> None:
        """Set or update the output directory for checkpoint files."""
        self._output_dir = Path(output_dir)

    @property
    def device(self) -> str:
        """Return the device string used when loading and saving checkpoints."""
        return self._device

    def set_device(self, device: str) -> None:
        """Set or update the device string for checkpoint loading."""
        self._device = device

    @property
    def start_point(self) -> CheckPoint | None:
        """Checkpoint used for resuming training, or ``None`` if no resume anchor is set."""
        return self._start_point

    def clear_start_point(self) -> None:
        """Clear any previously registered resume checkpoint."""
        self._start_point = None

    def load_for_resume(self, source: str | bytes | os.PathLike[str] | CheckPoint) -> CheckPoint:
        """
        Register a checkpoint for resume. If a path is provided, load the checkpoint from disk.

        Parameters
        ----------
        source:
            Path to a checkpoint file or an already-loaded ``CheckPoint`` instance.

        Returns
        -------
        CheckPoint
            The loaded or provided checkpoint instance.
        """
        if isinstance(source, CheckPoint):
            ckpt = source
        else:
            ckpt = CheckPoint.load_from(source, self._device)
        self._start_point = ckpt
        return ckpt

    def resume_settings_from(self, checkpoint: CheckPoint) -> ResumeSettings:
        """
        Extract a snapshot of training settings from checkpoint metadata for builder reuse.

        Parameters
        ----------
        checkpoint:
            Checkpoint to extract resume settings from.

        Returns
        -------
        ResumeSettings
            Settings required to resume training.
        """
        tr = checkpoint.meta.training
        return ResumeSettings(
            input_setting=checkpoint.meta.input,
            model_setting=checkpoint.meta.model,
            optimizer_setting=tr.optimizer,
            loss_setting=tr.lossfun,
            early_stop_setting=tr.early_stop,
        )

    def absolute_epoch_range(self, run_epoch_index: int) -> tuple[int, int]:
        """
        Convert a run-relative epoch index into an absolute epoch range considering resume state.

        Parameters
        ----------
        run_epoch_index:
            Epoch index within the current run.

        Returns
        -------
        tuple[int, int]
            ``(start_epoch, end_epoch)`` for ``TrainingResult``.
            If there is no resume checkpoint, returns ``(0, run_epoch_index)``.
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
    ) -> TrainingResult:
        """
        Build a ``TrainingResult`` object from the current training and validation metrics.

        Parameters
        ----------
        run_epoch_index:
            Epoch index within the current run.
        t_result:
            Intermediate training result containing loss information.
        v_result:
            Intermediate validation result containing validation loss.
        save_path:
            Destination path of the checkpoint file.

        Returns
        -------
        TrainingResult
            Constructed training result metadata.
        """
        start_epoch, end_epoch = self.absolute_epoch_range(run_epoch_index)
        return TrainingResult(
            save_as=str(save_path.absolute()),
            start_epoch=start_epoch,
            end_epoch=end_epoch,
            final_loss=float(t_result.loss),
            final_valloss=float(v_result.loss),
        )

    def build_training_meta(
        self,
        *,
        input_setting: InputSetting,
        model_setting: ModelSetting,
        optimizer_setting: OptimizerSetting,
        loss_setting: LossSetting,
        early_stop_setting: EarlyStopSetting,
        training_result: TrainingResult,
        last_update_time: datetime | None = None,
    ) -> TrainingMeta:
        """
        Build the ``TrainingMeta`` object used to save checkpoint metadata.

        Parameters
        ----------
        input_setting:
            Input-related settings for the current training session.
        model_setting:
            Model configuration settings.
        optimizer_setting:
            Optimizer settings used for training.
        loss_setting:
            Loss function settings.
        early_stop_setting:
            Early stopping configuration.
        training_result:
            Result summary for this training run.
        last_update_time:
            Optional timestamp for the metadata. Defaults to now.

        Returns
        -------
        TrainingMeta
            Constructed training metadata.
        """
        when = last_update_time if last_update_time is not None else datetime.now()
        return TrainingMeta(
            self._training_type,
            self._training_genre,
            input_setting,
            model_setting,
            TrainingSetting(optimizer_setting, loss_setting, early_stop_setting),
            training_result,
            when,
        )

    def default_checkpoint_path(self, end_epoch: int) -> Path:
        """Return the default checkpoint file path for a given end epoch."""
        return self._output_dir.absolute() / f"checkpoint_{end_epoch}.zip"

    def save_checkpoint(
        self,
        *,
        model: nn.Module,
        run_epoch_index: int,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
        input_setting: InputSetting,
        model_setting: ModelSetting,
        optimizer_setting: OptimizerSetting,
        loss_setting: LossSetting,
        early_stop_setting: EarlyStopSetting,
        save_path: Path | None = None,
    ) -> Path:
        """
        Assemble ``TrainingMeta`` and save the checkpoint as a zip file.

        Parameters
        ----------
        model:
            Model whose state dict will be saved.
        run_epoch_index:
            Epoch index within the current run.
        t_result:
            Intermediate training metrics.
        v_result:
            Intermediate validation metrics.
        input_setting:
            Input settings used for the current training session.
        model_setting:
            Model configuration for the current training.
        optimizer_setting:
            Optimizer settings.
        loss_setting:
            Loss function settings.
        early_stop_setting:
            Early stopping settings.
        save_path:
            Optional checkpoint file path. If omitted, a default path is generated.

        Returns
        -------
        Path
            Path of the saved checkpoint file.
        """
        _, end_epoch = self.absolute_epoch_range(run_epoch_index)
        path = save_path if save_path is not None else self.default_checkpoint_path(end_epoch)
        path.parent.mkdir(parents=True, exist_ok=True)

        training_result = self.build_training_result(
            run_epoch_index=run_epoch_index,
            t_result=t_result,
            v_result=v_result,
            save_path=path,
        )
        meta = self.build_training_meta(
            input_setting=input_setting,
            model_setting=model_setting,
            optimizer_setting=optimizer_setting,
            loss_setting=loss_setting,
            early_stop_setting=early_stop_setting,
            training_result=training_result,
        )
        CheckPoint(meta, model.state_dict()).save_to(path)
        return path
