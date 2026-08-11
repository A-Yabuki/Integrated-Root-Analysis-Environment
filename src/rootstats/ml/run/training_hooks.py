"""Validation metrics, checkpoint selection, and progress publication hooks."""

from __future__ import annotations

from pathlib import Path
from typing import Iterable, Literal

from torch import nn
from torch.utils.data import DataLoader

from rootstats.ml.container.data import MLClass
from rootstats.ml.container.meta import (
    CheckpointSavePolicy,
    CheckpointSetting,
    TrainingMeta,
    TrainingMonitorMetric,
)
from rootstats.ml.run.checkpoint_admin import TrainingCheckpointAdmin
from rootstats.ml.run.segmentation_analysis import SegmentationEvaluationResult, evaluate_indexed_segmentation_pairs
from rootstats.ml.run.trainer import IntermediateTrainingResult, IntermediateValidationResult, Trainer, TrainingEventType
from rootstats.ml.run.training_state import capture_training_runtime_state
from rootstats.utils.transfer import DataPublisher, Packet, PacketData, PacketHeader


def training_monitor_mode(metric: TrainingMonitorMetric) -> Literal["min", "max"]:
    """Return the optimization direction for a training monitor.

    Parameters
    ----------
    metric:
        Validation metric used to rank checkpoints.

    Returns
    -------
    Literal["min", "max"]
        ``"min"`` for validation loss and ``"max"`` for quality metrics.
    """
    return "min" if metric is TrainingMonitorMetric.validation_loss else "max"


def resolve_training_monitor(
    setting: CheckpointSetting,
    validation_loss: float,
    evaluation: SegmentationEvaluationResult,
) -> float:
    """Resolve the configured scalar checkpoint-selection value.

    Parameters
    ----------
    setting:
        Checkpoint and monitor configuration.
    validation_loss:
        Mean validation loss for the current epoch.
    evaluation:
        Segmentation metrics calculated from validation predictions.

    Returns
    -------
    float
        Scalar value used for improvement and early-stopping decisions.

    Raises
    ------
    ValueError
        If a class monitor is incomplete or its class has no validation support.
    """
    metric = setting.monitor
    if metric is TrainingMonitorMetric.validation_loss:
        return float(validation_loss)
    if metric is TrainingMonitorMetric.mean_iou:
        return evaluation.mean_iou
    if metric is TrainingMonitorMetric.macro_f1:
        return evaluation.mean_f1_score
    if metric is TrainingMonitorMetric.pixel_accuracy:
        return evaluation.accuracy
    if setting.class_value is None:
        raise ValueError("A target class is required for a class-specific training monitor.")
    class_metric = next((item for item in evaluation.classes if item.class_value == setting.class_value), None)
    if class_metric is None or class_metric.support <= 0:
        raise ValueError(f"Class {setting.class_value} is not present in the validation data.")
    return class_metric.iou if metric is TrainingMonitorMetric.class_iou else class_metric.f1_score


def segmentation_progress_metrics(evaluation: SegmentationEvaluationResult) -> dict[str, float]:
    """Flatten segmentation metrics into stable training-progress keys.

    Parameters
    ----------
    evaluation:
        Aggregate and per-class validation metrics.

    Returns
    -------
    dict[str, float]
        Values suitable for progress packets, CSV output, and checkpoints.
    """
    metrics = {
        "V_Accuracy": evaluation.accuracy,
        "V_MeanIoU": evaluation.mean_iou,
        "V_MacroF1": evaluation.mean_f1_score,
    }
    for item in evaluation.classes:
        prefix = f"V_Class_{item.class_value}"
        metrics[f"{prefix}_IoU"] = item.iou
        metrics[f"{prefix}_F1"] = item.f1_score
        metrics[f"{prefix}_Precision"] = item.precision
        metrics[f"{prefix}_Recall"] = item.recall
    return metrics


class StandardTrainingTrainerHooks:
    """Compute validation metrics, save checkpoints, and publish progress.

    Parameters
    ----------
    checkpoint_admin:
        Checkpoint path and resume-state manager.
    publisher:
        Destination for one progress packet per completed epoch.
    classes:
        Active classes in model-output-channel order.
    training_meta:
        Live metadata updated whenever a checkpoint is written.
    dataloaders:
        Training and validation loaders whose shuffle-generator states are
        required for exact continuation.
    """

    def __init__(
        self,
        checkpoint_admin: TrainingCheckpointAdmin,
        publisher: DataPublisher,
        classes: list[MLClass],
        *,
        training_meta: TrainingMeta,
        dataloaders: Iterable[DataLoader] = (),
    ) -> None:
        self._checkpoint_admin = checkpoint_admin
        self._publisher = publisher
        self._classes = classes
        self._training_meta = training_meta
        self._dataloaders = tuple(dataloaders)
        self._trainer: Trainer | None = None
        self._setting = training_meta.parameters.checkpoint
        self._recommended_checkpoint: Path | None = None
        self._initial_best_score: float | None = None
        self._restore_monitor_state()

    @property
    def recommended_checkpoint(self) -> Path | None:
        """Return the best checkpoint under the configured monitor."""
        return self._recommended_checkpoint

    @property
    def initial_best_score(self) -> float | None:
        """Return a compatible score restored from the resume checkpoint."""
        return self._initial_best_score

    @property
    def monitor_mode(self) -> Literal["min", "max"]:
        """Return whether lower or higher configured monitor values are better."""
        return training_monitor_mode(self._setting.monitor)

    def _restore_monitor_state(self) -> None:
        """Restore ranking state when the resume checkpoint uses the same monitor."""
        start = self._checkpoint_admin.start_point
        if start is None or start.meta.result is None:
            return
        result = start.meta.result
        if start.training_state is not None:
            best_score = start.training_state.adviser_state.get("best_score")
            if best_score is not None:
                self._initial_best_score = float(best_score)
            if start.meta.resume is not None and start.meta.resume.recommended_checkpoint:
                self._recommended_checkpoint = Path(start.meta.resume.recommended_checkpoint)
            return
        if (
            result.selection_metric == self._setting.monitor.value
            and result.selection_class_value == self._setting.class_value
            and result.selection_score is not None
        ):
            self._initial_best_score = float(result.selection_score)
            self._recommended_checkpoint = Path(result.save_as)

    def evaluate_validation(self, result: IntermediateValidationResult) -> float:
        """Calculate and attach validation metrics without additional inference.

        Parameters
        ----------
        result:
            Validation output containing manual and predicted index masks.

        Returns
        -------
        float
            Configured scalar monitor value.
        """
        evaluation = evaluate_indexed_segmentation_pairs(result.result, [item.value for item in self._classes])
        if evaluation.evaluated_pixels <= 0:
            raise ValueError("The validation data contains no evaluable pixels.")
        result.evaluation = evaluation
        result.monitor_name = self._setting.monitor.value
        return resolve_training_monitor(self._setting, float(result.loss), evaluation)

    def attach(self, trainer: Trainer) -> None:
        """Register checkpoint and progress handlers on a trainer.

        Parameters
        ----------
        trainer:
            Trainer that emits best-score and epoch-end events.
        """
        self._trainer = trainer
        trainer.add_event_handler(TrainingEventType.BEST_SCORE_MARK, self._on_best_score)
        trainer.add_event_handler(TrainingEventType.EPOCH_END, self._on_epoch_end)

    def _save_checkpoint(
        self,
        epoch: int,
        model: nn.Module,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
        reason: str,
    ) -> Path:
        """Persist one checkpoint and attach its path to the epoch result."""
        path = self._checkpoint_admin.save_checkpoint(
            model=model.module if isinstance(model, nn.DataParallel) else model,
            run_epoch_index=epoch,
            t_result=t_result,
            v_result=v_result,
            training_meta=self._training_meta,
            checkpoint_reason=reason,
        )
        v_result.checkpoint_path = str(path)
        return path

    def _on_best_score(
        self,
        epoch: int,
        model: nn.Module,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
    ) -> None:
        """Save and record a newly best checkpoint when configured."""
        if self._setting.save_policy is CheckpointSavePolicy.best:
            self._recommended_checkpoint = self._save_checkpoint(epoch, model, t_result, v_result, "new_best")

    def _on_epoch_end(
        self,
        epoch: int,
        model: nn.Module,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
    ) -> None:
        """Optionally save the epoch and publish its complete progress record."""
        if v_result.evaluation is None or v_result.monitor_value is None:
            raise RuntimeError("Validation metrics must be evaluated before the epoch-end event.")
        if self._setting.save_policy is CheckpointSavePolicy.every_epoch:
            path = self._save_checkpoint(epoch, model, t_result, v_result, "every_epoch")
            if v_result.new_best:
                self._recommended_checkpoint = path

        _, absolute_epoch = self._checkpoint_admin.absolute_epoch_range(epoch)
        if self._trainer is not None and self._dataloaders:
            fingerprint = self._training_meta.input.dataset_fingerprint if self._training_meta.input is not None else None
            if not fingerprint:
                raise RuntimeError("Training input fingerprint is required for exact continuation.")
            runtime_state = capture_training_runtime_state(
                self._trainer,
                self._dataloaders,
                completed_epoch=absolute_epoch,
                stop_reason=self._trainer.current_stop_reason,
                dataset_fingerprint=fingerprint,
            )
            resume_path = self._checkpoint_admin.save_resume_checkpoint(
                model=model.module if isinstance(model, nn.DataParallel) else model,
                run_epoch_index=epoch,
                t_result=t_result,
                v_result=v_result,
                training_meta=self._training_meta,
                runtime_state=runtime_state,
                recommended_checkpoint=self._recommended_checkpoint,
            )
            v_result.resume_checkpoint_path = str(resume_path)

        lineage = self._training_meta.lineage
        progress: dict[str, object] = {
            "Epoch": absolute_epoch,
            "RunEpoch": epoch,
            "ResumeAnchor": False,
            "StartMode": lineage.start_mode.value,
            "ParentCheckpoint": lineage.parent_checkpoint or "",
            "T_Loss": float(t_result.loss),
            "V_Loss": float(v_result.loss),
            **segmentation_progress_metrics(v_result.evaluation),
            "SelectionMetric": self._setting.monitor.value,
            "SelectionScore": float(v_result.monitor_value),
            "NewBest": bool(v_result.new_best),
            "CheckpointSaved": v_result.checkpoint_path is not None,
            "CheckpointPath": v_result.checkpoint_path or "",
            "ResumeCheckpointPath": v_result.resume_checkpoint_path or "",
        }
        packet = Packet(
            PacketHeader("TrainingProgress", seq_no=epoch, partial=True),
            PacketData(progress),
        )
        self._publisher.publish(packet)
