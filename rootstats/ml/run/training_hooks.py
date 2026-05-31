"""
Side effects for Trainer events such as checkpoint saving and progress notifications.

TrainingRunnerBuilder focuses on assembling the model and data,
and this module centralizes registration of handlers with ``Trainer.add_event_handler``.
"""

from __future__ import annotations

from torch import nn

from rootstats.logic.metrics import MultiClassConfusionMatrix
from rootstats.utils.transfer import DataPublisher, Packet, PacketData, PacketHeader
from ..container.data import MLClass
from ..container.meta import (
    EarlyStopSetting,
    InputSetting,
    LossSetting,
    ModelSetting,
    OptimizerSetting,
)
from .checkpoint_admin import TrainingCheckpointAdmin
from .trainer import (
    IntermediateTrainingResult,
    IntermediateValidationResult,
    Trainer,
    TrainingEventType,
)


class StandardTrainingTrainerHooks:
    """
    Typical training session hooks: save checkpoints on best score and publish progress at epoch end.

    Parameters
    ----------
    checkpoint_admin:
        Responsible for metadata assembly and zip saving.
    publisher:
        Destination for progress packets (use a dummy ``DataPublisher()`` if unused).
    classes:
        Classes used for confusion-matrix-based metrics.
    input_setting, model_setting, optimizer_setting, loss_setting, early_stop_setting:
        Current settings embedded in checkpoints (reference objects after builder completion).
    """

    def __init__(
        self,
        checkpoint_admin: TrainingCheckpointAdmin,
        publisher: DataPublisher,
        classes: list[MLClass],
        *,
        input_setting: InputSetting,
        model_setting: ModelSetting,
        optimizer_setting: OptimizerSetting,
        loss_setting: LossSetting,
        early_stop_setting: EarlyStopSetting,
    ) -> None:
        self._checkpoint_admin = checkpoint_admin
        self._publisher = publisher
        self._classes = classes
        self._input_setting = input_setting
        self._model_setting = model_setting
        self._optimizer_setting = optimizer_setting
        self._loss_setting = loss_setting
        self._early_stop_setting = early_stop_setting

    def attach(self, trainer: Trainer) -> None:
        """
        Attach event handlers to the trainer. Call once per instance to avoid duplicate registrations.

        Parameters
        ----------
        trainer:
            The trainer to which the handlers will be attached."""
        trainer.add_event_handler(TrainingEventType.BEST_SCORE_MARK, self._on_best_score)
        trainer.add_event_handler(TrainingEventType.EPOCH_END, self._on_epoch_end)

    def _on_best_score(
        self,
        epoch: int,
        model: nn.Module,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
    ) -> None:
        """Handle the best score event by saving a checkpoint with current metadata."""
        self._checkpoint_admin.save_checkpoint(
            model=model,
            run_epoch_index=epoch,
            t_result=t_result,
            v_result=v_result,
            input_setting=self._input_setting,
            model_setting=self._model_setting,
            optimizer_setting=self._optimizer_setting,
            loss_setting=self._loss_setting,
            early_stop_setting=self._early_stop_setting,
        )

    def _on_epoch_end(
        self,
        epoch: int,
        model: nn.Module,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
    ) -> None:
        """Handle epoch end by computing validation metrics and publishing a progress packet."""
        matrix = MultiClassConfusionMatrix([i.value for i in self._classes])
        for i, o in v_result.result:
            matrix.add(i, o)

        micro_avg = matrix.get_micro_average_confusion_matrix()
        progress = {
            "Epoch": epoch,
            "T_Loss": t_result.loss,
            "V_Loss": v_result.loss,
            "V_Accuracy": micro_avg.accuracy,
            "V_Precision": micro_avg.precision,
            "V_Recall": micro_avg.recall,
            "V_Specificity": micro_avg.specificity,
            "V_F1Score": micro_avg.f1_score,
            "V_MeanIoU": micro_avg.jaccard_coef,
            "V_MCC": micro_avg.matthews_correlation_coef,
        }

        packet = Packet(
            PacketHeader("TrainingProgress", seq_no=epoch, partial=True),
            PacketData(progress),
        )
        self._publisher.publish(packet)
