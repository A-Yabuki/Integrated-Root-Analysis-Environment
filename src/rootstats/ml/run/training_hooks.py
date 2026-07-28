"""
Side effects for :class:`~rootstats.ml.run.trainer.Trainer` events.

Registers handlers for best-score checkpoints and per-epoch progress publishing.
Used by :func:`~rootstats.ml.run.builder.create_runner` after the trainer is assembled.
"""

from __future__ import annotations

from torch import nn

from rootstats.logic.metrics import MultiClassConfusionMatrix
from rootstats.utils.transfer import DataPublisher, Packet, PacketData, PacketHeader

from ..container.data import SEGMENTATION_IGNORE_INDEX, MLClass
from ..container.meta import TrainingMeta
from .checkpoint_admin import TrainingCheckpointAdmin
from .trainer import (
    IntermediateTrainingResult,
    IntermediateValidationResult,
    Trainer,
    TrainingEventType,
)


class StandardTrainingTrainerHooks:
    """
    Default training session hooks: checkpoint on best score, progress at epoch end.

    Parameters
    ----------
    checkpoint_admin:
        Handles metadata assembly and zip persistence.
    publisher:
        Destination for progress packets (pass an unused ``DataPublisher()`` if not needed).
    classes:
        Class definitions used for confusion-matrix metrics.
    training_meta:
        Live ``TrainingMeta`` reference; updated in place when checkpoints are saved.
    """

    def __init__(
        self, checkpoint_admin: TrainingCheckpointAdmin, publisher: DataPublisher, classes: list[MLClass], *, training_meta: TrainingMeta
    ) -> None:
        self._checkpoint_admin = checkpoint_admin
        self._publisher = publisher
        self._classes = classes
        self._training_meta = training_meta

    def attach(self, trainer: Trainer) -> None:
        """
        Register event handlers on ``trainer``.

        Call once per trainer instance to avoid duplicate handler registration.

        Parameters
        ----------
        trainer:
            Trainer that emits ``BEST_SCORE_MARK`` and ``EPOCH_END`` events.
        """
        trainer.add_event_handler(TrainingEventType.BEST_SCORE_MARK, self._on_best_score)
        trainer.add_event_handler(TrainingEventType.EPOCH_END, self._on_epoch_end)

    def _on_best_score(
        self,
        epoch: int,
        model: nn.Module,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
    ) -> None:
        """Persist a checkpoint when validation score improves.

        Parameters
        ----------
        epoch:
            Zero-based epoch index in the current run.
        model:
            Trained model, possibly wrapped in ``DataParallel``.
        t_result, v_result:
            Intermediate training and validation results for the epoch.
        """
        self._checkpoint_admin.save_checkpoint(
            model=model.module if isinstance(model, nn.DataParallel) else model,
            run_epoch_index=epoch,
            t_result=t_result,
            v_result=v_result,
            training_meta=self._training_meta,
        )

    def _on_epoch_end(
        self,
        epoch: int,
        model: nn.Module,
        t_result: IntermediateTrainingResult,
        v_result: IntermediateValidationResult,
    ) -> None:
        """Compute metrics and publish a ``TrainingProgress`` packet.

        Parameters
        ----------
        epoch:
            Zero-based epoch index in the current run.
        model:
            Model supplied by the trainer event. It is not modified here.
        t_result, v_result:
            Intermediate training and validation results for the epoch.
        """
        matrix = MultiClassConfusionMatrix(list(range(len(self._classes))))
        for actual, prediction in v_result.result:
            valid = actual != SEGMENTATION_IGNORE_INDEX
            matrix.add(actual[valid], prediction[valid])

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
