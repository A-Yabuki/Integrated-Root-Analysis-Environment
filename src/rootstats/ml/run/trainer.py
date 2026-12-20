"""
Training abstractions and default training loop implementation.

This module provides:
- training event types for hooks and callbacks,
- helper result containers for training and validation,
- a lightweight stop/resume/abort token,
- a generic Trainer base class with event dispatch,
- an image-based trainer implementation using mixed-precision training.
"""

import gc
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from enum import IntEnum, auto
from typing import TYPE_CHECKING, Any, Callable, Literal, override

import numpy as np
import numpy.typing as npt
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from rootstats.ml.utils.functions import release_gpu_cache
from rootstats.ml.utils.weights import init_weight

if TYPE_CHECKING:
    from rootstats.ml.run.segmentation_analysis import SegmentationEvaluationResult


class TrainingEventType(IntEnum):
    """Event types emitted by Trainer during the training lifecycle."""

    TRAIN_START = auto()
    TRAIN_PAUSE = auto()
    TRAIN_ABORT = auto()
    TRAIN_END = auto()
    TRAIN_ERROR = auto()
    EPOCH_START = auto()
    EPOCH_END = auto()
    BEST_SCORE_MARK = auto()


@dataclass
class IntermediateTrainingResult:
    """Training metrics produced after a single epoch."""

    loss: np.floating


@dataclass
class IntermediateValidationResult:
    """Validation data and derived metrics produced after one epoch.

    Parameters
    ----------
    loss:
        Mean validation loss.
    result:
        Pairs of manual and predicted masks produced by validation.
    evaluation:
        Optional task-specific evaluation calculated from ``result``.
    monitor_name, monitor_value:
        Resolved checkpoint-selection metric and its value.
    new_best:
        Whether the value improved over the previous best by the configured
        minimum delta.
    checkpoint_path:
        Checkpoint written for this epoch, if any.
    resume_checkpoint_path:
        Latest exact-continuation checkpoint written for this epoch.
    """

    loss: np.floating
    result: list[tuple[npt.NDArray, npt.NDArray]]
    evaluation: SegmentationEvaluationResult | None = None
    monitor_name: str | None = None
    monitor_value: float | None = None
    new_best: bool = False
    checkpoint_path: str | None = None
    resume_checkpoint_path: str | None = None


class StopToken:
    """Lightweight signal object used to pause, resume, or abort training."""

    _REQUEST_NONE: int = 0
    _REQUEST_SUSPEND: int = 1
    _REQUEST_ABORT: int = 2
    _REQUEST_RESUME: int = 3

    def __init__(self) -> None:
        self.request: int = self._REQUEST_NONE

    def request_suspend(self) -> None:
        """Request that training be suspended."""
        self.request = self._REQUEST_SUSPEND

    def request_resume(self) -> None:
        """Request that training resume after suspension."""
        self.request = self._REQUEST_RESUME

    def request_abort(self) -> None:
        """Request that training be aborted gracefully."""
        self.request = self._REQUEST_ABORT

    def should_suspend(self) -> bool:
        """Return True if a suspend request is pending."""
        return self.request == self._REQUEST_SUSPEND

    def should_resume(self) -> bool:
        """Return True if a resume request is pending."""
        return self.request == self._REQUEST_RESUME

    def should_abort(self) -> bool:
        """Return True if an abort request is pending."""
        return self.request == self._REQUEST_ABORT


class Trainer(ABC):
    """Abstract base class for model training workflows.

    The Trainer provides event dispatch, callback-style handlers, and a
    consistent `train()` method for concrete implementations.
    """

    class Adviser:
        """Direction-aware advisor that tracks validation improvements."""

        def __init__(
            self,
            patience: int = 5,
            delta: float = 0.0,
            mode: Literal["min", "max"] = "min",
            initial_best_score: float | None = None,
            verbose: bool = False,
            trace_func: Callable[[str], None] = print,
        ):
            """Initialize improvement tracking and early-stopping state.

            Parameters
            ----------
            patience:
                Number of consecutive non-improving epochs before stopping.
            delta:
                Minimum absolute change required to count as improvement.
            mode:
                ``"min"`` when lower values are better, otherwise ``"max"``.
            initial_best_score:
                Optional score restored from a compatible resume checkpoint.
            verbose, trace_func:
                Diagnostic logging controls.
            """
            if mode not in ("min", "max"):
                raise ValueError("mode must be 'min' or 'max'.")
            # Tactics
            self.patience: int = patience
            self.delta: float = delta
            self.mode: Literal["min", "max"] = mode

            # Log Settings
            self.verbose: bool = verbose
            self.trace_func: Callable[[str], None] = trace_func

            # Current State
            self.best_score_updated: bool = False
            self.best_score: float | None = initial_best_score
            self.counter: int = 0
            self.early_stopping: bool = False
            self.val_loss_min: float = initial_best_score if mode == "min" and initial_best_score is not None else np.inf

        def __call__(
            self,
            score: float,
            legacy_validation_loss: float | None = None,
            legacy_model: torch.nn.Module | None = None,
        ) -> None:
            """Update improvement and early-stopping state for one epoch.

            Parameters
            ----------
            score:
                Current value of the configured validation monitor.
            legacy_validation_loss, legacy_model:
                Compatibility arguments for the former
                ``(training_loss, validation_loss, model)`` call form. When
                supplied, ``legacy_validation_loss`` becomes the monitored
                value and ``legacy_model`` is ignored.
            """
            if legacy_validation_loss is not None:
                score = float(legacy_validation_loss)
            if not np.isfinite(score):
                raise ValueError("The monitored validation score must be finite.")
            improved = self.best_score is None
            if self.best_score is not None:
                improved = score < self.best_score - self.delta if self.mode == "min" else score > self.best_score + self.delta

            if improved:
                self.best_score_updated = True
                self.best_score = score
                if self.verbose:
                    self.trace_func(f"Validation monitor improved to {score:.6f}.")

                if self.mode == "min":
                    self.val_loss_min = score
                self.counter = 0

            else:
                self.best_score_updated = False
                self.counter += 1
                if self.verbose:
                    self.trace_func(f"EarlyStopping counter: {self.counter} / {self.patience}")
                if self.counter >= self.patience:
                    self.early_stopping = True

        def state_dict(self) -> dict[str, Any]:
            """Return serializable best-score and early-stopping state.

            Returns
            -------
            dict[str, typing.Any]
                Adviser state at the current epoch boundary.
            """
            return {
                "patience": self.patience,
                "delta": self.delta,
                "mode": self.mode,
                "best_score_updated": self.best_score_updated,
                "best_score": self.best_score,
                "counter": self.counter,
                "early_stopping": self.early_stopping,
                "val_loss_min": float(self.val_loss_min),
            }

        def load_state_dict(self, state: dict[str, Any]) -> None:
            """Restore a state produced by :meth:`state_dict`.

            Parameters
            ----------
            state:
                Previously captured adviser state.

            Raises
            ------
            ValueError
                If fixed early-stopping settings differ.
            """
            if int(state["patience"]) != self.patience:
                raise ValueError("Early-stopping patience differs from the continuation checkpoint.")
            if float(state["delta"]) != self.delta or str(state["mode"]) != self.mode:
                raise ValueError("Early-stopping monitor settings differ from the continuation checkpoint.")
            self.best_score_updated = bool(state["best_score_updated"])
            self.best_score = float(state["best_score"]) if state.get("best_score") is not None else None
            self.counter = int(state["counter"])
            self.early_stopping = bool(state["early_stopping"])
            self.val_loss_min = float(state["val_loss_min"])

    def __init__(self):
        """Initialize the trainer with empty model, optimizer, and handler state."""
        self.model: nn.Module | None = None
        self.lossfn: nn.Module | None = None
        self.optimizer: optim.Optimizer | None = None
        self.scheduler: optim.lr_scheduler.LRScheduler | None = None
        self.debug: bool = False
        self.num_gpu: int = 0
        self.device = torch.device("cpu")
        self._scaler: torch.amp.GradScaler | None = None
        self._adviser: Trainer.Adviser | None = None
        self.current_stop_reason: str = "not_started"
        self._handlers: dict[TrainingEventType, list[Callable]] = defaultdict(list)

    def scaler_state_dict(self) -> dict[str, Any] | None:
        """Return the AMP scaler state when mixed precision is active.

        Returns
        -------
        dict[str, typing.Any] or None
            Scaler state, or ``None`` for CPU training.
        """
        if self._scaler is None or not self._scaler.is_enabled():
            return None
        return self._scaler.state_dict()

    def load_scaler_state_dict(self, state: dict[str, Any] | None) -> bool:
        """Restore AMP scaler state when compatible with the selected device.

        Parameters
        ----------
        state:
            Saved scaler state, or ``None`` when the source used no AMP.

        Returns
        -------
        bool
            ``True`` when no device adaptation was required.
        """
        enabled = self._scaler is not None and self._scaler.is_enabled()
        if state is None:
            return not enabled
        if not enabled:
            return False
        self._scaler.load_state_dict(state)
        return True

    def adviser_state_dict(self) -> dict[str, Any]:
        """Return the live validation adviser state.

        Returns
        -------
        dict[str, typing.Any]
            Best-score and early-stopping state.
        """
        if self._adviser is None:
            raise RuntimeError("Training adviser is unavailable before training starts.")
        return self._adviser.state_dict()

    def add_event_handler(self, event_type: TrainingEventType, handler: Callable) -> None:
        """Register a callback handler for a Trainer event."""
        self._handlers[event_type].append(handler)

    def remove_event_handler(self, event_type: TrainingEventType, handler: Callable) -> None:
        """Remove a previously registered handler for the given event type."""
        self._handlers[event_type].remove(handler)

    def setup(
        self,
        model: nn.Module,
        lossfn: nn.Module,
        optimizer: optim.Optimizer,
        scheduler: optim.lr_scheduler.LRScheduler | None,
        init_required: bool = False,
        num_gpu: int = 0,
        device: str | torch.device | None = None,
        debug: bool = False,
    ):
        """
        Prepare the model, optimizer, and training environment.

        This method configures device placement, optional weight initialization,
        training mode, and debug settings required before training begins.
        """
        if device is None:
            device = "cuda" if num_gpu > 0 and torch.cuda.is_available() else "cpu"
        self.device = torch.device(device)
        model = model.to(self.device)
        lossfn = lossfn.to(self.device)
        num_gpu = torch.cuda.device_count() if self.device.type == "cuda" else 0

        if init_required:
            init_weight(model)

        # Put the model in training mode before training begins.
        model.train(True)

        # Keep repeated runs comparable. Benchmark selection can choose
        # different convolution algorithms for changing image shapes.
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.deterministic = True

        if debug:
            # Context-manager that sets the anomaly detection for the autograd engine on or off.
            torch.autograd.set_detect_anomaly(True)

        self.model = model
        self.lossfn = lossfn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.num_gpu = num_gpu
        self.debug = debug
        self._scaler = torch.amp.GradScaler(enabled=self.device.type == "cuda")

    def train(
        self,
        training_dataloader: DataLoader,
        validation_dataloader: DataLoader,
        num_epochs: int,
        stop_token: StopToken | None = None,
        patience: int = -1,
        delta: float = 0.0,
        validation_evaluator: Callable[[IntermediateValidationResult], float] | None = None,
        monitor_mode: Literal["min", "max"] = "min",
        initial_best_score: float | None = None,
        initial_adviser_state: dict[str, Any] | None = None,
    ) -> None:
        """
        Run the training loop for the configured number of epochs.

        Parameters
        ----------
        training_dataloader : torch.utils.data.DataLoader
            DataLoader for training batches.
        validation_dataloader : torch.utils.data.DataLoader
            DataLoader for validation batches.
        num_epochs : int
            Number of epochs to run.
        stop_token : StopToken | None
            Optional signal object for pause/abort control.
        patience : int
            Early stopping patience in epochs. If negative, early stopping is disabled.
        delta : float
            Minimum validation improvement threshold for early stopping.
        validation_evaluator:
            Optional callback that derives validation metrics and returns the
            scalar value used for checkpoint selection.
        monitor_mode:
            Whether lower or higher monitor values are better.
        initial_best_score:
            Optional compatible score restored from a resume checkpoint.
        initial_adviser_state:
            Complete adviser state restored for exact continuation.
        """
        self._emit(TrainingEventType.TRAIN_START, num_epochs, self.model)

        stopping_enabled = patience >= 0
        adviser = Trainer.Adviser(
            max(patience, 1),
            delta,
            monitor_mode,
            initial_best_score,
            self.debug,
        )
        if initial_adviser_state is not None:
            adviser.load_state_dict(initial_adviser_state)
        self._adviser = adviser
        completed_epoch = 0
        try:
            for epoch in range(1, num_epochs + 1):
                completed_epoch = epoch
                self._emit(TrainingEventType.EPOCH_START, epoch)

                t_result = self._train(training_dataloader)
                v_result = self._validate(validation_dataloader)

                score = float(validation_evaluator(v_result)) if validation_evaluator is not None else float(v_result.loss)
                adviser(score)
                v_result.monitor_value = score
                v_result.new_best = adviser.best_score_updated

                early_stop = bool(stopping_enabled and adviser.early_stopping)
                abort_requested = bool(stop_token is not None and stop_token.should_abort())
                if early_stop:
                    self.current_stop_reason = "early_stopping"
                elif abort_requested:
                    self.current_stop_reason = "user_abort"
                elif epoch == num_epochs:
                    self.current_stop_reason = "completed"
                else:
                    self.current_stop_reason = "epoch_complete"

                # Store continuation state after the scheduler has advanced to
                # the learning rate that an uninterrupted next epoch would use.
                if self.scheduler is not None:
                    self.scheduler.step()

                if adviser.best_score_updated:
                    self._emit(TrainingEventType.BEST_SCORE_MARK, epoch, self.model, t_result, v_result)

                self._emit(TrainingEventType.EPOCH_END, epoch, self.model, t_result, v_result)

                if early_stop:
                    break

                if abort_requested:
                    self._emit(TrainingEventType.TRAIN_ABORT, epoch)
                    break

            self._emit(TrainingEventType.TRAIN_END, completed_epoch, self.model)
        finally:
            # Clean up resources
            gc.collect()  # garbage collection
            release_gpu_cache()  # free GPU memory

    def teardown(self) -> None:
        """Reset the trainer state and drop references to model and optimizer."""
        self.model = None
        self.optimizer = None
        self.lossfn = None
        self.scheduler = None
        self._scaler = None
        self._adviser = None
        self.current_stop_reason = "not_started"
        self.debug = False

    @abstractmethod
    def _train(self, dataloader: DataLoader) -> IntermediateTrainingResult:
        """Train the model for one epoch using the provided dataloader."""
        ...

    @abstractmethod
    def _validate(self, dataloader: DataLoader) -> IntermediateValidationResult:
        """Evaluate the model on validation data and return results."""
        ...

    def _emit(self, event_type: TrainingEventType, *data: Any) -> None:
        """Invoke all handlers registered for a given event type."""
        for handler in self._handlers[event_type]:
            handler(*data)


class ImageClassificationTrainer(Trainer):
    """Default image-based trainer implementation with mixed precision support."""

    @override
    def _train(self, dataloader: torch.utils.data.DataLoader) -> IntermediateTrainingResult:
        """
        Perform one epoch of image-based training with mixed precision.

        This implementation includes:
        - gradient scaling for mixed precision,
        - zeroing optimizer gradients,
        - forward/backward passes,
        - loss accumulation.

        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            DataLoader yielding `(input, label)` batches.

        Returns
        -------
        IntermediateTrainingResult
            Training result containing the average epoch loss.
        """
        # pytorch official documentation:
        #  [https://pytorch.org/docs/stable/amp.html#torch.cuda.amp.GradScaler]
        # > Gradient Scaling
        #   > If the forward pass for a particular op has float16 inputs,
        #   > the backward pass for that op will produce float16 gradients.
        #   > Gradient values with small magnitudes may not be representable in float16.
        #   > These values will flush to zero ("underflow"),
        #   > so the update for the corresponding parameters will be lost.
        #   >
        #   > To prevent underflow,
        #   > "gradient scaling" multiplies the network's loss(es)
        #   > by a scale factor and invokes a backward pass on the scaled loss(es).
        #   > Gradients flowing backward through the network are then scaled by the same factor.
        #   > In other words, gradient values have a larger magnitude, so they don't flush to zero.
        if self.model is None or self.lossfn is None or self.optimizer is None or self._scaler is None:
            raise RuntimeError("Trainer.setup() must be called before training.")
        if len(dataloader) == 0:
            raise ValueError("Dataloader has no data.")

        self.model.train()
        use_amp = self.device.type == "cuda"
        loss_sum = 0.0
        sample_count = 0

        for data in dataloader:
            self.optimizer.zero_grad(set_to_none=True)
            image = data[0].to(self.device, non_blocking=True)
            label = data[1].to(self.device, non_blocking=True)

            # Instances of autocast serve as context managers or decorators
            # that allow regions of your script to run in mixed precision.
            with torch.autocast(device_type=self.device.type, enabled=use_amp):
                output = self.model(image)
                loss = self.lossfn(output, label)

            # Calls backward() on scaled loss to create scaled gradients.
            self._scaler.scale(loss).backward()

            # > step() carries out the following two operations:
            # > 1. Internally invokes unscale_(optimizer)
            # >    (unless unscale_() was explicitly called for optimizer earlier in the iteration).
            # >    As part of the unscale_(), gradients are checked for infs/NaNs.
            # > 2. If no inf/NaN gradients are found, invokes optimizer.step() using the unscaled gradients.
            #      Otherwise, optimizer.step() is skipped to avoid corrupting the params.
            self._scaler.step(self.optimizer)

            # Updates the scale for next iteration.
            self._scaler.update()

            batch_size = int(image.shape[0])
            loss_sum += float(loss.detach().item()) * batch_size
            sample_count += batch_size

        return IntermediateTrainingResult(np.float64(loss_sum / sample_count))

    @override
    def _validate(self, dataloader: DataLoader) -> IntermediateValidationResult:
        """
        Evaluate the model on validation data and return validation metrics.

        This implementation performs a forward pass on the validation set,
        computes loss values, and constructs per-sample prediction results.

        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            DataLoader yielding `(input, label)` validation batches.

        Returns
        -------
        IntermediateValidationResult
            Validation result containing average loss and prediction tuples.

        Raises
        ------
        ValueError
            If the validation dataloader contains no batches.
        """
        if len(dataloader) == 0:
            raise ValueError("Dataloader has no data.")

        if self.model is None or self.lossfn is None:
            raise RuntimeError("Trainer.setup() must be called before validation.")
        was_training = self.model.training
        self.model.eval()

        result = list()
        loss_sum = 0.0
        sample_count = 0
        with torch.no_grad():
            for data in dataloader:
                inputs, labels = data
                inputs = inputs.to(self.device, non_blocking=True).requires_grad_(False)
                labels = labels.to(self.device, non_blocking=True).requires_grad_(False)

                outputs = self.model(inputs).detach()
                loss = self.lossfn(outputs, labels).detach()

                batch_size = int(inputs.shape[0])
                loss_sum += float(loss.item()) * batch_size
                sample_count += batch_size

                prediction = outputs.argmax(1).cpu().numpy()
                actual = labels.cpu().numpy()
                result.extend(zip(actual, prediction, strict=True))

        self.model.train(was_training)
        val_loss = np.float64(loss_sum / sample_count)
        return IntermediateValidationResult(val_loss, result)
