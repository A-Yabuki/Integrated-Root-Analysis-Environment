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
from typing import Any, Callable, override

import numpy as np
import numpy.typing as npt
import torch
from torch import nn, optim
from torch.utils.data import DataLoader

from ..utils.functions import release_gpu_cache
from ..utils.weights import init_weight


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
    """Validation metrics produced after a single epoch."""

    loss: np.floating
    result: list[tuple[npt.NDArray, npt.NDArray]]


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
        """Early-stopping advisor that tracks validation improvements."""

        def __init__(
            self,
            patience: int = 5,
            delta: float = 0.0,
            verbose: bool = False,
            trace_func: Callable[[str], None] = print,
        ):
            """Initialize the early-stopping advisor with patience and tolerance settings."""
            # Tactics
            self.patience: int = patience
            self.delta: float = delta

            # Log Settings
            self.verbose: bool = verbose
            self.trace_func: Callable[[str], None] = trace_func

            # Current State
            self.best_score_updated: bool = False
            self.best_score: float | None = None
            self.counter: int = 0
            self.early_stopping: bool = False
            self.val_loss_min: float = np.inf
            self.best_model_state: dict | None = None

        def __call__(self, train_loss: float, val_loss: float, model: torch.nn.Module) -> None:
            """
            Update early-stopping state after each validation epoch.

            Parameters
            ----------
            train_loss: float
                Current training loss.
            val_loss : float
                Current validation loss.
            model : torch.nn.Module
                Current model.
            """
            score: float = -val_loss

            if (self.best_score is None) or (score > self.best_score + self.delta):
                self.best_score_updated = True
                self.best_score = score
                if self.verbose:
                    self.trace_func(f"Validation loss decreased ({self.val_loss_min:.6f} → {val_loss:.6f}).")

                self.val_loss_min = val_loss
                self.counter = 0

            else:
                self.best_score_updated = False
                self.counter += 1
                if self.verbose:
                    self.trace_func(f"EarlyStopping counter: {self.counter} / {self.patience}")
                if self.counter >= self.patience:
                    self.early_stopping = True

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
        self._handlers: dict[TrainingEventType, list[Callable]] = defaultdict(list)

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
        """
        self._emit(TrainingEventType.TRAIN_START, num_epochs, self.model)

        stopping_enabled = patience >= 0
        adviser = Trainer.Adviser(max(patience, 1), delta, self.debug)
        completed_epoch = 0
        try:
            for epoch in range(1, num_epochs + 1):
                completed_epoch = epoch
                self._emit(TrainingEventType.EPOCH_START, epoch)

                t_result = self._train(training_dataloader)
                v_result = self._validate(validation_dataloader)

                self._emit(TrainingEventType.EPOCH_END, epoch, self.model, t_result, v_result)
                adviser(t_result.loss, v_result.loss, self.model)

                if adviser.best_score_updated:
                    self._emit(TrainingEventType.BEST_SCORE_MARK, epoch, self.model, t_result, v_result)

                if stopping_enabled and adviser.early_stopping:
                    break

                if stop_token is not None and stop_token.should_abort():
                    self._emit(TrainingEventType.TRAIN_ABORT, epoch)
                    break

                if self.scheduler is not None:
                    self.scheduler.step()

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
