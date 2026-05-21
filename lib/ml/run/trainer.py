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

from ..utils.functions import release_gpu_cache, try_gpu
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

        def __init__(self,
            patience: int = 5,
            delta: float = 0.0,
            verbose: bool = False,
            trace_func: Callable[[str], None] = print
        ):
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

            if (self.best_score is None) or (score > self.best_score - self.delta):
                self.best_score_updated = True
                self.best_score = score
                if self.verbose:
                    self.trace_func(f'Validation loss decreased ({self.val_loss_min:.6f} → {val_loss:.6f}).')

                self.val_loss_min = val_loss
                self.counter = 0

            else:
                self.best_score_updated = False
                self.counter += 1
                if self.verbose:
                    self.trace_func(f'EarlyStopping counter: {self.counter} / {self.patience}')
                if self.counter >= self.patience:
                    self.early_stopping = True

    def __init__(self):
        self.model: nn.Module | None = None
        self.lossfn: nn.Module | None = None
        self.optimizer: optim.Optimizer | None = None
        self.scheduler: optim.lr_scheduler.LRScheduler | None = None
        self.debug: bool = False
        self.num_gpu: int = 0
        self._handlers: dict[TrainingEventType, list[Callable]] = defaultdict(list)

    def add_event_handler(self, event_type: TrainingEventType, handler: Callable) -> None:
        """Register a callback handler for a Trainer event."""
        self._handlers[event_type].append(handler)

    def remove_event_handler(self, event_type: str, handler: Callable) -> None:
        """Remove a previously registered event handler."""
        self._handlers[event_type].remove(handler)

    def setup(
            self,
            model: nn.Module,
            lossfn: nn.Module,
            optimizer: optim.Optimizer,
            scheduler: optim.lr_scheduler.LRScheduler | None,
            init_required: bool = False,
            num_gpu: int = 1,
            debug: bool = False
        ):
        """
        Prepare the model, optimizer, and training environment.

        This method configures device placement, optional weight initialization,
        training mode, and debug settings required before training begins.
        """
        if num_gpu > 0:
            model = try_gpu(model)
            lossfn = try_gpu(lossfn)
            num_available_gpu = torch.cuda.device_count()
            num_gpu = min(num_gpu, num_available_gpu)

        # if filepath_initial_model_state is not None:
        #     filepath_initial_model_state = os.fspath(filepath_initial_model_state)
        #     if not os.path.exists(filepath_initial_model_state):
        #         raise FileNotFoundError(f"Initial parameter file not found: {filepath_initial_model_state}")

        #     # Load initial model weights from the specified file
        #     load_weight(model, filepath_initial_model_state)

        # else:
        #     # Initialize model weights if no initial parameters are provided
        if init_required:
            init_weight(model)

        # Put the model in training mode before training begins.
        model.train(True)

        # pytorch official documentation:
        #   [https://pytorch.org/docs/stable/backends.html#torch.backends.cudnn.benchmark]
        #     > A bool that, if True, causes cuDNN to benchmark
        #     > multiple convolution algorithms and select the fastest.
        torch.backends.cudnn.benchmark = True

        if debug:
            # Context-manager that sets the anomaly detection for the autograd engine on or off.
            torch.autograd.set_detect_anomaly(True)

        self.model = model
        self.lossfn = lossfn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.num_gpu = num_gpu
        self.debug = debug

    def train(
            self,
            training_dataloader: DataLoader,
            validation_dataloader: DataLoader,
            num_epochs: int,
            stop_token: StopToken | None = None,
            patience: int = -1,
            delta: float = 0.0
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
        self._emit(TrainingEventType.TRAIN_START)

        adviser = Trainer.Adviser(
            patience, delta, self.debug) if patience >= 0 else None
        try:
            for epoch in range(1, num_epochs):
                self._emit(TrainingEventType.EPOCH_START, epoch)

                t_result = self._train(training_dataloader)
                v_result = self._validate(validation_dataloader)

                self._emit(TrainingEventType.EPOCH_END, epoch, self.model, t_result, v_result)
                if adviser is not None:
                    adviser(t_result.loss, v_result.loss, self.model)

                if adviser is not None and adviser.best_score_updated:
                    self._emit(TrainingEventType.BEST_SCORE_MARK, epoch, self.model, t_result, v_result)

                if adviser is not None and adviser.early_stopping:
                    self._emit(TrainingEventType.TRAIN_END, epoch, self.model, t_result, v_result)
                    break
                
                if stop_token is not None and stop_token.should_abort():
                    self._emit(TrainingEventType.TRAIN_ABORT, epoch)
                    break

                if self.scheduler is not None:
                    self.scheduler.step()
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
        scaler = torch.amp.GradScaler()
        losses = np.zeros((len(dataloader),))

        for idx, data in enumerate(dataloader, 0):
            self.optimizer.zero_grad()
            image = torch.autograd.Variable(data[0])
            label = torch.autograd.Variable(data[1])

            if self.num_gpu > 0:
                image = try_gpu(image)
                label = try_gpu(label)

            # Instances of autocast serve as context managers or decorators
            # that allow regions of your script to run in mixed precision.
            with torch.autocast(device_type="cuda"):
                output = self.model(image)
                loss = self.lossfn(output, label)

            # Calls backward() on scaled loss to create scaled gradients.
            scaler.scale(loss).backward()

            # > step() carries out the following two operations:
            # > 1. Internally invokes unscale_(optimizer)
            # >    (unless unscale_() was explicitly called for optimizer earlier in the iteration).
            # >    As part of the unscale_(), gradients are checked for infs/NaNs.
            # > 2. If no inf/NaN gradients are found, invokes optimizer.step() using the unscaled gradients.
            #      Otherwise, optimizer.step() is skipped to avoid corrupting the params.
            scaler.step(self.optimizer)

            # Updates the scale for next iteration.
            scaler.update()

            losses[idx] = loss.data.cpu().numpy()

        return IntermediateTrainingResult(np.mean(losses))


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

        losses = np.zeros((len(dataloader),))
        self.model.eval()

        result = list()
        with torch.no_grad():
            for idx, data in enumerate(dataloader, 0):
                inputs, labels = data
                inputs = try_gpu(inputs).requires_grad_(False)
                labels = try_gpu(labels).requires_grad_(False)

                outputs = self.model(inputs).detach()
                loss = self.lossfn(outputs, labels).detach()

                loss_val = loss.data.cpu().numpy()
                losses[idx] = loss_val

                prediction = outputs.argmax(1).squeeze().data.cpu().numpy()
                actual = labels.squeeze().data.cpu().numpy()
                result.append((actual, prediction))

        val_loss = np.mean(losses)
        return IntermediateValidationResult(val_loss, result)
