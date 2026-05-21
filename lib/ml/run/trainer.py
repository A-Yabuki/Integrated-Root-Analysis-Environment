import gc
import os
from abc import ABC, abstractmethod
from collections import defaultdict
from dataclasses import dataclass
from enum import IntEnum, auto
from typing import Any, Callable, override

import numpy as np
import numpy.typing as npt
import torch
from torch.utils.data import DataLoader
from torch import nn, optim
from torch.utils.data.dataloader import DataLoader

from ..utils.functions import release_gpu_cache, try_gpu
from ..utils.weights import init_weight, load_weight
from ...logic.metrics import MultiClassConfusionMatrix


class TrainingEventType(IntEnum):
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
    loss: np.floating

@dataclass
class IntermediateValidationResult:
    loss: np.floating
    result: list[npt.NDArray, npt.NDArray]

class StopToken:
    _REQUEST_NONE: int = 0
    _REQUEST_SUSPEND: int = 1
    _REQUEST_ABORT: int = 2
    _REQUEST_RESUME: int = 3

    def __init__(self) -> None:
        self.request: int = self._REQUEST_NONE

    def request_suspend(self) -> None:
        self.request = self._REQUEST_SUSPEND
    
    def request_resume(self) -> None:
        self.request = self._REQUEST_RESUME
    
    def request_abort(self) -> None:
        self.request = self._REQUEST_ABORT
    
    def should_suspend(self) -> bool:
        return self.request == self._REQUEST_SUSPEND
    
    def should_resume(self) -> bool:
        return self.request == self._REQUEST_RESUME
    
    def should_abort(self) -> bool:
        return self.request == self._REQUEST_ABORT


class Trainer(ABC):

    class Adviser:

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
            Call this method at the end of each epoch.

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
        self._handlers[event_type].append(handler)

    def remove_event_handler(self, event_type: str, handler: Callable) -> None:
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
        Set up the model and training environment.
        
        This method handles:
        - GPU setup
        - Model initialization
        - Training mode setting
        - Performance optimizations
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

        # sets the module in training mode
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
        Train the model for the specified number of epochs.
        
        This method implements the main training loop, including:
        - Model setup
        - Training iterations
        - Validation (if validator is provided)
        - Progress publishing
        - Learning rate scheduling
        - Resource cleanup

        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            DataLoader for training data

        stop_token : StopToken | None
            StopToken for stopping the training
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
        self.model = None
        self.optimizer = None
        self.lossfn = None
        self.scheduler = None
        self.debug = False

    @abstractmethod
    def _train(self, dataloader: DataLoader) -> IntermediateTrainingResult:
        ...

    @abstractmethod
    def _validate(self, dataloader: DataLoader) -> IntermediateValidationResult:
        ...

    def _emit(self, event_type: TrainingEventType, *data: Any) -> None:
        for handler in self._handlers[event_type]:
            handler(*data)


class ImageClassificationTrainer(Trainer):
    @override
    def _train(self, dataloader: torch.utils.data.DataLoader) -> IntermediateTrainingResult:
        """
        Perform one epoch of semantic segmentation training.
        
        This implementation includes:
        - Mixed precision training
        - Gradient scaling
        - Proper handling of image and label data
        
        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            DataLoader for training data
            
        Returns
        -------
        np.floating
            Average loss for the epoch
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
        Validate semantic segmentation model performance.
        
        Performs forward pass on validation data and calculates various metrics
        including per-class confusion matrices.

        Parameters
        ----------
        model : nn.Module
            Semantic segmentation model to validate
        lossfn : nn.Module
            Loss function to use for validation
            
        Returns
        -------
        SemanticSegmentationValidationResult
            Validation results including loss and confusion matrix
            
        Raises
        ------
        ValueError
            If validation dataloader is empty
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
