"""
Training module for model training.

This module provides base classes for model training and specific implementations
for different types of tasks (e.g., semantic segmentation).
"""

from __future__ import annotations

import abc
import dataclasses
import gc
import pathlib
import typing
import warnings

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from ..functions import functions, weights
from ...utils import transfer
from . import validator

@dataclasses.dataclass
class DataFramePacketData(transfer.PacketData):
    data: pd.DataFrame

    @classmethod
    def from_dict(cls, data: dict) -> DataFramePacketData:
        """
        Create a Packet instance from a dictionary.

        Parameters
        ----------
        data : dict
            Dictionary containing the DataFrame and metadata.

        Returns
        -------
        Packet
            A new Packet instance.
        """

        # pd.DataFrame.from_dict requires a dictionary of lists, not a single dictionary
        # so we create a DataFrame with one row
        df = pd.DataFrame(columns=data.keys())
        df.loc[len(df)] = data
        return cls(df)


class Trainer(abc.ABC):
    """
    Abstract base class for model training.

    This class defines the interface and common functionality for training
    different types of models. Specific implementations should inherit from
    this class and override the necessary methods.

    Parameters
    ----------
    epochs : int
        Number of epochs to train the model.
    model : torch.nn.Module
        Model to train.
    lossfn : torch.nn.Module
        Loss function for training. 
    optimizer : torch.optim.Optimizer
        Optimizer for training.
    scheduler : torch.optim.lr_scheduler.LRScheduler, optional
        Scheduler for learning rate adjustment.
    validator : validator.Validator, optional
        Validator for model evaluation during training.
    publisher : progress.TrainingProgressPublisher, optional
        Publisher for training progress.
    init_param_filepath : pathlib.Path, optional
        Path to initialize model parameters.
    num_gpu : int, optional
        Number of GPUs to use for training, by default 1.
    debug : bool, optional
        Debug mode for training, by default False.
    """

    def __init__(
            self,
            epochs: int,
            model: nn.Module,
            lossfn: nn.Module,
            optimizer: torch.optim.Optimizer,
            scheduler: typing.Optional[torch.optim.lr_scheduler.LRScheduler] = None,
            validator: typing.Optional[validator.Validator] = None,
            publisher: typing.Optional[transfer.DataPublisher] = None,
            init_param_filepath: typing.Optional[pathlib.Path] = None,
            num_gpu: int = 1,
            debug: bool = False
    ):
        if num_gpu > 0 and not torch.cuda.is_available():
            warnings.warn("GPU usage was specified but no GPU is available. Falling back to CPU mode.", RuntimeWarning)
            num_gpu = 0

        if num_gpu > torch.cuda.device_count():
            warnings.warn(f"Requested number of GPUs ({num_gpu}) exceeds available GPUs ({torch.cuda.device_count()}). Using maximum available GPUs.", RuntimeWarning)
            num_gpu = torch.cuda.device_count()

        self.epochs = epochs
        self.model = model
        self.lossfn = lossfn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.validator = validator
        self.publisher = publisher
        self.init_param_filepath = init_param_filepath
        self.num_gpu = num_gpu
        self.debug = debug

    def train(self, dataloader: torch.utils.data.DataLoader) -> None:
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
        """
        self._setup()

        try:
            for epoch in range(1, self.epochs + 1):
                loss = self._train(dataloader)
                if self.validator is not None:
                    result = self.validator.validate(self.model, self.lossfn)

                    if result.should_stop:
                        return
                            
                    self._publish_progress(epoch, loss, result)
                else:
                    self._publish_progress(epoch, loss)

                if self.scheduler is not None:
                    self.scheduler.step()
        finally:
            # Clean up resources
            gc.collect()  # garbage collection
            functions.release_gpu_cache()  # free GPU memory
    
    def save(self, filepath: str | pathlib.Path) -> None:
        """
        Save the model parameters to a file.
        
        Parameters
        ----------
        filepath : str | pathlib.Path
            Path to save the model parameters
        """
        if isinstance(filepath, str):
            filepath = pathlib.Path(filepath)

        if not filepath.parent.exists():
            filepath.parent.mkdir(parents=True, exist_ok=True)

        weights.save_weight(self.model, str(filepath))

    def _setup(self) -> None:
        """
        Set up the model and training environment.
        
        This method handles:
        - GPU setup
        - Model initialization
        - Training mode setting
        - Performance optimizations
        """
        if self.num_gpu > 0:
            self.model = functions.try_gpu(self.model)

        if self.init_param_filepath is not None:
            if not self.init_param_filepath.exists():
                raise FileNotFoundError(f"Initial parameter file not found: {self.init_param_filepath}")

            # Load initial model weights from the specified file
            weights.load_weight(self.model, str(self.init_param_filepath))

        else:
            # Initialize model weights if no initial parameters are provided
            weights.init_weight(self.model)

        # sets the module in training mode
        self.model.train(True)

        # pytorch official documentation:
        #   [https://pytorch.org/docs/stable/backends.html#torch.backends.cudnn.benchmark]
        #     > A bool that, if True, causes cuDNN to benchmark
        #     > multiple convolution algorithms and select the fastest.
        torch.backends.cudnn.benchmark = True

        if self.debug:
            # Context-manager that sets the anomaly detection for the autograd engine on or off.
            torch.autograd.set_detect_anomaly(True)

    @abc.abstractmethod
    def _train(self, dataloader: torch.utils.data.DataLoader) -> np.floating:
        """
        Perform one epoch of training.
        
        This method should be implemented by derived classes to define
        the specific training logic for different types of models.
        
        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            DataLoader for training data
            
        Returns
        -------
        np.floating
            Average loss for the epoch
        """
        ...

    @abc.abstractmethod
    def _publish_progress(self, epoch: int, loss: float, validation_result: typing.Optional[validator.ValidationResult] = None) -> None:
        """
        Publish training progress.
        
        This method should be implemented by derived classes to define
        how training progress is published for different types of models.
        
        Parameters
        ----------
        epoch : int
            Current epoch number
        loss : float
            Training loss for the current epoch
        validation_result : ValidationResult, optional
            Results from validation if available
        """
        ...


class SemanticSegmentationTrainer(Trainer):
    """
    Trainer class specifically for semantic segmentation models.
    
    This class implements the training logic specific to semantic
    segmentation tasks, including proper handling of image and label
    data, and appropriate progress reporting.

    Parameters
    ----------
    epochs : int
        Number of epochs to train the model.
    model : torch.nn.Module
        Semantic segmentation model to train.
    lossfn : torch.nn.Module
        Loss function for training. 
    optimizer : torch.optim.Optimizer
        Optimizer for training.
    scheduler : torch.optim.lr_scheduler.LRScheduler, optional
        Scheduler for learning rate adjustment.
    validator : validator.Validator, optional
        Validator for model evaluation during training.
    publisher : progress.TrainingProgressPublisher, optional
        Publisher for training progress.
    init_param_filepath : pathlib.Path, optional
        Path to initialize model parameters.
    num_gpu : int, optional
        Number of GPUs to use for training, by default 1.
    debug : bool, optional
        Debug mode for training, by default False.
    """

    @typing.override
    def _train(self, dataloader: torch.utils.data.DataLoader) -> np.floating:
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
                image = functions.try_gpu(image)
                label = functions.try_gpu(label)

            # Instances of autocast serve as context managers or decorators
            # that allow regions of your script to run in mixed precision.
            with torch.autocast(device_type="cuda"):
                res = self.model(image)
                loss = self.lossfn(res, label)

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

        return np.mean(losses)

    @typing.override
    def _publish_progress(self, epoch: int, loss: float, validation_result: typing.Optional[validator.ValidationResult] = None) -> None:
        """
        Publish training progress for semantic segmentation.
        
        Parameters
        ----------
        epoch : int
            Current epoch number
        loss : float
            Training loss for the current epoch
        validation_result : ValidationResult, optional
            Results from validation if available
        """
        if self.publisher is None:
            return

        progress_data = {
            "[training] epoch": epoch,
            "[training] loss": loss
        }

        if validation_result is not None:
            progress_data.update(validation_result.to_dict())

        header = transfer.PacketHeader(
            name="training_progress",
            seq_no=epoch-1,
            last_seq_no=self.epochs -1,
            partial=True
        )

        data = DataFramePacketData.from_dict(progress_data)
        packet = transfer.Packet(header=header, data=data)
        self.publisher.publish(packet)


class ImageClassificationTrainer(Trainer):
    """
    Trainer class specifically for image classification models.
    
    This class implements the training logic specific to image
    classification tasks, including proper handling of image and label
    data, and appropriate progress reporting.

    Parameters
    ----------
    epochs : int
        Number of epochs to train the model.
    model : torch.nn.Module
        Image classification model to train.
    lossfn : torch.nn.Module
        Loss function for training. 
    optimizer : torch.optim.Optimizer
        Optimizer for training.
    scheduler : torch.optim.lr_scheduler.LRScheduler, optional
        Scheduler for learning rate adjustment.
    validator : validator.Validator, optional
        Validator for model evaluation during training.
    publisher : progress.TrainingProgressPublisher, optional
        Publisher for training progress.
    init_param_filepath : pathlib.Path, optional
        Path to initialize model parameters.
    num_gpu : int, optional
        Number of GPUs to use for training, by default 1.
    debug : bool, optional
        Debug mode for training, by default False.
    """

    @typing.override
    def _train(self, dataloader: torch.utils.data.DataLoader) -> np.floating:
        """
        Perform one epoch of image classification training.
        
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
        scaler = torch.amp.GradScaler()
        losses = np.zeros((len(dataloader),))
        correct = 0
        total = 0

        for idx, data in enumerate(dataloader, 0):
            self.optimizer.zero_grad()
            images, labels = data

            if self.num_gpu > 0:
                images = functions.try_gpu(images)
                labels = functions.try_gpu(labels)

            with torch.autocast(device_type="cuda"):
                outputs = self.model(images)
                loss = self.lossfn(outputs, labels)

            scaler.scale(loss).backward()
            scaler.step(self.optimizer)
            scaler.update()

            # Calculate accuracy
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            losses[idx] = loss.data.cpu().numpy()

        # Calculate average loss and accuracy
        avg_loss = np.mean(losses)
        accuracy = 100 * correct / total

        # Store accuracy for progress reporting
        self._last_accuracy = accuracy

        return avg_loss

    @typing.override
    def _publish_progress(self, epoch: int, loss: float, validation_result: typing.Optional[validator.ValidationResult] = None) -> None:
        """
        Publish training progress for image classification.
        
        Parameters
        ----------
        epoch : int
            Current epoch number
        loss : float
            Training loss for the current epoch
        validation_result : ValidationResult, optional
            Results from validation if available
        """

        if self.publisher is None:
            return
    
        progress_data = {
            "[training] epoch": epoch,
            "[training] loss": loss,
            "[training] accuracy": self._last_accuracy,
        }

        if validation_result is not None:
            progress_data.update(validation_result.to_dict())

        header = transfer.PacketHeader(
            name="training_progress",
            seq_no=epoch-1,
            last_seq_no=self.epochs -1,
            partial=True
        )

        data = DataFramePacketData.from_dict(progress_data)
        packet = transfer.Packet(header=header, data=data)
        self.publisher.publish(packet)
