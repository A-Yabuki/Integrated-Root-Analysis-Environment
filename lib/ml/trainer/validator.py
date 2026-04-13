"""
Validation module for model evaluation during training.

This module provides classes for validating model performance during training.
It supports different types of validation strategies and metrics calculation
through the Strategy pattern.
"""

import abc
import typing

import numpy as np
import torch
from torch import nn

from ...logic.metrics import MultiClassConfusionMatrix
from ..functions import functions


class ValidationResult(abc.ABC):
    """
    Abstract base class for validation results.
    
    This class defines the interface for storing and converting validation
    results to a dictionary format for progress tracking.
    """

    def __init__(self, loss: float, should_stop: bool = False) -> None:
        self.loss = loss
        self.should_stop = should_stop

    @abc.abstractmethod
    def to_dict(self) -> dict[str, object]:
        """
        Convert validation results to a dictionary format.
        
        Returns
        -------
        dict[str, object]
            Dictionary containing validation metrics with their values.
        """


class SemanticSegmentationValidationResult(ValidationResult):
    """
    Validation result for semantic segmentation tasks.
    
    This class stores and provides access to various metrics specific to
    semantic segmentation evaluation.

    Parameters
    ----------
    loss : float
        Validation loss value
    matrix : MultiClassConfusionMatrix
        Confusion matrix containing per-class metrics
    """

    def __init__(self, loss: float, matrix: MultiClassConfusionMatrix, should_stop: bool = False) -> None:
        super().__init__(loss, should_stop)
        self.matrix = matrix

    @typing.override
    def to_dict(self) -> dict[str, object]:
        """
        Convert semantic segmentation validation results to a dictionary.
        
        Calculates various metrics from the confusion matrix and returns them
        in a dictionary format.

        Returns
        -------
        dict[str, object]
            Dictionary containing validation metrics including loss, accuracy,
            recall, precision, F1 score, Dice coefficient, mean IoU, and
            Matthews correlation coefficient.
        """
        matrix = self.matrix.get_micro_average_confusion_matrix()
        return {
            "[validation] loss": self.loss,
            "[validation] accuracy": matrix.accuracy,
            "[validation] recall": matrix.recall,
            "[validation] precision": matrix.precision,
            "[validation] f1": matrix.f1_score,
            "[validation] dice": matrix.dice_coef,
            "[validation] meanIoU": matrix.jaccard_coef,
            "[validation] mcc": matrix.matthews_correlation_coef,
        }


class ImageClassificationValidationResult(ValidationResult):
    """
    Validation result for image classification tasks.
    
    This class stores and provides access to various metrics specific to
    image classification evaluation.

    Parameters
    ----------
    loss : float
        Validation loss value
    accuracy : float
        Classification accuracy (percentage)
    matrix : MultiClassConfusionMatrix
        Confusion matrix containing per-class metrics
    """

    def __init__(self, loss: float, accuracy: float, matrix: MultiClassConfusionMatrix, should_stop: bool = False) -> None:
        super().__init__(loss, should_stop)
        self.accuracy = accuracy
        self.matrix = matrix

    @typing.override
    def to_dict(self) -> dict[str, object]:
        """
        Convert image classification validation results to a dictionary.
        
        Calculates various metrics from the confusion matrix and returns them
        in a dictionary format.

        Returns
        -------
        dict[str, object]
            Dictionary containing validation metrics including loss, accuracy,
            per-class precision, recall, and F1 score.
        """
        matrix = self.matrix.get_micro_average_confusion_matrix()
        return {
            "[validation] loss": self.loss,
            "[validation] accuracy": self.accuracy,
            "[validation] precision": matrix.precision,
            "[validation] recall": matrix.recall,
            "[validation] f1": matrix.f1_score,
        }


class Validator(abc.ABC):
    """
    Abstract base class for model validators.
    
    This class defines the interface for validating model performance
    during training.

    Parameters
    ----------
    dataloader : torch.utils.data.DataLoader
        DataLoader containing validation dataset
    """

    def __init__(self, dataloader: torch.utils.data.DataLoader, early_stapping: typing.Optional[functions.EarlyStopping] = None) -> None:
        self._data = dataloader
        self.early_stopping = early_stapping

    @abc.abstractmethod
    def validate(self, model: nn.Module, lossfn: nn.Module) -> ValidationResult:
        """
        Validate model performance.
        
        Parameters
        ----------
        model : nn.Module
            Model to validate
        lossfn : nn.Module
            Loss function to use for validation
            
        Returns
        -------
        ValidationResult
            Results of the validation
        """

    def stop_early(self, model: nn.Module, loss: float) -> bool:
        if self.early_stopping is None:
            return False
        
        self.early_stopping(loss, model)
        return self.early_stopping.early_stop



class SemanticSegmentationValidator(Validator):
    """
    Validator for semantic segmentation models.
    
    This class implements validation logic specific to semantic segmentation tasks,
    including per-class metrics calculation.

    Parameters
    ----------
    dataloader : torch.utils.data.DataLoader
        DataLoader containing validation dataset
    class_indices : Iterable[int]
        Indices of classes to validate
    early_stapping : functions.EarlyStopping | None, optional
        Early stopping object to stop training when the validation loss does not improve.
    """

    def __init__(
            self,
            dataloader: torch.utils.data.DataLoader,
            class_indices: typing.Iterable[int],
            early_stapping: functions.EarlyStopping | None = None
        ) -> None:
        super().__init__(dataloader, early_stapping)
        self.class_indices = class_indices

    @typing.override
    def validate(self, model: nn.Module, lossfn: nn.Module) -> SemanticSegmentationValidationResult:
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
        if len(self._data) == 0:
            raise ValueError("Dataloader has no data.")

        matrix: MultiClassConfusionMatrix = MultiClassConfusionMatrix(self.class_indices)
        losses = np.zeros((len(self._data),))
        model.eval()

        with torch.no_grad():
            for idx, data in enumerate(self._data, 0):
                inputs, labels = data
                inputs = functions.try_gpu(inputs).requires_grad_(False)
                labels = functions.try_gpu(labels).requires_grad_(False)

                outputs = model(inputs).detach()
                loss = lossfn(outputs, labels).detach()

                loss_val = loss.data.cpu().numpy()
                losses[idx] = loss_val

                prediction = outputs.argmax(1).squeeze().data.cpu().numpy()
                actual = labels.squeeze().data.cpu().numpy()
                matrix.add(prediction, actual)

        mean_loss = np.mean(losses)
        should_stop = self.stop_early(mean_loss, model)
        return SemanticSegmentationValidationResult(mean_loss, matrix, should_stop)


class ImageClassificationValidator(Validator):
    """
    Validator for image classification models.
    
    This class implements validation logic specific to image classification tasks,
    including accuracy calculation and confusion matrix generation.

    Parameters
    ----------
    dataloader : torch.utils.data.DataLoader
        DataLoader containing validation dataset
    class_indices : Iterable[int]
        Indices of classes to validate
    early_stapping : functions.EarlyStopping | None, optional
        Early stopping object to stop training when the validation loss does not improve.
    """

    def __init__(
            self,
            dataloader: torch.utils.data.DataLoader,
            class_indices: typing.Iterable[int],
            early_stapping: functions.EarlyStopping | None = None
        ) -> None:

        super().__init__(dataloader, early_stapping)
        self.class_indices = class_indices

    @typing.override
    def validate(self, model: nn.Module, lossfn: nn.Module) -> ImageClassificationValidationResult:
        """
        Validate image classification model performance.
        
        Performs forward pass on validation data and calculates various metrics
        including accuracy and confusion matrix.

        Parameters
        ----------
        model : nn.Module
            Image classification model to validate
        lossfn : nn.Module
            Loss function to use for validation
            
        Returns
        -------
        ImageClassificationValidationResult
            Validation results including loss, accuracy, and confusion matrix
            
        Raises
        ------
        ValueError
            If validation dataloader is empty
        """
        if len(self._data) == 0:
            raise ValueError("Dataloader has no data.")

        matrix: MultiClassConfusionMatrix = MultiClassConfusionMatrix(self.class_indices)
        losses = np.zeros((len(self._data),))
        correct = 0
        total = 0
        model.eval()

        with torch.no_grad():
            for idx, data in enumerate(self._data, 0):
                inputs, labels = data
                inputs = functions.try_gpu(inputs).requires_grad_(False)
                labels = functions.try_gpu(labels).requires_grad_(False)

                outputs = model(inputs).detach()
                loss = lossfn(outputs, labels).detach()

                loss_val = loss.data.cpu().numpy()
                losses[idx] = loss_val

                # Calculate accuracy
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

                # Update confusion matrix
                prediction = predicted.cpu().numpy()
                actual = labels.cpu().numpy()
                matrix.add(prediction, actual)

        mean_loss = np.mean(losses)
        accuracy = 100 * correct / total
        should_stop = self.stop_early(mean_loss, model)
        return ImageClassificationValidationResult(mean_loss, accuracy, matrix, should_stop)
