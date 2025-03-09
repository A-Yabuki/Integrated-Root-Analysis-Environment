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

    def __init__(self):
        pass

    @abc.abstractmethod
    def to_dict(self) -> typing.Dict[str, object]:
        """
        Convert validation results to a dictionary format.
        
        Returns
        -------
        Dict[str, object]
            Dictionary containing validation metrics with their values.
        """
        pass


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

    def __init__(self, loss: float, matrix: MultiClassConfusionMatrix):
        super().__init__()
        self.loss = loss
        self.matrix = matrix

    @typing.override
    def to_dict(self) -> typing.Dict[str, object]:
        """
        Convert semantic segmentation validation results to a dictionary.
        
        Calculates various metrics from the confusion matrix and returns them
        in a dictionary format.

        Returns
        -------
        Dict[str, object]
            Dictionary containing validation metrics including loss, accuracy,
            recall, precision, F1 score, Dice coefficient, mean IoU, and
            Matthews correlation coefficient.
        """
        matrix = self.matrix.get_macro_confusion_matrix()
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

    def __init__(self, dataloader: torch.utils.data.DataLoader) -> None:
        self._data = dataloader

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
        pass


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
    """

    def __init__(self, dataloader: torch.utils.data.DataLoader, class_indices: typing.Iterable[int]) -> None:
        super().__init__(dataloader)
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

                loss_val = loss.data.to('cpu').numpy()
                losses[idx] = loss_val

                prediction = outputs.argmax(1).squeeze().data.to('cpu').numpy()
                actual = labels.squeeze().data.to('cpu').numpy()
                matrix.add(prediction, actual)

        mean_loss = np.mean(losses)
        return SemanticSegmentationValidationResult(mean_loss, matrix)
