"""
Prediction module for model inference.

This module provides base classes for model prediction and specific implementations
for different types of tasks (e.g., semantic segmentation, image classification).
"""

import abc
import dataclasses
import typing

import numpy as np
import numpy.typing as npt
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.v2 as v2

from ..functions import functions
from ..trainer.progress import ProgressPublisher


InputT = typing.TypeVar('InputT')
PredictionT = typing.TypeVar('PredictionT')


@dataclasses.dataclass
class PredictionResult(typing.Generic[InputT, PredictionT]):
    """
    Container class for prediction results.
    
    This class holds both the input data and its corresponding prediction,
    making it easy to maintain the relationship between inputs and outputs.

    Parameters
    ----------
    input : InputT
        Original input data
    prediction : PredictionT
        Model's prediction result
    """
    input: InputT
    prediction: PredictionT


class Predictor(abc.ABC):
    """
    Abstract base class for model prediction.
    
    This class defines the interface and common functionality for predicting
    using different types of models. Specific implementations should inherit from
    this class and override the necessary methods.

    Parameters
    ----------
    model : nn.Module
        Model to use for prediction
    publisher : ProgressPublisher, optional
        Progress publisher for prediction progress
    """

    def __init__(
        self, 
        model: nn.Module,
        publisher: typing.Optional[ProgressPublisher] = None
    ) -> None:
        self.model = model
        self.publisher = publisher

    def predict(self, dataloader: torch.utils.data.DataLoader) -> list[PredictionResult[npt.NDArray[np.uint8], npt.NDArray[np.float32]]]:
        """
        Perform prediction on input data.
        
        Parameters
        ----------
        dataloader : torch.utils.data.DataLoader
            DataLoader containing input data
            
        Returns
        -------
        list[PredictionResult[NDArray[uint8], NDArray[float32]]]
            List of prediction results, each containing input and its prediction
        """
        self.model.eval()
        with torch.no_grad():
            results = [self._predict(src) for src in dataloader]
        return results

    @abc.abstractmethod
    def _predict(self, src: npt.NDArray[np.uint8]) -> PredictionResult[npt.NDArray[np.uint8], npt.NDArray[np.float32]]:
        """
        Perform prediction on a single input.
        
        Parameters
        ----------
        src : npt.NDArray[np.uint8]
            Input data
            
        Returns
        -------
        PredictionResult[NDArray[uint8], NDArray[float32]]
            Prediction result containing input and its prediction
        """
        pass

    @abc.abstractmethod
    def _publish_progress(self, num: int) -> None:
        """
        Publish prediction progress.
        
        Parameters
        ----------
        num : int
            Number of processed items
        """
        pass


class SemanticSegmentationPredictor(Predictor):
    """
    Predictor class specifically for semantic segmentation models.
    
    This class implements prediction logic specific to semantic
    segmentation tasks, including proper handling of image data
    and appropriate result formatting.

    Parameters
    ----------
    model : nn.Module
        Semantic segmentation model for prediction
    publisher : ProgressPublisher, optional
        Progress publisher for prediction progress
    """

    def __init__(
        self,
        model: nn.Module,
        publisher: typing.Optional[ProgressPublisher] = None
    ) -> None:
        super().__init__(model, publisher)

    @typing.override
    def _predict(self, src: npt.NDArray[np.uint8]) -> PredictionResult[npt.NDArray[np.uint8], npt.NDArray[np.float32]]:
        """
        Perform semantic segmentation prediction.
        
        Parameters
        ----------
        src : npt.NDArray[np.uint8]
            Input image
            
        Returns
        -------
        PredictionResult[NDArray[uint8], NDArray[float32]]
            Prediction result containing input image and segmentation mask
        """
        expanded = src[torch.newaxis, :, :, :]
        tensor = functions.try_gpu(expanded)
        prob = F.softmax(self.model(tensor).detach(), dim=1)
        prediction = prob.squeeze().cpu().numpy().transpose(1, 2, 0)
        return PredictionResult(input=src, prediction=prediction)


class ImageClassificationPredictor(Predictor):
    """
    Predictor class specifically for image classification models.
    
    This class implements prediction logic specific to image
    classification tasks, including proper handling of image data
    and appropriate result formatting.

    Parameters
    ----------
    model : nn.Module
        Image classification model for prediction
    publisher : ProgressPublisher, optional
        Progress publisher for prediction progress
    """

    def __init__(
        self,
        model: nn.Module,
        publisher: typing.Optional[ProgressPublisher] = None
    ) -> None:
        super().__init__(model, publisher)

    @typing.override
    def _predict(self, src: npt.NDArray[np.uint8]) -> PredictionResult[npt.NDArray[np.uint8], npt.NDArray[np.float32]]:
        """
        Perform image classification prediction.
        
        Parameters
        ----------
        src : npt.NDArray[np.uint8]
            Input image
            
        Returns
        -------
        PredictionResult[NDArray[uint8], NDArray[float32]]
            Prediction result containing input image and class probabilities
        """
        expanded = src[torch.newaxis, :, :, :]
        tensor = functions.try_gpu(expanded)
        prob = F.softmax(self.model(tensor).detach(), dim=1)
        prediction = prob.squeeze().cpu().numpy()
        return PredictionResult(input=src, prediction=prediction)

