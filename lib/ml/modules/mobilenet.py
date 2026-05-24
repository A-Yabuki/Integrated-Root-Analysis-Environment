"""
MobileNetV3 models used as frozen feature extractors.

This module provides MobileNetV3 models (Small and Large variants) that are used as frozen feature
extractors. The models are pre-trained on ImageNet and only the final classifier layer is modified
for the target task.

References
----------
[1] Howard, A., et al. "Searching for MobileNetV3."
    Proceedings of the IEEE/CVF International Conference on Computer Vision. 2019.
    https://arxiv.org/abs/1905.02244
"""

import torch
import torch.nn as nn
import torchvision.models as models


class MobileNetV3Small(nn.Module):
    """
    MobileNetV3-Small model used as a frozen feature extractor.

    This class implements the MobileNetV3-Small architecture with pre-trained weights.
    All layers except the final classifier are frozen, making it an efficient feature
    extractor for transfer learning.

    Parameters
    ----------
    num_classes : int
        Number of classes for the final classification layer.

    Attributes
    ----------
    model : torchvision.models.MobileNetV3
        The underlying MobileNetV3-Small model with pre-trained weights.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.model = models.mobilenet_v3_small(weights=models.MobileNet_V3_Small_Weights.DEFAULT)
        self.model.classifier[3] = nn.Linear(1024, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, 3, H, W).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, num_classes).
        """
        return self.model(x)


class MobileNetV3Large(nn.Module):
    """
    MobileNetV3-Large model used as a frozen feature extractor.

    This class implements the MobileNetV3-Large architecture with pre-trained weights.
    All layers except the final classifier are frozen, making it an efficient feature
    extractor for transfer learning.

    Parameters
    ----------
    num_classes : int
        Number of classes for the final classification layer.

    Attributes
    ----------
    model : torchvision.models.MobileNetV3
        The underlying MobileNetV3-Large model with pre-trained weights.
    """

    def __init__(self, num_classes: int) -> None:
        super().__init__()
        self.model = models.mobilenet_v3_large(weights=models.MobileNet_V3_Large_Weights.DEFAULT)
        self.model.classifier[3] = nn.Linear(1280, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the model.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape (batch_size, 3, H, W).

        Returns
        -------
        torch.Tensor
            Output tensor of shape (batch_size, num_classes).
        """
        return self.model(x)
