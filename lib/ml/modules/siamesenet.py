"""
Siamese Network implementation using DeepLabv3+ as backbone.

This module provides a Siamese Network architecture that uses DeepLabv3+ as its backbone
for feature extraction. It includes attention mechanisms for feature comparison and
a classifier for final prediction.
"""

import torch
import torch.nn as nn
from .deeplabv3plus import DeepLabV3Plus


class SiameseNetwork(nn.Module):
    """
    Siamese Network with DeepLabv3+ backbone.
    
    This network takes two input images, extracts features using a shared backbone,
    compares the features using attention mechanisms, and produces a segmentation map
    indicating the differences between the inputs.

    Parameters
    ----------
    backbone : nn.Module
        The backbone network for feature extraction (e.g., DeepLabv3+)
    num_class : int
        Number of output classes for segmentation
    """

    def __init__(self, backbone: nn.Module, num_class: int):
        super().__init__()
        self.backbone = backbone
        backbone_channels = self._get_backbone_channels(backbone)
        self.attention = nn.MultiheadAttention(backbone_channels, num_heads=8)
        self.classifier = nn.Sequential(
            nn.Conv2d(backbone_channels, backbone_channels//2, 3, padding=1),
            nn.BatchNorm2d(backbone_channels//2),
            nn.ReLU(),
            nn.Conv2d(backbone_channels//2, num_class, 1)
        )
    
    def forward(self, x1: torch.Tensor, x2: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of the network.
        
        Parameters
        ----------
        x1 : torch.Tensor
            First input image
        x2 : torch.Tensor
            Second input image
            
        Returns
        -------
        torch.Tensor
            Segmentation map indicating differences between inputs
        """
        f1 = self.backbone(x1)
        f2 = self.backbone(x2)
        
        # compare features using attention mechanism
        f1_att, f2_att = self.attention(f1, f2, f2)
        diff = torch.abs(f1_att - f2_att)
        
        return self.classifier(diff)

    def _get_backbone_channels(self, backbone: nn.Module) -> int:
        """
        Get the number of output channels from the backbone.
        
        Parameters
        ----------
        backbone : nn.Module
            The backbone network
            
        Returns
        -------
        int
            Number of output channels
            
        Raises
        ------
        ValueError
            If the backbone is not a supported type
        """
        if isinstance(backbone, DeepLabV3Plus):
            # The output channel number of the encoder part of DeepLabv3+ is 2048
            return 2048
        else:
            raise ValueError(f"Unsupported backbone type: {type(backbone)}")
