"""
DeepLabV3+ implementation with support for multiple backbones.

This module provides the DeepLabV3+ architecture with support for different
backbone networks (Xception, ResNet50, ResNet101). The architecture includes
an encoder backbone, ASPP module, and decoder for semantic segmentation.
"""

import torch
import torch.nn as nn
import torchvision.models as models
from enum import Enum

from .poolings import KernelSharingAtrousSpatialPyramidPooling2d
from .convolutions import SeparableConv2d, ConvTransposePixelShuffle2d
from .normalizations import get_norm2d
from .activations import get_act
from .xception import Xception
from ..utils.functions import safe_cat


class BackboneType(Enum):
    """
    Supported backbone types for DeepLabV3+.
    """
    XCEPTION = "xception"
    RESNET50 = "resnet50"
    RESNET101 = "resnet101"


class DeepLabV3Plus(nn.Module):
    """
    DeepLabV3+ architecture for semantic segmentation.
    
    This implementation supports multiple backbone networks and includes
    the ASPP module and decoder components.

    Below are modified from the original implementation.
        * ASPP Layer
            replaced to share their kernels to reduce calculation cost.
    
        * Upsampling Layer
            replaced to pixel shuffle to avoid well-known deconvolution problem.

    Parameters
    ----------
    num_class : int
        Number of output classes
    backbone_type : BackboneType or str
        Type of backbone network to use
    mid_layers : int
        Number of middle flow layers (for Xception backbone)
    mid_stride : int
        Stride for middle flow (for Xception backbone)
    normalization : str
        Type of normalization to use
    activation : str
        Type of activation function to use
    pretrained_backbone : bool
        Whether to use pretrained backbone weights
    """

    def __init__(
        self,
        num_class: int,
        backbone_type: BackboneType | str = BackboneType.XCEPTION,
        mid_layers: int = 16,
        mid_stride: int = 16,
        normalization: str = "instance",
        activation: str = "relu",
        pretrained_backbone: bool = False
    ) -> None:
        super().__init__()

        if isinstance(backbone_type, str):
            backbone_type = BackboneType(backbone_type.lower())

        # Set the output channels of the backbone and ASPP
        if backbone_type == BackboneType.XCEPTION:
            self.backbone = Xception(
                mid_layers=mid_layers,
                mid_stride=mid_stride,
                normalization=normalization,
                activation=activation,
                return_branch=True
            )
            backbone_out_channels = 2048
            low_level_channels = 48
        elif backbone_type == BackboneType.RESNET50:
            self.backbone = self._create_resnet_backbone(
                models.resnet50(pretrained=pretrained_backbone)
            )
            backbone_out_channels = 2048
            low_level_channels = 256
        elif backbone_type == BackboneType.RESNET101:
            self.backbone = self._create_resnet_backbone(
                models.resnet101(pretrained=pretrained_backbone)
            )
            backbone_out_channels = 2048
            low_level_channels = 256
        else:
            raise ValueError(f"Unsupported backbone type: {backbone_type}")

        # ASPP module
        self.aspp = KernelSharingAtrousSpatialPyramidPooling2d(
            backbone_out_channels, 256,
            kernel_size=3, stride=1,
            dilations=(6, 12, 18)
        )

        # Decoder
        self.decoder_conv1 = ConvTransposePixelShuffle2d(
            256, 256,
            kernel_size=1, stride=4,
            padding=0
        )

        self.additional_conv = self._AdditionalConvBlock(
            256 + low_level_channels, 256,
            normalization=normalization,
            activation=activation
        )

        self.output_conv = ConvTransposePixelShuffle2d(
            256, num_class,
            kernel_size=1,
            stride=mid_stride//4,
            padding=0
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass of DeepLabV3+.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape [B, C, H, W]

        Returns
        -------
        torch.Tensor
            Segmentation output of shape [B, num_class, H, W]
        """
        # Encoder
        features, low_level_features = self.backbone(x)
        
        # ASPP
        features = self.aspp(features)
        
        # Decoder
        features = self.decoder_conv1(features)
        # Under autocast, conv paths may be fp16 while InstanceNorm branches stay fp32; torch.cat requires one dtype.
        features = safe_cat((features, low_level_features), dim=1)
        features = self.additional_conv(features)
        
        # Output
        out = self.output_conv(features)
        return out

    @staticmethod
    def _create_resnet_backbone(resnet: nn.Module) -> nn.Module:
        """
        Modify ResNet for use as DeepLabV3+ backbone.
        
        Parameters
        ----------
        resnet : nn.Module
            Base ResNet model
            
        Returns
        -------
        nn.Module
            Modified ResNet for DeepLabV3+
        """
        class ResNetBackbone(nn.Module):
            def __init__(self, base_model: nn.Module):
                super().__init__()
                self.layer0 = nn.Sequential(
                    base_model.conv1,
                    base_model.bn1,
                    base_model.relu,
                    base_model.maxpool
                )
                self.layer1 = base_model.layer1
                self.layer2 = base_model.layer2
                self.layer3 = base_model.layer3
                self.layer4 = base_model.layer4

            def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
                x = self.layer0(x)
                low_level_feat = self.layer1(x)
                x = self.layer2(low_level_feat)
                x = self.layer3(x)
                x = self.layer4(x)
                return x, low_level_feat

        return ResNetBackbone(resnet)

    class _AdditionalConvBlock(nn.Module):
        """
        Additional convolution block used in the decoder.
        
        This block applies two separable convolutions with normalization
        and activation.
        """
        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            normalization: str,
            activation: str
        ):
            super().__init__()

            self.conv1 = SeparableConv2d(
                in_channels, out_channels,
                kernel_size=3, padding=1,
                stride=1, bias=False
            )
            self.conv2 = SeparableConv2d(
                out_channels, out_channels,
                kernel_size=3, padding=1,
                stride=1, bias=False
            )
            
            self.bn1 = get_norm2d(normalization, out_channels)
            self.bn2 = get_norm2d(normalization, out_channels)
            self.act1 = get_act(activation)
            self.act2 = get_act(activation)
            
        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.act1(self.bn1(self.conv1(x)))
            x = self.act2(self.bn2(self.conv2(x)))
            return x
