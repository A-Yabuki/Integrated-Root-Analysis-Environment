"""
DeepLabV3+ implementation with support for multiple backbones.

This module provides the DeepLabV3+ architecture with support for different
backbone networks (Xception, ResNet50, ResNet101). The architecture includes
an encoder backbone, ASPP module, and decoder for semantic segmentation.
"""

from enum import Enum

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.models as models

from rootstats.ml.modules.activations import get_act
from rootstats.ml.modules.convolutions import SeparableConv2d
from rootstats.ml.modules.normalizations import get_norm2d
from rootstats.ml.modules.poolings import (
    AtrousSpatialPyramidPooling2d,
    KernelSharingAtrousSpatialPyramidPooling2d,
)
from rootstats.ml.modules.xception import Xception
from rootstats.ml.utils.functions import safe_cat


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

    The decoder uses bilinear interpolation followed by convolution, matching
    the spatial behavior of the reference DeepLabV3+ design.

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
    context_module:
        Multi-scale context implementation, ``"aspp"`` or ``"ksaspp"``.
    """

    def __init__(
        self,
        num_class: int,
        backbone_type: BackboneType | str = BackboneType.XCEPTION,
        mid_layers: int = 16,
        mid_stride: int = 16,
        normalization: str = "group",
        activation: str = "relu",
        pretrained_backbone: bool = False,
        context_module: str = "aspp",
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
                return_branch=True,
            )
            backbone_out_channels = 2048
            low_level_channels = 48
            backbone_output_stride = mid_stride
        elif backbone_type == BackboneType.RESNET50:
            weights = models.ResNet50_Weights.DEFAULT if pretrained_backbone else None
            base_model = models.resnet50(weights=weights, replace_stride_with_dilation=[False, True, True])
            self.backbone = self._create_resnet_backbone(base_model)
            backbone_out_channels = 2048
            low_level_channels = 256
            backbone_output_stride = 8
        elif backbone_type == BackboneType.RESNET101:
            weights = models.ResNet101_Weights.DEFAULT if pretrained_backbone else None
            base_model = models.resnet101(weights=weights, replace_stride_with_dilation=[False, True, True])
            self.backbone = self._create_resnet_backbone(base_model)
            backbone_out_channels = 2048
            low_level_channels = 256
            backbone_output_stride = 8
        else:
            raise ValueError(f"Unsupported backbone type: {backbone_type}")

        # ASPP module
        rate_scale = 16 / backbone_output_stride
        dilation_rates = tuple(max(1, round(rate * rate_scale)) for rate in (6, 12, 18))
        context_modules = {
            "aspp": AtrousSpatialPyramidPooling2d,
            "ksaspp": KernelSharingAtrousSpatialPyramidPooling2d,
        }
        try:
            context_module_type = context_modules[context_module.lower()]
        except KeyError as exc:
            raise ValueError(f"Unsupported DeepLabV3+ context module: {context_module}") from exc
        self.aspp = context_module_type(
            backbone_out_channels,
            256,
            kernel_size=3,
            stride=1,
            dilations=dilation_rates,
            normalization=normalization,
            activation=activation,
        )

        # Decoder
        self.additional_conv = self._AdditionalConvBlock(256 + low_level_channels, 256, normalization=normalization, activation=activation)
        self.output_conv = nn.Conv2d(256, num_class, kernel_size=1)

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
        input_size = x.shape[-2:]

        # Encoder
        features, low_level_features = self.backbone(x)

        # ASPP
        features = self.aspp(features)

        # Decoder
        features = F.interpolate(features, size=low_level_features.shape[-2:], mode="bilinear", align_corners=False)
        features = safe_cat((features, low_level_features), dim=1)
        features = self.additional_conv(features)

        # Output
        out = self.output_conv(features)
        return F.interpolate(out, size=input_size, mode="bilinear", align_corners=False)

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
                self.layer0 = nn.Sequential(base_model.conv1, base_model.bn1, base_model.relu, base_model.maxpool)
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

        def __init__(self, in_channels: int, out_channels: int, normalization: str, activation: str):
            super().__init__()

            self.conv1 = SeparableConv2d(in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False)
            self.conv2 = SeparableConv2d(out_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False)

            self.bn1 = get_norm2d(normalization, out_channels)
            self.bn2 = get_norm2d(normalization, out_channels)
            self.act1 = get_act(activation)
            self.act2 = get_act(activation)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x = self.act1(self.bn1(self.conv1(x)))
            x = self.act2(self.bn2(self.conv2(x)))
            return x
