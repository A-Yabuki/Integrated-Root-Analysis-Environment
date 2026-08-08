"""
Xception backbone implementation.

This module provides the Xception backbone architecture, which consists of
Entry Flow, Middle Flow, and Exit Flow components. It is commonly used as
a feature extractor in various computer vision tasks.
"""

import torch
import torch.nn as nn

from rootstats.ml.modules.activations import get_act
from rootstats.ml.modules.convolutions import SeparableConv2d
from rootstats.ml.modules.normalizations import get_norm2d
from rootstats.ml.utils.functions import get_padding_size


class Xception(nn.Module):
    """
    Xception backbone architecture.

    This class implements the Xception architecture, which is a deep convolutional
    neural network that uses depthwise separable convolutions throughout.

    Parameters
    ----------
    mid_layers : int
        Number of layers in the middle flow
    mid_stride : int
        Stride for the middle flow (8, 16, 32, or 64)
    normalization : str
        Type of normalization layer to use
    activation : str
        Type of activation function to use
    return_branch : bool
        Whether to return the branch output from entry flow.
        This is useful for architectures like DeepLabV3+ that need the branch
        output for decoder features.
    """

    def __init__(
        self,
        mid_layers: int = 16,
        mid_stride: int = 16,
        normalization: str = "instance",
        activation: str = "relu",
        return_branch: bool = False,
    ) -> None:
        super().__init__()
        self.return_branch = return_branch

        if mid_stride not in (8, 16, 32, 64):
            raise ValueError(f"mid_stride must be one of (8, 16, 32, 64), got {mid_stride}")

        # calculate stride
        layer_stride = 1
        conv1_stride = 2
        block_b_stride = 2
        block_c_stride = 2
        layer_stride *= conv1_stride * block_b_stride * block_c_stride

        block_a_stride = min(mid_stride // layer_stride, 2)
        layer_stride *= block_a_stride

        conv2_stride = mid_stride // layer_stride
        layer_stride *= conv2_stride

        # entry flow
        self.entry_flow = self._EntryFlow(
            3,
            32,
            728,
            48,
            mid_stride=mid_stride,
            normalization=normalization,
            activation=activation,
        )

        # middle flow
        self.middle_flow = self._MiddleFlow(728, layer=mid_layers, normalization=normalization, activation=activation)

        # exit flow
        self.exit_flow = self._ExitFlow(728, 1024, 1536, 2048, stride=1, normalization=normalization, activation=activation)

    def forward(self, x: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass through the Xception backbone.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor of shape [B, C, H, W]

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            If return_branch is False:
                Feature tensor of shape [B, 2048, H/16, W/16]
            If return_branch is True:
                Tuple of (feature tensor, branch tensor)
        """
        x, branch = self.entry_flow(x)
        x = self.middle_flow(x)
        x = self.exit_flow(x)

        if self.return_branch:
            return x, branch
        return x

    class _EntryFlow(nn.Module):
        """
        Entry Flow of the Xception Model.

        This module processes the input through the initial layers of Xception,
        including the first convolution and three separable blocks.
        """

        def __init__(
            self,
            in_channels: int,
            mid_channels: int,
            out_channels: int,
            branch_size: int,
            mid_stride: int = 16,
            normalization: str = "instance",
            activation: str = "relu",
        ) -> None:
            super().__init__()

            if mid_stride not in (8, 16, 32, 64):
                raise ValueError("the value of mid_stride must be one of the values (8, 16, 32, 64)")

            layer_stride = 1
            conv1_stride = 2
            block_b_stride = 2
            block_c_stride = 2
            layer_stride *= conv1_stride * block_b_stride * block_c_stride

            block_a_stride = min(mid_stride // layer_stride, 2)
            layer_stride *= block_a_stride

            conv2_stride = mid_stride // layer_stride
            layer_stride *= conv2_stride

            self.conv1 = nn.Conv2d(in_channels, mid_channels, kernel_size=3, stride=conv1_stride, padding=1, bias=False)
            self.norm1 = get_norm2d(normalization, mid_channels)
            self.act1 = get_act(activation)

            self.conv2 = nn.Conv2d(
                mid_channels,
                mid_channels * 2,
                kernel_size=3,
                stride=conv2_stride,
                padding=1,
                bias=False,
            )
            self.norm2 = get_norm2d(normalization, mid_channels * 2)
            self.act2 = get_act(activation)

            self.block_a = Xception._SeparableBlock(
                mid_channels * 2,
                mid_channels * 4,
                kernel_size=3,
                stride=block_a_stride,
                shortcut=True,
                branch=False,
                normalization=normalization,
                activation=activation,
            )

            self.block_b = Xception._SeparableBlock(
                mid_channels * 4,
                mid_channels * 8,
                kernel_size=3,
                stride=block_b_stride,
                shortcut=True,
                branch=False,
                normalization=normalization,
                activation=activation,
            )

            self.block_c = Xception._SeparableBlock(
                mid_channels * 8,
                out_channels,
                kernel_size=3,
                stride=block_c_stride,
                shortcut=True,
                branch=False,
                normalization=normalization,
                activation=activation,
            )

            self.conv_to_decoder = nn.Conv2d(mid_channels * 4, branch_size, kernel_size=1, stride=1, padding=0, bias=False)
            self.decoder_norm = get_norm2d(normalization, branch_size)
            self.decoder_act = get_act(activation)

        def forward(self, in_: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x = self.act1(self.norm1(self.conv1(in_)))
            x = self.act2(self.norm2(self.conv2(x)))
            branch = self.block_a(x)
            mid_ = self.block_b(branch)
            out_ = self.block_c(mid_)
            branch = self.decoder_act(self.decoder_norm(self.conv_to_decoder(branch)))
            return out_, branch

    class _MiddleFlow(nn.Module):
        """
        Middle Flow of the Xception model.

        This module contains multiple separable blocks that process the features
        extracted by the Entry Flow.
        """

        def __init__(
            self,
            channels: int,
            layer: int = 16,
            normalization: str = "instance",
            activation: str = "relu",
        ) -> None:
            super().__init__()

            self.choices = nn.ModuleDict({})

            for i in range(layer):
                self.choices.update(
                    {
                        f"middle{i}": Xception._SeparableBlock(
                            channels,
                            channels,
                            kernel_size=3,
                            shortcut=False,
                            branch=False,
                            normalization=normalization,
                            activation=activation,
                        )
                    }
                )

            self.layer = layer

        def forward(self, in_: torch.Tensor) -> torch.Tensor:
            out_ = in_
            for i in range(self.layer):
                out_ = self.choices[f"middle{i}"](out_)
            return out_

    class _ExitFlow(nn.Module):
        """
        Exit Flow of the Xception model.

        This module processes the final features through separable blocks and
        convolutions to produce the final feature representation.
        """

        def __init__(
            self,
            in_channels: int,
            mid1_channels: int,
            mid2_channels: int,
            out_channels: int,
            stride: int = 1,
            normalization: str = "instance",
            activation: str = "relu",
        ) -> None:
            super().__init__()
            self.block1 = Xception._SeparableBlock(
                in_channels,
                mid1_channels,
                kernel_size=3,
                stride=stride,
                shortcut=True,
                branch=False,
                normalization=normalization,
                activation=activation,
            )

            self.conv1 = SeparableConv2d(mid1_channels, mid2_channels, kernel_size=3, stride=1, padding=1, bias=False)
            self.conv2 = SeparableConv2d(mid2_channels, mid2_channels, kernel_size=3, stride=1, padding=1, bias=False)
            self.conv3 = SeparableConv2d(mid2_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
            self.norm1 = get_norm2d(normalization, mid2_channels)
            self.norm2 = get_norm2d(normalization, mid2_channels)
            self.norm3 = get_norm2d(normalization, out_channels)
            self.act1 = get_act(activation)
            self.act2 = get_act(activation)
            self.act3 = get_act(activation)

        def forward(self, in_: torch.Tensor) -> torch.Tensor:
            out_ = self.block1(in_)
            out_ = self.act1(self.norm1(self.conv1(out_)))
            out_ = self.act2(self.norm2(self.conv2(out_)))
            out_ = self.act3(self.norm3(self.conv3(out_)))
            return out_

    class _SeparableBlock(nn.Module):
        """
        Separable Block used in Xception.

        This module implements a block of separable convolutions with optional
        shortcut connections and branch outputs.
        """

        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            kernel_size: int,
            stride: int | tuple[int, int] = 1,
            shortcut: bool = True,
            branch: bool = False,
            normalization: str = "instance",
            activation: str = "relu",
            mid_channels: int | None = None,
        ):
            super().__init__()

            if mid_channels is None:
                mid_channels = out_channels

            padding_size = get_padding_size(kernel_size)
            self.shortcut = shortcut
            self.branch = branch

            self.conv1 = SeparableConv2d(
                in_channels,
                mid_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding_size,
                bias=False,
            )
            self.conv2 = SeparableConv2d(
                mid_channels,
                mid_channels,
                kernel_size=kernel_size,
                stride=1,
                padding=padding_size,
                bias=False,
            )
            self.conv3 = SeparableConv2d(
                mid_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding_size,
                bias=False,
            )

            self.bn1 = get_norm2d(normalization, mid_channels)
            self.bn2 = get_norm2d(normalization, mid_channels)
            self.bn3 = get_norm2d(normalization, out_channels)

            self.act1 = get_act(activation)
            self.act2 = get_act(activation)
            self.act3 = get_act(activation)

            if self.shortcut:
                self.conv_shortcut = nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False)
                self.shortcut_norm = get_norm2d(normalization, out_channels)

        def forward(self, in_: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            mid_1 = self.act1(self.bn1(self.conv1(in_)))
            mid_2 = self.act2(self.bn2(self.conv2(mid_1)))
            mid_3 = self.act3(self.bn3(self.conv3(mid_2)))

            shortcut = self.shortcut_norm(self.conv_shortcut(in_)) if self.shortcut else in_

            out_ = mid_3 + shortcut
            if self.branch:
                return out_, mid_2

            return out_
