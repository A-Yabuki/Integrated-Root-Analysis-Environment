from typing import Any

import torch
import torch.nn as nn


class SeparableConv2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: str | int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        bias: bool = False,
        padding_mode: str = "zeros",
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        """
        Separable Convolution 2D

        This layer performs a depthwise convolution that acts separately on channels,
        followed by a pointwise convolution that mixes channels.

        Parameters
        ----------
        in_channels: int
            Number of channels in the input image
        out_channels: int
            Number of channels produced by convolution
        kernel_size: int | tuple[int, int]
            Size of convolving kernel
        stride: int | tuple[int, int]
            Stride of convolution. Default: 1
        padding: str | int | tuple[int, int]
            Padding added to all four sides of the input. Default: 0
        dilation: int | tuple[int, int]
            Spacing between kernel elements. Default: 1
        bias: bool
            If ``True``, adds a learnable bias to the output. Default: ``True``
        padding_mode: str
        device: Any
        dtype: Any
        """
        super(SeparableConv2d, self).__init__()

        self.depth_wise_conv = nn.Conv2d(
            in_channels,
            in_channels,
            kernel_size=kernel_size,
            stride=stride,
            padding=padding,
            dilation=dilation,
            groups=in_channels,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )

        self.point_wise_conv = nn.Conv2d(
            in_channels,
            out_channels,
            kernel_size=1,
            stride=1,
            padding=0,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def forward(self, in_: torch.Tensor) -> torch.Tensor:
        out_ = self.depth_wise_conv(in_)
        out_ = self.point_wise_conv(out_)
        return out_


class ConvTransposePixelShuffle2d(nn.Module):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int] = 1,
        padding: str | int | tuple[int, int] = 0,
        dilation: int | tuple[int, int] = 1,
        bias: bool = False,
        padding_mode: str = "zeros",
        device: Any = None,
        dtype: Any = None,
    ) -> None:
        """
        Upsample with Pixel Shuffle

        Parameters
        ----------
        in_channels: int
            Number of channels in the input image
        out_channels: int
            Number of channels produced by convolution
        kernel_size: int | tuple[int, int]
            Size of convolving kernel
        stride: int | tuple[int, int]
            Stride of convolution. Default: 1
        padding: str | int | tuple[int, int]
            Padding added to all four sides of the input. Default: 0
        dilation: int | tuple[int, int]
            Spacing between kernel elements. Default: 1
        bias: bool
            If ``True``, adds a learnable bias to the output. Default: ``True``
        padding_mode: str
        device: Any
        dtype: Any
        """

        super(ConvTransposePixelShuffle2d, self).__init__()

        self.conv = nn.Conv2d(
            in_channels,
            out_channels * (stride**2),
            kernel_size=kernel_size,
            stride=1,
            padding=padding,
            bias=bias,
            dilation=dilation,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )

        self.pxshuf = nn.modules.PixelShuffle(stride)

    def forward(self, in_):
        out_ = self.pxshuf(self.conv(in_))
        return out_
