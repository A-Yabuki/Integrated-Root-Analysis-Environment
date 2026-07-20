import typing

import torch
import torch.nn as nn
import torch.nn.functional as F

from rootstats.ml.utils.functions import safe_cat
from rootstats.ml.modules.convolutions import SeparableConv2d


class AtrousSpatialPyramidPooling2d(nn.Module):
    _layer_prefix = "pyramid"

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int],
        dilations: typing.Sequence[int] | typing.Sequence[tuple[int, int]],
        bias: bool = False,
        padding_mode: str = "zeros",
        device: typing.Any = None,
        dtype: typing.Any = None,
    ) -> None:
        """
        Atrous Spatial Pyramid Pooling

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
        dilations: int | tuple[int, int]
            Spacing between kernel elements. Default: 1
        bias: bool
            If ``True``, adds a learnable bias to the output. Default: ``True``
        padding_mode: str
        device: Any
        dtype: Any
        """

        super(AtrousSpatialPyramidPooling2d, self).__init__()

        self.pyramids = nn.ModuleDict()
        self.pyramids.add_module(
            f"{self._layer_prefix}{0}",
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=1,
                stride=1,
                padding=0,
                bias=False,
                device=device,
                dtype=dtype,
            ),
        )

        for i, dilation in enumerate(dilations, start=1):
            self.pyramids.add_module(
                f"{self._layer_prefix}{i}",
                SeparableConv2d(
                    in_channels,
                    out_channels,
                    kernel_size=kernel_size,
                    stride=stride,
                    padding=dilation,
                    dilation=dilation,
                    bias=bias,
                    padding_mode=padding_mode,
                    device=device,
                    dtype=dtype,
                ),
            )

        self.conv_encoder_output = nn.Conv2d(
            (out_channels * 4 + in_channels),
            out_channels,
            kernel_size=1,
            bias=bias,
            device=device,
            dtype=dtype,
        )

    def forward(self, in_: torch.Tensor) -> torch.Tensor:
        """
        Feed forward

        Parameters
        ----------
        in_: Tensor

        Returns
        -------
        out_: Tensor
        """

        outs = []
        for pyramid in self.pyramids.values():
            # note: ModuleDict is an ordered dict, so the order is preserved.
            outs.append(pyramid(in_))

        out_global = F.avg_pool2d(in_, kernel_size=in_.size()[2:])
        out_global = out_global.expand(in_.size())

        outs.append(out_global)

        out_ = safe_cat(outs, dim=1)
        out_ = self.conv_encoder_output(out_)
        return out_


class KernelSharingAtrousSpatialPyramidPooling2d(AtrousSpatialPyramidPooling2d):
    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int],
        stride: int | tuple[int, int],
        dilations: typing.Sequence[int] | typing.Sequence[tuple[int, int]],
        bias: bool = False,
        padding_mode: str = "zeros",
        device: typing.Any = None,
        dtype: typing.Any = None,
    ) -> None:
        """
        Kernel Sharing Atrous Spatial Pyramid Pooling
        Reference : https://arxiv.org/pdf/1908.09443.pdf
        By sharing kernels in the ASPP layer, the number of required parameters were reduced without loss of accuracy.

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
        dilations: int | tuple[int, int]
            Spacing between kernel elements. Default: 1
        bias: bool
            If ``True``, adds a learnable bias to the output. Default: ``True``
        padding_mode: str
        device: Any
        dtype: Any
        """
        super(KernelSharingAtrousSpatialPyramidPooling2d, self).__init__(
            in_channels,
            out_channels,
            kernel_size,
            stride,
            dilations,
            bias,
            padding_mode,
            device,
            dtype,
        )

        self.shared_weight = list(self.pyramids.values())[1].depth_wise_conv.weight
        for pyramid in list(self.pyramids.values())[2:]:
            pyramid.depth_wise_conv.weight = self.shared_weight
