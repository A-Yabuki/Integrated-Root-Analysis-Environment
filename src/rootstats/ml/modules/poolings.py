import typing

import torch
import torch.nn as nn
import torch.nn.functional as F

from rootstats.ml.modules.activations import get_act
from rootstats.ml.modules.convolutions import SeparableConv2d
from rootstats.ml.modules.normalizations import get_norm2d
from rootstats.ml.utils.functions import safe_cat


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
        normalization: str = "group",
        activation: str = "relu",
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
        normalization:
            Feature normalization applied after each branch and projection.
        activation:
            Activation function applied after branch normalization.
        """

        super(AtrousSpatialPyramidPooling2d, self).__init__()

        self.pyramids = nn.ModuleDict()
        self.pyramids.add_module(
            f"{self._layer_prefix}{0}",
            nn.Sequential(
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
                get_norm2d(normalization, out_channels),
                get_act(activation),
            ),
        )

        for i, dilation in enumerate(dilations, start=1):
            self.pyramids.add_module(
                f"{self._layer_prefix}{i}",
                nn.Sequential(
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
                    get_norm2d(normalization, out_channels),
                    get_act(activation),
                ),
            )

        # The pooled branch is projected before interpolation so that every
        # scale contributes the same channel count.
        self.global_projection = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False, device=device, dtype=dtype),
            get_act(activation),
        )
        self.conv_encoder_output = nn.Sequential(
            nn.Conv2d(
                out_channels * (len(dilations) + 2),
                out_channels,
                kernel_size=1,
                bias=bias,
                device=device,
                dtype=dtype,
            ),
            get_norm2d(normalization, out_channels),
            get_act(activation),
            nn.Dropout2d(p=0.1),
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

        out_global = self.global_projection(in_)
        out_global = F.interpolate(out_global, size=in_.shape[-2:], mode="bilinear", align_corners=False)

        outs.append(out_global)

        out_ = safe_cat(outs, dim=1)
        out_ = self.conv_encoder_output(out_)
        return out_


class KernelSharingAtrousSpatialPyramidPooling2d(nn.Module):
    """Kernel-sharing atrous spatial pyramid pooling with separable convolution.

    The atrous branches reuse one depthwise-separable convolution at different
    dilation rates. Each rate has its own normalization statistics, then the
    activated branch outputs are summed as proposed by KSAC. The summed atrous
    feature is concatenated with a 1x1 branch and an image-level branch before
    projection.

    Parameters
    ----------
    in_channels:
        Number of input feature channels.
    out_channels:
        Number of channels produced by each context branch.
    kernel_size:
        Odd spatial size of the shared depthwise kernel.
    stride:
        Shared convolution stride. KSASPP requires a stride of one so all
        context branches have the same spatial size.
    dilations:
        Positive dilation rates used by the shared convolution.
    bias:
        Whether convolution layers include bias parameters.
    padding_mode:
        Padding mode accepted by :func:`torch.nn.functional.pad`.
    device, dtype:
        Optional tensor-construction settings.
    normalization:
        Feature normalization used by local, atrous, and output projections.
    activation:
        Activation function used after normalization.

    Raises
    ------
    ValueError
        If no dilation is supplied, a dilation is non-positive, the kernel is
        even, or ``stride`` is not one.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        kernel_size: int | tuple[int, int] = 3,
        stride: int | tuple[int, int] = 1,
        dilations: typing.Sequence[int] | typing.Sequence[tuple[int, int]] = (6, 12, 18),
        bias: bool = False,
        padding_mode: str = "zeros",
        device: typing.Any = None,
        dtype: typing.Any = None,
        normalization: str = "group",
        activation: str = "relu",
    ) -> None:
        super().__init__()
        kernel_size_pair = _to_2tuple(kernel_size, "kernel_size")
        stride_pair = _to_2tuple(stride, "stride")
        if any(size % 2 == 0 for size in kernel_size_pair):
            raise ValueError("KSASPP kernel dimensions must be odd.")
        if stride_pair != (1, 1):
            raise ValueError("KSASPP requires stride=1.")
        if not dilations:
            raise ValueError("KSASPP requires at least one dilation rate.")
        self.atrous_rates = tuple(_to_2tuple(rate, "dilation") for rate in dilations)
        if any(value <= 0 for rate in self.atrous_rates for value in rate):
            raise ValueError("KSASPP dilation rates must be positive.")
        self._padding_mode = padding_mode
        self._kernel_size = kernel_size_pair

        self.local_projection = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False, device=device, dtype=dtype),
            get_norm2d(normalization, out_channels),
            get_act(activation),
        )

        self.shared_conv = SeparableConv2d(
            in_channels,
            out_channels,
            kernel_size=kernel_size_pair,
            stride=1,
            padding=0,
            dilation=1,
            bias=bias,
            padding_mode=padding_mode,
            device=device,
            dtype=dtype,
        )
        self.branch_normalizations = nn.ModuleList(
            get_norm2d(normalization, out_channels) for _ in self.atrous_rates
        )
        self.branch_activations = nn.ModuleList(get_act(activation) for _ in self.atrous_rates)

        # The pooled branch is projected before interpolation so that every
        # scale contributes the same channel count.
        self.global_projection = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False, device=device, dtype=dtype),
            get_act(activation),
        )
        self.conv_encoder_output = nn.Sequential(
            nn.Conv2d(
                out_channels * 3,
                out_channels,
                kernel_size=1,
                bias=bias,
                device=device,
                dtype=dtype,
            ),
            get_norm2d(normalization, out_channels),
            get_act(activation),
            nn.Dropout2d(p=0.1),
        )

    def forward(self, in_: torch.Tensor) -> torch.Tensor:
        """Extract and aggregate local, multi-rate, and global context.

        Parameters
        ----------
        in_:
            Input tensor in ``BCHW`` layout.

        Returns
        -------
        torch.Tensor
            Context feature tensor with ``out_channels`` channels.
        """
        local = self.local_projection(in_)
        atrous_sum = None
        for rate, normalization, activation in zip(
            self.atrous_rates,
            self.branch_normalizations,
            self.branch_activations,
            strict=True,
        ):
            branch = self._shared_atrous_convolution(in_, rate)
            branch = activation(normalization(branch))
            atrous_sum = branch if atrous_sum is None else atrous_sum + branch
        if atrous_sum is None:
            raise RuntimeError("KSASPP has no atrous branches.")

        out_global = self.global_projection(in_)
        out_global = F.interpolate(out_global, size=in_.shape[-2:], mode="bilinear", align_corners=False)

        out_ = safe_cat((local, atrous_sum, out_global), dim=1)
        out_ = self.conv_encoder_output(out_)
        return out_

    def _shared_atrous_convolution(self, in_: torch.Tensor, rate: tuple[int, int]) -> torch.Tensor:
        """Apply the shared separable weights at one dilation rate.

        Parameters
        ----------
        in_:
            Input feature tensor in ``BCHW`` layout.
        rate:
            Vertical and horizontal dilation rates.

        Returns
        -------
        torch.Tensor
            Feature tensor produced with the shared parameters.
        """
        pad_h = rate[0] * (self._kernel_size[0] - 1) // 2
        pad_w = rate[1] * (self._kernel_size[1] - 1) // 2
        if self._padding_mode == "zeros":
            padded = in_
            padding = (pad_h, pad_w)
        else:
            padded = F.pad(in_, (pad_w, pad_w, pad_h, pad_h), mode=self._padding_mode)
            padding = (0, 0)
        depthwise = self.shared_conv.depth_wise_conv
        pointwise = self.shared_conv.point_wise_conv
        out = F.conv2d(
            padded,
            depthwise.weight,
            depthwise.bias,
            stride=depthwise.stride,
            padding=padding,
            dilation=rate,
            groups=depthwise.groups,
        )
        return F.conv2d(
            out,
            pointwise.weight,
            pointwise.bias,
            stride=pointwise.stride,
            padding=pointwise.padding,
            dilation=pointwise.dilation,
            groups=pointwise.groups,
        )


def _to_2tuple(value: int | tuple[int, int], name: str) -> tuple[int, int]:
    """Normalize a scalar or pair to a two-integer tuple.

    Parameters
    ----------
    value:
        Scalar applied to both dimensions or an explicit pair.
    name:
        Parameter name included in validation errors.

    Returns
    -------
    tuple[int, int]
        Normalized vertical and horizontal values.

    Raises
    ------
    ValueError
        If ``value`` is not an integer or a two-item tuple.
    """
    if isinstance(value, int):
        return value, value
    if len(value) != 2:
        raise ValueError(f"{name} must be an integer or a two-item tuple.")
    return int(value[0]), int(value[1])
