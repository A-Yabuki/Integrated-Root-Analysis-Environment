"""Standard U-Net architecture for semantic segmentation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as nnf

from rootstats.ml.modules.activations import get_act
from rootstats.ml.modules.normalizations import get_norm2d


class DoubleConv(nn.Module):
    """Apply two padded 3x3 convolutions with optional normalization.

    Parameters
    ----------
    in_channels:
        Number of input feature channels.
    out_channels:
        Number of output feature channels for both convolutions.
    normalization:
        ``"none"``, ``"batch"``, ``"group"``, or ``"instance"``.
    activation:
        Activation identifier accepted by
        :func:`rootstats.ml.modules.activations.get_act`.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        normalization: str = "none",
        activation: str = "relu",
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current_channels = in_channels
        for _ in range(2):
            layers.append(
                nn.Conv2d(
                    current_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1,
                    bias=normalization == "none",
                )
            )
            if normalization != "none":
                layers.append(get_norm2d(normalization, out_channels))
            layers.append(get_act(activation, inplace=True) if activation in {"relu", "leaky_relu"} else get_act(activation))
            current_channels = out_channels
        self.layers = nn.Sequential(*layers)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Transform one feature tensor.

        Parameters
        ----------
        inputs:
            Tensor with shape ``[batch, channels, height, width]``.

        Returns
        -------
        torch.Tensor
            Tensor with ``out_channels`` features and unchanged spatial size.
        """
        return self.layers(inputs)


class UpBlock(nn.Module):
    """Upsample decoder features and merge an encoder skip connection.

    Parameters
    ----------
    in_channels:
        Number of decoder input channels.
    out_channels:
        Number of upsampled and output channels.
    normalization:
        Normalization used by the post-concatenation double convolution.
    activation:
        Activation used by the post-concatenation double convolution.
    """

    def __init__(
        self,
        in_channels: int,
        out_channels: int,
        *,
        normalization: str,
        activation: str,
    ) -> None:
        super().__init__()
        self.upsample = nn.ConvTranspose2d(in_channels, out_channels, kernel_size=2, stride=2)
        self.convolution = DoubleConv(
            out_channels * 2,
            out_channels,
            normalization=normalization,
            activation=activation,
        )

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        """Upsample ``inputs`` and concatenate the matching ``skip`` tensor.

        Parameters
        ----------
        inputs:
            Decoder tensor from the next deeper level.
        skip:
            Encoder tensor at the target spatial resolution.

        Returns
        -------
        torch.Tensor
            Merged decoder feature tensor.
        """
        upsampled = self.upsample(inputs)
        if upsampled.shape[-2:] != skip.shape[-2:]:
            upsampled = nnf.interpolate(upsampled, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.convolution(torch.cat((skip, upsampled), dim=1))


class UNet(nn.Module):
    """Standard encoder-decoder U-Net with skip connections.

    The default configuration follows the common four-level U-Net: two 3x3
    convolutions per level, 2x2 max pooling, a 1024-channel bottleneck,
    transposed-convolution upsampling, skip concatenation, and a 1x1 output
    projection.

    Parameters
    ----------
    num_classes:
        Number of semantic-segmentation output channels.
    in_channels:
        Number of image input channels. The IRAE image pipeline uses three.
    base_channels:
        Feature channels in the first encoder level. Channels double after
        every downsampling operation.
    depth:
        Number of encoder levels before the bottleneck.
    normalization:
        ``"none"`` reproduces the original no-normalization block. Batch,
        group, and instance normalization are also supported.
    activation:
        Activation function used after each 3x3 convolution.

    Raises
    ------
    ValueError
        If class count, channel count, depth, normalization, or activation is
        unsupported.
    """

    def __init__(
        self,
        num_classes: int,
        *,
        in_channels: int = 3,
        base_channels: int = 64,
        depth: int = 4,
        normalization: str = "none",
        activation: str = "relu",
    ) -> None:
        super().__init__()
        if num_classes < 1:
            raise ValueError("num_classes must be at least one.")
        if in_channels < 1 or base_channels < 1:
            raise ValueError("in_channels and base_channels must be at least one.")
        if not 2 <= depth <= 5:
            raise ValueError("U-Net depth must be between two and five.")
        if normalization not in {"none", "batch", "group", "instance"}:
            raise ValueError(f"Unsupported U-Net normalization: {normalization}")
        if activation not in {"relu", "leaky_relu", "gelu", "prelu", "tanh", "tanhexp"}:
            raise ValueError(f"Unsupported U-Net activation: {activation}")

        channels = [base_channels * (2**level) for level in range(depth)]
        encoders: list[nn.Module] = []
        current_channels = in_channels
        for output_channels in channels:
            encoders.append(
                DoubleConv(
                    current_channels,
                    output_channels,
                    normalization=normalization,
                    activation=activation,
                )
            )
            current_channels = output_channels
        self.encoders = nn.ModuleList(encoders)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = DoubleConv(
            channels[-1],
            channels[-1] * 2,
            normalization=normalization,
            activation=activation,
        )

        decoder_channels = list(reversed(channels))
        decoder_inputs = [channels[-1] * 2, *decoder_channels[:-1]]
        self.decoders = nn.ModuleList(
            UpBlock(
                input_channels,
                output_channels,
                normalization=normalization,
                activation=activation,
            )
            for input_channels, output_channels in zip(decoder_inputs, decoder_channels, strict=True)
        )
        self.classifier = nn.Conv2d(base_channels, num_classes, kernel_size=1)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        """Calculate full-resolution segmentation logits.

        Parameters
        ----------
        inputs:
            RGB image tensor with shape ``[batch, 3, height, width]``.

        Returns
        -------
        torch.Tensor
            Logits with shape ``[batch, num_classes, height, width]``.
        """
        skips: list[torch.Tensor] = []
        features = inputs
        for encoder in self.encoders:
            features = encoder(features)
            skips.append(features)
            features = self.pool(features)
        features = self.bottleneck(features)
        for decoder, skip in zip(self.decoders, reversed(skips), strict=True):
            features = decoder(features, skip)
        return self.classifier(features)
