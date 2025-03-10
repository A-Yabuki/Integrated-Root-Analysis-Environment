import torch
import torch.nn as nn
import typing

from .poolings import KernelSharingAtrousSpatialPyramidPooling2d
from .convolutions import SeparableConv2d, ConvTransposePixelShuffle2d
from .normalizations import get_norm2d
from .activations import get_act
from ..functions.functions import get_padding_size


class DeepLabv3plusXception(nn.ModuleList):
    def __init__(
        self,
        num_class: int,
        mid_layers: int = 16,
        mid_stride: int = 16,
        normalization: str = "instance",
        activation: str = "relu"
    ) -> None:
        """
        DeepLab v3+  (Backbone: Xception), but following layers are modified.
        * ASPP Layer
            replaced to share their kernels to reduce calculation cost.
    
        * Upsampling Layer
            replaced to pixel shuffle to avoid well-known deconvolution problem.
    
        Parameters
        ----------
        num_class: int
        mid_layers: int
        mid_stride: int
        normalization: str
        activation: str
        """
        super(DeepLabv3plusXception, self).__init__([
            self._EntryFlow(
                3, 32, 728, 48, mid_stride=mid_stride, normalization=normalization, activation=activation),
            self._MiddleFlow(728, layer=mid_layers, normalization=normalization, activation=activation),
            self._ExitFlow(728, 1024, 1536, 2048, stride=1, normalization=normalization, activation=activation),
            KernelSharingAtrousSpatialPyramidPooling2d(
                2048, 256, kernel_size=3, stride=1, dilations=(6, 12, 18)),
            ConvTransposePixelShuffle2d(256, 256, kernel_size=1, stride=4, padding=0),
            self._AdditionalConvBlock(304, 256, normalization=normalization, activation=activation),
            ConvTransposePixelShuffle2d(256, num_class, kernel_size=1, stride=mid_layers//4, padding=0),
        ])
    
    def forward(self, in_: torch.Tensor) -> torch.Tensor:
        """
        Feed forward

        Parameters
        ----------
        in_: Tensor [batch_size, _, height, weight]

        Returns
        -------
        out_: Tensor [batch_size, _, height, weight]
        """
        
        mid_, branch = self[0](in_)
        mid_ = self[4](self[3](self[2](self[1](mid_))))
        
        # branch... [batch_size, -1, mid_h, mid_w] mid_h = in_h/4, mid_w = in_w/4
        # _, _, mid_h, mid_w = mid_.size()
        # _, _, branch_h, branch_w = branch.size()
        #
        # mid_h = min(mid_h, branch_h)
        # mid_w = min(mid_w, branch_w)
        #
        # # trim edge to correct size mismatch caused by input image size
        # branch = branch[:, :, :mid_h, :mid_w]
        # mid_ = mid_[:, :, :mid_h, :mid_w]

        mid_ = torch.cat((mid_, branch), dim=1)
        
        out_ = self[6](self[5](mid_))

        return out_
    
    class _EntryFlow(nn.Module):
        def __init__(
            self,
            in_channels: int,
            mid_channels: int,
            out_channels: int,
            branch_size: int,
            mid_stride: int = 16,
            normalization: str = "instance",
            activation: str = "relu"
        ) -> None:
            """
            Entry Flow of the Xception Model

            Parameters
            ----------
            in_channels: int
            mid_channels: int
            out_channels: int
            branch_size: int
            mid_stride: int
            normalization: str
            activation: str
            """
            super(DeepLabv3plusXception._EntryFlow, self).__init__()

            if mid_stride not in (8, 16, 32, 64):
                raise ValueError(f"the value of mid_stride must be one of the values (8, 16, 32, 64)")
            
            layer_stride = 1
            conv1_stride = 2
            block_b_stride = 2
            block_c_stride = 2
            layer_stride *= (conv1_stride * block_b_stride * block_c_stride)
            
            block_a_stride = min(mid_stride // layer_stride, 2)
            layer_stride *= block_a_stride 
            
            conv2_stride = mid_stride // layer_stride
            layer_stride *= conv2_stride
            
            self.conv1 = nn.Conv2d(
                in_channels, mid_channels, kernel_size=3, stride=conv1_stride, padding=1, bias=False)

            self.conv2 = nn.Conv2d(
                mid_channels, mid_channels * 2, kernel_size=3, stride=conv2_stride, padding=1, bias=False)

            self.block_a = DeepLabv3plusXception._SeparableBlock(
                mid_channels * 2, mid_channels * 4, kernel_size=3, stride=block_a_stride,
                shortcut=True, branch=False, normalization=normalization, activation=activation)

            self.block_b = DeepLabv3plusXception._SeparableBlock(
                mid_channels * 4, mid_channels * 8, kernel_size=3, stride=block_b_stride,
                shortcut=True, branch=True, normalization=normalization, activation=activation)

            self.block_c = DeepLabv3plusXception._SeparableBlock(
                mid_channels * 8, out_channels, kernel_size=3, stride=block_c_stride,
                shortcut=True, branch=False, normalization=normalization, activation=activation)

            self.conv_to_decoder = nn.Conv2d(
                mid_channels * 8, branch_size, kernel_size=1, stride=1, padding=0, bias=False)

        def forward(self, in_):
            mid_, branch = self.block_b(self.block_a(self.conv2(self.conv1(in_))))
            out_ = self.block_c(mid_)
            branch = self.conv_to_decoder(branch)

            return out_, branch
    
    class _MiddleFlow(nn.Module):
        def __init__(
            self,
            channels: int,
            layer: int = 16,
            normalization: str = "instance",
            activation: str = "relu"
        ) -> None:
            """
            Middle flow of the Xception model.
            
            Parameters
            ----------
            channels: int
            layer: int
            normalization: str
            activation: str
            """

            super(DeepLabv3plusXception._MiddleFlow, self).__init__()

            self.choices = nn.ModuleDict({})

            for i in range(1, layer):
                self.choices.update({
                        f'middle{i}': DeepLabv3plusXception._SeparableBlock(
                            channels, channels, kernel_size=3, shortcut=False, branch=False,
                            normalization=normalization, activation=activation
                        )
                    })

            self.layer = layer

        def forward(self, in_: torch.Tensor) -> torch.Tensor:
            out_ = in_
            for i in range(1, self.layer):
                out_ = self.choices[f'middle{i}'](out_)

            return out_
    
    class _ExitFlow(nn.Module):
        def __init__(
            self,
            in_channels: int,
            mid1_channels: int,
            mid2_channels: int,
            out_channels: int,
            stride: int = 1,
            normalization: str = "instance",
            activation: str = "relu"
        ) -> None:
            """
            Exit flow of the Xception model.
            
            Parameters
            ----------
            in_channels: int
            mid1_channels: int
            mid2_channels: int
            out_channels: int
            stride: int
            normalization: str
            activation: str
            """

            super(DeepLabv3plusXception._ExitFlow, self).__init__()
            self.block1 = DeepLabv3plusXception._SeparableBlock(
                in_channels, mid1_channels, kernel_size=3, stride=stride,
                shortcut=True, branch=False, normalization=normalization, activation=activation
            )

            self.conv1 = SeparableConv2d(
                mid1_channels, mid2_channels, kernel_size=3, stride=1, padding=1, bias=False)
            self.conv2 = SeparableConv2d(
                mid2_channels, mid2_channels, kernel_size=3, stride=1, padding=1, bias=False)
            self.conv3 = SeparableConv2d(
                mid2_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)

        def forward(self, in_: torch.Tensor) -> torch.Tensor:
            out_ = self.conv3(self.conv2(self.conv1(self.block1(in_))))
            return out_
    
    class _AdditionalConvBlock(nn.Module):
        def __init__(
            self,
            in_channels: int,
            out_channels: int,
            normalization: str,
            activation: str
        ):

            super(DeepLabv3plusXception._AdditionalConvBlock, self).__init__()

            self.conv1 = SeparableConv2d(
                in_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False)
            self.conv2 = SeparableConv2d(
                out_channels, out_channels, kernel_size=3, padding=1, stride=1, bias=False)
            
            self.bn1 = get_norm2d(normalization, out_channels)
            self.bn2 = get_norm2d(normalization, out_channels)
            self.act1 = get_act(activation)
            self.act2 = get_act(activation)
            
        def forward(self, in_):
            mid_ = self.act1(self.bn1(self.conv1(in_)))
            out_ = self.act2(self.bn2(self.conv2(mid_)))
            return out_
    
    class _SeparableBlock(nn.Module):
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
                mid_channels: typing.Optional[int] = None,
        ):
            super(DeepLabv3plusXception._SeparableBlock, self).__init__()

            if mid_channels is None:
                mid_channels = out_channels

            padding_size = get_padding_size(kernel_size)
            self.shortcut = shortcut
            self.branch = branch

            self.conv1 = SeparableConv2d(
                in_channels, mid_channels, kernel_size=kernel_size, stride=1, padding=padding_size, bias=False)
            self.conv2 = SeparableConv2d(
                mid_channels, mid_channels, kernel_size=kernel_size, stride=1, padding=padding_size, bias=False)
            self.conv3 = SeparableConv2d(
                mid_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding_size, bias=False)

            self.bn1 = get_norm2d(normalization, mid_channels)
            self.bn2 = get_norm2d(normalization, mid_channels)
            self.bn3 = get_norm2d(normalization, out_channels)

            self.act1 = get_act(activation)
            self.act2 = get_act(activation)
            self.act3 = get_act(activation)

            if self.shortcut:
                self.conv_shortcut = nn.Conv2d(
                    in_channels, out_channels, kernel_size=1, stride=stride, padding=0, bias=False)

        def forward(self, in_: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
            mid_1 = self.act1(self.bn1(self.conv1(in_)))
            mid_2 = self.act2(self.bn2(self.conv2(mid_1)))
            mid_3 = self.act3(self.bn3(self.conv3(mid_2)))

            shortcut = self.conv_shortcut(in_) if self.shortcut else in_

            out_ = mid_3 + shortcut
            if self.branch:
                return out_, mid_2

            return out_
