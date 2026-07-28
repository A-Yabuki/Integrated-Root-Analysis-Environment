import pytest
import torch
from torch import nn

from rootstats.ml.modules.deeplabv3plus import DeepLabV3Plus
from rootstats.ml.modules.poolings import (
    AtrousSpatialPyramidPooling2d,
    KernelSharingAtrousSpatialPyramidPooling2d,
)


def _parameter_count(module: nn.Module) -> int:
    """Count trainable and frozen parameters without double-counting sharing.

    Parameters
    ----------
    module:
        Module whose registered parameters are counted.

    Returns
    -------
    int
        Number of scalar parameters.
    """
    return sum(parameter.numel() for parameter in module.parameters())


def test_ksaspp_is_registered_module_with_fewer_parameters() -> None:
    aspp = AtrousSpatialPyramidPooling2d(
        32,
        8,
        kernel_size=3,
        stride=1,
        dilations=(2, 4, 6),
    )
    ksaspp = KernelSharingAtrousSpatialPyramidPooling2d(
        32,
        8,
        dilations=(2, 4, 6),
    )

    assert isinstance(ksaspp, nn.Module)
    assert _parameter_count(ksaspp) < _parameter_count(aspp)


def test_ksaspp_preserves_shape_and_backpropagates_to_shared_kernel() -> None:
    module = KernelSharingAtrousSpatialPyramidPooling2d(
        8,
        4,
        dilations=(1, 2, 3),
    )
    input_tensor = torch.randn(2, 8, 17, 19, requires_grad=True)

    output = module(input_tensor)
    output.mean().backward()

    assert output.shape == (2, 4, 17, 19)
    assert module.shared_conv.depth_wise_conv.weight.grad is not None
    assert module.shared_conv.point_wise_conv.weight.grad is not None


def test_deeplab_selects_requested_context_module() -> None:
    model = DeepLabV3Plus(
        num_class=2,
        mid_layers=1,
        context_module="ksaspp",
    )

    assert isinstance(model.aspp, KernelSharingAtrousSpatialPyramidPooling2d)


def test_deeplab_rejects_unknown_context_module() -> None:
    with pytest.raises(ValueError, match="context module"):
        DeepLabV3Plus(num_class=2, mid_layers=1, context_module="unknown")
