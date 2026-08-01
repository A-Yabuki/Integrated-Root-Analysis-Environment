"""Tests for the standard U-Net segmentation model."""

from types import SimpleNamespace

import pytest
import torch

from rootstats.ml.modules.unet import UNet
from rootstats.ml.run.builder import create_segmentation_model
from rootstats.ml.run.inference import build_model_from_metadata


def test_unet_preserves_odd_input_dimensions() -> None:
    model = UNet(
        num_classes=3,
        base_channels=8,
        depth=3,
        normalization="batch",
    ).eval()
    inputs = torch.randn(2, 3, 65, 81)

    with torch.inference_mode():
        output = model(inputs)

    assert output.shape == (2, 3, 65, 81)


def test_segmentation_factory_creates_unet_from_architecture() -> None:
    model = create_segmentation_model(
        "unet",
        2,
        {
            "base_channels": 8,
            "depth": 2,
            "normalization": "group",
            "activation": "gelu",
        },
        96,
    )

    assert isinstance(model, UNet)
    with torch.inference_mode():
        assert model.eval()(torch.randn(1, 3, 63, 79)).shape == (1, 2, 63, 79)


def test_inference_reconstructs_unet_from_checkpoint_metadata() -> None:
    """Inference should use the architecture stored by U-Net training."""
    meta = SimpleNamespace(
        input=SimpleNamespace(classes=[object(), object(), object()], input_data=None),
        model=SimpleNamespace(
            model="unet",
            architecture={
                "base_channels": 8,
                "depth": 2,
                "normalization": "none",
                "activation": "relu",
            },
        ),
    )

    model = build_model_from_metadata(meta)

    assert isinstance(model, UNet)
    with torch.inference_mode():
        assert model.eval()(torch.randn(1, 3, 71, 89)).shape == (1, 3, 71, 89)


@pytest.mark.parametrize(
    ("option", "value"),
    (("depth", 1), ("normalization", "unsupported"), ("activation", "unsupported")),
)
def test_unet_rejects_invalid_architecture_options(option: str, value: object) -> None:
    architecture = {
        "base_channels": 8,
        "depth": 2,
        "normalization": "none",
        "activation": "relu",
        option: value,
    }

    with pytest.raises(ValueError):
        create_segmentation_model("unet", 2, architecture, 64)
