from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from rootstats.img.preprocessing import apply_preprocessing
from rootstats.ml.run import inference
from rootstats.ml.run.inference import InferenceSession, TaskType, build_model_from_metadata


class _ConstantSegmentationModel(nn.Module):
    def forward(self, image: torch.Tensor) -> torch.Tensor:
        batch_size, _, height, width = image.shape
        logits = torch.zeros((batch_size, 2, height, width), dtype=image.dtype, device=image.device)
        logits[:, 1] = 1.0
        return logits


def test_segmentation_session_applies_normalization_and_class_values() -> None:
    session = InferenceSession(
        _ConstantSegmentationModel(),
        TaskType.semantic_segmentation,
        class_values=[0, 7],
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        device="cpu",
    )
    image = np.zeros((3, 5, 3), dtype=np.uint8)

    prepared = session.prepare_image(image)
    mask = session.predict_segmentation_mask(image)

    assert prepared.shape == (1, 3, 3, 5)
    assert np.array_equal(mask, np.full((3, 5), 7, dtype=np.uint8))


def test_session_applies_checkpoint_preprocessing_before_normalization() -> None:
    preprocessing = [
        {
            "name": "brightness_contrast",
            "enabled": True,
            "options": {"contrast": 1.0, "brightness": 20},
        }
    ]
    session = InferenceSession(
        _ConstantSegmentationModel(),
        TaskType.semantic_segmentation,
        class_values=[0, 1],
        mean=[0.1, 0.2, 0.3],
        std=[0.5, 0.5, 0.5],
        device="cpu",
        preprocessing=preprocessing,
    )
    image = np.full((3, 5, 3), 100, dtype=np.uint8)

    prepared = session.prepare_image(image)

    processed = apply_preprocessing(image, preprocessing).astype(np.float32) / 255.0
    expected = (processed.transpose(2, 0, 1)[None] - np.array([0.1, 0.2, 0.3])[None, :, None, None]) / 0.5
    assert np.allclose(prepared.numpy(), expected, atol=1e-6)


def test_checkpoint_metadata_selects_vit_instead_of_defaulting_to_deeplab(monkeypatch) -> None:
    created: dict[str, object] = {}
    expected_model = nn.Identity()

    def create_model(model_name: str, num_classes: int, architecture: dict, image_size: int):
        created["model_name"] = model_name
        created["num_classes"] = num_classes
        created["architecture"] = architecture
        created["image_size"] = image_size
        return expected_model

    monkeypatch.setattr(inference, "create_segmentation_model", create_model)
    meta = SimpleNamespace(
        input=SimpleNamespace(classes=[object(), object(), object()], input_data=None),
        model=SimpleNamespace(model="vit", architecture={"image_size": 384}),
    )

    model = build_model_from_metadata(meta)

    assert model is expected_model
    assert created == {
        "model_name": "vit",
        "num_classes": 3,
        "architecture": {"image_size": 384},
        "image_size": 384,
    }
