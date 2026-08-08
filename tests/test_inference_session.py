from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from rootstats.img.preprocessing import apply_preprocessing
from rootstats.ml.container.data import Normalization, SemanticSegmentationTransform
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


def test_segmentation_mask_resize_preserves_class_values() -> None:
    session = InferenceSession(
        _ConstantSegmentationModel(),
        TaskType.semantic_segmentation,
        class_values=[0, 7],
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        device="cpu",
        input_size=(2, 2),
    )
    image = np.zeros((5, 7, 3), dtype=np.uint8)

    mask = session.predict_segmentation_mask(image)

    assert mask.shape == (5, 7)
    assert set(np.unique(mask)) == {7}


def test_segmentation_result_exposes_class_probabilities_by_project_value() -> None:
    session = InferenceSession(
        _ConstantSegmentationModel(),
        TaskType.semantic_segmentation,
        class_values=[0, 7],
        mean=[0.0, 0.0, 0.0],
        std=[1.0, 1.0, 1.0],
        device="cpu",
        input_size=(2, 2),
    )
    image = np.zeros((5, 7, 3), dtype=np.uint8)

    result = session.predict_segmentation(image)
    foreground = result.probability_map(7)
    all_probabilities = result.probability_maps()

    assert result.prediction.shape == (5, 7)
    assert result.probabilities.shape == (2, 2, 2)
    assert result.class_values == (0, 7)
    assert foreground.shape == (5, 7)
    assert np.allclose(foreground, np.exp(1.0) / (1.0 + np.exp(1.0)), atol=1e-6)
    assert np.allclose(all_probabilities.sum(axis=0), 1.0, atol=1e-6)


def test_segmentation_probability_rejects_unknown_project_class_value() -> None:
    session = InferenceSession(
        _ConstantSegmentationModel(),
        TaskType.semantic_segmentation,
        class_values=[0, 7],
        device="cpu",
    )

    result = session.predict_segmentation(np.zeros((2, 2, 3), dtype=np.uint8))

    with pytest.raises(ValueError, match="Unknown segmentation class value"):
        result.probability_map(3)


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


def test_validation_and_inference_use_identical_input_pipeline() -> None:
    height, width = 24, 32
    yy, xx = np.indices((height, width), dtype=np.uint8)
    image = np.stack(
        [
            (xx * 7 + yy * 3) % 255,
            (xx * 2 + yy * 11) % 255,
            (xx * 13 + yy * 5) % 255,
        ],
        axis=2,
    ).astype(np.uint8)
    preprocessing = [
        {
            "name": "clahe",
            "enabled": True,
            "options": {"clip_limit": 2.0, "tile_grid_size": 4},
        },
        {
            "name": "brightness_contrast",
            "enabled": True,
            "options": {"contrast": 1.1, "brightness": -4},
        },
    ]
    normalization = Normalization(
        np.asarray([0.2, 0.3, 0.4], dtype=np.float32),
        np.asarray([0.5, 0.6, 0.7], dtype=np.float32),
    )
    validation_transform = SemanticSegmentationTransform(
        (17, 13),
        normalization,
        train=False,
        preprocessing=preprocessing,
    )
    session = InferenceSession(
        _ConstantSegmentationModel(),
        TaskType.semantic_segmentation,
        class_values=[0, 1],
        mean=normalization.mean,
        std=normalization.std,
        device="cpu",
        preprocessing=preprocessing,
        input_size=(17, 13),
    )

    validation_input = validation_transform.transform(image)
    inference_input = session.prepare_image(image)[0]

    assert validation_input.shape == (3, 13, 17)
    assert torch.equal(validation_input, inference_input)


def test_checkpoint_restores_input_pipeline_metadata(monkeypatch) -> None:
    model = _ConstantSegmentationModel()
    preprocessing = [
        {
            "name": "gamma",
            "enabled": True,
            "options": {"gamma": 1.2},
        }
    ]
    meta = SimpleNamespace(
        task=SimpleNamespace(value="semantic_segmentation"),
        input=SimpleNamespace(
            classes=[SimpleNamespace(value=0), SimpleNamespace(value=4)],
            stats=SimpleNamespace(mean=[0.1, 0.2, 0.3], std=[0.4, 0.5, 0.6]),
            input_data=SimpleNamespace(size=(19, 11)),
            preprocessing=preprocessing,
        ),
        model=SimpleNamespace(model="deeplabv3plus", architecture={}),
    )
    checkpoint = SimpleNamespace(meta=meta, params=model.state_dict())
    monkeypatch.setattr(inference, "build_model_from_metadata", lambda _meta: model)

    session = InferenceSession.from_checkpoint_data(checkpoint, device="cpu")

    assert session.input_size == (19, 11)
    assert session.preprocessing_config == preprocessing
    assert session.preprocessing_metadata_present is True
    assert np.array_equal(session.mean, np.asarray([0.1, 0.2, 0.3], dtype=np.float32))
    assert np.array_equal(session.std, np.asarray([0.4, 0.5, 0.6], dtype=np.float32))


def test_checkpoint_without_preprocessing_metadata_uses_identity_pipeline(monkeypatch) -> None:
    model = _ConstantSegmentationModel()
    meta = SimpleNamespace(
        task=SimpleNamespace(value="semantic_segmentation"),
        input=SimpleNamespace(
            classes=[SimpleNamespace(value=0), SimpleNamespace(value=1)],
            stats=SimpleNamespace(mean=[0.0, 0.0, 0.0], std=[1.0, 1.0, 1.0]),
            input_data=SimpleNamespace(size=(8, 6)),
        ),
        model=SimpleNamespace(model="deeplabv3plus", architecture={}),
    )
    checkpoint = SimpleNamespace(meta=meta, params=model.state_dict())
    monkeypatch.setattr(inference, "build_model_from_metadata", lambda _meta: model)

    session = InferenceSession.from_checkpoint_data(checkpoint, device="cpu")

    assert session.preprocessing_config == []
    assert session.preprocessing_metadata_present is False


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
        "architecture": {"image_size": 384, "pretrained_backbone": False},
        "image_size": 384,
    }
