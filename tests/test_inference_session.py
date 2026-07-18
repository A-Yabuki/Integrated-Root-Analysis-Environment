import numpy as np
import torch
from torch import nn

from rootstats.ml.run.inference import InferenceSession, TaskType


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
