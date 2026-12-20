from types import SimpleNamespace

import pytest

from annotator.classes import ClassDefinition
from annotator.inference import SegmentationInferenceAssistant
from rootstats.ml.container.checkpoint import CheckPoint
from rootstats.ml.run.inference import InferenceSession, TaskType


def _classes() -> list[ClassDefinition]:
    return [
        ClassDefinition(0, "background", 0, 1, False, "#000000"),
        ClassDefinition(1, "target", 3, 1, False, "#FFFFFF"),
    ]


def test_assistant_uses_checkpoint_metadata_model(monkeypatch, tmp_path) -> None:
    path = tmp_path / "model.zip"
    path.touch()
    checkpoint = SimpleNamespace(meta=SimpleNamespace(model=SimpleNamespace(model="vit")))
    session = SimpleNamespace(
        task=TaskType.semantic_segmentation,
        class_values=(0, 3),
        input_size=(320, 240),
        preprocessing_config=[
            {
                "name": "clahe",
                "enabled": True,
                "options": {"clip_limit": 2.0, "tile_grid_size": 8},
            }
        ],
        preprocessing_metadata_present=True,
    )
    received: dict[str, object] = {}

    def load_checkpoint(_cls, source, device=None):
        received["source"] = source
        received["load_device"] = device
        return checkpoint

    def build_session(_cls, source, device="auto"):
        received["checkpoint"] = source
        received["session_device"] = device
        return session

    monkeypatch.setattr(CheckPoint, "load_from", classmethod(load_checkpoint))
    monkeypatch.setattr(InferenceSession, "from_checkpoint_data", classmethod(build_session))

    assistant = SegmentationInferenceAssistant.from_file(path, _classes(), device="cpu")

    assert assistant.info.model_name == "vit"
    assert assistant.info.class_values == (0, 3)
    assert assistant.info.input_size == (320, 240)
    assert assistant.info.preprocessing_config == session.preprocessing_config
    assert assistant.info.preprocessing_metadata_present is True
    assert received == {
        "source": path,
        "load_device": "cpu",
        "checkpoint": checkpoint,
        "session_device": "cpu",
    }


def test_assistant_rejects_weight_file_without_metadata(tmp_path) -> None:
    path = tmp_path / "model.pth"
    path.touch()

    with pytest.raises(ValueError):
        SegmentationInferenceAssistant.from_file(path, _classes())


def test_assistant_delegates_every_mask_prediction_to_the_shared_result() -> None:
    predicted = object()
    received: list[object] = []

    class Session:
        def predict_segmentation(self, image):
            received.append(image)
            return SimpleNamespace(prediction=predicted)

    info = SimpleNamespace()
    assistant = SegmentationInferenceAssistant(Session(), info)
    image = object()

    result = assistant.predict_mask(image)

    assert result is predicted
    assert received == [image]
