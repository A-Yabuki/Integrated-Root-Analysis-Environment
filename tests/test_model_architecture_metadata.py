from pathlib import Path

from rootstats.ml.container.meta import TaskKind, TrainingType
from rootstats.ml.run.builder import TrainingConfig, complete_model_architecture


def test_deeplab_architecture_metadata_contains_explicit_defaults() -> None:
    architecture = complete_model_architecture("deeplabv3+", {})

    assert architecture == {
        "backbone_type": "xception",
        "pretrained_backbone": False,
        "mid_layer_num": 16,
        "mid_layer_scale": 16,
        "normalization": "group",
        "activation": "relu",
        "context_module": "aspp",
    }


def test_deeplab_architecture_metadata_preserves_selected_functions() -> None:
    architecture = complete_model_architecture(
        "deeplabv3+",
        {"normalization": "batch", "activation": "gelu"},
    )

    assert architecture["normalization"] == "batch"
    assert architecture["activation"] == "gelu"


def test_deeplab_architecture_metadata_preserves_context_module() -> None:
    architecture = complete_model_architecture(
        "deeplabv3+",
        {"context_module": "ksaspp"},
    )

    assert architecture["context_module"] == "ksaspp"


def test_unet_architecture_metadata_contains_standard_defaults() -> None:
    architecture = complete_model_architecture("unet", {})

    assert architecture == {
        "base_channels": 64,
        "depth": 4,
        "normalization": "none",
        "activation": "relu",
    }


def test_training_config_stores_preprocessing_in_input_metadata(tmp_path: Path) -> None:
    preprocessing = [
        {
            "name": "clahe",
            "enabled": True,
            "options": {"clip_limit": 3.0, "tile_grid_size": 12},
        }
    ]

    config = TrainingConfig.create_new(
        TrainingType.classification,
        TaskKind.semantic_segmentation,
        tmp_path,
        model_name="deeplabv3+",
        model_architecture={},
        optimizer_method="AdamW",
        optimizer_options={"lr": 1e-3},
        loss_method="CrossEntropy",
        loss_options=[1, 1],
        preprocessing=preprocessing,
    )

    assert config.meta.input is not None
    assert config.meta.input.preprocessing == preprocessing
