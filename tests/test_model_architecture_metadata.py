from rootstats.ml.run.builder import complete_model_architecture


def test_deeplab_architecture_metadata_contains_explicit_defaults() -> None:
    architecture = complete_model_architecture("deeplabv3+", {})

    assert architecture == {
        "mid_layer_num": 16,
        "mid_layer_scale": 16,
        "normalization": "batch",
        "activation": "relu",
    }


def test_deeplab_architecture_metadata_preserves_selected_functions() -> None:
    architecture = complete_model_architecture(
        "deeplabv3+",
        {"normalization": "batch", "activation": "gelu"},
    )

    assert architecture["normalization"] == "batch"
    assert architecture["activation"] == "gelu"
