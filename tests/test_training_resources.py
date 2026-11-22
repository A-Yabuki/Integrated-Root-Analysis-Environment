"""Resource estimates must detect unsafe settings without allocating a run."""

from dataclasses import replace
from types import SimpleNamespace

import pytest
import torch
from PIL import Image

from rootstats.ml.run import builder, resources


@pytest.fixture
def pairs(tmp_path):
    result = []
    for index in range(2):
        image = tmp_path / f"image-{index}.png"
        label = tmp_path / f"label-{index}.png"
        Image.new("RGB", (32, 32)).save(image)
        Image.new("RGB", (32, 32)).save(label)
        result.append((image, label))
    return result


@pytest.fixture(autouse=True)
def host_capacity(monkeypatch):
    monkeypatch.setattr(resources.psutil, "virtual_memory", lambda: SimpleNamespace(available=64 * 1024**3, total=128 * 1024**3))


def estimate(pairs, **overrides):
    settings = dict(
        model_name="unet", architecture={"base_channels": 4, "depth": 2},
        num_classes=2, batch_size=2, optimizer_method="AdamW", optimizer_options={},
    )
    settings.update(overrides)
    return resources.estimate_training_resources(pairs, **settings)


def test_estimation_reads_headers_only_and_preserves_rng(pairs, monkeypatch):
    def forbid_pixels(*_args, **_kwargs):
        pytest.fail("The estimate decoded image pixels")

    monkeypatch.setattr(Image.Image, "load", forbid_pixels)
    state = torch.get_rng_state().clone()
    result = estimate(pairs)
    assert torch.equal(state, torch.get_rng_state())
    assert result.dataset_bytes == 2 * 32 * 32 * 11
    assert result.parameter_count == 7474
    assert result.parameter_bytes == 7474 * 4
    assert result.optimizer_bytes == result.parameter_bytes * 2
    assert result.status == "available"
    assert result.gpus == ()


def test_batch_image_size_and_model_width_increase_demand(pairs, monkeypatch):
    small = estimate(pairs)
    batch = estimate(pairs, batch_size=4)
    wide = estimate(pairs, architecture={"base_channels": 8, "depth": 2})
    monkeypatch.setattr(resources, "_image_sizes", lambda _pairs: [(64, 64)] * 2)
    large = estimate(pairs)
    assert batch.activation_bytes > small.activation_bytes
    assert batch.host.required_bytes > small.host.required_bytes
    assert wide.parameter_count > small.parameter_count
    assert wide.host.required_bytes > small.host.required_bytes
    assert large.dataset_bytes == small.dataset_bytes * 4
    assert large.activation_bytes > small.activation_bytes


def test_optimizer_momentum_workers_cache_and_checkpoint_are_accounted_for(pairs):
    adam = estimate(pairs)
    sgd = estimate(pairs, optimizer_method="SGD")
    no_momentum = estimate(pairs, optimizer_method="SGD", optimizer_options={"momentum": 0})
    assert adam.optimizer_bytes == 2 * sgd.optimizer_bytes
    assert no_momentum.optimizer_bytes == 0
    assert adam.host.required_bytes > sgd.host.required_bytes > no_momentum.host.required_bytes
    assert estimate(pairs, num_workers=2).host.required_bytes > adam.host.required_bytes
    assert estimate(pairs, checkpoint_source=True).host.required_bytes > adam.host.required_bytes
    many_pairs = pairs * 20
    # Cached inputs are still retained during initial statistics calculation.
    assert estimate(many_pairs, use_cache=True).host.required_bytes >= estimate(many_pairs).host.required_bytes


def test_each_gpu_is_checked_and_primary_carries_optimizer_and_gather(pairs, monkeypatch):
    monkeypatch.setattr(builder, "available_gpu_devices", lambda: [(0, "large"), (2, "busy")])
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda index: (16 * 1024**3 if index == 0 else 1, 24 * 1024**3))
    monkeypatch.setattr(torch.cuda, "memory_reserved", lambda _index: 0)
    monkeypatch.setattr(torch.cuda, "memory_allocated", lambda _index: 0)
    result = estimate(pairs, device="cuda", gpu_ids=[0, 2], batch_size=5)
    assert [item.name for item in result.gpus] == ["cuda:0", "cuda:2"]
    assert result.gpus[0].required_bytes > result.gpus[1].required_bytes
    assert result.gpus[0].status == "available"
    assert result.gpus[1].status == result.status == "insufficient"
    single = estimate(pairs, device="cuda:0", batch_size=5)
    assert single.activation_bytes > result.activation_bytes


def test_unavailable_capacity_is_unknown_not_safe(pairs, monkeypatch):
    def unavailable(*_args):
        raise OSError("capacity unavailable")

    monkeypatch.setattr(resources.psutil, "virtual_memory", unavailable)
    monkeypatch.setattr(builder, "available_gpu_devices", lambda: [(0, "GPU")])
    monkeypatch.setattr(torch.cuda, "mem_get_info", unavailable)
    result = estimate(pairs, device="cuda:0")
    assert result.status == "unknown"
    assert result.host.available_bytes is None
    assert result.gpus[0].available_bytes is None
    assert result.to_dict()["gpus"][0]["status"] == "unknown"


def test_status_thresholds_and_serialization(pairs):
    result = estimate(pairs)
    demand = result.host.required_bytes
    tight = replace(result, host=replace(result.host, available_bytes=int(demand * 1.1)))
    insufficient = replace(result, host=replace(result.host, available_bytes=demand - 1))
    assert tight.status == "tight"
    assert insufficient.status == "insufficient"
    assert insufficient.to_dict()["host"]["status"] == "insufficient"
    assert result.to_dict()["safety_factor"] == 1.25


@pytest.mark.parametrize("name,architecture", [
    ("unet", {"base_channels": 4, "depth": 2, "normalization": "batch"}),
    ("deeplabv3+", {"mid_layer_num": 1}),
    ("deeplabv3+", {"mid_layer_num": 1, "context_module": "ksaspp"}),
    ("deeplabv3+", {"backbone_type": "resnet50", "pretrained_backbone": True}),
    ("vit", {"image_size": 32}),
])
def test_supported_models_use_meta_without_weight_downloads(pairs, monkeypatch, name, architecture):
    factory = builder.create_segmentation_model

    def check_factory(*args):
        assert torch.get_default_device().type == "meta"
        assert args[2]["pretrained_backbone"] is False
        model = factory(*args)
        assert all(parameter.device.type == "meta" for parameter in model.parameters())
        return model

    monkeypatch.setattr(builder, "create_segmentation_model", check_factory)
    result = estimate(pairs, model_name=name, architecture=architecture)
    assert result.parameter_count > 0
    assert result.activation_bytes > 0
    # The constructor setting must not alter the user's pretrained flag.
    if "pretrained_backbone" in architecture:
        assert architecture["pretrained_backbone"] is True


def test_impractically_large_model_is_estimated_without_real_tensors(pairs, monkeypatch):
    monkeypatch.setattr(resources, "_image_sizes", lambda _pairs: [(4096, 4096)] * 2)
    result = estimate(pairs, architecture={"base_channels": 512, "depth": 5}, batch_size=16)
    assert result.host.required_bytes > 1024**4
    assert result.status == "insufficient"


def test_incompatible_vit_and_mismatched_labels_fail_before_training(pairs):
    with pytest.raises(ValueError, match="does not match training labels"):
        estimate(pairs, model_name="vit", architecture={"image_size": 64})
    Image.new("RGB", (64, 32)).save(pairs[0][1])
    with pytest.raises(ValueError, match="dimensions differ"):
        estimate(pairs)
