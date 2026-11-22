"""Allocation-free, conservative RAM/VRAM estimates for segmentation training.

Model tensors and a training forward pass live on PyTorch's meta device. No
weights are downloaded and no image pixels, checkpoint tensors, or CUDA batches
are loaded. These estimates are planning aids, not measured memory peaks.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil
from pathlib import Path
from typing import Any, Sequence

import psutil
import torch
from PIL import Image

MIB = 1024**2
SAFETY_FACTOR = 1.25


@dataclass(frozen=True)
class MemoryEstimate:
    """Additional memory demand compared with currently available memory."""

    name: str
    required_bytes: int
    available_bytes: int | None
    total_bytes: int | None

    @property
    def status(self) -> str:
        if self.available_bytes is None:
            return "unknown"
        if self.required_bytes > self.available_bytes:
            return "insufficient"
        if self.required_bytes > self.available_bytes * 0.8:
            return "tight"
        return "available"

    def to_dict(self) -> dict[str, Any]:
        return {**asdict(self), "status": self.status}


@dataclass(frozen=True)
class TrainingResourceEstimate:
    """A snapshot of demand and capacity for the selected training settings."""

    model_name: str
    image_count: int
    input_size: tuple[int, int]
    batch_size: int
    parameter_count: int
    parameter_bytes: int
    optimizer_bytes: int
    activation_bytes: int
    dataset_bytes: int
    host: MemoryEstimate
    gpus: tuple[MemoryEstimate, ...]

    @property
    def status(self) -> str:
        statuses = {item.status for item in (self.host, *self.gpus)}
        return next(value for value in ("insufficient", "unknown", "tight", "available") if value in statuses)

    def to_dict(self) -> dict[str, Any]:
        result = asdict(self)
        result.update(
            host=self.host.to_dict(),
            gpus=[item.to_dict() for item in self.gpus],
            status=self.status,
            safety_factor=SAFETY_FACTOR,
            precision_assumption="float32 (conservative even when CUDA AMP is enabled)",
            note="Estimated additional RAM/VRAM, not a guarantee or a training-time estimate. "
            "Kernel workspaces, allocator fragmentation, preprocessing and other applications may change actual usage.",
        )
        return result


def _image_sizes(pairs: Sequence[tuple[Path, Path]]) -> list[tuple[int, int]]:
    """Read only headers; follow the first-image sizing used by the loader."""
    sizes = []
    for image_path, label_path in pairs:
        with Image.open(image_path) as image:
            size = image.size
        with Image.open(label_path) as label:
            if label.size != size:
                raise ValueError(f"Image and label dimensions differ: {image_path}")
        sizes.append(size)
    return sizes


def _model_memory(
    model_name: str,
    architecture: dict[str, Any],
    num_classes: int,
    size: tuple[int, int],
    batch_size: int,
) -> tuple[int, int, int, int, int]:
    """Count parameters, buffers and saved activations without allocating data."""
    from rootstats.ml.run.builder import create_segmentation_model

    width, height = size
    construction = dict(architecture)
    construction["pretrained_backbone"] = False
    with torch.device("meta"), torch.enable_grad():
        model = create_segmentation_model(model_name, num_classes, construction, max(size))
        parameters = tuple(model.parameters())
        buffers = tuple(model.buffers())
        parameter_count = sum(tensor.numel() for tensor in parameters)
        parameter_bytes = sum(tensor.numel() * tensor.element_size() for tensor in parameters)
        gradient_bytes = sum(tensor.numel() * tensor.element_size() for tensor in parameters if tensor.requires_grad)
        buffer_bytes = sum(tensor.numel() * tensor.element_size() for tensor in buffers)
        # Storage objects remain alive as dictionary keys, so shared views are
        # counted once; meta tensors all have data_ptr()==0, which cannot be used.
        model_storage = {tensor.untyped_storage() for tensor in (*parameters, *buffers)}
        saved_storage = {}

        def pack(tensor: torch.Tensor) -> torch.Tensor:
            storage = tensor.untyped_storage()
            if storage not in model_storage:
                saved_storage[storage] = storage.nbytes()
            return tensor.detach()

        with torch.autograd.graph.saved_tensors_hooks(pack, lambda tensor: tensor):
            output = model(torch.empty((batch_size, 3, height, width), dtype=torch.float32))
            if tuple(output.shape) != (batch_size, num_classes, height, width):
                raise ValueError(
                    f"Model output {tuple(output.shape)} does not match training labels "
                    f"({batch_size}, {height}, {width}). Check the model image_size and source images."
                )
            torch.nn.functional.cross_entropy(output, torch.empty((batch_size, height, width), dtype=torch.long))
        activation_bytes = sum(saved_storage.values())
    return parameter_count, parameter_bytes, gradient_bytes, buffer_bytes, activation_bytes


def estimate_training_resources(
    pairs: Sequence[tuple[Path, Path]],
    *,
    model_name: str,
    architecture: dict[str, Any],
    num_classes: int,
    batch_size: int,
    optimizer_method: str,
    optimizer_options: dict[str, Any],
    device: str = "cpu",
    gpu_ids: Sequence[int] = (),
    num_workers: int = 0,
    use_cache: bool = False,
    checkpoint_source: bool = False,
) -> TrainingResourceEstimate:
    """Estimate a run before data loading, model allocation, or resume loading.

    FP32 saved activations are doubled to reserve backward intermediates, with
    a further 25% margin and fixed runtime overhead. CUDA AMP savings are not
    assumed. A configured full batch is used even for smaller data partitions.
    DataParallel is budgeted per device, including optimizer state and gathered
    inputs/outputs on the primary GPU. CPU staging and checkpoint snapshots are
    included in host demand. Disk space and wall-clock duration are not estimated.
    """
    from rootstats.ml.run.builder import resolve_compute_device

    if len(pairs) < 2 or num_classes < 2:
        raise ValueError("Training estimation requires two labeled images and two non-ignored classes.")
    if batch_size < 1 or num_workers < 0:
        raise ValueError("batch_size must be positive and num_workers must be non-negative.")
    if optimizer_method not in {"AdamW", "SGD"}:
        raise ValueError(f"Unsupported optimizer: {optimizer_method}")
    if device != "cpu" and device != "cuda" and not device.startswith("cuda:"):
        raise ValueError(f"Unsupported training device: {device}")
    selected = list(gpu_ids)
    if device.startswith("cuda:") and not selected:
        selected = [int(device.split(":", 1)[1])]
    if len(selected) != len(set(selected)):
        raise ValueError("GPU IDs must be unique.")
    target = resolve_compute_device(device, selected)
    selected = (selected or [target.index]) if target.type == "cuda" else []
    sizes = _image_sizes(pairs)
    width, height = sizes[0]
    pixels = width * height
    max_pixels = max(w * h for w, h in sizes)
    dataset_bytes = sum(w * h for w, h in sizes) * (3 + 8)  # BGR uint8 + int64 labels
    # Use the largest scatter chunk on each GPU, conservatively accounting for
    # uneven batches (and devices unused when batch_size < GPU count).
    local_batch = ceil(batch_size / max(1, len(selected)))
    count, weights, gradients, buffers, activations = _model_memory(
        model_name, architecture, num_classes, sizes[0], local_batch
    )
    state_copies = 2 if optimizer_method == "AdamW" else int(float(optimizer_options.get("momentum", 0.9)) != 0)
    optimizer_bytes = gradients * state_copies
    local_io = local_batch * pixels * (3 * 4 + 8 + num_classes * 4)
    full_io = batch_size * pixels * (3 * 4 + 8 + num_classes * 4)
    working = 2 * activations + 3 * local_io
    persistent = weights + gradients + buffers

    # Four parallel decodes/statistics jobs retain float64 moments, masks and
    # temporary arrays. Windows loader workers can copy their dataset partition.
    # create_bundle reads every cached item to calculate statistics/fingerprints
    # and retains it until __getitem__ compresses it. Caching therefore does not
    # remove the initial full-dataset peak or the first worker copies.
    resident_data = dataset_bytes
    dataset_copies = 1 + num_workers
    preparation = min(4, len(pairs)) * max_pixels * 160
    if use_cache:
        preparation += min(4, len(pairs)) * max_pixels * 22  # hashing and serialization copies
    loader_memory = (2 * num_workers + 2) * full_io + max(1, num_workers) * max_pixels * 128
    # CPU checkpoint construction, serialization and an optional retained source
    # archive can overlap with data and the running model.
    checkpoint_memory = (weights + buffers + optimizer_bytes) * (3 if checkpoint_source else 2)
    # Validation retains int64 truth/prediction maps until metric evaluation.
    # Group splitting can make the validation partition larger than its ratio;
    # use all samples as an upper budget, at the loader's actual output size.
    validation_memory = len(pairs) * pixels * 16
    host_working = resident_data * dataset_copies + max(preparation, loader_memory + validation_memory) + checkpoint_memory
    gpu_estimates = []
    if selected:
        # A real model is initially constructed on CPU before being transferred.
        host_working += weights + buffers
        for position, gpu_id in enumerate(selected):
            primary_extra = optimizer_bytes + gradients + 3 * full_io if position == 0 else 0
            demand = ceil((persistent + working + primary_extra) * SAFETY_FACTOR) + 512 * MIB
            try:
                free, total = torch.cuda.mem_get_info(gpu_id)
                # Live tensors are already excluded by mem_get_info. Unused
                # cached allocator blocks are reusable by this same process.
                reusable = max(0, torch.cuda.memory_reserved(gpu_id) - torch.cuda.memory_allocated(gpu_id))
                available = min(total, free + reusable)
            except (RuntimeError, OSError):
                available = total = None
            gpu_estimates.append(MemoryEstimate(f"cuda:{gpu_id}", demand, available, total))
    else:
        host_working += persistent + optimizer_bytes + gradients + working
    try:
        memory = psutil.virtual_memory()
        host_available, host_total = int(memory.available), int(memory.total)
    except (OSError, RuntimeError):
        host_available = host_total = None
    host = MemoryEstimate("RAM", ceil(host_working * SAFETY_FACTOR) + 256 * MIB, host_available, host_total)
    return TrainingResourceEstimate(
        model_name, len(pairs), sizes[0], batch_size, count, weights, optimizer_bytes,
        activations, dataset_bytes, host, tuple(gpu_estimates),
    )
