"""Serializable runtime state used for exact training continuation."""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Iterable

import numpy as np
import torch

if TYPE_CHECKING:
    from torch.utils.data import DataLoader

    from rootstats.ml.run.trainer import Trainer


TRAINING_RUNTIME_STATE_VERSION = 1


@dataclass
class TrainingRuntimeState:
    """State required to continue training at a completed epoch boundary.

    Parameters
    ----------
    schema_version:
        Serialization schema version.
    completed_epoch:
        Absolute epoch represented by the state.
    stop_reason:
        Why the associated epoch ended.
    dataset_fingerprint:
        Fingerprint of the exact training input and fixed settings.
    optimizer_state, scheduler_state, scaler_state:
        PyTorch runtime component state dictionaries.
    adviser_state:
        Best-score and early-stopping state.
    python_random_state, numpy_random_state, torch_random_state,
    cuda_random_states:
        Random-number-generator states captured after the epoch.
    dataloader_random_states:
        Generator states used by the training and validation data loaders.
    """

    schema_version: int
    completed_epoch: int
    stop_reason: str
    dataset_fingerprint: str
    optimizer_state: dict[str, Any]
    scheduler_state: dict[str, Any] | None
    scaler_state: dict[str, Any] | None
    adviser_state: dict[str, Any]
    python_random_state: tuple[Any, ...]
    numpy_random_state: dict[str, Any]
    torch_random_state: torch.Tensor
    cuda_random_states: list[torch.Tensor]
    dataloader_random_states: list[torch.Tensor | None]

    def to_payload(self) -> dict[str, Any]:
        """Return a mapping accepted by ``torch.save`` and weights-only loading.

        Returns
        -------
        dict[str, typing.Any]
            Serializable runtime-state payload.
        """
        return {
            "schema_version": self.schema_version,
            "completed_epoch": self.completed_epoch,
            "stop_reason": self.stop_reason,
            "dataset_fingerprint": self.dataset_fingerprint,
            "optimizer_state": self.optimizer_state,
            "scheduler_state": self.scheduler_state,
            "scaler_state": self.scaler_state,
            "adviser_state": self.adviser_state,
            "python_random_state": self.python_random_state,
            "numpy_random_state": self.numpy_random_state,
            "torch_random_state": self.torch_random_state,
            "cuda_random_states": self.cuda_random_states,
            "dataloader_random_states": self.dataloader_random_states,
        }

    @classmethod
    def from_payload(cls, payload: dict[str, Any]) -> TrainingRuntimeState:
        """Validate and construct a runtime state from a loaded mapping.

        Parameters
        ----------
        payload:
            Mapping loaded from ``training_state.pt``.

        Returns
        -------
        TrainingRuntimeState
            Validated runtime state.

        Raises
        ------
        ValueError
            If the payload uses an unsupported schema.
        """
        version = int(payload.get("schema_version", 0))
        if version != TRAINING_RUNTIME_STATE_VERSION:
            raise ValueError(f"Unsupported training runtime state version: {version}")
        return cls(
            schema_version=version,
            completed_epoch=int(payload["completed_epoch"]),
            stop_reason=str(payload.get("stop_reason", "epoch_complete")),
            dataset_fingerprint=str(payload["dataset_fingerprint"]),
            optimizer_state=dict(payload["optimizer_state"]),
            scheduler_state=(
                dict(payload["scheduler_state"])
                if payload.get("scheduler_state") is not None
                else None
            ),
            scaler_state=(
                dict(payload["scaler_state"])
                if payload.get("scaler_state") is not None
                else None
            ),
            adviser_state=dict(payload["adviser_state"]),
            python_random_state=tuple(payload["python_random_state"]),
            numpy_random_state=dict(payload["numpy_random_state"]),
            torch_random_state=payload["torch_random_state"].cpu(),
            cuda_random_states=[state.cpu() for state in payload.get("cuda_random_states", [])],
            dataloader_random_states=[
                state.cpu() if state is not None else None
                for state in payload.get("dataloader_random_states", [])
            ],
        )


def capture_training_runtime_state(
    trainer: Trainer,
    dataloaders: Iterable[DataLoader],
    *,
    completed_epoch: int,
    stop_reason: str,
    dataset_fingerprint: str,
) -> TrainingRuntimeState:
    """Capture exact-continuation state after a completed epoch.

    Parameters
    ----------
    trainer:
        Configured trainer containing optimizer, scheduler, scaler, and adviser.
    dataloaders:
        Training and validation loaders whose generator states are retained.
    completed_epoch:
        Absolute completed epoch.
    stop_reason:
        Reason the epoch ended.
    dataset_fingerprint:
        Fingerprint of fixed input conditions.

    Returns
    -------
    TrainingRuntimeState
        Snapshot suitable for ``resume_latest.zip``.
    """
    if trainer.optimizer is None:
        raise RuntimeError("Trainer optimizer is unavailable for runtime-state capture.")
    numpy_state = np.random.get_state()
    loader_states: list[torch.Tensor | None] = []
    for loader in dataloaders:
        generator = getattr(loader, "generator", None)
        loader_states.append(generator.get_state().cpu() if generator is not None else None)
    return TrainingRuntimeState(
        schema_version=TRAINING_RUNTIME_STATE_VERSION,
        completed_epoch=int(completed_epoch),
        stop_reason=str(stop_reason),
        dataset_fingerprint=str(dataset_fingerprint),
        optimizer_state=trainer.optimizer.state_dict(),
        scheduler_state=trainer.scheduler.state_dict() if trainer.scheduler is not None else None,
        scaler_state=trainer.scaler_state_dict(),
        adviser_state=trainer.adviser_state_dict(),
        python_random_state=random.getstate(),
        numpy_random_state={
            "bit_generator": numpy_state[0],
            "state": torch.from_numpy(numpy_state[1].copy()),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        torch_random_state=torch.random.get_rng_state().cpu(),
        cuda_random_states=(
            [state.cpu() for state in torch.cuda.get_rng_state_all()]
            if torch.cuda.is_available()
            else []
        ),
        dataloader_random_states=loader_states,
    )


def restore_training_runtime_state(
    state: TrainingRuntimeState,
    trainer: Trainer,
    dataloaders: Iterable[DataLoader],
) -> list[str]:
    """Restore optimizer, scheduler, scaler, and random generator states.

    Parameters
    ----------
    state:
        Runtime state loaded from a continuation checkpoint.
    trainer:
        Configured trainer whose model-dependent objects already exist.
    dataloaders:
        Newly constructed training and validation loaders.

    Returns
    -------
    list[str]
        Non-fatal adaptation warnings, primarily for device changes.

    Raises
    ------
    ValueError
        If scheduler presence differs from the saved configuration.
    RuntimeError
        If the trainer has no optimizer.
    """
    if trainer.optimizer is None:
        raise RuntimeError("Trainer optimizer is unavailable for runtime-state restore.")
    trainer.optimizer.load_state_dict(state.optimizer_state)
    if (trainer.scheduler is None) != (state.scheduler_state is None):
        raise ValueError("Scheduler configuration differs from the continuation checkpoint.")
    if trainer.scheduler is not None and state.scheduler_state is not None:
        trainer.scheduler.load_state_dict(state.scheduler_state)

    warnings: list[str] = []
    if not trainer.load_scaler_state_dict(state.scaler_state):
        warnings.append("amp_device_adapted")

    random.setstate(state.python_random_state)
    numpy_state = state.numpy_random_state
    np.random.set_state(
        (
            str(numpy_state["bit_generator"]),
            numpy_state["state"].cpu().numpy().astype(np.uint32, copy=False),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.random.set_rng_state(state.torch_random_state.cpu())
    if state.cuda_random_states:
        if torch.cuda.is_available():
            device_count = torch.cuda.device_count()
            for index, cuda_state in enumerate(state.cuda_random_states[:device_count]):
                torch.cuda.set_rng_state(cuda_state.cpu(), device=index)
            if device_count != len(state.cuda_random_states):
                warnings.append("cuda_rng_gpu_count_adapted")
        else:
            warnings.append("cuda_rng_cpu")

    loaders = list(dataloaders)
    for index, saved_state in enumerate(state.dataloader_random_states):
        if saved_state is None or index >= len(loaders):
            continue
        generator = getattr(loaders[index], "generator", None)
        if generator is not None:
            generator.set_state(saved_state.cpu())
    if len(loaders) != len(state.dataloader_random_states):
        warnings.append("dataloader_count_adapted")
    return warnings
