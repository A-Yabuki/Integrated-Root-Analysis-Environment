"""
Zip-backed persistence for trained model weights and ``TrainingMeta``.

Each model checkpoint file contains:

- ``meta.json`` — serialized :class:`~rootstats.ml.container.meta.TrainingMeta`
- ``params.pt`` — PyTorch ``state_dict`` saved with :func:`torch.save`

Exact-continuation checkpoints additionally contain ``training_state.pt``.

:class:`CheckPoint` writes archives via temporary files in the archive's parent
directory and reads archives from an isolated temporary directory.
"""

import os
import tempfile
import zipfile
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
from typing import Any

import torch

from rootstats.ml.container.meta import TrainingMeta
from rootstats.ml.run.training_state import (
    TRAINING_RUNTIME_STATE_VERSION,
    TrainingRuntimeState,
)
from rootstats.utils import json as js


@dataclass(frozen=True)
class CheckpointInspection:
    """Metadata-only checkpoint inspection result.

    Attributes
    ----------
    path:
        Inspected archive path.
    meta:
        Training metadata loaded without model tensors.
    contains_training_state:
        Whether ``training_state.pt`` is present.
    exact_resume_available:
        Whether the archive can be offered for exact continuation.
    exact_resume_reason:
        Stable reason code suitable for localized user messages.
    """

    path: Path
    meta: TrainingMeta
    contains_training_state: bool
    exact_resume_available: bool
    exact_resume_reason: str


def checkpoint_sha256(path: str | os.PathLike[str]) -> str:
    """Calculate a checkpoint archive SHA-256 digest.

    Parameters
    ----------
    path:
        Checkpoint archive path.

    Returns
    -------
    str
        Lowercase hexadecimal digest.
    """
    digest = sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class CheckPoint:
    """
    In-memory representation of a training checkpoint.

    Attributes
    ----------
    meta:
        Full training metadata (settings, results, device, timestamps).
    params:
        Model ``state_dict`` mapping parameter names to tensors.
    """

    def __init__(
        self,
        meta: TrainingMeta,
        params: dict[str, Any],
        training_state: TrainingRuntimeState | None = None,
        *,
        contains_training_state: bool | None = None,
    ):
        """Initialize an in-memory checkpoint.

        Parameters
        ----------
        meta:
            Training metadata.
        params:
            Model state dictionary.
        training_state:
            Optional exact-continuation runtime state.
        contains_training_state:
            Archive-presence flag used when runtime tensors were not loaded.
        """
        self.meta: TrainingMeta = meta
        self.params: dict[str, Any] = params
        self.training_state = training_state
        self.contains_training_state = (
            training_state is not None
            if contains_training_state is None
            else bool(contains_training_state)
        )

    @classmethod
    def inspect(cls, path: str | os.PathLike[str]) -> CheckpointInspection:
        """Inspect checkpoint metadata without loading tensor payloads.

        Parameters
        ----------
        path:
            Checkpoint archive path.

        Returns
        -------
        CheckpointInspection
            Metadata and exact-resume capability.
        """
        source = Path(path)
        with tempfile.TemporaryDirectory() as temp_dir, zipfile.ZipFile(source, "r") as archive:
            names = set(archive.namelist())
            if "meta.json" not in names or "params.pt" not in names:
                raise ValueError("Checkpoint archive is missing meta.json or params.pt.")
            archive.extract("meta.json", temp_dir)
            meta = js.from_file(TrainingMeta, Path(temp_dir) / "meta.json")
        contains_state = "training_state.pt" in names
        reason = "available"
        available = True
        if meta.result is None:
            available = False
            reason = "training_result_missing"
        elif not contains_state or meta.resume is None:
            available = False
            reason = "runtime_state_missing"
        elif meta.resume.schema_version != TRAINING_RUNTIME_STATE_VERSION:
            available = False
            reason = "unsupported_state_version"
        elif meta.resume.stop_reason == "early_stopping":
            available = False
            reason = "early_stopping"
        return CheckpointInspection(source, meta, contains_state, available, reason)

    @classmethod
    def load_from(
        cls,
        path: bytes | str | os.PathLike,
        device: str | None = None,
        *,
        load_training_state: bool = False,
    ) -> CheckPoint:
        """
        Load a checkpoint zip from disk.

        The archive is extracted into an isolated temporary directory, then
        ``meta.json`` and ``params.pt`` are read. This prevents checkpoint
        loading from overwriting files next to the archive.

        Parameters
        ----------
        path:
            Path to a ``.zip`` checkpoint file.
        device:
            Torch device string passed to :func:`torch.load` as ``map_location``.
            When ``None``, uses ``meta.device`` from the loaded metadata.
        load_training_state:
            Whether to load the optional optimizer and RNG payload.

        Returns
        -------
        CheckPoint
            Loaded metadata and model parameters.
        """
        path = os.fspath(path)
        with tempfile.TemporaryDirectory() as temp_dir:
            with zipfile.ZipFile(path, "r") as zf:
                names = set(zf.namelist())
                if "meta.json" not in names or "params.pt" not in names:
                    raise ValueError("Checkpoint archive is missing meta.json or params.pt.")
                zf.extract("meta.json", temp_dir)
                zf.extract("params.pt", temp_dir)
                if load_training_state and "training_state.pt" in names:
                    zf.extract("training_state.pt", temp_dir)

            tmp_meta_path = os.path.join(temp_dir, "meta.json")
            tmp_param_path = os.path.join(temp_dir, "params.pt")
            meta = js.from_file(TrainingMeta, tmp_meta_path)

            device = meta.device if device is None else device
            params = torch.load(tmp_param_path, map_location=torch.device(device), weights_only=True)
            training_state = None
            if load_training_state and "training_state.pt" in names:
                payload = torch.load(
                    os.path.join(temp_dir, "training_state.pt"),
                    map_location=torch.device("cpu"),
                    weights_only=True,
                )
                training_state = TrainingRuntimeState.from_payload(payload)

        return CheckPoint(
            meta,
            params,
            training_state,
            contains_training_state="training_state.pt" in names,
        )

    def save_to(self, path: bytes | str | os.PathLike) -> None:
        """
        Write this checkpoint to a zip file.

        Metadata and parameters are written as temporary files beside ``path``,
        compressed into the zip, then the temporary files are removed.

        Parameters
        ----------
        path:
            Destination ``.zip`` file path. Missing parent directories are
            created automatically.
        """
        path = os.fspath(path)
        destination = Path(path)
        parent_dir = destination.parent
        parent_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=parent_dir) as temp_dir:
            temp_root = Path(temp_dir)
            tmp_meta_path = temp_root / "meta.json"
            tmp_param_path = temp_root / "params.pt"
            tmp_state_path = temp_root / "training_state.pt"
            tmp_archive_path = temp_root / "checkpoint.zip"

            js.to_file(self.meta, tmp_meta_path)
            torch.save(self.params, tmp_param_path)
            if self.training_state is not None:
                torch.save(self.training_state.to_payload(), tmp_state_path)

            with zipfile.ZipFile(tmp_archive_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
                zf.write(tmp_meta_path, "meta.json")
                zf.write(tmp_param_path, "params.pt")
                if self.training_state is not None:
                    zf.write(tmp_state_path, "training_state.pt")
            os.replace(tmp_archive_path, destination)
