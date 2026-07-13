"""
Zip-backed persistence for trained model weights and ``TrainingMeta``.

Each checkpoint file contains:

- ``meta.json`` — serialized :class:`~rootstats.ml.container.meta.TrainingMeta`
- ``params.pt`` — PyTorch ``state_dict`` saved with :func:`torch.save`

:class:`CheckPoint` reads and writes this layout via temporary files in the
archive's parent directory, then removes them after the zip is assembled or loaded.
"""

import os
import zipfile
from typing import Any

import torch

from rootstats.utils import json as js
from rootstats.ml.container.meta import TrainingMeta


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

    def __init__(self, meta: TrainingMeta, params: dict[str, Any]):
        self.meta: TrainingMeta = meta
        self.params: dict[str, Any] = params

    @classmethod
    def load_from(cls, path: bytes | str | os.PathLike, device: str | None = None) -> CheckPoint:
        """
        Load a checkpoint zip from disk.

        The archive is extracted next to ``path``, ``meta.json`` and ``params.pt``
        are read, then the extracted files are deleted.

        Parameters
        ----------
        path:
            Path to a ``.zip`` checkpoint file.
        device:
            Torch device string passed to :func:`torch.load` as ``map_location``.
            When ``None``, uses ``meta.device`` from the loaded metadata.

        Returns
        -------
        CheckPoint
            Loaded metadata and model parameters.
        """
        path = os.fspath(path)
        parent_dir = os.path.dirname(path)

        tmp_meta_path = os.path.join(parent_dir, "meta.json")
        tmp_param_path = os.path.join(parent_dir, "params.pt")

        with zipfile.ZipFile(path, "r") as zf:
            zf.extractall(parent_dir)

        meta = js.from_file(TrainingMeta, tmp_meta_path)

        device = meta.device if device is None else device
        params = torch.load(tmp_param_path, map_location=torch.device(device), weights_only=True)

        os.remove(tmp_meta_path)
        os.remove(tmp_param_path)

        return CheckPoint(meta, params)

    def save_to(self, path: bytes | str | os.PathLike) -> None:
        """
        Write this checkpoint to a zip file.

        Metadata and parameters are written as temporary files beside ``path``,
        compressed into the zip, then the temporary files are removed.

        Parameters
        ----------
        path:
            Destination ``.zip`` file path. Parent directories are not created
            automatically; callers should ensure the directory exists.
        """
        path = os.fspath(path)
        parent_dir = os.path.dirname(path)

        tmp_meta_path = os.path.join(parent_dir, "meta.json")
        tmp_param_path = os.path.join(parent_dir, "params.pt")

        js.to_file(self.meta, tmp_meta_path)
        torch.save(self.params, tmp_param_path)

        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(tmp_meta_path, "meta.json")
            zf.write(tmp_param_path, "params.pt")

        os.remove(tmp_meta_path)
        os.remove(tmp_param_path)
