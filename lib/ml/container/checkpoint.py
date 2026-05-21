import os
import zipfile
from typing import Any

import torch

from .meta import TrainingMeta
from ...utils import json as js

class CheckPoint:
    def __init__(self, meta: TrainingMeta, params: dict[str, Any]):
        self.meta: TrainingMeta = meta
        self.params: dict[str, Any] = params

    @classmethod
    def load_from(cls, path: bytes| str | os.PathLike, device: str) -> CheckPoint:
        path = os.fspath(path)
        parent_dir = os.path.dirname(path)

        tmp_meta_path = os.path.join(parent_dir, "meta.json")
        tmp_param_path = os.path.join(parent_dir, "params.pt")

        # First, extract all files from zipfile
        with zipfile.ZipFile(path, 'r') as zf:
            zf.extractall(parent_dir)
        
        # Then, load extracted files
        meta = js.from_file(tmp_meta_path)
        params = torch.load(tmp_param_path, map_location=torch.device(device), weight_only=True)

        # Finaly, delete extracted files
        os.remove(tmp_meta_path)
        os.remove(tmp_param_path)

        return CheckPoint(meta, params)
    
    def save_to(self, path: bytes| str | os.PathLike) -> None:
        path = os.fspath(path)
        parent_dir = os.path.dirname(path)

        # First, save as temporary files
        tmp_meta_path = os.path.join(parent_dir, "meta.json")
        tmp_param_path = os.path.join(parent_dir, "params.pt")

        js.to_file(self.meta, tmp_meta_path)
        torch.save(self.params, tmp_param_path)

        # Then, compress as zipfile
        with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
            zf.write(tmp_meta_path, "meta.json")
            zf.write(tmp_param_path, "params.pt")
        
        # Finally, delete temporary files
        os.remove(tmp_meta_path)
        os.remove(tmp_param_path)
