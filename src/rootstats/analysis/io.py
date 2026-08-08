"""Persistence helpers for reproducible analysis output."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Mapping


def write_analysis_metadata(csv_path: str | Path, metadata: Mapping[str, object]) -> Path:
    """Write a JSON sidecar next to an analysis CSV file.

    Parameters
    ----------
    csv_path:
        Analysis CSV path used to derive the sidecar filename.
    metadata:
        JSON-compatible analysis settings and source information.

    Returns
    -------
    Path
        Written ``*.metadata.json`` path.
    """
    csv_path = Path(csv_path)
    output = csv_path.with_name(f"{csv_path.stem}.metadata.json")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as stream:
        json.dump(dict(metadata), stream, ensure_ascii=False, indent=2)
    return output
