"""Example user script for the IRAE annotation-script plugin interface."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np


def main(request_path: str) -> None:
    """Copy the current mask unchanged and return a status message.

    Parameters
    ----------
    request_path:
        JSON request path supplied by IRAE.
    """
    with Path(request_path).open(encoding="utf-8") as file:
        request = json.load(file)

    current_mask = np.load(request["current_mask_path"], allow_pickle=False)
    np.save(request["output_mask_path"], current_mask, allow_pickle=False)
    with Path(request["output_result_path"]).open("w", encoding="utf-8") as file:
        json.dump({"message": "Copied the current mask."}, file)


if __name__ == "__main__":
    main(sys.argv[1])
