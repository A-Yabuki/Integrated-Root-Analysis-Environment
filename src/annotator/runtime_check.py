"""Non-interactive runtime verification for source and frozen distributions."""

from __future__ import annotations

import importlib
import importlib.metadata
import json
import sys
import traceback
from pathlib import Path
from typing import Any

REQUIRED_MODULES = (
    "aiofiles",
    "cv2",
    "cvxopt",
    "cvxpy",
    "exifread",
    "matplotlib",
    "numpy",
    "onnxscript",
    "pandas",
    "psutil",
    "PySide6",
    "skimage",
    "tensorboard",
    "torch",
    "torchvision",
    "tqdm",
    "typeguard",
    "annotator.inference",
    "annotator.startup",
    "annotator.ui.crop_tool",
    "annotator.ui.probability_viewer",
    "annotator.ui.registration_tool",
    "rootstats.analysis",
    "rootstats.ml.modules.deeplabv3plus",
    "rootstats.ml.modules.unet",
    "rootstats.ml.modules.vit",
    "rootstats.ml.run.inference",
    "rootstats.ml.run.prediction_export",
    "rootstats.ui.widgets.splash",
)


def collect_runtime_check() -> dict[str, Any]:
    """Import required modules and return distribution diagnostics.

    Returns
    -------
    dict[str, Any]
        JSON-compatible runtime status and module versions.

    Raises
    ------
    ImportError
        If any required runtime module cannot be imported.
    """
    modules: dict[str, str] = {}
    for module_name in REQUIRED_MODULES:
        module = importlib.import_module(module_name)
        package_name = module_name.split(".", maxsplit=1)[0]
        try:
            version = importlib.metadata.version(package_name)
        except importlib.metadata.PackageNotFoundError:
            version = str(getattr(module, "__version__", "local"))
        modules[module_name] = version
    return {
        "status": "ok",
        "python": sys.version,
        "frozen": bool(getattr(sys, "frozen", False)),
        "executable": str(Path(sys.executable).resolve()),
        "modules": modules,
    }


def write_runtime_check(output_path: Path) -> None:
    """Write runtime diagnostics to a JSON file.

    Parameters
    ----------
    output_path:
        Destination JSON path used by the distribution builder.
    """
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    try:
        result = collect_runtime_check()
    except BaseException as exc:
        result = {
            "status": "error",
            "python": sys.version,
            "frozen": bool(getattr(sys, "frozen", False)),
            "executable": str(Path(sys.executable).resolve()),
            "error_type": type(exc).__name__,
            "error": str(exc),
            "traceback": traceback.format_exc(),
        }
    output_path.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    if result["status"] != "ok":
        raise RuntimeError(f"Runtime self-check failed: {result['error']}") from None
