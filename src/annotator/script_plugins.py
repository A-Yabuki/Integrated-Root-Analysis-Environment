"""Registration and isolated execution support for user annotation scripts."""

from __future__ import annotations

import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np

from annotator.classes import ClassDefinition

REGISTRY_FILENAME = "annotation_scripts.json"
PLUGIN_PROTOCOL_VERSION = 1


@dataclass(frozen=True)
class ScriptPlugin:
    """A registered Python script available from the annotation UI.

    Parameters
    ----------
    name:
        User-visible script name.
    path:
        Absolute source path.
    """

    name: str
    path: Path


@dataclass
class ScriptInvocation:
    """One isolated script execution and its temporary files.

    Parameters
    ----------
    plugin:
        Registered script being invoked.
    temporary_directory:
        Isolated working-directory lifetime manager.
    request_path, output_mask_path, output_result_path:
        Protocol input and output paths.
    expected_mask_shape:
        Required output mask shape.
    allowed_class_values:
        Class values accepted in output masks.
    """

    plugin: ScriptPlugin
    temporary_directory: tempfile.TemporaryDirectory
    request_path: Path
    output_mask_path: Path
    output_result_path: Path
    expected_mask_shape: tuple[int, int]
    allowed_class_values: frozenset[int]

    @property
    def command(self) -> tuple[str, list[str]]:
        """Return the command used to launch the script.

        Returns
        -------
        tuple[str, list[str]]
            Interpreter path and argument list.
        """
        return sys.executable, [str(self.plugin.path), str(self.request_path)]

    def collect_result(self) -> ScriptResult:
        """Validate and load optional script outputs.

        Returns
        -------
        ScriptResult
            Validated mask and message.

        Raises
        ------
        ValueError
            If an output mask has an invalid shape, type, or class value.
        """
        try:
            message = _read_result_message(self.output_result_path)
            mask = None
            if self.output_mask_path.exists():
                mask = np.load(self.output_mask_path, allow_pickle=False)
                _validate_output_mask(mask, self.expected_mask_shape, self.allowed_class_values)
                mask = np.ascontiguousarray(mask.astype(np.uint8, copy=False))
            return ScriptResult(mask=mask, message=message)
        finally:
            self.temporary_directory.cleanup()

    def discard(self) -> None:
        """Remove temporary invocation files without consuming an output."""
        self.temporary_directory.cleanup()


@dataclass(frozen=True)
class ScriptResult:
    """The validated result returned by a script.

    Parameters
    ----------
    mask:
        Optional class-value mask.
    message:
        Optional status message.
    """

    mask: np.ndarray | None
    message: str | None


class ScriptPluginRegistry:
    """JSON-backed registry for user-selected annotation scripts.

    Parameters
    ----------
    config_dir:
        Directory containing the registry JSON.
    """

    def __init__(self, config_dir: Path) -> None:
        self._path = config_dir / REGISTRY_FILENAME

    def list_plugins(self) -> list[ScriptPlugin]:
        """List registered scripts whose source files remain available.

        Returns
        -------
        list[ScriptPlugin]
            Valid plugins sorted by name.
        """
        if not self._path.exists():
            return []
        try:
            with self._path.open(encoding="utf-8") as file:
                payload = json.load(file)
        except OSError, json.JSONDecodeError:
            return []

        plugins: list[ScriptPlugin] = []
        for item in payload.get("scripts", []):
            try:
                path = Path(item["path"]).resolve()
                if path.is_file() and path.suffix.lower() == ".py":
                    plugins.append(ScriptPlugin(name=str(item["name"]), path=path))
            except KeyError, OSError, TypeError:
                continue
        return sorted(plugins, key=lambda plugin: plugin.name.casefold())

    def register(self, script_path: Path) -> ScriptPlugin:
        """Register a script, replacing an existing path entry.

        Parameters
        ----------
        script_path:
            Existing ``.py`` file to register.

        Returns
        -------
        ScriptPlugin
            Registered plugin descriptor.

        Raises
        ------
        ValueError
            If the path is not an existing Python file.
        """
        path = Path(script_path).resolve()
        if not path.is_file() or path.suffix.lower() != ".py":
            raise ValueError("Only existing Python (.py) script files can be registered.")

        plugin = ScriptPlugin(name=path.stem, path=path)
        plugins = [item for item in self.list_plugins() if item.path != path]
        plugins.append(plugin)
        self._save(plugins)
        return plugin

    def _save(self, plugins: Iterable[ScriptPlugin]) -> None:
        """Replace the registry file with the supplied plugin descriptors.

        Parameters
        ----------
        plugins:
            Plugin descriptors to serialize as UTF-8 JSON.
        """
        self._path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": PLUGIN_PROTOCOL_VERSION,
            "scripts": [{"name": item.name, "path": str(item.path)} for item in plugins],
        }
        with self._path.open("w", encoding="utf-8") as file:
            json.dump(payload, file, indent=2, ensure_ascii=False)


def create_invocation(
    plugin: ScriptPlugin,
    *,
    image_path: Path,
    label_path: Path,
    mask: np.ndarray,
    classes: Iterable[ClassDefinition],
) -> ScriptInvocation:
    """Write an isolated request for a script invocation.

    Parameters
    ----------
    plugin:
        Script to execute.
    image_path, label_path:
        Current project image and label paths.
    mask:
        Current class-value mask.
    classes:
        Active project class definitions.

    Returns
    -------
    ScriptInvocation
        Invocation paths and validation constraints.
    """
    temporary_directory = tempfile.TemporaryDirectory(prefix="irae-annotation-script-")
    work_dir = Path(temporary_directory.name)
    current_mask_path = work_dir / "current_mask.npy"
    output_mask_path = work_dir / "output_mask.npy"
    output_result_path = work_dir / "result.json"
    request_path = work_dir / "request.json"
    classes = list(classes)

    np.save(current_mask_path, mask, allow_pickle=False)
    request = {
        "protocol_version": PLUGIN_PROTOCOL_VERSION,
        "image_path": str(image_path),
        "label_path": str(label_path),
        "current_mask_path": str(current_mask_path),
        "output_mask_path": str(output_mask_path),
        "output_result_path": str(output_result_path),
        "classes": [item.to_dict() for item in classes],
    }
    with request_path.open("w", encoding="utf-8") as file:
        json.dump(request, file, indent=2, ensure_ascii=False)

    return ScriptInvocation(
        plugin=plugin,
        temporary_directory=temporary_directory,
        request_path=request_path,
        output_mask_path=output_mask_path,
        output_result_path=output_result_path,
        expected_mask_shape=tuple(mask.shape[:2]),
        allowed_class_values=frozenset(item.value for item in classes),
    )


def _read_result_message(path: Path) -> str | None:
    """Read an optional user-facing message from a script result file.

    Parameters
    ----------
    path:
        JSON result path written by the plugin script.

    Returns
    -------
    str or None
        Message converted to text, or ``None`` when absent.
    """
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as file:
        payload = json.load(file)
    message = payload.get("message")
    return str(message) if message is not None else None


def _validate_output_mask(mask: np.ndarray, expected_shape: tuple[int, int], allowed_values: frozenset[int]) -> None:
    """Validate a plugin-produced annotation mask.

    Parameters
    ----------
    mask:
        Candidate two-dimensional integer mask.
    expected_shape:
        Required image-aligned mask shape.
    allowed_values:
        Project class values permitted in the mask.

    Raises
    ------
    ValueError
        If shape, data type, or class values are invalid.
    """
    if mask.ndim != 2 or mask.shape != expected_shape:
        raise ValueError(f"Output mask shape must be {expected_shape}, got {mask.shape}.")
    if not np.issubdtype(mask.dtype, np.integer):
        raise ValueError("Output mask must have an integer data type.")
    values = {int(value) for value in np.unique(mask)}
    invalid_values = values - allowed_values
    if invalid_values:
        raise ValueError(f"Output mask contains undefined class values: {sorted(invalid_values)}.")
