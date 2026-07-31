"""Project and image input helpers shared by CLI commands."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import cv2
import numpy as np

from annotator.project import IMAGE_EXTENSIONS, AnnotationProject, ImageEntry
from annotator.project_registry import ProjectProfile
from irae_cli.protocol import CliError, ExitCode


@dataclass(frozen=True)
class LoadedProject:
    """A project profile and its source path.

    Parameters
    ----------
    profile:
        Selected project configuration.
    source_path:
        JSON file from which the profile was loaded.
    """

    profile: ProjectProfile
    source_path: Path

    def annotation_project(self) -> AnnotationProject:
        """Create the UI-independent image and label project.

        Returns
        -------
        AnnotationProject
            Scanned image/label project.
        """
        return AnnotationProject(self.profile.image_dir, self.profile.label_dir, list(self.profile.classes))


def load_project(path: str | Path, project_name: str | None = None) -> LoadedProject:
    """Load a standalone profile or select one from ``projects.json``.

    Relative image and label directories are resolved against the project
    JSON file so automation does not depend on its working directory.

    Parameters
    ----------
    path:
        Standalone project JSON or registry JSON containing ``projects``.
    project_name:
        Required registry entry name when the registry contains more than one
        project.

    Returns
    -------
    LoadedProject
        Validated profile and source path.
    """
    source = Path(path).resolve()
    try:
        payload = json.loads(source.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        raise CliError(ExitCode.INPUT, "project_not_found", f"Project file does not exist: {source}") from exc
    except (OSError, json.JSONDecodeError) as exc:
        raise CliError(ExitCode.INPUT, "project_unreadable", f"Could not load project file: {source}") from exc
    if not isinstance(payload, dict):
        raise CliError(ExitCode.USAGE, "invalid_project", "Project JSON must contain an object.")

    candidates = payload.get("projects")
    if candidates is None:
        selected = payload.get("project", payload)
    else:
        if not isinstance(candidates, list) or not candidates:
            raise CliError(ExitCode.INPUT, "project_not_found", "The project registry contains no projects.")
        if project_name is None and len(candidates) != 1:
            raise CliError(ExitCode.USAGE, "project_name_required", "--project-name is required for a multi-project registry.")
        selected = next(
            (
                item
                for item in candidates
                if isinstance(item, dict) and (project_name is None or str(item.get("name", "")).casefold() == project_name.casefold())
            ),
            None,
        )
        if selected is None:
            raise CliError(ExitCode.INPUT, "project_not_found", f"Project was not found in registry: {project_name}")
    if not isinstance(selected, dict):
        raise CliError(ExitCode.USAGE, "invalid_project", "Selected project must be a JSON object.")

    normalized = dict(selected)
    for key in ("image_dir", "label_dir"):
        raw = Path(str(normalized.get(key, "")))
        if not raw.is_absolute():
            raw = source.parent / raw
        normalized[key] = str(raw.resolve())
    try:
        profile = ProjectProfile.from_dict(normalized)
    except (KeyError, TypeError, ValueError) as exc:
        raise CliError(ExitCode.USAGE, "invalid_project", f"Project definition is invalid: {exc}") from exc
    if not profile.image_dir.is_dir():
        raise CliError(ExitCode.INPUT, "image_directory_not_found", f"Image directory does not exist: {profile.image_dir}")
    return LoadedProject(profile, source)


def select_entries(project: AnnotationProject, requested: Iterable[str] | None = None) -> list[ImageEntry]:
    """Select project entries by filename, stem, or absolute path.

    Parameters
    ----------
    project:
        Scanned annotation project.
    requested:
        Optional image identifiers. ``None`` selects every image.

    Returns
    -------
    list[ImageEntry]
        Entries in project scan order.
    """
    if requested is None:
        return list(project.entries)
    keys = {str(item).casefold() for item in requested}
    selected = [
        entry
        for entry in project.entries
        if entry.image_path.name.casefold() in keys or entry.image_path.stem.casefold() in keys or str(entry.image_path.resolve()).casefold() in keys
    ]
    found = {
        key
        for entry in selected
        for key in (entry.image_path.name.casefold(), entry.image_path.stem.casefold(), str(entry.image_path.resolve()).casefold())
    }
    missing = sorted(keys - found)
    if missing:
        raise CliError(ExitCode.INPUT, "images_not_found", "Some requested images are not in the project.", details={"images": missing})
    return selected


def discover_images(input_dir: str | Path, requested: Iterable[str] | None = None) -> list[Path]:
    """Discover supported images in a directory.

    Parameters
    ----------
    input_dir:
        Directory containing source images.
    requested:
        Optional filenames or stems to select.

    Returns
    -------
    list[Path]
        Sorted image paths.
    """
    root = Path(input_dir).resolve()
    if not root.is_dir():
        raise CliError(ExitCode.INPUT, "input_directory_not_found", f"Input directory does not exist: {root}")
    paths = sorted(path for path in root.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS)
    if requested is not None:
        keys = {str(item).casefold() for item in requested}
        paths = [path for path in paths if path.name.casefold() in keys or path.stem.casefold() in keys]
    if not paths:
        raise CliError(ExitCode.INPUT, "no_images", f"No supported images were found in: {root}")
    return paths


def read_class_id_mask(path: str | Path) -> np.ndarray:
    """Read a lossless class-ID mask.

    Parameters
    ----------
    path:
        PNG mask path.

    Returns
    -------
    numpy.ndarray
        Two-dimensional integer mask.
    """
    source = Path(path)
    mask = cv2.imdecode(np.fromfile(str(source), dtype=np.uint8), cv2.IMREAD_UNCHANGED)
    if mask is None or mask.ndim != 2 or not np.issubdtype(mask.dtype, np.integer):
        raise CliError(ExitCode.INPUT, "invalid_class_mask", f"Class-ID mask must be a single-channel integer image: {source}")
    return mask


def masks_from_directory(mask_dir: str | Path, image_names: Iterable[str]) -> list[tuple[str, np.ndarray]]:
    """Load class-ID masks corresponding to source image names.

    Parameters
    ----------
    mask_dir:
        Directory containing ``<source-stem>.png`` masks.
    image_names:
        Source image names defining required masks and order.

    Returns
    -------
    list[tuple[str, numpy.ndarray]]
        Source names and decoded masks.
    """
    root = Path(mask_dir).resolve()
    if not root.is_dir():
        raise CliError(ExitCode.INPUT, "mask_directory_not_found", f"Mask directory does not exist: {root}")
    loaded = []
    for name in image_names:
        path = root / f"{Path(name).stem}.png"
        if not path.is_file():
            raise CliError(ExitCode.INPUT, "mask_not_found", f"Mask does not exist: {path}")
        loaded.append((name, read_class_id_mask(path)))
    return loaded


def require(parameters: dict[str, Any], name: str) -> Any:
    """Return a required non-empty request parameter.

    Parameters
    ----------
    parameters:
        Command request mapping.
    name:
        Required field name.

    Returns
    -------
    Any
        Field value.
    """
    value = parameters.get(name)
    if value is None or value == "":
        raise CliError(ExitCode.USAGE, "missing_parameter", f"Required parameter is missing: {name}", details={"parameter": name})
    return value
