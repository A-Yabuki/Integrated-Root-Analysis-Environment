"""Persistent named project profiles for the annotation application."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from annotator.classes import ClassDefinition


@dataclass(frozen=True)
class ProjectProfile:
    """The directories and class definitions belonging to one named project."""

    name: str
    image_dir: Path
    label_dir: Path
    classes: tuple[ClassDefinition, ...]

    def to_dict(self) -> dict:
        """Serialize the profile for persistent storage."""
        return {
            "name": self.name,
            "image_dir": str(self.image_dir),
            "label_dir": str(self.label_dir),
            "classes": [item.to_dict() for item in self.classes],
        }

    @classmethod
    def from_dict(cls, payload: dict) -> ProjectProfile:
        """Deserialize one validated profile."""
        classes = tuple(ClassDefinition.from_dict(item) for item in payload["classes"])
        if not classes:
            raise ValueError("A project must define at least one class.")
        return cls(
            name=str(payload["name"]),
            image_dir=Path(payload["image_dir"]),
            label_dir=Path(payload["label_dir"]),
            classes=classes,
        )


class ProjectRegistry:
    """JSON-backed store for the application's named project profiles."""

    def __init__(self, config_dir: Path) -> None:
        self._path = config_dir / "projects.json"

    def list_profiles(self) -> list[ProjectProfile]:
        """Return all readable profiles in ascending name order."""
        if not self._path.exists():
            return []
        try:
            with self._path.open(encoding="utf-8") as file:
                payload = json.load(file)
            profiles = [ProjectProfile.from_dict(item) for item in payload.get("projects", [])]
        except (KeyError, OSError, TypeError, ValueError, json.JSONDecodeError):
            return []
        return sorted(profiles, key=lambda profile: profile.name.casefold())

    def save(self, profile: ProjectProfile) -> None:
        """Create or replace a project profile with the same name."""
        name = profile.name.strip()
        if not name:
            raise ValueError("Project name is required.")
        profiles = [item for item in self.list_profiles() if item.name.casefold() != name.casefold()]
        profiles.append(
            ProjectProfile(
                name=name,
                image_dir=profile.image_dir,
                label_dir=profile.label_dir,
                classes=profile.classes,
            )
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as file:
            json.dump({"projects": [item.to_dict() for item in profiles]}, file, indent=2, ensure_ascii=False)
