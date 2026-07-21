"""Persistent named project profiles for the annotation application."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

from annotator.classes import ClassDefinition


@dataclass(frozen=True)
class ProjectAnalysisSettings:
    """Analysis defaults stored with a project profile.

    Parameters
    ----------
    profile:
        ``"fine_root"`` for the guided domain workflow or ``"generic"`` for
        class-area statistics.
    root_class_values:
        Class values combined as root foreground.
    pixel_size_x_mm, pixel_size_y_mm:
        Horizontal and vertical physical pixel dimensions.
    minimum_component_area_mm2:
        Smaller root components are treated as noise.
    timestamp_pattern, timestamp_format:
        Optional regular expression and ``strptime`` format used to extract
        observation times from filenames.
    group_pattern:
        Optional regular expression used to group observation series.
    trend_method, trend_window:
        Default trend extraction method and centred window size.
    """

    profile: str = "generic"
    root_class_values: tuple[int, ...] = ()
    pixel_size_x_mm: float = 1.0
    pixel_size_y_mm: float = 1.0
    minimum_component_area_mm2: float = 0.0
    timestamp_pattern: str = ""
    timestamp_format: str = "%Y%m%d"
    group_pattern: str = ""
    trend_method: str = "moving_average"
    trend_window: int = 3

    def __post_init__(self) -> None:
        if self.profile not in {"generic", "fine_root"}:
            raise ValueError(f"Unsupported analysis profile: {self.profile}")
        if self.pixel_size_x_mm <= 0 or self.pixel_size_y_mm <= 0:
            raise ValueError("Pixel sizes must be positive.")
        if self.minimum_component_area_mm2 < 0:
            raise ValueError("Minimum component area cannot be negative.")
        if self.trend_method not in {"none", "moving_average"}:
            raise ValueError(f"Unsupported trend method: {self.trend_method}")
        if self.trend_window < 1:
            raise ValueError("Trend window must be at least one.")

    def to_dict(self) -> dict:
        """Serialize settings to a JSON-compatible mapping.

        Returns
        -------
        dict
            Persistent analysis settings.
        """
        return {
            "profile": self.profile,
            "root_class_values": list(self.root_class_values),
            "pixel_size_x_mm": self.pixel_size_x_mm,
            "pixel_size_y_mm": self.pixel_size_y_mm,
            "minimum_component_area_mm2": self.minimum_component_area_mm2,
            "timestamp_pattern": self.timestamp_pattern,
            "timestamp_format": self.timestamp_format,
            "group_pattern": self.group_pattern,
            "trend_method": self.trend_method,
            "trend_window": self.trend_window,
        }

    @classmethod
    def from_dict(cls, payload: dict | None) -> ProjectAnalysisSettings:
        """Deserialize analysis settings with generic compatibility defaults.

        Parameters
        ----------
        payload:
            Persisted mapping, or ``None`` for a legacy generic project.

        Returns
        -------
        ProjectAnalysisSettings
            Validated settings.
        """
        if payload is None:
            return cls()
        return cls(
            profile=str(payload.get("profile", "generic")),
            root_class_values=tuple(int(value) for value in payload.get("root_class_values", ())),
            pixel_size_x_mm=float(payload.get("pixel_size_x_mm", 1.0)),
            pixel_size_y_mm=float(payload.get("pixel_size_y_mm", 1.0)),
            minimum_component_area_mm2=float(payload.get("minimum_component_area_mm2", 0.0)),
            timestamp_pattern=str(payload.get("timestamp_pattern", "")),
            timestamp_format=str(payload.get("timestamp_format", "%Y%m%d")),
            group_pattern=str(payload.get("group_pattern", "")),
            trend_method=str(payload.get("trend_method", "moving_average")),
            trend_window=int(payload.get("trend_window", 3)),
        )


@dataclass(frozen=True)
class ProjectProfile:
    """Directories and class definitions belonging to one named project.

    Parameters
    ----------
    name:
        User-visible project name.
    image_dir, label_dir:
        Source-image and label directories.
    classes:
        Semantic classes embedded in the profile.
    analysis:
        Analysis workflow defaults and physical calibration.
    """

    name: str
    image_dir: Path
    label_dir: Path
    classes: tuple[ClassDefinition, ...]
    analysis: ProjectAnalysisSettings = field(default_factory=ProjectAnalysisSettings)

    def to_dict(self) -> dict:
        """Serialize the profile for persistent storage.

        Returns
        -------
        dict
            JSON-compatible profile mapping.
        """
        return {
            "name": self.name,
            "image_dir": str(self.image_dir),
            "label_dir": str(self.label_dir),
            "classes": [item.to_dict() for item in self.classes],
            "analysis": self.analysis.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict) -> ProjectProfile:
        """Deserialize one validated profile.

        Parameters
        ----------
        payload:
            Persisted profile mapping.

        Returns
        -------
        ProjectProfile
            Parsed profile.

        Raises
        ------
        ValueError
            If no classes are defined.
        """
        classes = tuple(ClassDefinition.from_dict(item) for item in payload["classes"])
        if not classes:
            raise ValueError("A project must define at least one class.")
        return cls(
            name=str(payload["name"]),
            image_dir=Path(payload["image_dir"]),
            label_dir=Path(payload["label_dir"]),
            classes=classes,
            analysis=ProjectAnalysisSettings.from_dict(payload.get("analysis")),
        )


class ProjectRegistry:
    """JSON-backed store for named project profiles.

    Parameters
    ----------
    config_dir:
        Directory containing ``projects.json``.
    """

    def __init__(self, config_dir: Path) -> None:
        self._path = config_dir / "projects.json"

    def list_profiles(self) -> list[ProjectProfile]:
        """Return readable profiles in ascending name order.

        Returns
        -------
        list[ProjectProfile]
            Valid profiles, or an empty list when storage is unreadable.
        """
        if not self._path.exists():
            return []
        try:
            with self._path.open(encoding="utf-8") as file:
                payload = json.load(file)
            profiles = [ProjectProfile.from_dict(item) for item in payload.get("projects", [])]
        except KeyError, OSError, TypeError, ValueError, json.JSONDecodeError:
            return []
        return sorted(profiles, key=lambda profile: profile.name.casefold())

    def save(self, profile: ProjectProfile) -> None:
        """Create or replace a project profile with the same name.

        Parameters
        ----------
        profile:
            Profile to persist.

        Raises
        ------
        ValueError
            If the project name is empty.
        """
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
                analysis=profile.analysis,
            )
        )
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as file:
            json.dump({"projects": [item.to_dict() for item in profiles]}, file, indent=2, ensure_ascii=False)

    def delete(self, name: str) -> bool:
        """Delete one named profile without touching project data directories.

        Parameters
        ----------
        name:
            Project name matched case-insensitively.

        Returns
        -------
        bool
            ``True`` when a stored profile was removed; otherwise ``False``.
        """
        normalized = name.strip().casefold()
        if not normalized:
            return False
        profiles = self.list_profiles()
        retained = [profile for profile in profiles if profile.name.casefold() != normalized]
        if len(retained) == len(profiles):
            return False
        self._path.parent.mkdir(parents=True, exist_ok=True)
        with self._path.open("w", encoding="utf-8") as file:
            json.dump({"projects": [item.to_dict() for item in retained]}, file, indent=2, ensure_ascii=False)
        return True
