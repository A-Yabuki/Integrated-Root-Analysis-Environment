from pathlib import Path

from annotator.classes import ClassDefinition
from annotator.project_registry import ProjectProfile, ProjectRegistry


def _profile(name: str) -> ProjectProfile:
    return ProjectProfile(
        name=name,
        image_dir=Path("C:/images"),
        label_dir=Path("C:/labels"),
        classes=(ClassDefinition(0, "background", 0, 1, False, "#000000"),),
    )


def test_project_registry_persists_and_replaces_by_name(tmp_path) -> None:
    registry = ProjectRegistry(tmp_path)
    registry.save(_profile("Experiment"))
    registry.save(_profile("experiment"))

    profiles = registry.list_profiles()

    assert len(profiles) == 1
    assert profiles[0].name == "experiment"
    assert profiles[0].classes[0].name == "background"
