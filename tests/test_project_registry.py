from pathlib import Path

from annotator.classes import ClassDefinition
from annotator.project_registry import ProjectAnalysisSettings, ProjectProfile, ProjectRegistry


def _profile(name: str) -> ProjectProfile:
    return ProjectProfile(
        name=name,
        image_dir=Path("C:/images"),
        label_dir=Path("C:/labels"),
        classes=(ClassDefinition(0, "background", 0, 1, False, "#000000"),),
        analysis=ProjectAnalysisSettings(
            profile="fine_root",
            root_class_values=(1,),
            pixel_size_x_mm=0.1,
            pixel_size_y_mm=0.2,
        ),
    )


def test_project_registry_persists_and_replaces_by_name(tmp_path) -> None:
    registry = ProjectRegistry(tmp_path)
    registry.save(_profile("Experiment"))
    registry.save(_profile("experiment"))

    profiles = registry.list_profiles()

    assert len(profiles) == 1
    assert profiles[0].name == "experiment"
    assert profiles[0].classes[0].name == "background"
    assert profiles[0].analysis.profile == "fine_root"
    assert profiles[0].analysis.pixel_size_y_mm == 0.2


def test_project_profile_without_analysis_uses_generic_defaults() -> None:
    profile = ProjectProfile.from_dict(
        {
            "name": "legacy",
            "image_dir": "C:/images",
            "label_dir": "C:/labels",
            "classes": [ClassDefinition(0, "background", 0, 1, False, "#000000").to_dict()],
        }
    )

    assert profile.analysis == ProjectAnalysisSettings()
