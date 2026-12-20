from pathlib import Path

from annotator.classes import ClassDefinition
from annotator.project_registry import ProjectAnalysisSettings, ProjectProfile, ProjectRegistry
from rootstats.ml.run.probability_refinement import (
    ClassProbabilityRefinementSetting,
    ProbabilityFieldRefinementSettings,
)


def _profile(name: str) -> ProjectProfile:
    return ProjectProfile(
        name=name,
        image_dir=Path("C:/images"),
        label_dir=Path("C:/labels"),
        classes=(
            ClassDefinition(0, "background", 0, 1, False, "#000000"),
            ClassDefinition(1, "root", 1, 1, False, "#00FF00"),
        ),
        analysis=ProjectAnalysisSettings(
            profile="fine_root",
            root_class_values=(1,),
            pixel_size_x_mm=0.1,
            pixel_size_y_mm=0.2,
            calibration_source="manual",
            registration_enabled=True,
            registration_strategy="sequential",
        ),
        refinement=ProbabilityFieldRefinementSettings(
            classes=(
                ClassProbabilityRefinementSetting(0),
                ClassProbabilityRefinementSetting(1, enabled=True, high_threshold=0.8),
            ),
            background_value=0,
        ),
        refinement_tuning_images=("tuning.png",),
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
    assert profiles[0].analysis.calibration_source == "manual"
    assert profiles[0].analysis.registration_enabled is True
    assert profiles[0].analysis.registration_strategy == "sequential"
    assert profiles[0].refinement is not None
    assert profiles[0].refinement.setting_for(1).high_threshold == 0.8
    assert profiles[0].refinement_tuning_images == ("tuning.png",)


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
    assert profile.analysis.calibration_source == "unset"
    assert profile.refinement is not None
    assert profile.refinement.enabled_classes == ()


def test_project_registry_deletes_profile_without_touching_directories(tmp_path) -> None:
    registry = ProjectRegistry(tmp_path / "config")
    image_dir = tmp_path / "images"
    label_dir = tmp_path / "labels"
    image_dir.mkdir()
    label_dir.mkdir()
    profile = ProjectProfile(
        name="Experiment",
        image_dir=image_dir,
        label_dir=label_dir,
        classes=_profile("template").classes,
    )
    registry.save(profile)

    assert registry.delete("experiment") is True
    assert registry.list_profiles() == []
    assert image_dir.is_dir()
    assert label_dir.is_dir()
    assert registry.delete("missing") is False
