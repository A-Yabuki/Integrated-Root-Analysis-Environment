from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

from annotator.app import application_base_dir, application_resource_path
from annotator.runtime_check import collect_runtime_check


def _distribution_module():
    source_path = Path(__file__).parents[1] / "tools" / "build_distribution.py"
    spec = importlib.util.spec_from_file_location("build_distribution", source_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_source_distribution_contains_runtime_and_manual(tmp_path: Path) -> None:
    module = _distribution_module()

    results = module.build_distribution(tmp_path, mode="source")

    assert len(results) == 1
    package_dir, archive_path = results[0]
    assert archive_path.is_file()
    assert (package_dir / "src" / "annotator" / "__main__.py").is_file()
    assert (package_dir / "src" / "irae_cli" / "__main__.py").is_file()
    assert (package_dir / "src" / "rootstats" / "ml" / "input.py").is_file()
    assert (package_dir / "resources" / "kidney-bean-plant-timelapse.gif").is_file()
    assert (package_dir / "README.md").is_file()
    assert (package_dir / "README.ja.md").is_file()
    assert (package_dir / "docs" / "user-manual.md").is_file()
    assert (package_dir / "docs" / "user-manual.ja.md").is_file()
    assert (package_dir / "docs" / "cli-manual.ja.md").is_file()
    assert (package_dir / "docs" / "cli-manual.en.md").is_file()
    assert (package_dir / "install.bat").is_file()
    assert (package_dir / "IRAE.bat").is_file()
    assert (package_dir / "IRAE-CLI.bat").is_file()
    assert not tuple(package_dir.rglob("__pycache__"))
    assert not tuple(package_dir.rglob("projects.json"))
    assert not tuple(package_dir.rglob("annotation_scripts.json"))

    build_info = json.loads((package_dir / "BUILD_INFO.json").read_text(encoding="utf-8"))
    manifest = json.loads((package_dir / "MANIFEST.json").read_text(encoding="utf-8"))
    assert build_info["distribution"] == "windows-source"
    assert build_info["git_dirty"] in {True, False, None}
    manifest_paths = {record["path"] for record in manifest}
    assert {
        "README.md",
        "README.ja.md",
        "docs/user-manual.md",
        "docs/user-manual.ja.md",
    } <= manifest_paths
    for record in manifest:
        distributed_file = package_dir / record["path"]
        content = distributed_file.read_bytes()
        assert record["size"] == len(content)
        assert record["sha256"] == hashlib.sha256(content).hexdigest()


def test_application_base_dir_uses_executable_folder_when_frozen(monkeypatch, tmp_path: Path) -> None:
    executable = tmp_path / "IRAE.exe"
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(executable))

    assert application_base_dir() == tmp_path.resolve()


def test_application_resource_path_uses_bundle_folder(monkeypatch, tmp_path: Path) -> None:
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)

    assert application_resource_path("resources/splash.gif") == tmp_path.resolve() / "resources" / "splash.gif"


def test_pyinstaller_spec_builds_one_file_executable() -> None:
    spec_path = Path(__file__).parents[1] / "packaging" / "irae.spec"
    source = spec_path.read_text(encoding="utf-8")

    assert 'name="IRAE"' in source
    assert "analysis.binaries" in source
    assert "analysis.datas" in source
    assert 'PROJECT_ROOT / "resources"' in source
    assert "COLLECT(" not in source


def test_cli_pyinstaller_spec_builds_console_one_file_executable() -> None:
    spec_path = Path(__file__).parents[1] / "packaging" / "irae-cli.spec"
    source = spec_path.read_text(encoding="utf-8")

    assert 'name="irae-cli"' in source
    assert "console=True" in source
    assert "analysis.binaries" in source
    assert "analysis.datas" in source
    assert "COLLECT(" not in source


def test_cli_entrypoint_uses_frozen_compatible_absolute_import() -> None:
    """PyInstaller executes ``__main__.py`` without package context."""
    entrypoint = Path(__file__).parents[1] / "src" / "irae_cli" / "__main__.py"
    source = entrypoint.read_text(encoding="utf-8")

    assert "from irae_cli.cli import main" in source
    assert "from .cli import main" not in source


def test_runtime_self_check_imports_required_modules() -> None:
    result = collect_runtime_check()

    assert result["status"] == "ok"
    assert "torch" in result["modules"]
    assert "annotator.startup" in result["modules"]
    assert "rootstats.ml.run.inference" in result["modules"]
    assert "rootstats.ml.modules.unet" in result["modules"]
