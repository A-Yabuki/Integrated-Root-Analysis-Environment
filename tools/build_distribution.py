"""Build a versioned Windows source distribution for IRAE."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
import tomllib
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "dist"
PACKAGE_ITEMS = (
    Path("src/annotator"),
    Path("src/irae_cli"),
    Path("src/rootstats"),
    Path("config/classes.example.json"),
    Path("docs"),
    Path("examples"),
    Path("packaging"),
    Path("resources"),
    Path("tools"),
    Path(".python-version"),
    Path("README.md"),
    Path("README.ja.md"),
    Path("LICENSE"),
    Path("pyproject.toml"),
    Path("uv.lock"),
    Path("install.bat"),
    Path("IRAE.bat"),
    Path("IRAE-CLI.bat"),
    Path("run.bat"),
)
EXECUTABLE_PACKAGE_ITEMS = (
    Path("docs"),
    Path("examples"),
    Path("README.md"),
    Path("README.ja.md"),
    Path("LICENSE"),
)
IGNORED_NAMES = {
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
}
IGNORED_SUFFIXES = {".pyc", ".pyo"}


def _project_version() -> str:
    """Read the distribution version from ``pyproject.toml``.

    Returns
    -------
    str
        PEP 621 project version.
    """
    with (PROJECT_ROOT / "pyproject.toml").open("rb") as stream:
        return str(tomllib.load(stream)["project"]["version"])


def _git_revision() -> str:
    """Return the current Git revision when available.

    Returns
    -------
    str
        Commit hash or ``"unknown"`` outside a Git worktree.
    """
    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except OSError, subprocess.CalledProcessError:
        return "unknown"
    return result.stdout.strip() or "unknown"


def _git_dirty() -> bool | None:
    """Return whether tracked or untracked workspace changes exist.

    Returns
    -------
    bool | None
        ``True`` for a modified worktree, ``False`` for a clean worktree, or
        ``None`` when Git status is unavailable.
    """
    try:
        result = subprocess.run(
            ["git", "status", "--porcelain"],
            cwd=PROJECT_ROOT,
            check=True,
            capture_output=True,
            text=True,
        )
    except OSError, subprocess.CalledProcessError:
        return None
    return bool(result.stdout.strip())


def _ignore_copy_item(_directory: str, names: list[str]) -> set[str]:
    """Select generated files that must not enter a distribution.

    Parameters
    ----------
    _directory:
        Directory currently visited by :func:`shutil.copytree`.
    names:
        Child names in that directory.

    Returns
    -------
    set[str]
        Names to exclude.
    """
    return {name for name in names if name in IGNORED_NAMES or Path(name).suffix.lower() in IGNORED_SUFFIXES}


def _copy_package_items(target_dir: Path) -> None:
    """Copy runtime modules, launchers, configuration, and documentation.

    Parameters
    ----------
    target_dir:
        Empty package directory receiving the distribution contents.

    Raises
    ------
    FileNotFoundError
        If a required source item is missing.
    """
    for relative_path in PACKAGE_ITEMS:
        source = PROJECT_ROOT / relative_path
        if not source.exists():
            raise FileNotFoundError(f"Required distribution item is missing: {relative_path}")
        destination = target_dir / relative_path
        if source.is_dir():
            shutil.copytree(source, destination, ignore=_ignore_copy_item)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)


def _copy_selected_items(target_dir: Path, items: tuple[Path, ...]) -> None:
    """Copy selected project items into a distribution directory.

    Parameters
    ----------
    target_dir:
        Distribution directory receiving the selected items.
    items:
        Paths relative to the project root.
    """
    for relative_path in items:
        source = PROJECT_ROOT / relative_path
        if not source.exists():
            raise FileNotFoundError(f"Required distribution item is missing: {relative_path}")
        destination = target_dir / relative_path
        if source.is_dir():
            shutil.copytree(source, destination, ignore=_ignore_copy_item)
        else:
            destination.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, destination)


def _file_manifest(target_dir: Path) -> list[dict[str, Any]]:
    """Create a checksum manifest for distributed files.

    Parameters
    ----------
    target_dir:
        Completed distribution directory.

    Returns
    -------
    list[dict[str, Any]]
        Relative paths, byte sizes, and SHA-256 checksums.
    """
    records: list[dict[str, Any]] = []
    for path in sorted(item for item in target_dir.rglob("*") if item.is_file()):
        payload = path.read_bytes()
        records.append(
            {
                "path": path.relative_to(target_dir).as_posix(),
                "size": len(payload),
                "sha256": hashlib.sha256(payload).hexdigest(),
            }
        )
    return records


def _prepare_package_dir(output_dir: Path, package_name: str) -> Path:
    """Create an empty, safely replaceable package directory.

    Parameters
    ----------
    output_dir:
        Parent distribution directory.
    package_name:
        Versioned child directory name.

    Returns
    -------
    pathlib.Path
        Empty package directory.
    """
    output_dir = output_dir.resolve()
    package_dir = output_dir / package_name
    if package_dir.exists():
        if package_dir.parent != output_dir:
            raise RuntimeError(f"Refusing to replace an unsafe distribution path: {package_dir}")
        shutil.rmtree(package_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    package_dir.mkdir()
    return package_dir


def _write_distribution_metadata(package_dir: Path, distribution: str) -> None:
    """Write build identity and file checksums.

    Parameters
    ----------
    package_dir:
        Completed package content directory.
    distribution:
        Stable distribution variant identifier.
    """
    build_info = {
        "application": "IRAE",
        "version": _project_version(),
        "distribution": distribution,
        "built_at_utc": datetime.now(UTC).isoformat(),
        "git_revision": _git_revision(),
        "git_dirty": _git_dirty(),
        "python": "bundled" if distribution == "windows-x64-onefile" else ">=3.14",
    }
    (package_dir / "BUILD_INFO.json").write_text(
        json.dumps(build_info, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    manifest = _file_manifest(package_dir)
    (package_dir / "MANIFEST.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )


def _archive_package(output_dir: Path, package_dir: Path) -> Path:
    """Create a ZIP archive containing one package directory.

    Parameters
    ----------
    output_dir:
        Archive parent directory.
    package_dir:
        Directory to archive.

    Returns
    -------
    pathlib.Path
        Created ZIP path.
    """
    archive_path = output_dir.resolve() / f"{package_dir.name}.zip"
    if archive_path.exists():
        archive_path.unlink()
    shutil.make_archive(
        str(archive_path.with_suffix("")),
        "zip",
        root_dir=output_dir.resolve(),
        base_dir=package_dir.name,
    )
    return archive_path


def build_source_distribution(output_dir: Path = DEFAULT_OUTPUT_DIR) -> tuple[Path, Path]:
    """Build an unpacked distribution and matching ZIP archive.

    Parameters
    ----------
    output_dir:
        Parent directory for versioned distribution outputs.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Unpacked package directory and ZIP archive.
    """
    version = _project_version()
    package_dir = _prepare_package_dir(output_dir, f"IRAE-{version}-windows-source")
    _copy_package_items(package_dir)
    (package_dir / "config").mkdir(exist_ok=True)
    _write_distribution_metadata(package_dir, "windows-source")
    return package_dir, _archive_package(output_dir, package_dir)


def build_executable_distribution(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    reuse_executables: bool = False,
) -> tuple[Path, Path]:
    """Build and package the GUI and CLI one-file executables.

    Parameters
    ----------
    output_dir:
        Parent directory for executable distribution outputs.
    reuse_executables:
        Validate and package executables already present in the PyInstaller
        output directory instead of rebuilding them. This is useful after
        rebuilding only one entry point.

    Returns
    -------
    tuple[pathlib.Path, pathlib.Path]
        Unpacked executable package and ZIP archive.

    Raises
    ------
    RuntimeError
        If PyInstaller is unavailable or does not produce both executables.
    """
    try:
        import PyInstaller.__main__
    except ImportError as exc:
        raise RuntimeError(
            "PyInstaller is not installed. Run "
            "'uv pip install --python .venv\\Scripts\\python.exe -r packaging\\requirements-build.txt' "
            "before building the EXE."
        ) from exc

    build_root = PROJECT_ROOT / "build" / "pyinstaller"
    pyinstaller_dist = build_root / "dist"
    work_dir = build_root / "work"
    if not reuse_executables:
        for path in (pyinstaller_dist, work_dir):
            if path.exists():
                shutil.rmtree(path)
        pyinstaller_dist.mkdir(parents=True, exist_ok=True)
        work_dir.mkdir(parents=True, exist_ok=True)

        for spec_name in ("irae.spec", "irae-cli.spec"):
            PyInstaller.__main__.run(
                [
                    str(PROJECT_ROOT / "packaging" / spec_name),
                    "--noconfirm",
                    "--clean",
                    "--distpath",
                    str(pyinstaller_dist),
                    "--workpath",
                    str(work_dir / Path(spec_name).stem),
                ]
            )
    executable = pyinstaller_dist / "IRAE.exe"
    cli_executable = pyinstaller_dist / "irae-cli.exe"
    missing = [str(path) for path in (executable, cli_executable) if not path.is_file()]
    if missing:
        raise RuntimeError(f"PyInstaller did not create the expected executables: {missing}")
    self_check_path = build_root / "runtime-check.json"
    if self_check_path.exists():
        self_check_path.unlink()
    self_check_process = subprocess.run(
        [str(executable), "--self-check", str(self_check_path)],
        cwd=PROJECT_ROOT,
        check=False,
        timeout=300,
    )
    if not self_check_path.is_file():
        raise RuntimeError(f"The frozen executable did not write its runtime self-check result (exit code {self_check_process.returncode}).")
    self_check = json.loads(self_check_path.read_text(encoding="utf-8"))
    if self_check_process.returncode != 0 or self_check.get("status") != "ok" or not self_check.get("frozen"):
        raise RuntimeError(f"The frozen executable failed its runtime self-check: {self_check}")
    cli_check_process = subprocess.run(
        [str(cli_executable), "infer", "--no-events"],
        cwd=PROJECT_ROOT,
        check=False,
        capture_output=True,
        text=True,
        timeout=300,
    )
    try:
        cli_check = json.loads(cli_check_process.stdout)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"The frozen CLI did not return JSON: {cli_check_process.stdout!r}") from exc
    if cli_check_process.returncode != 2 or cli_check.get("status") != "error":
        raise RuntimeError(f"The frozen CLI failed its protocol check: {cli_check}")

    version = _project_version()
    package_dir = _prepare_package_dir(output_dir, f"IRAE-{version}-windows-x64")
    shutil.copy2(executable, package_dir / executable.name)
    shutil.copy2(cli_executable, package_dir / cli_executable.name)
    shutil.copy2(self_check_path, package_dir / "RUNTIME_CHECK.json")
    _copy_selected_items(package_dir, EXECUTABLE_PACKAGE_ITEMS)
    (package_dir / "config").mkdir()
    _write_distribution_metadata(package_dir, "windows-x64-onefile")
    return package_dir, _archive_package(output_dir, package_dir)


def build_distribution(
    output_dir: Path = DEFAULT_OUTPUT_DIR,
    *,
    mode: str = "all",
    reuse_executables: bool = False,
) -> list[tuple[Path, Path]]:
    """Build requested source and executable distribution variants.

    Parameters
    ----------
    output_dir:
        Parent directory for versioned outputs.
    mode:
        ``"source"``, ``"executable"``, or ``"all"``.
    reuse_executables:
        Package existing PyInstaller outputs instead of rebuilding them.

    Returns
    -------
    list[tuple[pathlib.Path, pathlib.Path]]
        Package directories and archives in build order.
    """
    if mode not in {"source", "executable", "all"}:
        raise ValueError(f"Unsupported distribution mode: {mode}")
    results: list[tuple[Path, Path]] = []
    if mode in {"source", "all"}:
        results.append(build_source_distribution(output_dir))
    if mode in {"executable", "all"}:
        results.append(build_executable_distribution(output_dir, reuse_executables=reuse_executables))
    return results


def main() -> None:
    """Parse command-line arguments and build the distribution."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory that receives the unpacked package and ZIP archive.",
    )
    parser.add_argument(
        "--mode",
        choices=("source", "executable", "all"),
        default="all",
        help="Distribution variant to build. The default builds both variants.",
    )
    parser.add_argument(
        "--reuse-executables",
        action="store_true",
        help="Validate and package existing PyInstaller GUI and CLI executables.",
    )
    args = parser.parse_args()
    for package_dir, archive_path in build_distribution(
        args.output_dir,
        mode=args.mode,
        reuse_executables=args.reuse_executables,
    ):
        print(f"Package: {package_dir}")
        print(f"Archive: {archive_path}")


if __name__ == "__main__":
    main()
