"""Language and model coverage checks for user-facing documentation."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).parents[1]


def test_primary_readme_is_english_and_links_japanese_version() -> None:
    """The default README should be English and expose the Japanese edition."""
    primary = (PROJECT_ROOT / "README.md").read_text(encoding="utf-8")
    japanese = (PROJECT_ROOT / "README.ja.md").read_text(encoding="utf-8")

    assert "[日本語](README.ja.md)" in primary
    assert "[English](README.md)" in japanese
    assert "U-Net" in primary
    assert "U-Net" in japanese


def test_primary_gui_manual_is_english_and_links_japanese_version() -> None:
    """The default GUI manual should be English and expose the Japanese edition."""
    primary = (PROJECT_ROOT / "docs" / "user-manual.md").read_text(encoding="utf-8")
    japanese = (PROJECT_ROOT / "docs" / "user-manual.ja.md").read_text(encoding="utf-8")

    assert primary.startswith("# IRAE GUI User Manual")
    assert "[日本語](user-manual.ja.md)" in primary
    assert "[English](user-manual.md)" in japanese
    assert "U-Net" in primary
    assert "U-Net" in japanese
