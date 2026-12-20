"""Documentation checks for the probability-field refinement feature."""

from pathlib import Path


def test_probability_refinement_guides_are_bilingual_and_linked() -> None:
    root = Path(__file__).parents[1]
    english = (root / "docs" / "probability-field-refinement.md").read_text(encoding="utf-8")
    japanese = (root / "docs" / "probability-field-refinement.ja.md").read_text(encoding="utf-8")

    for number in range(1, 6):
        assert f"[{number}]" in english
        assert f"[{number}]" in japanese
    for url in (
        "https://doi.org/10.1109/TPAMI.1986.4767851",
        "https://doi.org/10.1109/83.217222",
        "https://docs.scipy.org/doc/scipy/reference/generated/scipy.ndimage.binary_propagation.html",
        "https://doi.org/10.1109/TIP.2007.894239",
        "https://arxiv.org/abs/1210.5644",
    ):
        assert url in english
        assert url in japanese
    assert "probability-field-refinement.ja.md" in english
    assert "probability-field-refinement.md" in japanese

    linked_files = (
        root / "README.md",
        root / "README.ja.md",
        root / "docs" / "user-manual.md",
        root / "docs" / "user-manual.ja.md",
    )
    for path in linked_files:
        assert "probability-field-refinement" in path.read_text(encoding="utf-8")
