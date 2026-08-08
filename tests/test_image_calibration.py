from pathlib import Path

import pytest
from PIL import Image

import rootstats.analysis.calibration as calibration_module
from rootstats.analysis import calibration_from_dpi, calibration_from_image_dpi
from rootstats.img.meta import ResolutionUnit, get_dpi


def test_calibration_from_dpi_supports_non_square_pixels() -> None:
    calibration = calibration_from_dpi(254.0, 127.0)

    assert calibration.pixel_size_x_mm == pytest.approx(0.1)
    assert calibration.pixel_size_y_mm == pytest.approx(0.2)


def test_calibration_from_image_reads_png_dpi(tmp_path: Path) -> None:
    image_path = tmp_path / "calibrated.png"
    Image.new("RGB", (8, 8), "white").save(image_path, dpi=(254.0, 127.0))

    detected = calibration_from_image_dpi(image_path)

    assert detected is not None
    assert detected.image_path == image_path
    # PNG stores pixels per metre as integers, so Pillow's restored DPI is
    # close to, but not always exactly, the requested value.
    assert detected.dpi_x == pytest.approx(254.0, rel=1e-4)
    assert detected.dpi_y == pytest.approx(127.0, rel=1e-4)
    assert detected.calibration.pixel_size_x_mm == pytest.approx(0.1, rel=1e-4)
    assert detected.calibration.pixel_size_y_mm == pytest.approx(0.2, rel=1e-4)


def test_calibration_from_image_returns_none_without_dpi(tmp_path: Path) -> None:
    image_path = tmp_path / "uncalibrated.png"
    Image.new("RGB", (8, 8), "white").save(image_path)

    assert calibration_from_image_dpi(image_path) is None


def test_resolution_in_centimeters_is_normalized_to_dpi() -> None:
    assert get_dpi(100.0, 200.0, ResolutionUnit.Centimeters) == pytest.approx((254.0, 508.0))


def test_image_calibration_falls_back_to_resolution_fields(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    class ResolutionOnlyMetadata:
        """Minimal metadata object without a pre-computed DPI value."""

        dpi = (None, None)
        x_resolution = 100.0
        y_resolution = 200.0
        resolution_unit = ResolutionUnit.Centimeters

    monkeypatch.setattr(calibration_module, "ImageMeta", lambda _path: ResolutionOnlyMetadata())

    detected = calibration_from_image_dpi(tmp_path / "resolution-only.tif")

    assert detected is not None
    assert detected.dpi_x == pytest.approx(254.0)
    assert detected.dpi_y == pytest.approx(508.0)
    assert detected.calibration.pixel_size_x_mm == pytest.approx(0.1)
    assert detected.calibration.pixel_size_y_mm == pytest.approx(0.05)


@pytest.mark.parametrize("dpi", [0.0, -1.0, float("inf"), float("nan")])
def test_calibration_from_dpi_rejects_invalid_values(dpi: float) -> None:
    with pytest.raises(ValueError, match="positive and finite"):
        calibration_from_dpi(dpi)
