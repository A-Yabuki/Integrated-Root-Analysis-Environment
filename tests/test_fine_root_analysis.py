from datetime import datetime
from math import sqrt

import numpy as np

from rootstats.analysis import (
    AnalysisRecord,
    SpatialCalibration,
    analyze_fine_root_records,
    create_default_registry,
    parse_capture_time,
    parse_group,
)
from rootstats.analysis.fine_root import measure_skeleton_length, smooth_series
from rootstats.analysis.io import write_analysis_metadata


def test_measure_skeleton_length_uses_physical_edge_lengths() -> None:
    horizontal = np.array([[1, 1, 1]], dtype=bool)
    diagonal = np.eye(3, dtype=bool)
    calibration = SpatialCalibration(0.5, 0.25)

    assert measure_skeleton_length(horizontal, calibration) == 1.0
    assert measure_skeleton_length(diagonal, calibration) == 2 * sqrt(0.5**2 + 0.25**2)


def test_fine_root_analysis_calculates_projected_area_and_filters_noise() -> None:
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:3, 1:3] = 2
    mask[4, 4] = 2

    result = analyze_fine_root_records(
        [AnalysisRecord("sample.png", mask)],
        root_class_values=[2],
        calibration=SpatialCalibration(0.5, 0.25),
        minimum_component_area_mm2=0.2,
    )

    record = result.records[0]
    assert record.root_pixels == 4
    assert record.component_count == 1
    assert record.projected_area_mm2 == 0.5
    assert record.area_ratio == 4 / 25


def test_fine_root_analysis_uses_valid_region_as_observation_area() -> None:
    mask = np.zeros((5, 5), dtype=np.uint8)
    mask[1:3, 1:3] = 2
    valid = np.zeros_like(mask, dtype=bool)
    valid[:4, :4] = True

    result = analyze_fine_root_records(
        [AnalysisRecord("sample.png", mask, valid_mask=valid)],
        root_class_values=[2],
        calibration=SpatialCalibration(1.0, 1.0),
    )

    assert result.records[0].root_pixels == 4
    assert result.records[0].area_ratio == 4 / 16


def test_capture_time_and_moving_average_preserve_series_length() -> None:
    captured = parse_capture_time("tube-a_20250318.png", r"(\d{8})", "%Y%m%d")
    group = parse_group("tube-a_20250318.png", r"(tube-[a-z])")
    trend = smooth_series([1.0, 10.0, 1.0], window=3)

    assert captured == datetime(2025, 3, 18)
    assert group == "tube-a"
    np.testing.assert_allclose(trend, [5.5, 4.0, 5.5])


def test_default_analysis_registry_preserves_generic_and_domain_profiles() -> None:
    assert create_default_registry().list_ids() == ("fine_root", "generic")


def test_analysis_metadata_is_written_next_to_csv(tmp_path) -> None:
    output = write_analysis_metadata(tmp_path / "result.csv", {"profile": "fine_root"})

    assert output.name == "result.metadata.json"
    assert '"fine_root"' in output.read_text(encoding="utf-8")
