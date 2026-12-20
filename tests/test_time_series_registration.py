import cv2
import numpy as np

from rootstats.img.registration import (
    TimeSeriesRegistrationSettings,
    export_registration_result,
    group_time_series_paths,
    register_time_series,
)


def _shift(image: np.ndarray, x: float, y: float = 0.0) -> np.ndarray:
    matrix = np.asarray(((1.0, 0.0, x), (0.0, 1.0, y)), dtype=np.float32)
    return cv2.warpAffine(image, matrix, image.shape[1::-1], borderMode=cv2.BORDER_CONSTANT)


def test_sequential_registration_composes_adjacent_transforms() -> None:
    rng = np.random.default_rng(42)
    first = cv2.GaussianBlur(rng.integers(0, 255, size=(96, 128), dtype=np.uint8), (5, 5), 0)
    images = [first, _shift(first, 4), _shift(first, 8)]
    settings = TimeSeriesRegistrationSettings(
        strategy="sequential",
        bidirectional_check=False,
        max_level=2,
        min_ecc_score=0.5,
        max_translation_px=20,
    )

    result = register_time_series(images, settings=settings)

    assert result.included_indices == (0, 1, 2)
    assert abs(result.frames[1].translation_x - 4) < 0.75
    assert abs(result.frames[2].translation_x - 4) < 0.75
    assert abs(result.frames[2].cumulative_matrix[0, 2] - 8) < 1.0
    aligned = result.warp_image(images[2], 2)
    valid_difference = np.abs(aligned.astype(float) - first.astype(float))[result.common_valid_mask]
    assert np.mean(valid_difference) < 3
    assert 0.85 < result.common_area_ratio < 1.0


def test_registered_masks_use_nearest_neighbour_and_common_region() -> None:
    rng = np.random.default_rng(7)
    first = cv2.GaussianBlur(rng.integers(0, 255, size=(80, 100), dtype=np.uint8), (5, 5), 0)
    second = _shift(first, 6)
    settings = TimeSeriesRegistrationSettings(
        bidirectional_check=False,
        max_level=2,
        min_ecc_score=0.5,
        max_translation_px=20,
    )
    result = register_time_series([first, second], settings=settings)
    class_mask = np.zeros(first.shape, dtype=np.uint8)
    class_mask[20:40, 30:50] = 2

    warped = result.warp_mask(_shift(class_mask, 6), 1)

    assert set(np.unique(warped)) <= {0, 2}
    np.testing.assert_array_equal(warped[:, 10:-2], class_mask[:, 10:-2])
    assert not np.any(result.common_valid_mask[:, -6:])


def test_registration_export_writes_aligned_images_and_quality_files(tmp_path) -> None:
    rng = np.random.default_rng(11)
    first = cv2.GaussianBlur(rng.integers(0, 255, size=(64, 80), dtype=np.uint8), (5, 5), 0)
    second = _shift(first, 4)
    paths = (tmp_path / "first.png", tmp_path / "second.png")
    cv2.imwrite(str(paths[0]), first)
    cv2.imwrite(str(paths[1]), second)
    result = register_time_series(
        [first, second],
        names=[path.name for path in paths],
        settings=TimeSeriesRegistrationSettings(
            bidirectional_check=False,
            max_level=2,
            min_ecc_score=0.5,
            max_translation_px=20,
        ),
    )

    exported = export_registration_result(result, paths, tmp_path / "export")

    assert (exported.output_dir / "common_valid_mask.png").is_file()
    assert (exported.output_dir / "quality.csv").is_file()
    assert (exported.output_dir / "registration.json").is_file()
    assert len(tuple((exported.output_dir / "aligned_images").glob("*.png"))) == 2


def test_group_time_series_paths_orders_each_group_by_timestamp() -> None:
    grouped = group_time_series_paths(
        (
            "tube-b_20250102.png",
            "tube-a_20250103.png",
            "tube-a_20250101.png",
        ),
        group_pattern=r"(tube-[a-z])",
        timestamp_pattern=r"(\d{8})",
        timestamp_format="%Y%m%d",
    )

    assert tuple(grouped) == ("tube-a", "tube-b")
    assert tuple(path.name for path in grouped["tube-a"]) == ("tube-a_20250101.png", "tube-a_20250103.png")
