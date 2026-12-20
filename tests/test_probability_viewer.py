"""Tests for probability display and shared inference caching."""

from __future__ import annotations

import os
from types import SimpleNamespace

import numpy as np

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from annotator.project_registry import ProjectAnalysisSettings
from annotator.ui.main_window import MainWindow
from annotator.ui.probability_viewer import ProbabilityMapViewer, viridis_legend_pixmap
from rootstats.ml.run.inference import SegmentationInferenceResult
from rootstats.ml.run.probability_refinement import (
    ClassProbabilityRefinementSetting,
    ProbabilityFieldRefinementSettings,
)
from rootstats.utils.cache import DiskCacheManager


def _result() -> SegmentationInferenceResult:
    """Create a small two-class segmentation result."""
    return SegmentationInferenceResult(
        prediction=np.array([[0, 4], [4, 0]], dtype=np.uint8),
        probabilities=np.array(
            [
                [[0.8, 0.2], [0.3, 0.9]],
                [[0.2, 0.8], [0.7, 0.1]],
            ],
            dtype=np.float32,
        ),
        class_values=(0, 4),
        source_shape=(2, 2),
    )


def test_probability_viewer_renders_fixed_viridis_range() -> None:
    app = QApplication.instance() or QApplication([])
    viewer = ProbabilityMapViewer()
    source = np.zeros((2, 2, 3), dtype=np.uint8)
    probability = np.array([[0.0, 1.0], [0.25, 0.75]], dtype=np.float32)

    viewer.set_content(source, probability, np.array([[0, 4], [0, 4]], dtype=np.uint8))
    legend = viridis_legend_pixmap(256, 1).toImage()

    assert not viewer._pixmap_item.pixmap().isNull()
    assert legend.pixelColor(0, 0) != legend.pixelColor(255, 0)
    viewer.set_overlay_enabled(False)
    viewer.set_heatmap_alpha(0.2)
    app.processEvents()


def test_probability_viewer_renders_refinement_region_overlay() -> None:
    app = QApplication.instance() or QApplication([])
    viewer = ProbabilityMapViewer()
    source = np.full((2, 2, 3), 32, dtype=np.uint8)
    probability = np.full((2, 2), 0.5, dtype=np.float32)
    region = np.array([[False, True], [False, False]])

    viewer.set_content(
        source,
        probability,
        np.zeros((2, 2), dtype=np.uint8),
        region_overlay=region,
        region_color_bgr=(0, 255, 0),
    )

    image = viewer._pixmap_item.pixmap().toImage()
    assert image.pixelColor(0, 0) != image.pixelColor(1, 0)
    app.processEvents()


def test_main_window_contains_probability_workspace(tmp_path) -> None:
    app = QApplication.instance() or QApplication([])
    logger = SimpleNamespace(
        info=lambda *_args: None,
        warning=lambda *_args: None,
        error=lambda *_args: None,
    )

    window = MainWindow(tmp_path, logger)

    assert window._model_use_tabs.indexOf(window._probability_page) == 2
    assert window._probability_legend_min.text() == "0%"
    assert window._probability_legend_max.text() == "100%"
    assert window._probability_export_scope_combo.currentData() == "current"
    assert window._probability_export_classes_combo.currentData() == "selected"
    assert window._probability_export_format_combo.currentData() == "both"
    window.close()
    app.processEvents()


def test_shared_prediction_cache_preserves_probabilities_without_reinference(tmp_path) -> None:
    expected = _result()
    assistant = SimpleNamespace(calls=0)

    def predict_result(_image):
        assistant.calls += 1
        return expected

    assistant.predict_result = predict_result
    project = SimpleNamespace(load_image=lambda _entry: np.zeros((2, 2, 3), dtype=np.uint8))
    window_state = SimpleNamespace(
        _model_prediction_cache=DiskCacheManager(tmp_path),
        _project=project,
        _inference_assistant=assistant,
    )
    entry = SimpleNamespace()

    first = MainWindow._prediction_result_for_entry(window_state, 3, entry)
    second = MainWindow._prediction_result_for_entry(window_state, 3, entry)
    background = second.probability_map(0)
    foreground = second.probability_map(4)

    assert assistant.calls == 1
    assert np.array_equal(first.prediction, second.prediction)
    assert np.allclose(background + foreground, 1.0)


def test_refinement_cache_reuses_raw_probabilities_without_reinference(tmp_path) -> None:
    expected = _result()
    assistant = SimpleNamespace(calls=0)

    def predict_result(_image):
        assistant.calls += 1
        return expected

    assistant.predict_result = predict_result
    project = SimpleNamespace(load_image=lambda _entry: np.zeros((2, 2, 3), dtype=np.uint8))
    window_state = SimpleNamespace(
        _model_prediction_cache=DiskCacheManager(tmp_path),
        _project=project,
        _inference_assistant=assistant,
        _project_analysis_settings=ProjectAnalysisSettings(),
        _project_refinement_settings=ProbabilityFieldRefinementSettings(
            classes=(
                ClassProbabilityRefinementSetting(0),
                ClassProbabilityRefinementSetting(4, enabled=True, minimum_component_pixels=0),
            ),
            background_value=0,
        ),
    )
    window_state._verified_spatial_calibration = lambda: MainWindow._verified_spatial_calibration(window_state)
    window_state._prediction_result_for_entry = lambda index, source_entry: MainWindow._prediction_result_for_entry(
        window_state,
        index,
        source_entry,
    )
    entry = SimpleNamespace()

    first = MainWindow._refinement_for_entry(window_state, 3, entry)
    second = MainWindow._refinement_for_entry(window_state, 3, entry)

    assert assistant.calls == 1
    assert np.array_equal(first.prediction, second.prediction)
    assert np.array_equal(expected.prediction, _result().prediction)


def test_refinement_cache_invalidation_preserves_raw_prediction(tmp_path) -> None:
    cache = DiskCacheManager(tmp_path)
    cache.cache_data(_result(), "prediction_1")
    cache.cache_data({"derived": True}, "refinement_1_digest")

    removed = cache.clear_prefix("refinement_")

    assert removed == 1
    assert cache.is_cached("prediction_1")
    assert not cache.is_cached("refinement_1_digest")
