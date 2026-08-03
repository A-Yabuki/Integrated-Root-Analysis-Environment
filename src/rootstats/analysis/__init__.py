"""UI-independent analysis profiles for segmentation masks."""

from rootstats.analysis.calibration import ImageDpiCalibration, calibration_from_dpi, calibration_from_image_dpi
from rootstats.analysis.core import AnalysisProvider, AnalysisRecord, AnalysisRegistry, SpatialCalibration
from rootstats.analysis.fine_root import (
    FineRootAnalysisProvider,
    FineRootAnalysisResult,
    FineRootImageMetrics,
    analyze_fine_root_records,
    parse_capture_time,
    parse_group,
)
from rootstats.analysis.io import write_analysis_metadata
from rootstats.analysis.segmentation import SegmentationAreaAnalysisProvider


def create_default_registry() -> AnalysisRegistry:
    """Create a registry containing standard generic and fine-root providers.

    Returns
    -------
    AnalysisRegistry
        Registry with built-in analysis profiles.
    """
    registry = AnalysisRegistry()
    registry.register(SegmentationAreaAnalysisProvider())
    registry.register(FineRootAnalysisProvider())
    return registry


__all__ = [
    "AnalysisProvider",
    "AnalysisRecord",
    "AnalysisRegistry",
    "FineRootAnalysisProvider",
    "FineRootAnalysisResult",
    "FineRootImageMetrics",
    "ImageDpiCalibration",
    "SpatialCalibration",
    "SegmentationAreaAnalysisProvider",
    "analyze_fine_root_records",
    "calibration_from_dpi",
    "calibration_from_image_dpi",
    "parse_capture_time",
    "parse_group",
    "create_default_registry",
    "write_analysis_metadata",
]
