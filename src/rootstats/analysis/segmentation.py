"""Generic semantic-segmentation area analysis provider."""

from __future__ import annotations

from typing import Iterable, Sequence

from rootstats.analysis.core import AnalysisRecord
from rootstats.ml.run.segmentation_analysis import SegmentationStatisticsResult, summarize_segmentation_masks


class SegmentationAreaAnalysisProvider:
    """Registry-compatible provider for class pixel and area summaries."""

    id = "generic"

    def analyze(
        self,
        records: Sequence[AnalysisRecord],
        *,
        class_values: Iterable[int],
        **_options,
    ) -> SegmentationStatisticsResult:
        """Calculate per-image and aggregate class areas.

        Parameters
        ----------
        records:
            Input masks and image identifiers.
        class_values:
            Class values included in the summary.
        **_options:
            Ignored options accepted for registry-level dispatch.

        Returns
        -------
        SegmentationStatisticsResult
            Per-image and aggregate class-area statistics.
        """
        return summarize_segmentation_masks(
            ((record.name, record.mask) for record in records),
            tuple(class_values),
            valid_masks=(record.valid_mask for record in records),
        )
