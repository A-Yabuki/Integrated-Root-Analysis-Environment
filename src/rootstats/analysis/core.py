"""Common data contracts and registration for domain analysis providers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Protocol, Sequence

import numpy.typing as npt


@dataclass(frozen=True)
class SpatialCalibration:
    """Physical pixel dimensions used by image measurements.

    Parameters
    ----------
    pixel_size_x_mm, pixel_size_y_mm:
        Horizontal and vertical pixel sizes in millimetres.

    Raises
    ------
    ValueError
        If either pixel size is zero or negative.
    """

    pixel_size_x_mm: float
    pixel_size_y_mm: float

    def __post_init__(self) -> None:
        if self.pixel_size_x_mm <= 0 or self.pixel_size_y_mm <= 0:
            raise ValueError("Pixel sizes must be positive.")

    @property
    def pixel_area_mm2(self) -> float:
        """Return the physical area represented by one pixel.

        Returns
        -------
        float
            Pixel area in square millimetres.
        """
        return self.pixel_size_x_mm * self.pixel_size_y_mm


@dataclass(frozen=True)
class AnalysisRecord:
    """One segmentation mask and its optional series metadata.

    Parameters
    ----------
    name:
        Stable image identifier used in tables and exports.
    mask:
        Two-dimensional class-value mask.
    captured_at:
        Optional observation time.
    group:
        Optional series identifier, such as a tube or observation window.
    valid_mask:
        Optional two-dimensional mask restricting measurements to valid
        observation pixels, such as the common region after registration.
    """

    name: str
    mask: npt.ArrayLike
    captured_at: datetime | None = None
    group: str = "default"
    valid_mask: npt.ArrayLike | None = None


class AnalysisProvider(Protocol):
    """Interface implemented by reusable analysis profiles."""

    id: str

    def analyze(self, records: Sequence[AnalysisRecord], **options: Any) -> Any:
        """Analyze records with provider-specific options.

        Parameters
        ----------
        records:
            Input masks and series metadata.
        **options:
            Provider-specific analysis options.

        Returns
        -------
        Any
            Provider-specific immutable result object.
        """
        ...


class AnalysisRegistry:
    """Registry for built-in and application-supplied analysis providers."""

    def __init__(self) -> None:
        self._providers: dict[str, AnalysisProvider] = {}

    def register(self, provider: AnalysisProvider) -> None:
        """Register or replace a provider by identifier.

        Parameters
        ----------
        provider:
            Analysis provider to register.
        """
        self._providers[provider.id] = provider

    def get(self, provider_id: str) -> AnalysisProvider:
        """Return a registered provider.

        Parameters
        ----------
        provider_id:
            Stable provider identifier.

        Returns
        -------
        AnalysisProvider
            Registered provider.

        Raises
        ------
        KeyError
            If no provider has the requested identifier.
        """
        return self._providers[provider_id]

    def list_ids(self) -> tuple[str, ...]:
        """Return registered identifiers in sorted order.

        Returns
        -------
        tuple[str, ...]
            Sorted provider identifiers.
        """
        return tuple(sorted(self._providers))
