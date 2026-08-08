"""Deterministic image preprocessing shared by training and inference."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import cv2
import numpy as np
import numpy.typing as npt

from rootstats.img import colour

PreprocessingConfig = list[dict[str, Any]]


@dataclass(frozen=True)
class PreprocessingOption:
    """Editable numeric option for a preprocessing operation.

    Parameters
    ----------
    name:
        Stable option key stored in metadata.
    kind:
        ``"int"`` or ``"float"``.
    default, minimum, maximum, step:
        Recommended value and UI range.
    """

    name: str
    kind: str
    default: int | float
    minimum: int | float
    maximum: int | float
    step: int | float


@dataclass(frozen=True)
class PreprocessingDescriptor:
    """Description of one supported preprocessing operation.

    Parameters
    ----------
    name:
        Stable operation identifier stored in checkpoints.
    options:
        Ordered editable options and recommended defaults.
    """

    name: str
    options: tuple[PreprocessingOption, ...]


_DESCRIPTORS = (
    PreprocessingDescriptor(
        "clahe",
        (
            PreprocessingOption("clip_limit", "float", 2.0, 0.1, 20.0, 0.1),
            PreprocessingOption("tile_grid_size", "int", 8, 1, 64, 1),
        ),
    ),
    PreprocessingDescriptor("gamma", (PreprocessingOption("gamma", "float", 1.0, 0.1, 5.0, 0.1),)),
    PreprocessingDescriptor(
        "brightness_contrast",
        (
            PreprocessingOption("contrast", "float", 1.0, 0.1, 4.0, 0.05),
            PreprocessingOption("brightness", "int", 0, -255, 255, 1),
        ),
    ),
    PreprocessingDescriptor(
        "gaussian_blur",
        (
            PreprocessingOption("kernel_size", "int", 3, 1, 31, 2),
            PreprocessingOption("sigma", "float", 0.0, 0.0, 20.0, 0.1),
        ),
    ),
    PreprocessingDescriptor("median_blur", (PreprocessingOption("kernel_size", "int", 3, 1, 31, 2),)),
    PreprocessingDescriptor(
        "unsharp_mask",
        (
            PreprocessingOption("kernel_size", "int", 3, 1, 31, 2),
            PreprocessingOption("sigma", "float", 1.0, 0.0, 20.0, 0.1),
            PreprocessingOption("amount", "float", 0.5, 0.0, 5.0, 0.1),
        ),
    ),
    PreprocessingDescriptor(
        "illumination_correction",
        (PreprocessingOption("sigma", "float", 30.0, 1.0, 500.0, 1.0),),
    ),
    PreprocessingDescriptor("gray_world_white_balance", ()),
)
_DESCRIPTOR_BY_NAME = {descriptor.name: descriptor for descriptor in _DESCRIPTORS}


def available_preprocessing() -> tuple[PreprocessingDescriptor, ...]:
    """Return supported deterministic preprocessing operations.

    Returns
    -------
    tuple[PreprocessingDescriptor, ...]
        Operations in recommended display order.
    """
    return _DESCRIPTORS


def default_step_config(name: str) -> dict[str, Any]:
    """Create one enabled step with recommended parameters.

    Parameters
    ----------
    name:
        Supported operation identifier.

    Returns
    -------
    dict[str, Any]
        JSON-compatible step configuration.
    """
    descriptor = _descriptor(name)
    return {
        "name": descriptor.name,
        "enabled": True,
        "options": {option.name: option.default for option in descriptor.options},
    }


def recommended_preprocessing_config() -> PreprocessingConfig:
    """Return the recommended fine-root preprocessing pipeline.

    Returns
    -------
    list[dict[str, Any]]
        Pipeline containing luminance-only CLAHE.
    """
    return [default_step_config("clahe")]


class ImagePreprocessingPipeline:
    """Validated, ordered deterministic image preprocessing pipeline.

    Parameters
    ----------
    config:
        Sequence of step mappings containing ``name``, ``enabled``, and
        operation-specific ``options``.
    """

    def __init__(self, config: Sequence[Mapping[str, Any]] | None = None) -> None:
        self._config = _normalize_config(config or ())

    @property
    def config(self) -> PreprocessingConfig:
        """Return a detached JSON-compatible pipeline configuration.

        Returns
        -------
        list[dict[str, Any]]
            Ordered preprocessing steps.
        """
        return deepcopy(self._config)

    @property
    def enabled(self) -> bool:
        """Return whether at least one processing step is active.

        Returns
        -------
        bool
            ``True`` when an enabled step exists.
        """
        return any(bool(step["enabled"]) for step in self._config)

    def apply(self, image: npt.ArrayLike) -> npt.NDArray[np.uint8]:
        """Apply enabled operations in configured order.

        Parameters
        ----------
        image:
            Grayscale or BGR image.

        Returns
        -------
        numpy.ndarray
            Processed ``uint8`` image.
        """
        result = _as_uint8(image)
        for step in self._config:
            if not step["enabled"]:
                continue
            result = _apply_step(result, str(step["name"]), dict(step["options"]))
        return result


def apply_preprocessing(
    image: npt.ArrayLike,
    config: Sequence[Mapping[str, Any]] | None,
) -> npt.NDArray[np.uint8]:
    """Apply a serialized preprocessing configuration to one image.

    Parameters
    ----------
    image:
        Grayscale or BGR source image.
    config:
        Ordered preprocessing configuration.

    Returns
    -------
    numpy.ndarray
        Processed ``uint8`` image.
    """
    return ImagePreprocessingPipeline(config).apply(image)


def _descriptor(name: str) -> PreprocessingDescriptor:
    """Return one supported operation descriptor.

    Parameters
    ----------
    name:
        Stable operation identifier.

    Returns
    -------
    PreprocessingDescriptor
        Matching operation descriptor.

    Raises
    ------
    ValueError
        If ``name`` is not registered.
    """
    try:
        return _DESCRIPTOR_BY_NAME[name]
    except KeyError:
        raise ValueError(f"Unsupported preprocessing operation: {name}") from None


def _normalize_config(config: Sequence[Mapping[str, Any]]) -> PreprocessingConfig:
    """Validate and normalize a serialized pipeline.

    Parameters
    ----------
    config:
        Ordered raw operation mappings.

    Returns
    -------
    list[dict[str, Any]]
        Detached, JSON-compatible configuration with complete options.

    Raises
    ------
    TypeError
        If an operation's options are not a mapping.
    ValueError
        If an operation or option value is unsupported.
    """
    normalized: PreprocessingConfig = []
    for raw_step in config:
        name = str(raw_step.get("name", ""))
        descriptor = _descriptor(name)
        raw_options = raw_step.get("options", {})
        if not isinstance(raw_options, Mapping):
            raise TypeError(f"Preprocessing options for {name} must be a mapping.")
        options: dict[str, int | float] = {}
        for option in descriptor.options:
            value = raw_options.get(option.name, option.default)
            value = int(value) if option.kind == "int" else float(value)
            if value < option.minimum or value > option.maximum:
                raise ValueError(f"Preprocessing option {name}.{option.name} must be between {option.minimum} and {option.maximum}.")
            options[option.name] = value
        normalized.append({"name": name, "enabled": bool(raw_step.get("enabled", True)), "options": options})
    return normalized


def _apply_step(image: npt.NDArray[np.uint8], name: str, options: dict[str, Any]) -> npt.NDArray[np.uint8]:
    """Dispatch one validated preprocessing operation.

    Parameters
    ----------
    image:
        Source grayscale or BGR image.
    name:
        Stable operation identifier.
    options:
        Validated operation parameters.

    Returns
    -------
    numpy.ndarray
        Processed ``uint8`` image.

    Raises
    ------
    ValueError
        If ``name`` is not registered.
    """
    if name == "clahe":
        tile_size = int(options["tile_grid_size"])
        return colour.clahe(image, float(options["clip_limit"]), (tile_size, tile_size))
    if name == "gamma":
        return colour.apply_gamma(image, float(options["gamma"]))
    if name == "brightness_contrast":
        adjusted = image.astype(np.float32) * float(options["contrast"]) + float(options["brightness"])
        return np.clip(adjusted, 0, 255).astype(np.uint8)
    if name == "gaussian_blur":
        kernel = _odd_kernel(options["kernel_size"])
        return cv2.GaussianBlur(image, (kernel, kernel), float(options["sigma"]))
    if name == "median_blur":
        kernel = _odd_kernel(options["kernel_size"])
        return image.copy() if kernel == 1 else cv2.medianBlur(image, kernel)
    if name == "unsharp_mask":
        kernel = _odd_kernel(options["kernel_size"])
        blurred = cv2.GaussianBlur(image, (kernel, kernel), float(options["sigma"]))
        amount = float(options["amount"])
        return np.clip(image.astype(np.float32) * (1.0 + amount) - blurred.astype(np.float32) * amount, 0, 255).astype(np.uint8)
    if name == "illumination_correction":
        return colour.correct_illumination(image, float(options["sigma"]))
    if name == "gray_world_white_balance":
        return colour.gray_world_white_balance(image)
    raise ValueError(f"Unsupported preprocessing operation: {name}")


def _as_uint8(image: npt.ArrayLike) -> npt.NDArray[np.uint8]:
    """Convert supported image data to a detached 8-bit array.

    Parameters
    ----------
    image:
        Grayscale or three-channel BGR data.

    Returns
    -------
    numpy.ndarray
        Detached array clipped to the 8-bit range.

    Raises
    ------
    ValueError
        If the image shape is unsupported.
    """
    source = np.asarray(image)
    if source.ndim not in {2, 3} or (source.ndim == 3 and source.shape[2] != 3):
        raise ValueError("Preprocessing requires a grayscale or three-channel BGR image.")
    if source.dtype == np.uint8:
        return source.copy()
    return np.clip(source, 0, 255).astype(np.uint8)


def _odd_kernel(value: int | float) -> int:
    """Return a positive odd OpenCV kernel size.

    Parameters
    ----------
    value:
        Requested kernel size.

    Returns
    -------
    int
        Positive odd kernel size.
    """
    kernel = max(1, int(value))
    return kernel if kernel % 2 else kernel + 1
