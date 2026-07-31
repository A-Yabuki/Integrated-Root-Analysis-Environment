"""Non-interactive command implementations backed by IRAE services."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

from irae_cli.project import (
    LoadedProject,
    discover_images,
    load_project,
    masks_from_directory,
    require,
    select_entries,
)
from irae_cli.protocol import CliError, EventWriter, ExitCode, to_jsonable


@dataclass(frozen=True)
class CommandOutcome:
    """Command result and process-level completion state.

    Parameters
    ----------
    result:
        Command-specific JSON-compatible result.
    warnings:
        Non-fatal diagnostic messages.
    partial:
        Whether processing completed for only a subset of requested items.
    """

    result: Any
    warnings: tuple[str, ...] = ()
    partial: bool = False


def run_command(command: str, parameters: dict[str, Any], events: EventWriter) -> CommandOutcome:
    """Dispatch one validated command request.

    Parameters
    ----------
    command:
        Command identifier.
    parameters:
        Parsed request parameters.
    events:
        JSONL progress event writer.

    Returns
    -------
    CommandOutcome
        Structured command result.
    """
    handlers: dict[str, Callable[[dict[str, Any], EventWriter], CommandOutcome]] = {
        "infer": run_infer,
        "evaluate": run_evaluate,
        "analyze": run_analyze,
        "register": run_register,
    }
    try:
        handler = handlers[command]
    except KeyError as exc:
        raise CliError(ExitCode.USAGE, "unknown_command", f"Unsupported command: {command}") from exc
    return handler(parameters, events)


def run_infer(parameters: dict[str, Any], events: EventWriter) -> CommandOutcome:
    """Run checkpoint inference and export prediction images.

    Parameters
    ----------
    parameters:
        ``project``, ``checkpoint``, ``output_dir``, and optional inference
        settings.
    events:
        JSONL progress event writer.

    Returns
    -------
    CommandOutcome
        Model metadata, exported files, and per-image failures.
    """
    loaded = _loaded_project(parameters)
    project = loaded.annotation_project()
    entries = select_entries(project, parameters.get("images"))
    if not entries:
        raise CliError(ExitCode.INPUT, "no_images", "The project contains no selected images.")
    assistant, warnings = _load_assistant(parameters, loaded, events)
    predictions, failures = _predict_entries(
        assistant,
        project,
        entries,
        events,
        continue_on_error=bool(parameters.get("continue_on_error", False)),
    )
    export = _export_predictions(predictions, loaded, parameters, output_key="output_dir")
    return CommandOutcome(
        {
            "model": _model_result(assistant),
            "processed_images": len(predictions),
            "failed_images": failures,
            "output_dir": export.output_dir,
            "files": export.files,
        },
        tuple(warnings),
        bool(failures),
    )


def run_evaluate(parameters: dict[str, Any], events: EventWriter) -> CommandOutcome:
    """Evaluate one checkpoint against manual project labels.

    Predictions requested for visual review are exported from the same
    inference pass used for metrics.

    Parameters
    ----------
    parameters:
        Project, checkpoint, selection, CSV, and prediction export settings.
    events:
        JSONL progress event writer.

    Returns
    -------
    CommandOutcome
        Aggregate metrics, class metrics, confusion matrix, and outputs.
    """
    from rootstats.ml.run.segmentation_analysis import evaluate_segmentation_pairs, write_csv_records

    loaded = _loaded_project(parameters)
    project = loaded.annotation_project()
    entries = [entry for entry in select_entries(project, parameters.get("images")) if entry.is_labeled]
    if not entries:
        raise CliError(ExitCode.INPUT, "no_labeled_images", "No selected project images have manual labels.")
    assistant, warnings = _load_assistant(parameters, loaded, events)
    predictions, failures = _predict_entries(
        assistant,
        project,
        entries,
        events,
        continue_on_error=bool(parameters.get("continue_on_error", False)),
    )
    prediction_by_name = {name: mask for name, mask in predictions}
    compared_entries = [entry for entry in entries if entry.image_path.name in prediction_by_name]
    if not compared_entries:
        raise CliError(ExitCode.EXECUTION, "evaluation_failed", "No images could be evaluated.", details={"failures": failures})
    evaluation = evaluate_segmentation_pairs(
        ((project.load_mask(entry), prediction_by_name[entry.image_path.name]) for entry in compared_entries),
        [item.value for item in loaded.profile.classes],
        ignored_values=[item.value for item in loaded.profile.classes if item.ignore],
    )

    outputs: dict[str, Any] = {}
    csv_path = parameters.get("csv")
    if csv_path:
        destination = _writable_path(csv_path, overwrite=bool(parameters.get("overwrite", False)))
        rows = [
            {
                "class_value": item.class_value,
                "support": item.support,
                "predicted_pixels": item.predicted_pixels,
                "precision": item.precision,
                "recall": item.recall,
                "f1_score": item.f1_score,
                "iou": item.iou,
                "overall_accuracy": evaluation.accuracy,
                "mean_iou": evaluation.mean_iou,
                "mean_f1_score": evaluation.mean_f1_score,
            }
            for item in evaluation.classes
        ]
        write_csv_records(destination, rows)
        outputs["csv"] = destination

    prediction_output = parameters.get("prediction_output_dir")
    if prediction_output:
        export_parameters = dict(parameters)
        export_parameters["prediction_output_dir"] = prediction_output
        export = _export_predictions(predictions, loaded, export_parameters, output_key="prediction_output_dir")
        outputs["prediction_output_dir"] = export.output_dir
        outputs["prediction_files"] = export.files

    return CommandOutcome(
        {
            "model": _model_result(assistant),
            "image_count": evaluation.image_count,
            "evaluated_pixels": evaluation.evaluated_pixels,
            "accuracy": evaluation.accuracy,
            "mean_iou": evaluation.mean_iou,
            "mean_f1_score": evaluation.mean_f1_score,
            "classes": evaluation.classes,
            "confusion_matrix": evaluation.confusion_matrix,
            "failed_images": failures,
            "outputs": outputs,
        },
        tuple(warnings),
        bool(failures),
    )


def run_analyze(parameters: dict[str, Any], events: EventWriter) -> CommandOutcome:
    """Analyze inferred or previously exported class-ID masks.

    Parameters
    ----------
    parameters:
        Project, mask source, analysis profile, calibration, and export
        settings.
    events:
        JSONL progress event writer.

    Returns
    -------
    CommandOutcome
        Generic segmentation statistics or fine-root measurements.
    """
    from rootstats.analysis import AnalysisRecord, SpatialCalibration, create_default_registry, parse_capture_time, parse_group
    from rootstats.ml.run.segmentation_analysis import write_csv_records

    loaded = _loaded_project(parameters)
    project = loaded.annotation_project()
    entries = select_entries(project, parameters.get("images"))
    if not entries:
        raise CliError(ExitCode.INPUT, "no_images", "The project contains no selected images.")

    warnings: list[str] = []
    failures: list[dict[str, str]] = []
    assistant = None
    checkpoint = parameters.get("checkpoint")
    mask_dir = parameters.get("mask_dir")
    if bool(checkpoint) == bool(mask_dir):
        raise CliError(ExitCode.USAGE, "mask_source_required", "Specify exactly one of checkpoint or mask_dir.")
    if checkpoint:
        assistant, warnings = _load_assistant(parameters, loaded, events)
        masks, failures = _predict_entries(
            assistant,
            project,
            entries,
            events,
            continue_on_error=bool(parameters.get("continue_on_error", False)),
        )
    else:
        masks = masks_from_directory(mask_dir, [entry.image_path.name for entry in entries])

    analysis_options = loaded.profile.analysis.to_dict()
    supplied = parameters.get("analysis", {})
    if supplied is not None and not isinstance(supplied, dict):
        raise CliError(ExitCode.USAGE, "invalid_analysis_options", "analysis must be a JSON object.")
    analysis_options.update(supplied or {})
    for name in (
        "profile",
        "root_class_values",
        "pixel_size_x_mm",
        "pixel_size_y_mm",
        "minimum_component_area_mm2",
        "timestamp_pattern",
        "timestamp_format",
        "group_pattern",
        "trend_method",
        "trend_window",
    ):
        if name in parameters:
            analysis_options[name] = parameters[name]

    valid_mask = None
    if parameters.get("valid_mask"):
        from irae_cli.project import read_class_id_mask

        valid_mask = read_class_id_mask(parameters["valid_mask"]).astype(bool)
    records = [
        AnalysisRecord(
            name=name,
            mask=mask,
            captured_at=parse_capture_time(
                name,
                str(analysis_options.get("timestamp_pattern", "")),
                str(analysis_options.get("timestamp_format", "%Y%m%d")),
            ),
            group=parse_group(name, str(analysis_options.get("group_pattern", ""))),
            valid_mask=valid_mask,
        )
        for name, mask in masks
    ]
    profile = str(analysis_options.get("profile", "generic"))
    provider = create_default_registry().get(profile)
    if profile == "generic":
        result = provider.analyze(records, class_values=[item.value for item in loaded.profile.classes if not item.ignore])
        csv_rows = [to_jsonable(item) for item in result.image_areas]
    elif profile == "fine_root":
        root_values = analysis_options.get("root_class_values", ())
        if not root_values:
            raise CliError(ExitCode.USAGE, "root_classes_required", "Fine-root analysis requires root_class_values.")
        result = provider.analyze(
            records,
            root_class_values=root_values,
            calibration=SpatialCalibration(
                float(analysis_options.get("pixel_size_x_mm", 1.0)),
                float(analysis_options.get("pixel_size_y_mm", 1.0)),
            ),
            minimum_component_area_mm2=float(analysis_options.get("minimum_component_area_mm2", 0.0)),
            trend_method=str(analysis_options.get("trend_method", "moving_average")),
            trend_window=int(analysis_options.get("trend_window", 3)),
        )
        csv_rows = [to_jsonable(item) for item in result.records]
    else:
        raise CliError(ExitCode.USAGE, "unknown_analysis_profile", f"Unsupported analysis profile: {profile}")

    outputs: dict[str, Any] = {}
    if parameters.get("csv"):
        destination = _writable_path(parameters["csv"], overwrite=bool(parameters.get("overwrite", False)))
        if not csv_rows:
            raise CliError(ExitCode.EXECUTION, "empty_analysis", "No analysis records are available for CSV output.")
        write_csv_records(destination, csv_rows)
        outputs["csv"] = destination
    if checkpoint and parameters.get("prediction_output_dir"):
        export = _export_predictions(masks, loaded, parameters, output_key="prediction_output_dir")
        outputs["prediction_output_dir"] = export.output_dir
        outputs["prediction_files"] = export.files

    return CommandOutcome(
        {
            "profile": profile,
            "model": _model_result(assistant) if assistant is not None else None,
            "analysis": result,
            "failed_images": failures,
            "outputs": outputs,
        },
        tuple(warnings),
        bool(failures),
    )


def run_register(parameters: dict[str, Any], events: EventWriter) -> CommandOutcome:
    """Register one or more time-series image groups and export results.

    Parameters
    ----------
    parameters:
        Input selection, grouping, registration settings, and output path.
    events:
        JSONL progress event writer.

    Returns
    -------
    CommandOutcome
        Per-group quality data and exported files.
    """
    from rootstats.img.registration import (
        TimeSeriesRegistrationSettings,
        export_registration_result,
        group_time_series_paths,
        register_image_paths,
    )

    input_dir = require(parameters, "input_dir")
    paths = discover_images(input_dir, parameters.get("images"))
    groups = group_time_series_paths(
        paths,
        group_pattern=str(parameters.get("group_pattern", "")),
        timestamp_pattern=str(parameters.get("timestamp_pattern", "")),
        timestamp_format=str(parameters.get("timestamp_format", "%Y%m%d")),
    )
    settings_values = parameters.get("settings", {})
    if not isinstance(settings_values, dict):
        raise CliError(ExitCode.USAGE, "invalid_registration_settings", "settings must be a JSON object.")
    settings_values = dict(settings_values)
    for name in (
        "strategy",
        "failure_policy",
        "bidirectional_check",
        "max_level",
        "gamma",
        "min_ecc_score",
        "max_translation_px",
        "max_bidirectional_error_px",
    ):
        if name in parameters:
            settings_values[name] = parameters[name]
    try:
        settings = TimeSeriesRegistrationSettings(**settings_values)
    except (TypeError, ValueError) as exc:
        raise CliError(ExitCode.USAGE, "invalid_registration_settings", str(exc)) from exc

    output_root = Path(require(parameters, "output_dir")).resolve()
    overwrite = bool(parameters.get("overwrite", False))
    continue_on_error = bool(parameters.get("continue_on_error", False))
    results: list[dict[str, Any]] = []
    failures: list[dict[str, str]] = []
    used_names: set[str] = set()
    for group_index, (group, group_paths) in enumerate(groups.items(), start=1):
        directory_name = _safe_group_name(group, group_index, used_names)
        events.emit("group_started", command="register", group=group, current=group_index, total=len(groups), image_count=len(group_paths))

        def progress(completed: int, total: int, name: str, *, current_group: str = group) -> None:
            events.emit("progress", command="register", group=current_group, current=completed, total=total, image=name)

        try:
            registration = register_image_paths(group_paths, settings=settings, progress_callback=progress)
            export = export_registration_result(registration, group_paths, output_root / directory_name, overwrite=overwrite)
        except Exception as exc:
            failure = {"group": group, "error": str(exc), "type": type(exc).__name__}
            failures.append(failure)
            events.emit("group_failed", command="register", **failure)
            if not continue_on_error:
                raise CliError(ExitCode.EXECUTION, "registration_failed", f"Registration failed for group '{group}': {exc}") from exc
            continue
        results.append(
            {
                "group": group,
                "image_count": len(group_paths),
                "included_indices": registration.included_indices,
                "common_area_ratio": registration.common_area_ratio,
                "quality": registration.quality_records(),
                "output_dir": export.output_dir,
                "files": export.files,
            }
        )
        events.emit("group_completed", command="register", group=group, included_count=len(registration.included_indices))
    if not results:
        raise CliError(ExitCode.EXECUTION, "registration_failed", "No image groups were registered.", details={"failures": failures})
    return CommandOutcome(
        {"settings": settings, "groups": results, "failed_groups": failures, "output_dir": output_root},
        (),
        bool(failures),
    )


def _loaded_project(parameters: dict[str, Any]) -> LoadedProject:
    """Load the project selected by common command parameters."""
    return load_project(require(parameters, "project"), parameters.get("project_name"))


def _load_assistant(parameters: dict[str, Any], loaded: LoadedProject, events: EventWriter):
    """Restore a segmentation model and collect compatibility warnings."""
    from annotator.inference import SegmentationInferenceAssistant

    checkpoint = Path(require(parameters, "checkpoint")).resolve()
    events.emit("model_loading", checkpoint=checkpoint)
    try:
        assistant = SegmentationInferenceAssistant.from_file(
            checkpoint,
            loaded.profile.classes,
            device=str(parameters.get("device", "auto")),
        )
    except FileNotFoundError as exc:
        raise CliError(ExitCode.INPUT, "checkpoint_not_found", f"Checkpoint does not exist: {checkpoint}") from exc
    except ValueError as exc:
        raise CliError(ExitCode.COMPATIBILITY, "checkpoint_incompatible", str(exc)) from exc
    warnings = []
    if not assistant.info.preprocessing_metadata_present:
        warning = "Checkpoint has no preprocessing metadata; inference uses no deterministic preprocessing."
        warnings.append(warning)
        events.emit("warning", code="preprocessing_metadata_missing", message=warning)
    events.emit(
        "model_loaded",
        checkpoint=checkpoint,
        model=assistant.info.model_name,
        input_size=assistant.info.input_size,
        class_values=assistant.info.class_values,
    )
    return assistant, warnings


def _predict_entries(assistant, project, entries, events: EventWriter, *, continue_on_error: bool):
    """Predict selected project entries while emitting progress events."""
    predictions: list[tuple[str, np.ndarray]] = []
    failures: list[dict[str, str]] = []
    for index, entry in enumerate(entries, start=1):
        events.emit("progress", command="infer", current=index - 1, total=len(entries), image=entry.image_path.name)
        try:
            prediction = assistant.predict_mask(project.load_image(entry))
        except Exception as exc:
            failure = {"image": entry.image_path.name, "error": str(exc), "type": type(exc).__name__}
            failures.append(failure)
            events.emit("image_failed", command="infer", **failure)
            if not continue_on_error:
                raise CliError(ExitCode.EXECUTION, "inference_failed", f"Inference failed for '{entry.image_path.name}': {exc}") from exc
            continue
        predictions.append((entry.image_path.name, prediction))
        events.emit("progress", command="infer", current=index, total=len(entries), image=entry.image_path.name)
    if not predictions:
        raise CliError(ExitCode.EXECUTION, "inference_failed", "No images were inferred successfully.", details={"failures": failures})
    return predictions, failures


def _export_predictions(predictions, loaded: LoadedProject, parameters: dict[str, Any], *, output_key: str):
    """Export prediction masks using project class colors."""
    from rootstats.ml.run.prediction_export import export_segmentation_predictions

    output = require(parameters, output_key)
    image_format = str(parameters.get("prediction_format", parameters.get("image_format", "both")))
    return export_segmentation_predictions(
        predictions,
        Path(output).resolve(),
        image_format=image_format,
        class_colors={item.value: item.bgr for item in loaded.profile.classes},
        overwrite=bool(parameters.get("overwrite", False)),
    )


def _model_result(assistant) -> dict[str, Any]:
    """Create the stable model metadata section returned by CLI commands."""
    info = assistant.info
    return {
        "checkpoint": info.path,
        "architecture": info.model_name,
        "class_values": info.class_values,
        "input_size": info.input_size,
        "preprocessing": info.preprocessing_config,
        "preprocessing_metadata_present": info.preprocessing_metadata_present,
    }


def _writable_path(value: str | Path, *, overwrite: bool) -> Path:
    """Validate a single output path and create its parent directory."""
    path = Path(value).resolve()
    if path.exists() and not overwrite:
        raise CliError(ExitCode.INPUT, "output_exists", f"Output already exists: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def _safe_group_name(group: str, index: int, used: set[str]) -> str:
    """Create a unique filesystem-safe registration group directory name."""
    base = re.sub(r"[^0-9A-Za-z._-]+", "_", group).strip("._") or f"group_{index:04d}"
    candidate = base
    suffix = 2
    while candidate.casefold() in used:
        candidate = f"{base}_{suffix}"
        suffix += 1
    used.add(candidate.casefold())
    return candidate
