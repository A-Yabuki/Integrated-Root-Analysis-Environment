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
        "train": run_train,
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


class _TrainingProgressSubscriber:
    """Forward RootStats training packets to the CLI JSONL event stream."""

    def __init__(self, events: EventWriter) -> None:
        self.events = events
        self.records: list[dict[str, Any]] = []

    def update(self, packet) -> None:
        """Forward one ``TrainingProgress`` packet.

        Parameters
        ----------
        packet:
            RootStats publisher packet.
        """
        if packet.header.name != "TrainingProgress" or not isinstance(packet.data.data, dict):
            return
        record = dict(packet.data.data)
        self.records.append(record)
        self.events.emit("training_progress", command="train", **record)


def run_train(parameters: dict[str, Any], events: EventWriter) -> CommandOutcome:
    """Train or resume a semantic-segmentation model synchronously.

    Parameters
    ----------
    parameters:
        Project, output, model, optimizer, data, runtime, preprocessing, and
        optional resume/export settings.
    events:
        JSONL progress event writer.

    Returns
    -------
    CommandOutcome
        Training metadata, checkpoints, progress CSV, and optional structure
        export files.
    """
    import torch
    from torch import nn

    from rootstats.analysis import parse_group
    from rootstats.img.preprocessing import ImagePreprocessingPipeline
    from rootstats.ml.container.data import ImageClassificationClass
    from rootstats.ml.container.meta import OversamplingSetting, TaskKind, TrainingType
    from rootstats.ml.run.builder import (
        InputDataManager,
        TrainingConfig,
        available_gpu_devices,
        create_runner,
        export_model_structure,
        recommended_semantic_segmentation_training_settings,
    )
    from rootstats.ml.run.progress import CsvTrainingProgressWriter
    from rootstats.ml.run.resources import estimate_training_resources

    loaded = _loaded_project(parameters)
    project = loaded.annotation_project()
    entries = [entry for entry in select_entries(project, parameters.get("images")) if entry.is_labeled]
    if len(entries) < 2:
        raise CliError(ExitCode.INPUT, "training_data_insufficient", "Training requires at least two selected images with labels.")

    estimate_only = bool(parameters.get("estimate_only", False))
    epochs = int(parameters.get("epochs", 1) if estimate_only else require(parameters, "epochs"))
    if epochs < 1:
        raise CliError(ExitCode.USAGE, "invalid_epochs", "epochs must be at least one.")
    output_dir = Path(parameters.get("output_dir", ".") if estimate_only else require(parameters, "output_dir")).resolve()
    overwrite = bool(parameters.get("overwrite", False))
    if not estimate_only and output_dir.exists() and (output_dir.is_file() or (any(output_dir.iterdir()) and not overwrite)):
        raise CliError(ExitCode.INPUT, "output_not_empty", f"Training output directory is not empty: {output_dir}")

    progress_csv = Path(parameters.get("progress_csv", output_dir / "training_progress.csv")).resolve()
    if not estimate_only and progress_csv.exists() and not overwrite:
        raise CliError(ExitCode.INPUT, "output_exists", f"Training progress CSV already exists: {progress_csv}")
    progress_subscriber = _TrainingProgressSubscriber(events)
    subscribers = [progress_subscriber, CsvTrainingProgressWriter(progress_csv)]

    data_options = _object_parameter(parameters, "data")
    runtime_options = _object_parameter(parameters, "runtime")
    model_options = _object_parameter(parameters, "model")
    optimizer_options = _object_parameter(parameters, "optimizer")
    scheduler_supplied = "scheduler" in parameters or "scheduler_method" in parameters
    scheduler_options = _nullable_object_parameter(parameters, "scheduler")
    loss_options = _object_parameter(parameters, "loss")
    early_options = _object_parameter(parameters, "early_stopping")
    checkpoint_options = _object_parameter(parameters, "checkpoint")

    requested_model_name = str(parameters.get("model_name", model_options.get("name", "deeplabv3+")))
    defaults = recommended_semantic_segmentation_training_settings(requested_model_name)
    model_name = str(parameters.get("model_name", model_options.get("name", defaults["model_name"])))
    architecture = dict(model_options.get("architecture", parameters.get("architecture", defaults["architecture"])))
    preprocessing = parameters.get("preprocessing", defaults["preprocessing"])
    preprocessing = ImagePreprocessingPipeline(preprocessing).config
    batch_size = int(parameters.get("batch_size", data_options.get("batch_size", defaults["batch_size"])))
    num_workers = int(parameters.get("num_workers", data_options.get("num_workers", defaults["num_workers"])))
    validation_ratio = float(data_options.get("validation_ratio", defaults["validation_ratio"]))
    split_seed = int(data_options.get("split_seed", defaults["split_seed"]))
    use_cache = bool(data_options.get("use_cache", False))
    cache_dir = Path(data_options.get("cache_dir", output_dir / "cache")).resolve()
    group_pattern = str(data_options.get("group_pattern", loaded.profile.analysis.group_pattern))
    oversampling_options = data_options.get("oversampling", defaults["oversampling"])
    if not isinstance(oversampling_options, dict):
        raise CliError(ExitCode.USAGE, "invalid_oversampling", "data.oversampling must be an object.")
    oversampling = OversamplingSetting(
        enabled=bool(oversampling_options.get("enabled", False)),
        target_class_values=list(dict.fromkeys(int(value) for value in oversampling_options.get("target_class_values", []))),
        saturation_ratio=float(oversampling_options.get("saturation_ratio", 0.05)),
        maximum_multiplier=float(oversampling_options.get("maximum_multiplier", 3.0)),
        strategy=str(oversampling_options.get("strategy", "ratio")),
        baseline_share=float(oversampling_options.get("baseline_share", 0.5)),
        minimum_target_pixels=int(oversampling_options.get("minimum_target_pixels", 1)),
    )
    if batch_size < 1 or num_workers < 0 or not 0.0 < validation_ratio < 1.0:
        raise CliError(
            ExitCode.USAGE,
            "invalid_data_settings",
            "batch_size must be positive, num_workers non-negative, and validation_ratio between zero and one.",
        )
    active_values = {item.value for item in loaded.profile.classes if not item.ignore}
    background_value = loaded.annotation_project().background_value()
    invalid_targets = sorted(set(oversampling.target_class_values) - (active_values - {background_value}))
    if oversampling.enabled and (
        not oversampling.target_class_values
        or invalid_targets
        or oversampling.saturation_ratio <= 0.0
        or oversampling.maximum_multiplier < 1.0
        or oversampling.strategy not in {"ratio", "class_balanced_mixture"}
        or not 0.0 <= oversampling.baseline_share <= 1.0
        or oversampling.minimum_target_pixels < 1
    ):
        raise CliError(
            ExitCode.USAGE,
            "invalid_oversampling",
            "Oversampling requires non-background active target classes, a positive saturation_ratio, "
            "a supported strategy, valid numeric limits, and maximum_multiplier of at least one."
        )

    available_gpus = [index for index, _name in available_gpu_devices()]
    device = str(parameters.get("device", runtime_options.get("device", "auto"))).lower()
    gpu_ids_supplied = "gpu_ids" in parameters or "gpu_ids" in runtime_options
    gpu_ids = [int(value) for value in parameters.get("gpu_ids", runtime_options.get("gpu_ids", defaults["gpu_ids"]))]
    if device == "auto":
        device = "cuda" if available_gpus else "cpu"
    if device.startswith("cuda:"):
        try:
            device_id = int(device.split(":", 1)[1])
        except ValueError as exc:
            raise CliError(ExitCode.USAGE, "invalid_device", f"Unsupported training device: {device}") from exc
        if gpu_ids_supplied and (not gpu_ids or gpu_ids[0] != device_id):
            raise CliError(ExitCode.USAGE, "device_gpu_mismatch", "The CUDA device ID must match the first gpu_ids value.")
        if not gpu_ids_supplied:
            gpu_ids = [device_id]
        device = "cuda"
    if device == "cpu":
        gpu_ids = []
    elif not device.startswith("cuda"):
        raise CliError(ExitCode.USAGE, "invalid_device", f"Unsupported training device: {device}")
    elif not gpu_ids and available_gpus:
        gpu_ids = [available_gpus[0]]

    optimizer_method = str(parameters.get("optimizer_method", optimizer_options.get("method", defaults["optimizer_method"])))
    optimizer_kwargs = dict(optimizer_options.get("options", defaults["optimizer_options"]))
    scheduler_method = parameters.get(
        "scheduler_method",
        defaults["scheduler_method"] if not scheduler_supplied else None if scheduler_options is None else scheduler_options.get("method"),
    )
    scheduler_kwargs = (
        dict(defaults["scheduler_options"])
        if not scheduler_supplied
        else {}
        if scheduler_options is None
        else dict(scheduler_options.get("options", {}))
    )
    loss_method = str(loss_options.get("method", "CrossEntropy"))
    class_weights = [item.weight for item in loaded.profile.classes if not item.ignore]
    loss_weights = list(loss_options.get("weights", class_weights))
    early_enabled = bool(early_options.get("enabled", defaults["enable_earlystop"]))
    early_patience = int(early_options.get("patience", defaults["earlystop_patience"]))
    early_delta = float(early_options.get("delta", defaults["earlystop_delta"]))
    checkpoint_save_policy = str(checkpoint_options.get("save_policy", defaults["checkpoint_save_policy"]))
    checkpoint_monitor = str(checkpoint_options.get("monitor", defaults["checkpoint_monitor"]))
    checkpoint_class_value = checkpoint_options.get("class_value", defaults["checkpoint_class_value"])
    if checkpoint_class_value is not None:
        checkpoint_class_value = int(checkpoint_class_value)
    if early_patience < 1 or early_delta < 0:
        raise CliError(ExitCode.USAGE, "invalid_early_stopping", "Early-stopping patience must be positive and delta non-negative.")

    resume_checkpoint = parameters.get("resume_checkpoint")
    try:
        if resume_checkpoint:
            from rootstats.ml.container.checkpoint import CheckPoint
            from rootstats.ml.run.checkpoint_admin import TrainingCheckpointAdmin

            # Inspect metadata first so the resource check precedes allocating
            # checkpoint weights as well as the training model and dataset.
            meta = CheckPoint.inspect(Path(resume_checkpoint).resolve()).meta
            if meta.result is None:
                raise ValueError("A checkpoint without a training result cannot be used to resume training.")
            device_supplied = "device" in parameters or "device" in runtime_options
            meta.device = device if device_supplied else meta.device
            resume_gpu_ids = gpu_ids if gpu_ids_supplied else (
                [int(meta.device.split(":", 1)[1])] if meta.device.startswith("cuda:") else []
            )
            config = TrainingConfig(
                meta,
                TrainingCheckpointAdmin(output_dir, device=meta.device, training_type=meta.type, training_genre=meta.task),
                report_subscribers=subscribers, gpu_ids=resume_gpu_ids,
            )
            _validate_resume_project(config, loaded)
            model_name_supplied = "model_name" in parameters or "name" in model_options
            architecture_supplied = "architecture" in parameters or "architecture" in model_options
            if (model_name_supplied and config.meta.model.model != model_name) or (
                architecture_supplied and config.meta.model.architecture != architecture
            ):
                raise CliError(
                    ExitCode.COMPATIBILITY,
                    "resume_model_mismatch",
                    "Model architecture cannot be changed when resuming a checkpoint.",
                )
            optimizer_supplied = bool(optimizer_options) or "optimizer_method" in parameters
            if optimizer_supplied or scheduler_supplied:
                current_optimizer = config.meta.parameters.optimizer
                current_scheduler = current_optimizer.scheduler
                resumed_optimizer_method = (
                    str(parameters.get("optimizer_method", optimizer_options.get("method", current_optimizer.method)))
                    if optimizer_supplied
                    else current_optimizer.method
                )
                resumed_optimizer_options = (
                    dict(optimizer_options.get("options", current_optimizer.options))
                    if optimizer_supplied
                    else dict(current_optimizer.options)
                )
                if scheduler_supplied:
                    resumed_scheduler_method = scheduler_method
                    resumed_scheduler_options = scheduler_kwargs
                else:
                    resumed_scheduler_method = current_scheduler.method if current_scheduler is not None else None
                    resumed_scheduler_options = dict(current_scheduler.options) if current_scheduler is not None else {}
                config.set_optimizer_setting(
                    resumed_optimizer_method,
                    resumed_optimizer_options,
                    resumed_scheduler_method,
                    resumed_scheduler_options,
                )
            if loss_options:
                config.set_loss_setting(loss_method, loss_weights)
            if early_options:
                config.set_early_stop_setting(early_enabled, early_patience, early_delta)
            if checkpoint_options:
                config.set_checkpoint_setting(
                    checkpoint_save_policy,
                    checkpoint_monitor,
                    checkpoint_class_value,
                )
            if config.meta.input.options is None:
                raise CliError(ExitCode.COMPATIBILITY, "resume_input_missing", "Resume checkpoint has no input options.")
            if "batch_size" in parameters or "batch_size" in data_options:
                config.meta.input.batch_size = batch_size
            if "preprocessing" in parameters:
                config.meta.input.preprocessing = preprocessing
            if "num_workers" in parameters or "num_workers" in data_options:
                config.meta.input.options.num_loader_workers = num_workers
            if "use_cache" in data_options:
                config.meta.input.options.use_cache = use_cache
            if "cache_dir" in data_options:
                config.meta.input.options.cache_dir = str(cache_dir)
            if "validation_ratio" in data_options:
                config.meta.input.options.validation_ratio = validation_ratio
            if "split_seed" in data_options:
                config.meta.input.options.split_seed = split_seed
            if "oversampling" in data_options and config.meta.input.options.oversampling != oversampling:
                raise CliError(
                    ExitCode.COMPATIBILITY,
                    "resume_oversampling_mismatch",
                    "Oversampling settings cannot be changed during exact checkpoint continuation.",
                )
            device = config.meta.device
            gpu_ids = list(config.gpu_ids)
        else:
            config = TrainingConfig.create_new(
                TrainingType.classification,
                TaskKind.semantic_segmentation,
                output_dir,
                model_name=model_name,
                model_architecture=architecture,
                optimizer_method=optimizer_method,
                optimizer_options=optimizer_kwargs,
                loss_method=loss_method,
                loss_options=loss_weights,
                scheduler_method=scheduler_method,
                scheduler_options=scheduler_kwargs,
                enable_earlystop=early_enabled,
                earlystop_patience=early_patience,
                earlystop_delta=early_delta,
                checkpoint_save_policy=checkpoint_save_policy,
                checkpoint_monitor=checkpoint_monitor,
                checkpoint_class_value=checkpoint_class_value,
                use_cache=use_cache,
                cache_dir=cache_dir,
                device=device,
                batch_size=batch_size,
                num_workers=num_workers,
                report_subscribers=subscribers,
                gpu_ids=gpu_ids,
                preprocessing=preprocessing,
            )
            config.meta.input.options.validation_ratio = validation_ratio
            config.meta.input.options.split_seed = split_seed
            config.meta.input.options.oversampling = oversampling
    except FileNotFoundError as exc:
        raise CliError(ExitCode.INPUT, "resume_checkpoint_not_found", f"Resume checkpoint does not exist: {resume_checkpoint}") from exc
    except CliError:
        raise
    except (TypeError, ValueError) as exc:
        raise CliError(ExitCode.COMPATIBILITY if resume_checkpoint else ExitCode.USAGE, "invalid_training_config", str(exc)) from exc

    data_manager = InputDataManager()
    groups = [parse_group(entry.image_path.name, group_pattern) for entry in entries]
    data_manager.add_data(
        [entry.image_path for entry in entries],
        [entry.label_path for entry in entries],
        group_ids=groups if len(set(groups)) >= 2 else None,
    )
    classes = [
        ImageClassificationClass(item.id, item.name, item.value, item.weight, item.ignore, item.color)
        for item in loaded.profile.classes
    ]
    data_manager.add_classes(classes)

    input_options = config.meta.input.options
    try:
        estimate = estimate_training_resources(
            [(entry.image_path, entry.label_path) for entry in entries],
            model_name=config.meta.model.model,
            architecture=config.meta.model.architecture,
            num_classes=sum(not item.ignore for item in classes),
            batch_size=config.meta.input.batch_size,
            optimizer_method=config.meta.parameters.optimizer.method,
            optimizer_options=config.meta.parameters.optimizer.options,
            device=config.meta.device,
            gpu_ids=config.gpu_ids,
            num_workers=input_options.num_loader_workers,
            use_cache=input_options.use_cache,
            checkpoint_source=bool(resume_checkpoint),
        )
    except (OSError, RuntimeError, TypeError, ValueError) as exc:
        raise CliError(ExitCode.EXECUTION, "resource_estimate_failed", str(exc)) from exc
    resource_report = estimate.to_dict()
    events.emit("training_resource_estimate", command="train", **resource_report)
    resource_warnings = () if estimate.status == "available" else (
        f"Training resource status: {estimate.status}. Reduce batch size, image dimensions, or model size; "
        "close other applications or select GPUs with more free memory.",
    )
    if estimate_only:
        return CommandOutcome({"estimate_only": True, "resource_estimate": resource_report}, warnings=resource_warnings)
    if resource_warnings and not parameters.get("allow_resource_risk", False):
        raise CliError(
            ExitCode.EXECUTION, "training_resource_limit",
            resource_warnings[0] + " Inspect --estimate-only; use --allow-resource-risk to proceed explicitly.",
            details={"resource_estimate": resource_report},
        )
    if resume_checkpoint:
        config.checkpoint_admin.load_for_resume(CheckPoint.load_from(Path(resume_checkpoint).resolve(), device="cpu"))
    output_dir.mkdir(parents=True, exist_ok=True)
    if progress_csv.exists() and overwrite:
        progress_csv.unlink()

    events.emit(
        "training_preparing",
        command="train",
        image_count=len(entries),
        epochs=epochs,
        device=device,
        gpu_ids=gpu_ids,
        resume=bool(resume_checkpoint),
    )
    try:
        bundle = create_runner(data_manager, config)
    except (RuntimeError, TypeError, ValueError) as exc:
        code = ExitCode.COMPATIBILITY if resume_checkpoint else ExitCode.EXECUTION
        raise CliError(code, "training_setup_failed", str(exc)) from exc

    structure_files: list[Path] = []
    structure_options = _nullable_object_parameter(parameters, "structure_export")
    if structure_options is not None:
        structure_dir = Path(require(structure_options, "output_dir")).resolve()
        if structure_dir.exists() and any(structure_dir.iterdir()) and not overwrite:
            raise CliError(ExitCode.INPUT, "output_not_empty", f"Model structure output directory is not empty: {structure_dir}")
        input_size = config.meta.input.input_data.size
        sample = torch.zeros((1, config.meta.input.input_data.num_channel, input_size[1], input_size[0]), dtype=torch.float32)
        export_model_structure(
            bundle.runner.trainer.model.module if isinstance(bundle.runner.trainer.model, nn.DataParallel) else bundle.runner.trainer.model,
            sample,
            structure_dir,
            write_onnx=bool(structure_options.get("onnx", False)),
            write_tfevent=bool(structure_options.get("tfevent", False)),
        )
        structure_files = sorted(path for path in structure_dir.rglob("*") if path.is_file())
        events.emit("model_structure_exported", command="train", output_dir=structure_dir, files=structure_files)

    events.emit("training_started", command="train", epochs=epochs)
    try:
        bundle.runner.run_blocking(epochs)
    except Exception as exc:
        raise CliError(ExitCode.EXECUTION, "training_failed", str(exc), details={"type": type(exc).__name__}) from exc
    checkpoints = sorted(output_dir.glob("checkpoint_*.zip"))
    if not checkpoints or config.meta.result is None:
        raise CliError(ExitCode.EXECUTION, "checkpoint_not_created", "Training completed without creating a checkpoint.")
    hooks = getattr(bundle, "hooks", None)
    recommended_checkpoint = getattr(hooks, "recommended_checkpoint", None) or Path(config.meta.result.save_as)
    events.emit(
        "training_completed",
        command="train",
        completed_epochs=len(progress_subscriber.records),
        checkpoint=recommended_checkpoint,
    )
    return CommandOutcome(
        {
            "output_dir": output_dir,
            "progress_csv": progress_csv,
            "requested_epochs": epochs,
            "completed_epochs": len(progress_subscriber.records),
            "resumed": bool(resume_checkpoint),
            "checkpoints": checkpoints,
            "best_checkpoint": recommended_checkpoint,
            "training": config.meta,
            "structure_files": structure_files,
            "resource_estimate": resource_report,
        },
        warnings=resource_warnings,
    )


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


def _object_parameter(parameters: dict[str, Any], name: str) -> dict[str, Any]:
    """Return an optional request object or reject an invalid value."""
    value = parameters.get(name, {})
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise CliError(ExitCode.USAGE, "invalid_parameter", f"{name} must be a JSON object.", details={"parameter": name})
    return dict(value)


def _nullable_object_parameter(parameters: dict[str, Any], name: str) -> dict[str, Any] | None:
    """Return an optional nullable request object."""
    if name not in parameters or parameters[name] is None:
        return None
    return _object_parameter(parameters, name)


def _validate_resume_project(config, loaded: LoadedProject) -> None:
    """Verify that resume checkpoint classes match the selected project."""
    checkpoint_classes = config.meta.input.classes if config.meta.input is not None else None
    if checkpoint_classes is None:
        raise CliError(ExitCode.COMPATIBILITY, "resume_classes_missing", "Resume checkpoint has no class metadata.")
    checkpoint_values = [int(item.value) for item in checkpoint_classes]
    project_values = [int(item.value) for item in loaded.profile.classes if not item.ignore]
    if checkpoint_values != project_values:
        raise CliError(
            ExitCode.COMPATIBILITY,
            "resume_class_mismatch",
            "Resume checkpoint classes do not match the selected project.",
            details={"checkpoint_values": checkpoint_values, "project_values": project_values},
        )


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
