# IRAE CLI User Manual

## 1. Overview

IRAE CLI is a non-interactive interface for invoking IRAE model training, inference, model evaluation, statistical analysis, and image registration from other systems. It never asks for input or opens confirmation dialogs. Every required value must be supplied through command-line arguments or a JSON request.

For operational commands, stdout contains exactly one final JSON object. Progress is written to stderr as JSON Lines, allowing callers to capture results and events independently.

## 2. Starting the CLI

The standalone Windows distribution contains `irae-cli.exe` next to the GUI executable.

```powershell
.\irae-cli.exe infer --request infer.json > result.json 2> events.jsonl
```

The source distribution provides `IRAE-CLI.bat`.

```powershell
.\IRAE-CLI.bat infer --request infer.json
```

In a development checkout, it can also be started as a Python module.

```powershell
$env:PYTHONPATH = "src"
uv run python -m irae_cli infer --request infer.json
```

## 3. Common I/O Contract

### 3.1 JSON requests

Every command accepts `--request <file>`. Use `--request -` to read UTF-8 JSON from stdin. The recommended envelope is:

```json
{
  "schema_version": "1.0",
  "command": "infer",
  "parameters": {
    "project": "C:/work/config/projects.json",
    "project_name": "root-series-A",
    "checkpoint": "C:/work/models/best.zip",
    "output_dir": "C:/work/predictions",
    "image_format": "both",
    "device": "auto",
    "overwrite": false
  }
}
```

The parameter fields may also be placed directly at the JSON root. When a value is present both in JSON and on the command line, the command-line value wins. Absolute paths are recommended.

### 3.2 Result JSON

A successful stdout response has this form:

```json
{
  "schema_version": "1.0",
  "command": "infer",
  "status": "ok",
  "warnings": [],
  "result": {}
}
```

With `--continue-on-error`, a run in which only some images or groups fail returns `status: "partial"` and exit code 6. A failed run returns `status: "error"`; use `error.code` for programmatic decisions.

### 3.3 Progress JSONL

stderr receives events such as `command_started`, `model_loaded`, `progress`, `image_failed`, and `command_completed`. Each line is an independent JSON object. Use `--no-events` to suppress progress events.

### 3.4 Exit codes

| Code | Meaning |
|---:|---|
| 0 | Success |
| 2 | Invalid arguments or request schema |
| 3 | Invalid or missing input, or an unsafe output condition |
| 4 | Checkpoint, task, or class-definition incompatibility |
| 5 | Inference, analysis, or registration execution failure |
| 6 | Partial success with `--continue-on-error` |
| 10 | Unexpected internal error |
| 130 | Interrupted by the user or parent process |

## 4. Project Selection

The `infer`, `evaluate`, and `analyze` commands require `project`. It may point to either:

- `config/projects.json` saved by the GUI. Supply `project_name` when it contains multiple projects.
- A standalone JSON object containing one `ProjectProfile`.

Relative image and label directories are resolved against the project JSON location. Class values, colors, ignored classes, and analysis defaults come from the selected project.

## 5. Model Training: `train`

`train` starts a new semantic-segmentation training run or resumes one from a checkpoint using labeled project images. Metrics are emitted both as JSONL events and CSV records.

### 5.1 New training run

```json
{
  "command": "train",
  "parameters": {
    "project": "C:/work/config/projects.json",
    "project_name": "root-series-A",
    "output_dir": "C:/work/models/run-001",
    "epochs": 50,
    "model": {
      "name": "deeplabv3+",
      "architecture": {
        "backbone_type": "xception",
        "mid_layer_num": 16,
        "mid_layer_scale": 16,
        "normalization": "group",
        "activation": "relu",
        "context_module": "aspp"
      }
    },
    "preprocessing": [
      {
        "name": "clahe",
        "enabled": true,
        "options": {"clip_limit": 2.0, "tile_grid_size": 8}
      }
    ],
    "data": {
      "batch_size": 4,
      "num_workers": 0,
      "validation_ratio": 0.2,
      "split_seed": 42,
      "oversampling": {
        "enabled": true,
        "strategy": "class_balanced_mixture",
        "target_class_values": [1, 4],
        "saturation_ratio": 0.05,
        "maximum_multiplier": 3.0,
        "baseline_share": 0.5,
        "minimum_target_pixels": 1
      },
      "group_pattern": "^(tube_[0-9]+)",
      "use_cache": false
    },
    "runtime": {
      "device": "auto",
      "gpu_ids": [0]
    },
    "optimizer": {
      "method": "AdamW",
      "options": {"lr": 0.0003, "weight_decay": 0.0001}
    },
    "scheduler": {
      "method": "CosineAnnealingLR",
      "options": {"T_max": 50}
    },
    "loss": {
      "method": "CrossEntropy"
    },
    "early_stopping": {
      "enabled": true,
      "patience": 10,
      "delta": 0.0
    },
    "checkpoint": {
      "save_policy": "best",
      "monitor": "mean_iou",
      "class_value": null
    }
  }
}
```

Omitted fields use the same recommended defaults as the GUI. The defaults are DeepLabV3+, CLAHE on the Lab luminance channel, AdamW, and CosineAnnealingLR. Set `scheduler` to `null` to disable scheduling.

`model.name` accepts `deeplabv3+`, `unet`, or `vit`. Standard U-Net architecture options are `base_channels` (default `64`), `depth` (default `4`), `normalization` (default `none`), and `activation` (default `relu`).

`runtime.device` accepts `auto`, `cpu`, `cuda`, or `cuda:<ID>`. Multiple values in `gpu_ids` enable DataParallel multi-GPU training. GPU IDs are ignored in CPU mode.

`data.group_pattern` prevents images from the same group from being divided between training and validation. If fewer than two independent groups are found, IRAE uses a deterministic image-level split.

`checkpoint.save_policy` accepts `best` or `every_epoch`. `checkpoint.monitor` accepts `mean_iou`, `macro_f1`, `pixel_accuracy`, `validation_loss`, `class_iou`, or `class_f1`; class monitors also require the project `class_value`. Early stopping follows this monitor. The output directory receives the selected `checkpoint_<epoch>.zip` files and `training_progress.csv`, including aggregate and per-class validation metrics. A non-empty output directory is rejected by default.

### 5.2 Resuming training

```json
{
  "command": "train",
  "parameters": {
    "project": "C:/work/config/projects.json",
    "project_name": "root-series-A",
    "output_dir": "C:/work/models/resumed-001",
    "epochs": 20,
    "resume_checkpoint": "C:/work/models/run-001/checkpoint_35.zip",
    "runtime": {"device": "cuda", "gpu_ids": [0, 1]}
  }
}
```

Resume mode restores the model architecture, classes, input conditions, preprocessing, optimizer, and other metadata. Only runtime, data-loader, preprocessing, optimizer/scheduler, loss, early-stopping, and checkpoint-selection fields explicitly supplied in the new request are overridden. A model architecture or class-value mismatch is rejected with exit code 4.

### 5.3 Optional model-structure export

Add the following object to export the model structure before training starts:

```json
"structure_export": {
  "output_dir": "C:/work/models/run-001/structure",
  "onnx": true,
  "tfevent": true
}
```

Either or both ONNX and TensorBoard event output may be selected. Structure export is optional and not required for normal training.

The principal command-line flags are `--project`, `--project-name`, `--output-dir`, `--epochs`, `--resume-checkpoint`, `--model-name`, `--device`, `--gpu-ids`, `--batch-size`, `--num-workers`, `--optimizer-method`, `--scheduler-method`, and `--progress-csv`. Use a JSON request for advanced settings.

### 5.4 Resource estimation before training

```bat
IRAE-CLI.bat train --project C:/work/project.json --model-name unet --batch-size 4 --device cpu --estimate-only
```

`--estimate-only` (`"estimate_only": true` in JSON) returns additional RAM/VRAM demand and current free capacity in `result.resource_estimate` without starting training. `--epochs` and `--output-dir` are optional in this mode. Output folders and progress CSV files are not created or modified. Resumed runs read only checkpoint metadata during estimation.

Normal `train` also estimates before loading data, model tensors, or source checkpoint weights, and emits a `training_resource_estimate` event. Status is `available` (within estimated capacity), `tight` (over 80% of free capacity), `insufficient` (exceeds free capacity), or `unknown` (a capacity reading is unavailable). Any status other than `available` stops with `training_resource_limit` (exit code 5). After reviewing the report, explicitly proceed with `--allow-resource-risk` (`"allow_resource_risk": true` in JSON). Estimation failures use `resource_estimate_failed` and cannot be bypassed with that flag.

All sizes are bytes. Demand includes weights, gradients, optimizer state, intermediates, data loading and checkpoint staging, plus a 25% margin and fixed runtime overhead. GPUs are checked individually, including optimizer and gathered-output memory on the primary GPU. Estimates use FP32 without assuming mixed-precision savings. Caching still requires RAM during initial loading. These are estimates, not guarantees; duration and disk space are excluded. Reducing epochs does not reduce per-batch memory demand.

## 6. Inference: `infer`

This command loads a checkpoint once, predicts the selected images, and writes PNG files to a directory independent of the annotation label directory.

```powershell
.\irae-cli.exe infer `
  --project C:\work\config\projects.json `
  --project-name root-series-A `
  --checkpoint C:\work\models\best.zip `
  --output-dir C:\work\predictions `
  --image-format both
```

Main parameters:

- `project`, `project_name`: project selection
- `checkpoint`: RootStats ZIP checkpoint
- `output_dir`: prediction output root
- `image_format`: `color`, `class_id`, or `both`
- `device`: `auto`, `cpu`, `cuda`, `cuda:0`, and similar Torch devices
- `images`: optional array of filenames or stems
- `overwrite`: allow replacing existing outputs
- `continue_on_error`: continue after an image-level failure

Images are written below `output_dir/color` and `output_dir/class_id`. Preprocessing, input size, and class values are restored from checkpoint metadata. If preprocessing metadata is absent, IRAE does not guess it; inference runs without deterministic preprocessing and reports a warning in both the result and event stream.

## 7. Model Evaluation: `evaluate`

Evaluation uses only selected images with manual labels. It calculates accuracy, mean IoU, mean F1, per-class precision/recall/F1/IoU, and a confusion matrix.

```json
{
  "command": "evaluate",
  "parameters": {
    "project": "C:/work/config/projects.json",
    "project_name": "root-series-A",
    "checkpoint": "C:/work/models/best.zip",
    "csv": "C:/work/evaluation/metrics.csv",
    "prediction_output_dir": "C:/work/evaluation/predictions",
    "prediction_format": "both"
  }
}
```

When `prediction_output_dir` is supplied, the predictions used for metrics are exported directly. The model is not run a second time. `csv` optionally writes the per-class metrics.

## 8. Statistical and Domain Analysis: `analyze`

Analysis can either run a checkpoint or consume existing class-ID masks. Specify exactly one of `checkpoint` and `mask_dir`.

Generic area analysis:

```json
{
  "command": "analyze",
  "parameters": {
    "project": "C:/work/project.json",
    "checkpoint": "C:/work/models/best.zip",
    "profile": "generic",
    "csv": "C:/work/analysis/areas.csv",
    "prediction_output_dir": "C:/work/analysis/predictions"
  }
}
```

Fine-root analysis:

```json
{
  "command": "analyze",
  "parameters": {
    "project": "C:/work/project.json",
    "mask_dir": "C:/work/predictions/class_id",
    "profile": "fine_root",
    "root_class_values": [1, 2],
    "pixel_size_x_mm": 0.05,
    "pixel_size_y_mm": 0.05,
    "minimum_component_area_mm2": 0.1,
    "timestamp_pattern": "(\\d{8})",
    "timestamp_format": "%Y%m%d",
    "group_pattern": "^(tube_[0-9]+)",
    "trend_method": "moving_average",
    "trend_window": 3,
    "csv": "C:/work/analysis/fine-root.csv"
  }
}
```

The `generic` profile returns per-image/per-class pixel counts and area ratios. `fine_root` returns root length, projected area, area ratio, root length density, connected-component count, and moving-average trends. `valid_mask` may point to the common valid-region PNG produced by registration.

## 9. Image Registration: `register`

This command groups and chronologically orders time-series images, then registers every group. The default `sequential` strategy prioritizes similarity by matching each frame to the last accepted frame while composing transforms into the first-frame coordinate system.

```json
{
  "command": "register",
  "parameters": {
    "input_dir": "C:/work/timeseries",
    "output_dir": "C:/work/registered",
    "group_pattern": "^(tube_[0-9]+)",
    "timestamp_pattern": "(\\d{8})",
    "timestamp_format": "%Y%m%d",
    "settings": {
      "strategy": "sequential",
      "failure_policy": "exclude",
      "bidirectional_check": true,
      "max_level": 4,
      "gamma": 2.2,
      "min_ecc_score": 0.8,
      "max_translation_px": 50.0,
      "max_bidirectional_error_px": 3.0
    }
  }
}
```

Each group output contains aligned images, per-frame valid masks, the common valid-region mask, `quality.csv`, and `registration.json`. Frames below quality thresholds are omitted with `failure_policy: "exclude"`; `"stop"` fails that group immediately.

## 10. Calling from a Parent System

PowerShell example:

```powershell
$process = Start-Process -FilePath .\irae-cli.exe `
  -ArgumentList @("evaluate", "--request", "evaluate.json") `
  -RedirectStandardOutput result.json `
  -RedirectStandardError events.jsonl `
  -Wait -PassThru
if ($process.ExitCode -notin @(0, 6)) {
  throw "IRAE CLI failed: $($process.ExitCode)"
}
```

Branch on the exit code, `status`, and `error.code`, not on display text. Existing outputs are protected by default. Set `overwrite: true` only when the parent system intentionally replaces files during a retry.

## 11. Protocol Compatibility

The current protocol is `schema_version: "1.0"`. Clients should ignore unknown JSON fields and validate only the fields they require. A breaking contract change will increment the protocol major version.
