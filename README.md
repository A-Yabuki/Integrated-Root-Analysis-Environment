# IRAE — Integrated Root Analysis Environment

[日本語](README.ja.md)

IRAE is a desktop application for semantic-segmentation annotation, model training, inference and evaluation, and statistical analysis. It remains suitable for general segmentation projects while providing measurements and time-series workflows for fine-root dynamics research using soil-profile images.

> IRAE is currently under development. Validate processing settings and results against known data before using outputs in research.

## Features

- Create, save, switch, and delete multiple projects
- Edit class definitions and store segmentation labels as PNG images
- Brush, eraser, region selection, Undo/Redo, and previous-frame mask copying
- Switch the image list between thumbnails and filenames
- Reconstruct models and inference preprocessing from checkpoint metadata
- Evaluate models with confusion matrices and per-class Precision, Recall, F1, and IoU
- Inspect per-class softmax probability heatmaps and export aligned float32 NPZ or 16-bit PNG data
- Derive optional class-specific masks by seeded, locally adaptive probability-field refinement while retaining raw results
- Calculate prediction statistics and export prediction images independently of labels
- Train DeepLabV3+, standard U-Net, and ViT models with advanced hyperparameter settings
- Apply deterministic preprocessing, including CLAHE, and choose CPU or multiple GPUs
- Compare loss and validation-metric trends, choose a checkpoint monitor, and export all progress to CSV
- Choose an explicit new-training, exact-resume, or weights-only additional-training route
- View model structure and optionally export ONNX and TensorBoard representations
- Calculate general area statistics and fine-root length, projected area, density, and trends
- Register time-series images against adjacent or fixed references and analyze the common valid region
- Crop images, run standalone image registration, and register user-script plugins
- Use the GUI in English or Japanese with RootStats application logging
- Automate training, inference, evaluation, analysis, and registration through a non-interactive CLI with JSON results, JSONL progress events, and stable exit codes

## Requirements

- Windows 10 or 11, 64-bit
- Python 3.14 for source distributions
- [uv](https://docs.astral.sh/uv/) 0.11 or later for source distributions
- CPU or a CUDA-capable NVIDIA GPU
- Several gigabytes of free disk space for PyTorch, the CUDA runtime, and trained models

## Quick start

### Standalone executable ZIP (recommended)

1. Extract the ZIP into a writable folder.
2. Run `IRAE.exe`.

Python, uv, and PyTorch do not need to be installed separately. The first launch may take longer because PyInstaller extracts the bundled runtime to a temporary directory.
An animated splash remains responsive while the GUI modules load in a startup worker. The main window is shown only after all tabs are initialized, so opening a tab does not defer startup work. The source image is center-cropped from `resources/kidney-bean-plant-timelapse.gif`, so it can be replaced without changing the startup code.

### Source distribution ZIP

1. Extract the ZIP into a writable folder.
2. Install Python 3.14 and uv.
3. Run `install.bat`.
4. Run `IRAE.bat` after setup completes.

### Development repository

```powershell
uv sync
.\run.bat
```

To launch directly from Python:

```powershell
$env:PYTHONPATH = "src"
uv run python -m annotator
```

## Typical GUI workflow

1. In **Project**, register the project name, image and label folders, classes, and analysis settings.
2. Create manual training labels in **Annotation**.
3. In **Model training**, choose DeepLabV3+, U-Net, or ViT, configure preprocessing and runtime settings, and train the model.
4. Load a checkpoint in **Model use** and evaluate it against manual labels first.
5. After confirming accuracy, export predictions, calculate prediction statistics, or perform research analysis in **Analysis**.

See the [English GUI User Manual](docs/user-manual.md) or [Japanese GUI User Manual](docs/user-manual.ja.md) for detailed operation. The algorithm and its limitations are documented in [Probability-field refinement](docs/probability-field-refinement.md), with a complete [Japanese version](docs/probability-field-refinement.ja.md). For automation, see the [English CLI Manual](docs/cli-manual.en.md) or [Japanese CLI Manual](docs/cli-manual.ja.md). The user-script interface is documented in [Annotation Script Plugins](docs/annotation-script-plugins.md).

## Data and outputs

- Input images: PNG, JPEG, TIFF, and BMP
- Labels: PNG files sharing the input image stem and using configured class colors
- Model checkpoints: ZIP archives containing RootStats metadata and model parameters
- Exact continuation state: `resume_latest.zip`, atomically replaced after every completed epoch
- Application log: `logs/annotator.log`
- Project registry: `config/projects.json`
- Training outputs: `models/<run-date-time>/`
- Default prediction output: `predictions/`
- Default class-probability output: `probabilities/`

Choose folders that the application can write to. Keeping source images and labels in separate directories is recommended.

## Reproducible inference inputs

Checkpoints record the model architecture, classes, input dimensions, deterministic preprocessing, and channel mean and standard deviation used for training. Model evaluation, annotation assistance, prediction statistics, and specialized analysis use the same input pipeline.

When a checkpoint has no preprocessing metadata, IRAE does not guess a configuration. It runs inference without deterministic preprocessing and displays a warning in the GUI and application log.

## Tests

```powershell
uv run pytest -q
uv run ruff check src tests tools
```

Registration quality can vary with image content and OpenCV versions. Before distribution or research use, inspect previews and quality metrics with images representative of the target dataset.

## Building distributions

After updating code or documentation, run:

```powershell
uv sync
uv pip install --python .venv\Scripts\python.exe -r packaging\requirements-build.txt
uv run python tools/build_distribution.py --mode all
```

The builder writes four outputs under `dist/`:

- `IRAE-<version>-windows-x64/`: unpacked standalone executable distribution
- `IRAE-<version>-windows-x64.zip`: standalone executable ZIP for end users
- `IRAE-<version>-windows-source/`: unpacked source distribution
- `IRAE-<version>-windows-source.zip`: source distribution ZIP

Use `--mode executable` or `--mode source` to build only one variant. The executable distribution contains `IRAE.exe` for the GUI and `irae-cli.exe` for automation, with Python and runtime dependencies bundled. The source distribution includes setup and launcher scripts, including `IRAE-CLI.bat`, fixed dependencies, and configuration examples. Both variants contain English and Japanese README files, GUI manuals, CLI manuals, and checksum manifests. The version is read from `project.version` in `pyproject.toml`.

After building the executables, the builder runs the GUI executable in self-check mode without opening the GUI and verifies that PySide6, PyTorch, OpenCV, model modules, and analysis modules can be imported. Results are included as `RUNTIME_CHECK.json`.

The standalone executables are not code-signed. Windows Defender or organization security policies may display a warning. A code-signing certificate is recommended for formal distribution.

## License

See [LICENSE](LICENSE).
