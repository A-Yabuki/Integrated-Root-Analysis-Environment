# IRAE GUI User Manual

[日本語](user-manual.ja.md)

## 1. Introduction

IRAE (Integrated Root Analysis Environment) is a desktop application for creating semantic-segmentation training data, training and evaluating models, running inference, and performing statistical analysis.

It is intended for two main groups:

- Users creating and evaluating general semantic-segmentation datasets
- Researchers measuring fine-root length, projected area, density, and time-series trends in soil-profile images

This manual primarily describes the standalone Windows executable distribution.

## 2. Installation and startup

### 2.1 Requirements

- Windows 10 or 11, 64-bit
- CPU or a CUDA-capable NVIDIA GPU
- Several gigabytes of free disk space

The standalone executable does not require Python or uv. The source distribution additionally requires Python 3.14 and uv.

GPU operation requires an NVIDIA driver compatible with the bundled PyTorch runtime. Training and inference can use the CPU when a GPU is unavailable, but processing will take longer.

### 2.2 Standalone executable distribution

1. Extract `IRAE-<version>-windows-x64.zip`.
2. Confirm that the destination folder is writable.
3. Double-click `IRAE.exe`.

Python and uv do not need to be installed. The first launch can take longer while bundled libraries are extracted to a temporary directory.

If Windows Defender displays a warning, verify the distributor and checksums in `MANIFEST.json`. Development executables are not currently code-signed.

### 2.3 Source distribution

1. Extract the source ZIP.
2. Confirm that the destination folder is writable.
3. Double-click `install.bat`.
4. Close the window after `Installation completed` appears.
5. Double-click `IRAE.bat`.

Run `install.bat` again after overwriting an installation with a newer source distribution because dependencies may have changed.

### 2.4 Startup troubleshooting

- Executable distribution: confirm that the folder containing `IRAE.exe` is writable.
- Source distribution without `.venv`: run `install.bat`.
- `uv was not found`: install Python 3.14, then run `python -m pip install uv`.
- Application closes immediately: inspect `logs/annotator.log` beside `IRAE.exe` or `IRAE.bat`.
- CUDA error: select CPU under **Advanced settings** and retry.

## 3. GUI organization

The top-level tabs follow the normal workflow.

| Tab | Purpose |
| --- | --- |
| Project | Manage images, labels, classes, and analysis settings |
| Model use | Evaluate models, calculate prediction statistics, export predictions, and assist annotation |
| Annotation | Create and edit manual labels |
| Model training | Train models, inspect progress, and view model structure |
| Analysis | Analyze manual labels or model predictions, including fine-root measurements |

The menu bar provides language selection, cropping, image registration, and user-script plugins.

## 4. Projects

### 4.1 Creating a project

1. Open **Project**.
2. Select **New**.
3. Enter a unique project name.
4. Type image and label folder paths or select each folder with its `…` button.
5. Open **Edit classes** and define the segmentation classes.
6. Select an analysis template.
7. Open **Analysis settings** when additional configuration is required.
8. Select **Save**.

The project name identifies entries in the saved project list and must be unique.

### 4.2 Recommended folder structure

```text
study/
├─ images/
│  ├─ plot01_20250101.png
│  └─ plot01_20250201.png
├─ labels/
└─ outputs/
```

IRAE accepts PNG, JPEG, TIFF, and BMP input images. Labels are always stored as PNG files with the same stem as their source image.

### 4.3 Class definitions

Each class has the following properties:

- ID: display-order identifier
- Name: user-facing class name
- Value: value from 0 to 255 stored in class-ID masks
- Weight: class weight used during training
- Ignore: whether the class is excluded from training and evaluation
- Color: label and overlay display color

Using value `0` for the background is recommended. Do not duplicate class values or colors. Changing classes after loading a model unloads the model and clears prediction caches to prevent incorrect class mappings.

### 4.4 Analysis templates

- **Fine-root dynamics**: calculates root length, projected area, root-length density, and trends.
- **General semantic segmentation**: calculates per-class pixels, area ratios, and image counts.

Fine-root settings specify root classes, physical pixel size, minimum connected-component area, timestamp and group extraction rules, and the trend method.

When an image contains DPI metadata, or `XResolution`, `YResolution`, and `ResolutionUnit`, **Calculate pixel size from image metadata** converts those values to mm/pixel. Enter a measured value when metadata is unavailable or unreliable.

The calibration state is saved separately as uncalibrated, metadata-derived, or manual. An uncalibrated project uses px-based probability-refinement radius and area even when an older/default pixel size reads `1.0 mm/pixel`.

### 4.5 Probability-field refinement

Open **Probability-field refinement** on the Project tab to configure each semantic class independently. Background and Ignore classes are protected. A class remains unchanged until **Enable refinement for this class** is selected.

The initial values are strong threshold `0.70`, growth ceiling `0.35`, absolute floor `0.10`, local factor `1.0`, competition tolerance `0.10`, local radius `8 px`, and minimum area `4 px`. Physical radius and area take precedence only when project calibration is verified.

These settings derive a second mask from cached softmax fields; they never replace raw probabilities or raw argmax. See [Probability-field refinement](probability-field-refinement.md) for the equations, parameter effects, failure modes, and references.

### 4.6 Saved projects

- **Open** loads the selected project configuration.
- **Save** creates or updates the project from the current form.
- **Delete** removes an unwanted saved configuration.

Deleting a project configuration does not delete images or labels from disk.

## 5. Annotation

### 5.1 Selecting images

Select an image from the list on the left. Toggle **Show thumbnails** to switch between thumbnail and filename-only views.

### 5.2 Basic operation

1. Select a drawing class.
2. Choose the brush, eraser, or a region tool from the toolbar.
3. Adjust brush radius or color tolerance as needed.
4. Edit the label while using the mask overlay and opacity controls for reference.
5. Select **Save**.

Undo and Redo apply to the current image's edit history. Save before changing images. IRAE asks for confirmation when an image has unsaved changes.

Number keys `1` through `9` select the first nine classes. Toolbar actions also move to the previous or next image and copy the previous image's label.

### 5.3 Model-assisted annotation

For one image, load a model and run inference to place its prediction on the annotation canvas.

For multiple images, open **Model use > Annotation assistance**, choose the processing range, and run a preview. Review the results before selecting **Apply preview to labels**, which writes predictions into the label folder.

For evaluation or analysis, use prediction export instead of the annotation-assistance workflow so predictions remain separate from manual labels.

## 6. Model use

### 6.1 Loading a model

Select a RootStats checkpoint ZIP. The GUI displays:

- Model name
- Input dimensions
- Inference preprocessing pipeline

IRAE reconstructs DeepLabV3+, U-Net, or ViT from checkpoint metadata. A checkpoint whose output class values do not match the active project cannot be used.

When preprocessing metadata is absent, IRAE does not guess training settings. It runs without deterministic preprocessing and displays a warning in the GUI and log.

### 6.2 Recommended workflow

1. Prepare manual reference labels.
2. Run **Model evaluation**.
3. Inspect raw and refined summaries, per-class metrics, and both confusion matrices.
4. Save the evaluation CSV if required.
5. Open **Class probability** to inspect per-class probability maps without repeating inference.
6. Open prediction export and save the predictions already calculated during evaluation.
7. Continue to statistical analysis or annotation assistance only after verifying that accuracy is suitable for the intended use.

### 6.3 Model evaluation

Evaluation compares model predictions with every image that has a manual label.

Use **Suggest refinement from tuning images** only when you can reserve separate labeled images. Selected tuning images are stored in the project and excluded from final evaluation. IRAE ranks deterministic candidates by class IoU, Precision, and false-positive component count, and applies nothing until you approve the proposal. Raw and refined results remain separate because refinement is project-specific post-processing rather than model output.

Main metrics:

- Accuracy: proportion of all evaluated pixels classified correctly
- Precision: reliability of pixels predicted as a class
- Recall: proportion of the true class detected
- F1: harmonic mean of Precision and Recall
- IoU: overlap between predicted and reference regions

For imbalanced classes, inspect per-class IoU, Recall, and the confusion matrix rather than relying on Accuracy alone.

### 6.4 Prediction statistics

For the current image or all images, IRAE calculates predicted pixels, area ratio, and the number of images containing each class. Results can be exported as CSV. When one or more classes enable probability-field refinement, statistics use the refined mask by default.

### 6.5 Class probability

Select an image and output class, then choose **Show class probability**. IRAE displays a Viridis heatmap on a fixed 0–100% scale. You can overlay it on the source image, adjust heatmap opacity, zoom, and inspect the probability and predicted class at the pointer position.

The **Display** selector switches among the softmax heatmap, selected-class raw mask, refined mask, regions added by refinement, regions removed by refinement, and strong seeds. Class changes and display changes use cached probabilities and derived results without another model forward pass. The summary reports seed, grown, added, removed, and removed-component counts with the algorithm version.

Buttons on Model evaluation, Prediction statistics, and Annotation assistance open this page using the already cached model result. Changing classes also reuses the cached probabilities and does not run inference again.

Displayed values are uncalibrated softmax probabilities. They are useful for comparing model responses and inspecting boundaries, but they do not guarantee the actual probability that a pixel is correct.

Probability export supports the current image, the most recent result scope, or all images. Export either the displayed class or every class as:

- Compressed NPZ containing source-aligned float32 probabilities and class values
- 16-bit grayscale PNG scaled as `round(probability × 65535)`
- Both formats

The output manifest records the model, class mapping, source dimensions, PNG scale, and generated files. Exporting all images and classes at source resolution can require substantial disk space.

### 6.6 Prediction image export

Predictions can be saved in a directory separate from the manual label folder.

Processing ranges:

- Predictions from the most recent evaluation, statistics, or analysis run
- All images
- Current image

Output formats:

- Color image
- Class-ID image
- Both

When an image was already inferred during evaluation or analysis, IRAE reuses the prediction cache instead of running the model again.

Choose **Probability-field refinement** or **Raw argmax** as the exported mask. Refinement is the default when enabled. Probability exports always contain the unchanged softmax fields.

### 6.7 Annotation assistance

Choose **Raw argmax** or **Probability-field refinement** before generating previews. Previewing either result reuses the same cached model output. Applying a preview writes it to the label folder only after confirmation; use Prediction image export when the result must remain separate from manual labels.

## 7. Model training

### 7.1 Preparation

- At least two labeled images are required.
- Verify class values and label colors before training.
- For time-series data or repeated observations of one subject, configure the analysis group rule so related images are not split between training and validation.

### 7.2 Basic settings

First choose one training route at the top of the page:

- **New training** trains a new model from the active project and current settings.
- **Resume training exactly** restores the model, optimizer, scheduler, AMP scaler, early-stopping state, and random generators. Select `resume_latest.zip`. Model structure, preprocessing, split, optimizer, loss, early stopping, and checkpoint monitor remain locked. Only additional epochs, CPU/GPU, selected GPUs, batch size, and output directory can change.
- **Additional training from a model** uses model weights as initialization but resets the epoch, optimizer, scheduler, early-stopping, and best-score state. Use this route after adding images, changing labels, or changing training conditions.

For new training, select DeepLabV3+, U-Net, or ViT, set the epoch count, review preprocessing, and open **Advanced settings** when necessary. For continuation routes, select a source checkpoint and review the displayed model, completed epoch, monitor, optimizer, scheduler, preprocessing, classes, and compatibility result. The start-button text and epoch summary change to reflect the selected route.

Exact continuation requires identical decoded images, labels, class definitions, preprocessing, split groups, validation ratio, and split seed. If any fixed input differs, IRAE blocks exact continuation and directs the user to additional training. A model checkpoint without runtime state is also accepted only by the additional-training route.

Deterministic preprocessing is applied in the same order during validation and inference and is stored in the checkpoint. Random data augmentation is separate and applies only to training data.

### 7.3 Preprocessing

Available operations include:

- CLAHE on the Lab L channel
- Gamma correction
- Brightness and contrast adjustment
- Gaussian and median blur
- Unsharp masking
- Uneven-illumination correction
- Gray-World white balance

Operations run from top to bottom. CLAHE is the recommended initial operation for fine-root images. Compare previews and evaluation results because excessive preprocessing can remove useful information.

### 7.4 Model architectures

- **DeepLabV3+**: multi-scale context architecture. Advanced settings include the Xception or ResNet backbone, ASPP or KSASPP, normalization, activation, and output stride.
- **U-Net**: standard encoder-decoder with two 3x3 convolutions per level, MaxPool downsampling, transposed-convolution upsampling, skip concatenation, and a 1x1 output layer. Defaults are 64 base channels, four encoder/decoder levels, no normalization, and ReLU. Advanced settings can change base channels, depth, normalization, and activation.
- **ViT**: transformer-based segmentation model using a configurable square input size.

U-Net and DeepLabV3+ accept non-square images. The U-Net implementation also restores logits to the exact input size when dimensions are not divisible by its downsampling factor.

### 7.5 Advanced settings

Common settings include batch size, CPU or GPU, multiple GPU selection, optimizer, learning rate, weight decay, scheduler, and early stopping. Checkpoint settings select either **Save every epoch** or **Save only when the monitor improves**. The monitor can be Mean IoU, Macro F1, Pixel Accuracy, Validation Loss, or the IoU/F1 of one class. Mean IoU is the recommended default, and early stopping follows the same monitor.

Enable **Target-object oversampling** to draw training images containing selected classes more often. The recommended **Class-balanced mixture** keeps 50% of draws uniform by default and distributes the remainder equally among target classes. After choosing a class, it uniformly selects an image containing at least the configured number of pixels, preserving opportunities for extremely rare classes. **Object ratio** retains the earlier behavior: the combined selected-class ratio reaches its 3x cap at 5%. Both strategies keep the epoch length equal to the training image count and leave validation unchanged. Combining this option with class loss weights can emphasize the same class twice. Exact continuation locks these settings; use warm-start training to change them.

New users should retain recommended defaults and initially change only batch size and compute device. Reduce batch size when GPU memory is insufficient. The original-style U-Net default uses no normalization; group normalization is generally more stable than batch normalization when using very small batches.

#### Estimate resources before training

Click **Estimate compute resources** to compare estimated additional RAM and GPU memory with current free and total capacity. The estimate reflects image count and dimensions, batch size, model architecture, active class count, and optimizer. Multiple GPUs are checked individually. Estimation reads image headers and checkpoint metadata without loading pixels or weights, and creates no training output.

The dedicated dialog shows an overall status followed by separate RAM and GPU cards with demand, available capacity, and remaining capacity or shortfall. Bars compare demand against currently available capacity. Percentages above 100% and shortfalls remain explicit; unknown or zero capacity has no percentage. Expand **Details and assumptions** for components, total capacity, and calculation assumptions. Content scrolls while action buttons remain at the bottom.

Starting training repeats the estimate using the latest settings and available memory. A confirmation appears when demand exceeds available capacity, exceeds 80% of available capacity, or a capacity reading is unavailable. **Back to settings** is selected by default. Closing the dialog or pressing Esc also cancels; only **Start with these settings** continues. Reduce batch size, crop to smaller images, or reduce model channels/depth, then estimate again.

Demand includes weights, gradients, optimizer state, backward intermediates, data loading, checkpoint staging, a 25% margin, and fixed runtime overhead. This conservative FP32 estimate does not assume CUDA mixed-precision savings. Disk caching still requires RAM during initial loading. Estimates do not guarantee actual peak usage or successful training; duration and disk space are outside their scope.

### 7.6 Training outputs

The **Loss** graph shows training and validation loss. **Validation metrics** shows Pixel Accuracy, Mean IoU, and Macro F1, or Precision, Recall, F1, and IoU for a selected class. Metric graphs use percent values; `training_progress.csv` and checkpoint metadata retain ratios in the range 0–1.

The recommended checkpoint, epoch, monitor, and score are shown above the graphs. When every epoch is saved, this recommendation identifies the best checkpoint among them. The run folder contains checkpoints and `training_progress.csv`, including aggregate metrics, per-class metrics, selection scores, and checkpoint paths.

The recommended model checkpoint and latest continuation state are displayed separately. Ordinary `checkpoint_<epoch>.zip` files remain compact files for inference, evaluation, and weights-only additional training. `resume_latest.zip` additionally contains optimizer, scheduler, AMP, early-stopping, and random-generator state and is atomically replaced after every completed epoch. If a run terminates unexpectedly, exact continuation returns to the preceding completed epoch.

When exact continuation starts, the source checkpoint's final loss and metrics appear as `RunEpoch=0`, followed by new absolute epoch numbers. `training_progress.csv` records the start mode, parent checkpoint, resume anchor, and latest continuation path. The GUI does not merge the previous run's complete CSV history.

**View model structure** displays an approachable hierarchy and parameter counts. Export ONNX or TensorBoard event files only when an external advanced representation is required.

## 8. Analysis

### 8.1 Analysis source

- Manual labels
- Model predictions

Load a checkpoint in **Model use** before selecting model predictions. Moving from analysis to prediction export reuses predictions calculated during analysis.

### 8.2 Fine-root analysis

Fine-root analysis calculates root length, projected area, area ratio, root-length density, and time-series trends according to project settings.

Physical measurements depend directly on pixel size. Verify image metadata or measured calibration. The minimum connected-component area removes small false-positive regions.

### 8.3 General analysis

General analysis calculates per-class label pixels, area ratios, and image counts without using fine-root-specific settings.

### 8.4 Time-series registration

Enable image registration to compensate for image displacement.

- **Sequential**: aligns each image with the previous accepted image and composes transformations. This is suitable when appearance changes over a long period.
- **Fixed reference**: aligns every image directly with one reference image. Use it when appearance remains similar across the complete series.

Sequential registration is usually recommended for fine-root time series because later images can become dissimilar to the initial image. It prioritizes adjacent-image similarity over avoiding cumulative error. Inspect previews, ECC score, translation, and round-trip error.

Enable **Use the common valid region across all images** to analyze only pixels backed by real image data at every retained time point. This should normally remain enabled for time-series comparisons.

Frames failing quality thresholds can be excluded or can stop processing, depending on project settings.

### 8.5 Standalone registration tool

Open **Tools > Image registration** to create and export registered images independently of the Analysis tab. Use it to review registration quality before analysis or to produce aligned images for another workflow.

## 9. Other tools

### 9.1 Crop

Open **Tools > Crop** to crop images. Preserve source images and write cropped results into a separate folder. Enable **Pad image edges** to add reflection padding at incomplete edges. Disable it to keep every output at the requested size by overlapping the final crop on each axis with the preceding crop. Without padding, the source image must be at least as large as the crop size.

### 9.2 Script plugins

Use **Scripts > Register Python script** to add a user script. Scripts execute with the current user's permissions and can perform arbitrary operations. Register and run only scripts whose author and contents you trust.

See [Annotation Script Plugins](annotation-script-plugins.md) for the input and output interface.

## 10. Logs, backups, and reproducibility

### 10.1 Logs

Application logs are written to `logs/annotator.log` and rotated after reaching the configured size. For a problem report, preserve the operation sequence, source image, checkpoint, and log.

### 10.2 Backups

Back up at least:

- Source images
- Label folder
- Project settings under `config/`
- Checkpoints used for inference or continued training
- Analysis CSV files
- Training settings and progress CSV files

### 10.3 Research records

For reproducibility, record the IRAE version, checkpoint, class definitions, preprocessing, pixel dimensions, registration settings, and analysis template. `BUILD_INFO.json` in a distribution records the application version, Git revision, and whether the build used a modified worktree.

## 11. Troubleshooting

### A checkpoint cannot be loaded

- Confirm that it is a RootStats checkpoint ZIP.
- Compare project class values with checkpoint output classes.
- Inspect the log for architecture or parameter mismatches.

### Inference differs from training validation

- Check the displayed input dimensions and preprocessing pipeline.
- Check for a warning about missing preprocessing metadata.
- Confirm that the same checkpoint and unmodified source image are being used.

### Another class appears at label boundaries

- IRAE uses nearest-neighbor interpolation when resizing masks.
- Use nearest-neighbor interpolation in external tools as well.
- Never store segmentation labels as JPEG.

### Registered images are excluded

- Inspect image overlap in the preview.
- Review the minimum ECC score, maximum translation, and round-trip error.
- Use sequential registration when intervals between images are long.
- Remove images with substantially different fields of view from the series.

### GPU memory is insufficient

- Reduce batch size.
- Reduce input image dimensions.
- Select a single GPU.
- Switch to CPU to verify operation.
- For U-Net, reduce base channels or depth.
