"""Dialogs for model-training options and optional structure export."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QListWidget,
    QListWidgetItem,
    QMessageBox,
    QPushButton,
    QScrollArea,
    QSpinBox,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from annotator.i18n import tr
from annotator.ui.screen_geometry import fit_window_to_available_screen


class ModelSettingsDialog(QDialog):
    """Edit settings for one model-training run.

    Parameters
    ----------
    model_name:
        Architecture identifier controlling visible fields.
    settings:
        Current architecture, runtime, and optimization values.
    parent:
        Optional owning Qt widget.
    classes:
        Active ``(class_value, class_name)`` pairs available to class-specific
        checkpoint monitors.
    edit_policy:
        ``"all"`` for new training, ``"runtime"`` for exact continuation, or
        ``"warm_start"`` to lock only model architecture.
    """

    def __init__(
        self,
        model_name: str,
        settings: dict[str, Any],
        parent=None,
        *,
        classes: Sequence[tuple[int, str]] = (),
        edit_policy: str = "all",
    ) -> None:
        super().__init__(parent)
        self._model_name = model_name
        if edit_policy not in {"all", "runtime", "warm_start"}:
            raise ValueError(f"Unsupported training settings edit policy: {edit_policy}")
        self._edit_policy = edit_policy
        self.setModal(True)
        self.setWindowTitle(tr("training_details"))
        fit_window_to_available_screen(self, 760, 820, minimum_width=560, minimum_height=400)
        outer_layout = QVBoxLayout(self)
        scroll_area = QScrollArea(self)
        scroll_area.setWidgetResizable(True)
        scroll_area.setFrameShape(QScrollArea.Shape.NoFrame)
        scroll_content = QWidget(scroll_area)
        layout = QVBoxLayout(scroll_content)
        scroll_area.setWidget(scroll_content)
        outer_layout.addWidget(scroll_area, stretch=1)

        architecture_box = QGroupBox(tr("model_details"))
        architecture_form = QFormLayout(architecture_box)
        architecture = settings.get("architecture", {})
        self._backbone = QComboBox()
        self._backbone.addItem("Xception", "xception")
        self._backbone.addItem("ResNet-50", "resnet50")
        self._backbone.addItem("ResNet-101", "resnet101")
        self._backbone.setCurrentIndex(max(0, self._backbone.findData(architecture.get("backbone_type", "xception"))))
        self._pretrained_backbone = QCheckBox()
        self._pretrained_backbone.setChecked(bool(architecture.get("pretrained_backbone", False)))
        self._context_module = QComboBox()
        self._context_module.addItem("ASPP", "aspp")
        self._context_module.addItem("KSASPP", "ksaspp")
        self._context_module.setCurrentIndex(
            max(0, self._context_module.findData(architecture.get("context_module", "aspp")))
        )
        self._mid_layers = QSpinBox()
        self._mid_layers.setRange(1, 32)
        self._mid_layers.setValue(int(architecture.get("mid_layer_num", 16)))
        self._mid_stride = QComboBox()
        for value in (8, 16, 32):
            self._mid_stride.addItem(str(value), value)
        self._mid_stride.setCurrentIndex(max(0, self._mid_stride.findData(int(architecture.get("mid_layer_scale", 16)))))
        self._image_size = QSpinBox()
        self._image_size.setRange(32, 4096)
        self._image_size.setSingleStep(16)
        self._image_size.setValue(int(architecture.get("image_size", 224)))
        self._base_channels = QSpinBox()
        self._base_channels.setRange(1, 512)
        self._base_channels.setSingleStep(8)
        self._base_channels.setValue(int(architecture.get("base_channels", 64)))
        self._unet_depth = QSpinBox()
        self._unet_depth.setRange(2, 5)
        self._unet_depth.setValue(int(architecture.get("depth", 4)))
        self._normalization = QComboBox()
        if self._model_name == "unet":
            self._normalization.addItem(tr("normalization_none"), "none")
        self._normalization.addItem(tr("normalization_group"), "group")
        self._normalization.addItem(tr("normalization_instance"), "instance")
        self._normalization.addItem(tr("normalization_batch"), "batch")
        default_normalization = "none" if self._model_name == "unet" else "group"
        self._normalization.setCurrentIndex(
            max(0, self._normalization.findData(architecture.get("normalization", default_normalization)))
        )
        self._activation = QComboBox()
        for label, value in (
            ("ReLU", "relu"),
            ("Leaky ReLU", "leaky_relu"),
            ("GELU", "gelu"),
            ("PReLU", "prelu"),
            ("Tanh", "tanh"),
            ("TanhExp", "tanhexp"),
        ):
            self._activation.addItem(label, value)
        self._activation.setCurrentIndex(max(0, self._activation.findData(architecture.get("activation", "relu"))))
        self._backbone_caption = QLabel(tr("model_backbone"))
        self._pretrained_backbone_caption = QLabel(tr("pretrained_backbone"))
        self._context_module_caption = QLabel(tr("context_module"))
        self._mid_layers_caption = QLabel(tr("mid_layers"))
        self._mid_stride_caption = QLabel(tr("mid_stride"))
        self._image_size_caption = QLabel(tr("model_image_size"))
        self._base_channels_caption = QLabel(tr("unet_base_channels"))
        self._unet_depth_caption = QLabel(tr("unet_depth"))
        self._normalization_caption = QLabel(tr("normalization"))
        self._activation_caption = QLabel(tr("activation"))
        architecture_form.addRow(self._backbone_caption, self._backbone)
        architecture_form.addRow(self._pretrained_backbone_caption, self._pretrained_backbone)
        architecture_form.addRow(self._context_module_caption, self._context_module)
        architecture_form.addRow(self._mid_layers_caption, self._mid_layers)
        architecture_form.addRow(self._mid_stride_caption, self._mid_stride)
        architecture_form.addRow(self._normalization_caption, self._normalization)
        architecture_form.addRow(self._activation_caption, self._activation)
        architecture_form.addRow(self._image_size_caption, self._image_size)
        architecture_form.addRow(self._base_channels_caption, self._base_channels)
        architecture_form.addRow(self._unet_depth_caption, self._unet_depth)
        self._backbone.currentIndexChanged.connect(self._update_backbone_fields)
        self._update_visible_fields()
        self._update_backbone_fields()
        layout.addWidget(architecture_box)

        runtime_box = QGroupBox(tr("runtime_settings"))
        runtime_form = QFormLayout(runtime_box)
        self._batch_size = QSpinBox()
        self._batch_size.setRange(1, 1024)
        self._batch_size.setValue(int(settings.get("batch_size", 4)))
        self._device_mode = QComboBox()
        self._device_mode.addItem(tr("cpu"), "cpu")
        self._device_mode.addItem(tr("gpu"), "cuda")
        self._device_mode.setCurrentIndex(max(0, self._device_mode.findData(settings.get("device", "cpu"))))
        self._gpu_list = QListWidget()
        self._gpu_list.setMaximumHeight(96)
        self._populate_gpus(settings.get("gpu_ids", []))
        self._device_mode.currentIndexChanged.connect(self._update_gpu_enabled)
        self._update_gpu_enabled()
        runtime_form.addRow(tr("batch_size"), self._batch_size)
        runtime_form.addRow(tr("compute_device"), self._device_mode)
        runtime_form.addRow(tr("selected_gpus"), self._gpu_list)
        layout.addWidget(runtime_box)

        oversampling_box = QGroupBox(tr("oversampling_settings"))
        oversampling_form = QFormLayout(oversampling_box)
        oversampling = settings.get("oversampling", {})
        self._oversampling_enabled = QCheckBox()
        self._oversampling_enabled.setChecked(bool(oversampling.get("enabled", False)))
        self._oversampling_strategy = QComboBox()
        self._oversampling_strategy.addItem(tr("oversampling_strategy_balanced"), "class_balanced_mixture")
        self._oversampling_strategy.addItem(tr("oversampling_strategy_ratio"), "ratio")
        self._oversampling_strategy.setCurrentIndex(
            max(0, self._oversampling_strategy.findData(oversampling.get("strategy", "ratio")))
        )
        self._oversampling_classes = QListWidget()
        self._oversampling_classes.setMaximumHeight(112)
        selected_targets = {int(value) for value in oversampling.get("target_class_values", [])}
        for class_value, class_name in classes:
            item = QListWidgetItem(class_name)
            item.setData(Qt.ItemDataRole.UserRole, int(class_value))
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(
                Qt.CheckState.Checked if int(class_value) in selected_targets else Qt.CheckState.Unchecked
            )
            self._oversampling_classes.addItem(item)
        self._oversampling_ratio = QDoubleSpinBox()
        self._oversampling_ratio.setRange(0.01, 100.0)
        self._oversampling_ratio.setDecimals(2)
        self._oversampling_ratio.setSuffix(" %")
        self._oversampling_ratio.setValue(float(oversampling.get("saturation_ratio", 0.05)) * 100.0)
        self._oversampling_multiplier = QDoubleSpinBox()
        self._oversampling_multiplier.setRange(1.0, 100.0)
        self._oversampling_multiplier.setDecimals(2)
        self._oversampling_multiplier.setValue(float(oversampling.get("maximum_multiplier", 3.0)))
        self._oversampling_baseline_share = QDoubleSpinBox()
        self._oversampling_baseline_share.setRange(0.0, 100.0)
        self._oversampling_baseline_share.setDecimals(1)
        self._oversampling_baseline_share.setSuffix(" %")
        self._oversampling_baseline_share.setValue(float(oversampling.get("baseline_share", 0.5)) * 100.0)
        self._oversampling_minimum_pixels = QSpinBox()
        self._oversampling_minimum_pixels.setRange(1, 2_147_483_647)
        self._oversampling_minimum_pixels.setValue(int(oversampling.get("minimum_target_pixels", 1)))
        oversampling_form.addRow(tr("oversampling_enabled"), self._oversampling_enabled)
        oversampling_form.addRow(tr("oversampling_strategy"), self._oversampling_strategy)
        oversampling_form.addRow(tr("oversampling_target_classes"), self._oversampling_classes)
        oversampling_form.addRow(tr("oversampling_saturation_ratio"), self._oversampling_ratio)
        oversampling_form.addRow(tr("oversampling_maximum_multiplier"), self._oversampling_multiplier)
        oversampling_form.addRow(tr("oversampling_baseline_share"), self._oversampling_baseline_share)
        oversampling_form.addRow(tr("oversampling_minimum_pixels"), self._oversampling_minimum_pixels)
        self._oversampling_enabled.toggled.connect(self._update_oversampling_fields)
        self._oversampling_strategy.currentIndexChanged.connect(self._update_oversampling_fields)
        self._update_oversampling_fields()
        oversampling_box.setEnabled(edit_policy != "runtime")
        layout.addWidget(oversampling_box)

        optimization_box = QGroupBox(tr("optimization_settings"))
        optimization_form = QFormLayout(optimization_box)
        optimizer_options = settings.get("optimizer_options", {})
        scheduler_options = settings.get("scheduler_options", {})
        self._optimizer = QComboBox()
        self._optimizer.addItem("AdamW", "AdamW")
        self._optimizer.addItem("SGD", "SGD")
        self._optimizer.setCurrentIndex(max(0, self._optimizer.findData(settings.get("optimizer_method", "AdamW"))))
        self._learning_rate = self._decimal_spin(1e-8, 10.0, float(optimizer_options.get("lr", 3e-4)))
        self._weight_decay = self._decimal_spin(0.0, 10.0, float(optimizer_options.get("weight_decay", 1e-4)))
        self._momentum = self._decimal_spin(0.0, 0.9999, float(optimizer_options.get("momentum", 0.9)))
        self._scheduler = QComboBox()
        self._scheduler.addItem(tr("scheduler_none"), None)
        self._scheduler.addItem("StepLR", "StepLR")
        self._scheduler.addItem("CosineAnnealingLR", "CosineAnnealingLR")
        self._scheduler.setCurrentIndex(max(0, self._scheduler.findData(settings.get("scheduler_method"))))
        self._scheduler_step = QSpinBox()
        self._scheduler_step.setRange(1, 100_000)
        self._scheduler_step.setValue(int(scheduler_options.get("step_size", 10)))
        self._scheduler_gamma = self._decimal_spin(0.0001, 1.0, float(scheduler_options.get("gamma", 0.1)))
        self._scheduler_tmax = QSpinBox()
        self._scheduler_tmax.setRange(1, 100_000)
        self._scheduler_tmax.setValue(int(scheduler_options.get("T_max", 50)))
        self._early_stop = QCheckBox()
        self._early_stop.setChecked(bool(settings.get("enable_earlystop", True)))
        self._early_stop_patience = QSpinBox()
        self._early_stop_patience.setRange(1, 10_000)
        self._early_stop_patience.setValue(int(settings.get("earlystop_patience", 10)))
        self._early_stop_delta = self._decimal_spin(0.0, 1.0, float(settings.get("earlystop_delta", 0.0)))
        self._optimizer.currentIndexChanged.connect(self._update_optimizer_fields)
        self._scheduler.currentIndexChanged.connect(self._update_scheduler_fields)
        optimization_form.addRow(tr("optimizer"), self._optimizer)
        optimization_form.addRow(tr("learning_rate"), self._learning_rate)
        optimization_form.addRow(tr("weight_decay"), self._weight_decay)
        self._momentum_caption = QLabel(tr("momentum"))
        optimization_form.addRow(self._momentum_caption, self._momentum)
        optimization_form.addRow(tr("scheduler"), self._scheduler)
        self._scheduler_step_caption = QLabel(tr("scheduler_step"))
        optimization_form.addRow(self._scheduler_step_caption, self._scheduler_step)
        self._scheduler_gamma_caption = QLabel(tr("scheduler_gamma"))
        optimization_form.addRow(self._scheduler_gamma_caption, self._scheduler_gamma)
        self._scheduler_tmax_caption = QLabel(tr("scheduler_tmax"))
        optimization_form.addRow(self._scheduler_tmax_caption, self._scheduler_tmax)
        optimization_form.addRow(tr("early_stopping"), self._early_stop)
        optimization_form.addRow(tr("early_stop_patience"), self._early_stop_patience)
        optimization_form.addRow(tr("early_stop_delta"), self._early_stop_delta)
        self._update_optimizer_fields()
        self._update_scheduler_fields()
        self._apply_tooltips()
        layout.addWidget(optimization_box)

        checkpoint_box = QGroupBox(tr("checkpoint_settings"))
        checkpoint_form = QFormLayout(checkpoint_box)
        self._checkpoint_policy = QComboBox()
        self._checkpoint_policy.addItem(tr("checkpoint_best_only"), "best")
        self._checkpoint_policy.addItem(tr("checkpoint_every_epoch"), "every_epoch")
        self._checkpoint_policy.setCurrentIndex(
            max(0, self._checkpoint_policy.findData(settings.get("checkpoint_save_policy", "best")))
        )
        self._checkpoint_monitor = QComboBox()
        for key, value in (
            ("monitor_mean_iou", "mean_iou"),
            ("monitor_macro_f1", "macro_f1"),
            ("monitor_pixel_accuracy", "pixel_accuracy"),
            ("monitor_validation_loss", "validation_loss"),
            ("monitor_class_iou", "class_iou"),
            ("monitor_class_f1", "class_f1"),
        ):
            self._checkpoint_monitor.addItem(tr(key), value)
        self._checkpoint_monitor.setCurrentIndex(
            max(0, self._checkpoint_monitor.findData(settings.get("checkpoint_monitor", "mean_iou")))
        )
        self._checkpoint_class = QComboBox()
        selected_class = settings.get("checkpoint_class_value")
        for class_value, class_name in classes:
            self._checkpoint_class.addItem(class_name, int(class_value))
        if selected_class is not None:
            self._checkpoint_class.setCurrentIndex(max(0, self._checkpoint_class.findData(int(selected_class))))
        self._checkpoint_class_caption = QLabel(tr("checkpoint_target_class"))
        checkpoint_form.addRow(tr("checkpoint_save_policy"), self._checkpoint_policy)
        checkpoint_form.addRow(tr("checkpoint_monitor"), self._checkpoint_monitor)
        checkpoint_form.addRow(self._checkpoint_class_caption, self._checkpoint_class)
        self._checkpoint_monitor.currentIndexChanged.connect(self._update_checkpoint_fields)
        self._update_checkpoint_fields()
        self._checkpoint_policy.setToolTip(tr("tooltip_checkpoint_save_policy"))
        self._checkpoint_monitor.setToolTip(tr("tooltip_checkpoint_monitor"))
        self._checkpoint_class.setToolTip(tr("tooltip_checkpoint_target_class"))
        self._checkpoint_class_caption.setToolTip(tr("tooltip_checkpoint_target_class"))
        layout.addWidget(checkpoint_box)
        architecture_box.setEnabled(edit_policy == "all")
        optimization_box.setEnabled(edit_policy != "runtime")
        checkpoint_box.setEnabled(edit_policy != "runtime")
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        outer_layout.addWidget(buttons)

    @staticmethod
    def _decimal_spin(minimum: float, maximum: float, value: float) -> QDoubleSpinBox:
        """Create a decimal spin box with a scale-appropriate step.

        Parameters
        ----------
        minimum, maximum:
            Inclusive numeric range.
        value:
            Initial value used to derive the step size.

        Returns
        -------
        QDoubleSpinBox
            Configured decimal spin box.
        """
        spin = QDoubleSpinBox()
        spin.setRange(minimum, maximum)
        spin.setDecimals(8)
        spin.setSingleStep(max(value / 10, 0.0001))
        spin.setValue(value)
        return spin

    def _populate_gpus(self, selected: list[int]) -> None:
        """Populate the GPU checklist and restore selected device IDs.

        Parameters
        ----------
        selected:
            CUDA device IDs that should initially be checked.
        """
        try:
            from rootstats.ml.run.builder import available_gpu_devices

            devices = available_gpu_devices()
        except Exception:
            devices = []
        for index, name in devices:
            item = QListWidgetItem(f"GPU {index}: {name}")
            item.setData(Qt.ItemDataRole.UserRole, index)
            item.setFlags(item.flags() | Qt.ItemFlag.ItemIsUserCheckable)
            item.setCheckState(Qt.CheckState.Checked if index in selected else Qt.CheckState.Unchecked)
            self._gpu_list.addItem(item)

    def _update_visible_fields(self) -> None:
        """Show only architecture fields supported by the selected model."""
        deeplab = self._model_name == "deeplabv3+"
        unet = self._model_name == "unet"
        for widget in (
            self._backbone_caption,
            self._backbone,
            self._pretrained_backbone_caption,
            self._pretrained_backbone,
            self._context_module_caption,
            self._context_module,
            self._mid_layers_caption,
            self._mid_layers,
            self._mid_stride_caption,
            self._mid_stride,
        ):
            widget.setVisible(deeplab)
        for widget in (
            self._normalization_caption,
            self._normalization,
            self._activation_caption,
            self._activation,
        ):
            widget.setVisible(deeplab or unet)
        for widget in (self._image_size_caption, self._image_size):
            widget.setVisible(self._model_name == "vit")
        for widget in (
            self._base_channels_caption,
            self._base_channels,
            self._unet_depth_caption,
            self._unet_depth,
        ):
            widget.setVisible(unet)

    def _update_backbone_fields(self) -> None:
        """Update controls that only apply to a selected DeepLab backbone."""
        deeplab = self._model_name == "deeplabv3+"
        xception = self._backbone.currentData() == "xception"
        self._pretrained_backbone.setEnabled(deeplab and not xception)
        for widget in (self._mid_layers_caption, self._mid_layers, self._mid_stride_caption, self._mid_stride):
            widget.setEnabled(xception)

    def _update_gpu_enabled(self) -> None:
        """Enable GPU selection only for CUDA execution."""
        self._gpu_list.setEnabled(self._device_mode.currentData() == "cuda")

    def _update_oversampling_fields(self) -> None:
        """Enable detailed sampling controls only when the feature is active."""
        enabled = self._oversampling_enabled.isChecked()
        self._oversampling_classes.setEnabled(enabled)
        self._oversampling_strategy.setEnabled(enabled)
        ratio = enabled and self._oversampling_strategy.currentData() == "ratio"
        balanced = enabled and self._oversampling_strategy.currentData() == "class_balanced_mixture"
        self._oversampling_ratio.setEnabled(ratio)
        self._oversampling_multiplier.setEnabled(ratio)
        self._oversampling_baseline_share.setEnabled(balanced)
        self._oversampling_minimum_pixels.setEnabled(balanced)

    def _update_optimizer_fields(self) -> None:
        """Show optimizer-specific controls for the selected optimizer."""
        visible = self._optimizer.currentData() == "SGD"
        self._momentum_caption.setVisible(visible)
        self._momentum.setVisible(visible)

    def _update_scheduler_fields(self) -> None:
        """Show scheduler-specific controls for the selected scheduler."""
        method = self._scheduler.currentData()
        step = method == "StepLR"
        cosine = method == "CosineAnnealingLR"
        for widget in (self._scheduler_step_caption, self._scheduler_step, self._scheduler_gamma_caption, self._scheduler_gamma):
            widget.setVisible(step)
        self._scheduler_tmax_caption.setVisible(cosine)
        self._scheduler_tmax.setVisible(cosine)

    def _update_checkpoint_fields(self) -> None:
        """Show the target-class selector only for class-specific monitors."""
        class_specific = self._checkpoint_monitor.currentData() in ("class_iou", "class_f1")
        self._checkpoint_class_caption.setVisible(class_specific)
        self._checkpoint_class.setVisible(class_specific)

    def _apply_tooltips(self) -> None:
        """Attach localized guidance to every advanced setting control."""
        tooltips = (
            ("tooltip_model_backbone", self._backbone_caption, self._backbone),
            ("tooltip_pretrained_backbone", self._pretrained_backbone_caption, self._pretrained_backbone),
            ("tooltip_context_module", self._context_module_caption, self._context_module),
            ("tooltip_mid_layers", self._mid_layers_caption, self._mid_layers),
            ("tooltip_mid_stride", self._mid_stride_caption, self._mid_stride),
            ("tooltip_model_image_size", self._image_size_caption, self._image_size),
            ("tooltip_unet_base_channels", self._base_channels_caption, self._base_channels),
            ("tooltip_unet_depth", self._unet_depth_caption, self._unet_depth),
            ("tooltip_normalization", self._normalization_caption, self._normalization),
            ("tooltip_activation", self._activation_caption, self._activation),
            ("tooltip_batch_size", self._batch_size),
            ("tooltip_compute_device", self._device_mode),
            ("tooltip_selected_gpus", self._gpu_list),
            ("tooltip_optimizer", self._optimizer),
            ("tooltip_learning_rate", self._learning_rate),
            ("tooltip_weight_decay", self._weight_decay),
            ("tooltip_momentum", self._momentum_caption, self._momentum),
            ("tooltip_scheduler", self._scheduler),
            ("tooltip_scheduler_step", self._scheduler_step_caption, self._scheduler_step),
            ("tooltip_scheduler_gamma", self._scheduler_gamma_caption, self._scheduler_gamma),
            ("tooltip_scheduler_tmax", self._scheduler_tmax_caption, self._scheduler_tmax),
            ("tooltip_early_stopping", self._early_stop),
            ("tooltip_early_stop_patience", self._early_stop_patience),
            ("tooltip_early_stop_delta", self._early_stop_delta),
        )
        for key, *widgets in tooltips:
            text = tr(key)
            for widget in widgets:
                widget.setToolTip(text)

    def settings(self) -> dict[str, Any]:
        """Collect values accepted by ``TrainingConfig``.

        Returns
        -------
        dict[str, Any]
            Architecture, runtime, optimizer, scheduler, and early-stop values.
        """
        gpu_ids = [
            int(self._gpu_list.item(row).data(Qt.ItemDataRole.UserRole))
            for row in range(self._gpu_list.count())
            if self._gpu_list.item(row).checkState() == Qt.CheckState.Checked
        ]
        if self._model_name == "deeplabv3+":
            architecture = {
                "backbone_type": str(self._backbone.currentData()),
                "pretrained_backbone": self._backbone.currentData() != "xception" and self._pretrained_backbone.isChecked(),
                "context_module": str(self._context_module.currentData()),
                "mid_layer_num": self._mid_layers.value(),
                "mid_layer_scale": int(self._mid_stride.currentData()),
                "normalization": str(self._normalization.currentData()),
                "activation": str(self._activation.currentData()),
            }
        elif self._model_name == "unet":
            architecture = {
                "base_channels": self._base_channels.value(),
                "depth": self._unet_depth.value(),
                "normalization": str(self._normalization.currentData()),
                "activation": str(self._activation.currentData()),
            }
        else:
            architecture = {"image_size": self._image_size.value()}
        optimizer = str(self._optimizer.currentData())
        optimizer_options: dict[str, float] = {"lr": self._learning_rate.value(), "weight_decay": self._weight_decay.value()}
        if optimizer == "SGD":
            optimizer_options["momentum"] = self._momentum.value()
        scheduler = self._scheduler.currentData()
        scheduler_options: dict[str, float | int] = {}
        if scheduler == "StepLR":
            scheduler_options = {"step_size": self._scheduler_step.value(), "gamma": self._scheduler_gamma.value()}
        elif scheduler == "CosineAnnealingLR":
            scheduler_options = {"T_max": self._scheduler_tmax.value()}
        return {
            "architecture": architecture,
            "batch_size": self._batch_size.value(),
            "device": str(self._device_mode.currentData()),
            "gpu_ids": gpu_ids,
            "oversampling": {
                "enabled": self._oversampling_enabled.isChecked(),
                "strategy": str(self._oversampling_strategy.currentData()),
                "target_class_values": [
                    int(self._oversampling_classes.item(row).data(Qt.ItemDataRole.UserRole))
                    for row in range(self._oversampling_classes.count())
                    if self._oversampling_classes.item(row).checkState() == Qt.CheckState.Checked
                ],
                "saturation_ratio": self._oversampling_ratio.value() / 100.0,
                "maximum_multiplier": self._oversampling_multiplier.value(),
                "baseline_share": self._oversampling_baseline_share.value() / 100.0,
                "minimum_target_pixels": self._oversampling_minimum_pixels.value(),
            },
            "optimizer_method": optimizer,
            "optimizer_options": optimizer_options,
            "scheduler_method": scheduler,
            "scheduler_options": scheduler_options,
            "enable_earlystop": self._early_stop.isChecked(),
            "earlystop_patience": self._early_stop_patience.value(),
            "earlystop_delta": self._early_stop_delta.value(),
            "checkpoint_save_policy": str(self._checkpoint_policy.currentData()),
            "checkpoint_monitor": str(self._checkpoint_monitor.currentData()),
            "checkpoint_class_value": (
                int(self._checkpoint_class.currentData())
                if self._checkpoint_monitor.currentData() in ("class_iou", "class_f1")
                and self._checkpoint_class.currentData() is not None
                else None
            ),
        }

    def accept(self) -> None:
        """Reject an enabled oversampling configuration without a target class."""
        has_target = any(
            self._oversampling_classes.item(row).checkState() == Qt.CheckState.Checked
            for row in range(self._oversampling_classes.count())
        )
        if self._oversampling_enabled.isChecked() and not has_target:
            QMessageBox.warning(self, tr("oversampling_settings"), tr("oversampling_target_required"))
            return
        super().accept()


class ModelStructureDialog(QDialog):
    """Display an approachable hierarchical model structure.

    Parameters
    ----------
    summary:
        Summary produced by ``summarize_model_structure``.
    model_name:
        User-facing model name.
    input_size:
        Input image height and width.
    class_count:
        Number of segmentation output classes.
    architecture:
        Model-specific architecture options.
    parent:
        Optional owning Qt widget.
    """

    def __init__(
        self,
        summary: Any,
        model_name: str,
        input_size: tuple[int, int],
        class_count: int,
        architecture: dict[str, Any],
        parent=None,
    ) -> None:
        super().__init__(parent)
        self.setModal(True)
        self.setWindowTitle(tr("model_structure_view"))
        fit_window_to_available_screen(self, 900, 650, minimum_width=520, minimum_height=360)
        layout = QVBoxLayout(self)
        height, width = input_size
        overview = QLabel(
            tr(
                "model_structure_summary",
                model=model_name,
                implementation=summary.model_type,
                width=width,
                height=height,
                classes=class_count,
                total=f"{summary.total_parameters:,}",
                trainable=f"{summary.trainable_parameters:,}",
            )
        )
        overview.setWordWrap(True)
        layout.addWidget(overview)
        setting_labels = {
            "backbone_type": tr("model_backbone"),
            "pretrained_backbone": tr("pretrained_backbone"),
            "context_module": tr("context_module"),
            "mid_layer_num": tr("mid_layers"),
            "mid_layer_scale": tr("mid_stride"),
            "normalization": tr("normalization"),
            "activation": tr("activation"),
            "image_size": tr("model_image_size"),
            "base_channels": tr("unet_base_channels"),
            "depth": tr("unet_depth"),
        }
        value_labels = {
            "xception": "Xception",
            "resnet50": "ResNet-50",
            "resnet101": "ResNet-101",
            "aspp": "ASPP",
            "ksaspp": "KSASPP",
            "group": tr("normalization_group"),
            "batch": tr("normalization_batch"),
            "instance": tr("normalization_instance"),
            "none": tr("normalization_none"),
            "relu": "ReLU",
            "leaky_relu": "Leaky ReLU",
            "gelu": "GELU",
            "prelu": "PReLU",
            "tanh": "Tanh",
            "tanhexp": "TanhExp",
        }
        settings_text = ", ".join(
            f"{setting_labels.get(key, key)}={value_labels.get(str(value), value)}" for key, value in architecture.items()
        ) or tr("recommended_defaults")
        architecture_label = QLabel(tr("model_architecture_summary", settings=settings_text))
        architecture_label.setWordWrap(True)
        layout.addWidget(architecture_label)
        explanation = QLabel(tr("model_structure_tree_help"))
        explanation.setWordWrap(True)
        layout.addWidget(explanation)

        self._tree = QTreeWidget()
        self._tree.setColumnCount(4)
        self._tree.setHeaderLabels(
            [
                tr("model_block"),
                tr("layer_type"),
                tr("direct_parameters"),
                tr("subtree_parameters"),
            ]
        )
        self._tree.setAlternatingRowColors(True)
        self._add_module(self._tree, summary.root)
        self._tree.expandToDepth(1)
        for column in range(4):
            self._tree.resizeColumnToContents(column)
        layout.addWidget(self._tree, stretch=1)

        tree_buttons = QHBoxLayout()
        expand_button = QPushButton(tr("expand_all"))
        expand_button.clicked.connect(self._tree.expandAll)
        collapse_button = QPushButton(tr("collapse_all"))
        collapse_button.clicked.connect(self._tree.collapseAll)
        tree_buttons.addWidget(expand_button)
        tree_buttons.addWidget(collapse_button)
        tree_buttons.addStretch(1)
        layout.addLayout(tree_buttons)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Close)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def _add_module(self, parent: QTreeWidget | QTreeWidgetItem, module: Any) -> QTreeWidgetItem:
        """Append one summary node and its descendants to the tree.

        Parameters
        ----------
        parent:
            Tree or parent tree item receiving the node.
        module:
            ``ModuleStructure``-compatible summary node.

        Returns
        -------
        QTreeWidgetItem
            Newly created tree item.
        """
        item = QTreeWidgetItem(
            parent,
            [
                module.name,
                module.type_name,
                f"{module.own_parameters:,}",
                f"{module.total_parameters:,}",
            ],
        )
        for child in module.children:
            self._add_module(item, child)
        return item


class ModelExportDialog(QDialog):
    """Choose optional graph representations for model export.

    Parameters
    ----------
    parent:
        Optional owning Qt widget.
    """

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setModal(True)
        self.setWindowTitle(tr("model_structure_output"))
        layout = QVBoxLayout(self)
        self._onnx = QCheckBox(tr("export_onnx"))
        self._onnx.setChecked(True)
        self._tfevent = QCheckBox(tr("export_tfevent"))
        self._tfevent.setChecked(True)
        layout.addWidget(self._onnx)
        layout.addWidget(self._tfevent)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Ok | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)
        layout.addWidget(buttons)

    def formats(self) -> tuple[bool, bool]:
        """Return the selected export formats.

        Returns
        -------
        tuple[bool, bool]
            ONNX-enabled and TensorBoard-tfevent-enabled flags.
        """
        return self._onnx.isChecked(), self._tfevent.isChecked()
