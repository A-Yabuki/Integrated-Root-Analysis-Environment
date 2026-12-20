"""Readable capacity comparisons for training resource estimates."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QDialog,
    QDialogButtonBox,
    QFormLayout,
    QFrame,
    QLabel,
    QProgressBar,
    QScrollArea,
    QToolButton,
    QVBoxLayout,
    QWidget,
)

from annotator.i18n import tr
from annotator.ui.screen_geometry import fit_window_to_available_screen
from rootstats.ml.run.resources import MemoryEstimate, TrainingResourceEstimate

_COLORS = {"available": "#18794e", "tight": "#986000", "insufficient": "#b42318", "unknown": "#626b76"}


def format_memory(value: int | None) -> str:
    """Keep small estimates readable without changing the underlying units."""
    if value is None:
        return tr("resource_unknown")
    scale, unit = (1024**3, "GiB") if abs(value) >= 1024**3 else (1024**2, "MiB")
    return f"{value / scale:,.2f} {unit}"


def _label(text: str) -> QLabel:
    label = QLabel(text)
    label.setTextFormat(Qt.TextFormat.PlainText)
    label.setWordWrap(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
    return label


class ResourceMemoryCard(QFrame):
    """One resource, compared against its own available capacity."""

    def __init__(self, memory: MemoryEstimate, parent=None):
        super().__init__(parent)
        self.setFrameShape(QFrame.Shape.StyledPanel)
        layout = QVBoxLayout(self)
        name = tr("resource_ui_ram") if memory.name == "RAM" else tr("resource_ui_gpu", device=memory.name)
        self.heading = _label(f"{name} — {tr('resource_ui_' + memory.status)}")
        self.heading.setStyleSheet(f"font-weight: 600; color: {_COLORS[memory.status]};")
        layout.addWidget(self.heading)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        form.addRow(_label(tr("resource_ui_required")), _label(format_memory(memory.required_bytes)))
        form.addRow(_label(tr("resource_ui_free")), _label(format_memory(memory.available_bytes)))
        difference = None if memory.available_bytes is None else memory.available_bytes - memory.required_bytes
        self.balance = _label(format_memory(None if difference is None else abs(difference)))
        form.addRow(_label(tr("resource_ui_shortfall" if difference is not None and difference < 0 else "resource_ui_remaining")), self.balance)
        layout.addLayout(form)
        self.bar = QProgressBar()
        self.bar.setRange(0, 1000)
        self.bar.setTextVisible(False)
        self.bar.setFixedHeight(12)
        self.bar.setStyleSheet(f"QProgressBar::chunk {{ background-color: {_COLORS[memory.status]}; }}")
        if memory.available_bytes is None or memory.available_bytes <= 0:
            self.bar.setValue(0)
            self.bar.hide()
            text = tr("resource_ui_no_reading" if memory.available_bytes is None else "resource_ui_zero_free")
        else:
            ratio = memory.required_bytes / memory.available_bytes
            self.bar.setValue(min(1000, round(ratio * 1000)))
            text = tr("resource_ui_ratio", percent=f"{ratio * 100:,.1f}")
        self.ratio = _label(text)
        layout.addWidget(self.bar)
        layout.addWidget(self.ratio)


class TrainingResourceEstimateDialog(QDialog):
    """Present an estimate, optionally asking for explicit training consent."""

    def __init__(self, estimate: TrainingResourceEstimate, parent=None, *, confirm_start: bool = False):
        super().__init__(parent)
        self.setWindowTitle(tr("training_resource_estimate"))
        self.setModal(True)
        outer = QVBoxLayout(self)
        self.scroll = QScrollArea()
        self.scroll.setWidgetResizable(True)
        self.scroll.setFrameShape(QFrame.Shape.NoFrame)
        content = QWidget()
        layout = QVBoxLayout(content)
        self.summary = _label(tr("resource_ui_" + estimate.status))
        self.summary.setStyleSheet(f"font-size: 20px; font-weight: 700; color: {_COLORS[estimate.status]};")
        layout.addWidget(self.summary)
        layout.addWidget(_label(tr(
            "resource_ui_settings", model=estimate.model_name, count=estimate.image_count,
            width=estimate.input_size[0], height=estimate.input_size[1], batch=estimate.batch_size,
        )))
        layout.addWidget(_label(tr("resource_ui_disclaimer")))
        self.cards = [ResourceMemoryCard(memory) for memory in (estimate.host, *estimate.gpus)]
        for card in self.cards:
            layout.addWidget(card)
        advice = []
        if estimate.host.status in {"tight", "insufficient"}:
            advice.append(tr("resource_ui_ram_advice"))
        if any(gpu.status in {"tight", "insufficient"} for gpu in estimate.gpus):
            advice.append(tr("resource_ui_gpu_advice"))
        if any(memory.status == "unknown" for memory in (estimate.host, *estimate.gpus)):
            advice.append(tr("resource_ui_unknown_advice"))
        if advice:
            layout.addWidget(_label(tr("resource_ui_advice") + "\n" + "\n".join(advice)))
        self.details_toggle = QToolButton()
        self.details_toggle.setText(tr("resource_ui_details"))
        self.details_toggle.setToolButtonStyle(Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.details_toggle.setArrowType(Qt.ArrowType.RightArrow)
        self.details_toggle.setCheckable(True)
        layout.addWidget(self.details_toggle)
        self.details = QWidget()
        details_layout = QVBoxLayout(self.details)
        form = QFormLayout()
        form.setRowWrapPolicy(QFormLayout.RowWrapPolicy.WrapLongRows)
        for key, value in (
            ("parameters", f"{estimate.parameter_count:,}"),
            ("weights", format_memory(estimate.parameter_bytes)),
            ("optimizer", format_memory(estimate.optimizer_bytes)),
            ("activations", format_memory(estimate.activation_bytes)),
            ("dataset", format_memory(estimate.dataset_bytes)),
        ):
            form.addRow(_label(tr("resource_ui_" + key)), _label(value))
        for memory in (estimate.host, *estimate.gpus):
            form.addRow(_label(tr("resource_ui_total", name=memory.name)), _label(format_memory(memory.total_bytes)))
        details_layout.addLayout(form)
        details_layout.addWidget(_label(tr("resource_ui_not_sum")))
        details_layout.addWidget(_label(tr("training_resource_note")))
        layout.addWidget(self.details)
        self.details.hide()
        self.details_toggle.toggled.connect(self._toggle_details)
        layout.addStretch()
        self.scroll.setWidget(content)
        outer.addWidget(self.scroll, stretch=1)
        self.buttons = QDialogButtonBox()
        if confirm_start:
            self.back_button = self.buttons.addButton(tr("resource_ui_back"), QDialogButtonBox.ButtonRole.RejectRole)
            self.start_button = self.buttons.addButton(tr("resource_ui_start"), QDialogButtonBox.ButtonRole.AcceptRole)
            self.start_button.setAutoDefault(False)
        else:
            self.back_button = self.buttons.addButton(tr("resource_ui_close"), QDialogButtonBox.ButtonRole.RejectRole)
        self.back_button.setDefault(True)
        self.back_button.setFocus()
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        outer.addWidget(self.buttons)
        fit_window_to_available_screen(self, 760, 640, minimum_width=360, minimum_height=300)

    def _toggle_details(self, expanded: bool) -> None:
        self.details.setVisible(expanded)
        self.details_toggle.setArrowType(Qt.ArrowType.DownArrow if expanded else Qt.ArrowType.RightArrow)
