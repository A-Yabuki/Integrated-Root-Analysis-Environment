"""GUI utility for cropping every image in a directory into patches."""

from __future__ import annotations

import glob
import os
from functools import partial

import cv2
from PySide6 import QtGui as Qtg
from PySide6 import QtWidgets as Qtw
from PySide6.QtCore import Qt

from annotator.i18n import tr
from annotator.ui.screen_geometry import fit_window_to_available_screen
from rootstats.img import cv2ext, transforms


def is_supported_image_format(filename: str) -> bool:
    """Check whether a filename has a supported image extension.

    Parameters
    ----------
    filename:
        Filename or path to inspect.

    Returns
    -------
    bool
        ``True`` for a supported image extension.
    """
    extension = os.path.splitext(filename)[-1].lower()
    return extension in {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def crop_images(
    source_dir: str,
    destination_dir: str,
    crop_size: int,
    *,
    padding: bool = True,
) -> int:
    """Crop every supported image in a directory into square patches.

    Parameters
    ----------
    source_dir:
        Directory containing source images.
    destination_dir:
        Directory receiving cropped patches. It is created when necessary.
    crop_size:
        Patch width and height in pixels.
    padding:
        Whether to reflect-pad image edges. When disabled, trailing patches
        overlap earlier patches to retain the requested output size.

    Returns
    -------
    int
        Number of image patches written.

    Raises
    ------
    ValueError
        If the source directory is missing or ``crop_size`` is below one.
    """
    if not os.path.isdir(source_dir):
        raise ValueError("source_dir must be an existing directory")
    if crop_size < 1:
        raise ValueError("crop_size must be at least 1")

    os.makedirs(destination_dir, exist_ok=True)
    filepaths = [path for path in glob.iglob(os.path.join(source_dir, "*.*")) if is_supported_image_format(path)]
    written = 0
    for filepath in filepaths:
        image = cv2ext.imread(filepath, cv2.IMREAD_UNCHANGED)
        if image is None:
            raise OSError(f"Could not read source image: {filepath}")
        cropped_images = transforms.chunk(image, crop_size, crop_size, padding=padding)
        stem, extension = os.path.splitext(os.path.basename(filepath))
        image_patch_index = 0
        for row in cropped_images:
            for cropped_image in row:
                output_path = os.path.join(destination_dir, f"{stem}_{image_patch_index}{extension}")
                cv2ext.imwrite(output_path, cropped_image)
                image_patch_index += 1
                written += 1
    return written


class CropTool(Qtw.QWidget):
    """Window for selecting directories and running batch image cropping.

    Parameters
    ----------
    parent:
        Optional owning Qt widget.
    """

    def __init__(self, parent: Qtw.QWidget | None = None) -> None:
        super().__init__(parent, Qt.WindowType.Tool)
        self._setup_ui()
        self.retranslate_ui()

    def _setup_ui(self) -> None:
        """Construct crop inputs, browse buttons, and execution controls."""
        layout = Qtw.QVBoxLayout(self)

        source_layout = Qtw.QHBoxLayout()
        self._src_dir_label = Qtw.QLabel()
        self._src_dir_label.setFixedWidth(110)
        self._src_dir_lineedit = Qtw.QLineEdit()
        self._src_dir_lineedit.setMinimumWidth(160)
        self._src_dir_button = Qtw.QPushButton("…")
        self._src_dir_button.setFixedWidth(40)
        self._src_dir_button.clicked.connect(partial(self.set_text_to_lineedit, self._src_dir_lineedit))
        source_layout.addWidget(self._src_dir_label)
        source_layout.addWidget(self._src_dir_lineedit)
        source_layout.addWidget(self._src_dir_button)

        destination_layout = Qtw.QHBoxLayout()
        self._dst_dir_label = Qtw.QLabel()
        self._dst_dir_label.setFixedWidth(110)
        self._dst_dir_lineedit = Qtw.QLineEdit()
        self._dst_dir_lineedit.setMinimumWidth(160)
        self._dst_dir_button = Qtw.QPushButton("…")
        self._dst_dir_button.setFixedWidth(40)
        self._dst_dir_button.clicked.connect(partial(self.set_text_to_lineedit, self._dst_dir_lineedit))
        destination_layout.addWidget(self._dst_dir_label)
        destination_layout.addWidget(self._dst_dir_lineedit)
        destination_layout.addWidget(self._dst_dir_button)

        crop_size_layout = Qtw.QHBoxLayout()
        self._crop_size_label = Qtw.QLabel()
        self._crop_size_label.setFixedWidth(110)
        self._crop_size_edit = Qtw.QLineEdit()
        self._crop_size_edit.setFixedWidth(100)
        self._crop_size_edit.setAlignment(Qt.AlignmentFlag.AlignRight)
        validator = Qtg.QIntValidator(1, 1_000_000, self)
        self._crop_size_edit.setValidator(validator)
        self._padding_checkbox = Qtw.QCheckBox()
        self._padding_checkbox.setChecked(True)
        self._crop_exec_button = Qtw.QPushButton()
        self._crop_exec_button.clicked.connect(self.run)
        crop_size_layout.addWidget(self._crop_size_label)
        crop_size_layout.addWidget(self._crop_size_edit)
        crop_size_layout.addWidget(self._padding_checkbox)
        crop_size_layout.addWidget(self._crop_exec_button)
        crop_size_layout.addStretch(1)

        layout.addLayout(source_layout)
        layout.addLayout(destination_layout)
        layout.addLayout(crop_size_layout)
        fit_window_to_available_screen(self, 680, 180, minimum_width=420, minimum_height=160, screen_fraction=0.9)

        self.setTabOrder(self._src_dir_lineedit, self._src_dir_button)
        self.setTabOrder(self._src_dir_button, self._dst_dir_lineedit)
        self.setTabOrder(self._dst_dir_lineedit, self._dst_dir_button)
        self.setTabOrder(self._dst_dir_button, self._crop_size_edit)
        self.setTabOrder(self._crop_size_edit, self._padding_checkbox)
        self.setTabOrder(self._padding_checkbox, self._crop_exec_button)

    def retranslate_ui(self) -> None:
        """Apply the currently selected application language."""
        self.setWindowTitle(tr("crop_tool_title"))
        self._src_dir_label.setText(tr("crop_source"))
        self._dst_dir_label.setText(tr("crop_destination"))
        self._crop_size_label.setText(tr("crop_size"))
        self._padding_checkbox.setText(tr("crop_padding"))
        self._padding_checkbox.setToolTip(tr("crop_padding_tooltip"))
        self._crop_exec_button.setText(tr("run"))

    def run(self) -> None:
        """Validate the form and crop all supported source images."""
        source_dir = self._src_dir_lineedit.text().strip()
        destination_dir = self._dst_dir_lineedit.text().strip()
        crop_size_text = self._crop_size_edit.text().strip()

        if not os.path.isdir(source_dir):
            self._show_warning(tr("crop_invalid_source"))
            return
        if not destination_dir:
            self._show_warning(tr("crop_invalid_destination"))
            return
        if not crop_size_text.isnumeric() or int(crop_size_text) < 1:
            self._show_warning(tr("crop_invalid_size"))
            return

        try:
            count = crop_images(
                source_dir,
                destination_dir,
                int(crop_size_text),
                padding=self._padding_checkbox.isChecked(),
            )
        except Exception as exc:
            Qtw.QMessageBox.critical(self, tr("crop_tool_title"), tr("crop_failed", error=exc))
            return
        Qtw.QMessageBox.information(self, tr("crop_tool_title"), tr("crop_finished", count=count))

    def _show_warning(self, message: str) -> None:
        """Display a non-fatal crop validation message.

        Parameters
        ----------
        message:
            Localized warning text.
        """
        Qtw.QMessageBox.warning(self, tr("crop_tool_title"), message)

    def set_text_to_lineedit(self, line_edit: Qtw.QLineEdit) -> None:
        """Select a directory and assign it to a line edit.

        Parameters
        ----------
        line_edit:
            Target directory input control.
        """
        selected_path = self.show_folder_browser_dialog(tr("select_directory"))
        if selected_path:
            line_edit.setText(selected_path)

    def show_folder_browser_dialog(self, caption: str) -> str:
        """Show a read-only directory-selection dialog.

        Parameters
        ----------
        caption:
            Dialog title.

        Returns
        -------
        str
            Selected directory, or an empty string after cancellation.
        """
        options = Qtw.QFileDialog.Option.ReadOnly
        return Qtw.QFileDialog.getExistingDirectory(self, caption, options=options)
