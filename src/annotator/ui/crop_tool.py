"""
Image cropping tool with graphical user interface.

This module provides a GUI tool for cropping images in a directory into smaller patches.
It supports various image formats and allows users to specify source/destination directories
and crop size through a simple interface.
"""

import glob
import os
import cv2
from functools import partial
from typing import Optional
from PySide6 import QtGui as Qtg, QtWidgets as Qtw
from PySide6.QtCore import Qt

from rootstats.img import cv2ext, transforms


def is_supported_image_format(filename: str) -> bool:
    """
    @todo: move to suitable place 
    Check if the given filename has a supported image format extension.
    
    Parameters
    ----------
    filename : str
        Name of the file to check
        
    Returns
    -------
    bool
        True if the file extension is supported, False otherwise
    """
    ext = os.path.splitext(filename)[-1]
    supported_ext = [".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"]
    supported_ext.extend([str.upper(i) for i in supported_ext])
    return ext in supported_ext
    

class CropTool(Qtw.QWidget):
    """
    GUI tool for cropping images into smaller patches.
    
    This widget provides a user interface for:
    - Selecting source and destination directories
    - Specifying crop size
    - Processing multiple images in batch
    - Supporting various image formats
    
    Parameters
    ----------
    parent : QWidget, optional
        Parent widget
    """

    def __init__(self, parent: Optional[Qtw.QWidget]=None) -> None:
        super().__init__(parent)
        self._setup_ui()
    
    def _setup_ui(self) -> None:
        """
        Set up the user interface components.
        
        Creates and arranges:
        - Source directory selection
        - Destination directory selection
        - Crop size input
        - Execute button
        """
        self.setWindowTitle("Crop Tool")
        layout = Qtw.QVBoxLayout()

        # Add source directory label
        src_dir_layout = Qtw.QHBoxLayout()
        self._src_dir_label = Qtw.QLabel("Source: ")
        self._src_dir_label.setFixedSize(70, 22)

        # Add source directory textedit
        self._src_dir_lineedit = Qtw.QLineEdit()
        self._src_dir_lineedit.setFixedSize(300, 22)

        # Add button to open folder browser dialog
        self._src_dir_button = Qtw.QPushButton("..")
        self._src_dir_button.setFixedSize(40, 24)
        self._src_dir_button.clicked.connect(partial(self.set_text_to_lineedit, self._src_dir_lineedit))

        src_dir_layout.addWidget(self._src_dir_label)
        src_dir_layout.addWidget(self._src_dir_lineedit)
        src_dir_layout.addWidget(self._src_dir_button)

        dst_dir_layout = Qtw.QHBoxLayout()

        # Add dst directory label
        self._dst_dir_label = Qtw.QLabel("Destination: ")
        self._dst_dir_label.setFixedSize(70, 22)

        # Add dst directory textedit
        self._dst_dir_lineedit = Qtw.QLineEdit()
        self._dst_dir_lineedit.setFixedSize(300, 22)

        # Add button to open folder browser dialog
        self._dst_dir_button = Qtw.QPushButton("..", self)
        self._dst_dir_button.setFixedSize(40, 24)
        self._dst_dir_button.clicked.connect(partial(self.set_text_to_lineedit, self._dst_dir_lineedit))

        dst_dir_layout.addWidget(self._dst_dir_label)
        dst_dir_layout.addWidget(self._dst_dir_lineedit)
        dst_dir_layout.addWidget(self._dst_dir_button)

        # Add crop size input field
        crop_size_field_layout = Qtw.QHBoxLayout()
        self._crop_size_label = Qtw.QLabel("Crop Size: ")
        self._crop_size_label.setFixedSize(70, 22)

        # Add crop size edit control
        self._crop_size_edit = Qtw.QLineEdit()
        self._crop_size_edit.setFixedSize(100, 22)
        self._crop_size_edit.setAlignment(Qt.AlignmentFlag.AlignRight)

        # Add input limit
        int_validator = Qtg.QIntValidator()
        self._crop_size_edit.setValidator(int_validator)

        # Add run button
        self._crop_exec_button = Qtw.QPushButton("Run")
        self._crop_exec_button.clicked.connect(self.run)

        # Set layout
        crop_size_field_layout.addWidget(self._crop_size_label)
        crop_size_field_layout.addWidget(self._crop_size_edit)
        crop_size_field_layout.addWidget(self._crop_exec_button)

        layout.addLayout(src_dir_layout)
        layout.addLayout(dst_dir_layout)
        layout.addLayout(crop_size_field_layout)
        self.setLayout(layout)

        # Set fixed size
        self.setFixedSize(self.minimumSizeHint())

        # Set tab order
        self.setTabOrder(self._src_dir_lineedit, self._src_dir_button)
        self.setTabOrder(self._src_dir_button, self._dst_dir_lineedit)
        self.setTabOrder(self._dst_dir_lineedit, self._dst_dir_button)
        self.setTabOrder(self._crop_size_edit, self._crop_exec_button)


    def run(self) -> None:
        """
        Execute the image cropping operation.
        
        This method:
        1. Validates input parameters
        2. Processes each image in the source directory
        3. Saves cropped patches to the destination directory
        4. Shows completion message
        """
        src_path = self._src_dir_lineedit.text()
        dir_path = self._src_dir_lineedit.text()
        
        if not os.path.exists(src_path):
            return

        if not os.path.exists(dir_path):
            return
        
        txt = self._crop_size_edit.text()
        if not str.isnumeric(txt):
            return

        filepaths = [i for i in glob.iglob(f"{src_path}/*.*") if is_supported_image_format(i)]
        crop_size = int(txt)

        for filepath in filepaths:
            # Read an image
            image = cv2ext.imread(filepath, cv2.IMREAD_UNCHANGED)

            # Crop
            cropped_images = transforms.crop(image, crop_size, crop_size)
            
            # Write cropped images
            file_name_without_ext, file_ext = os.path.splitext(filepath)
            for i, image_cropped in enumerate(cropped_images):
                cv2ext.imwrite(f"{file_name_without_ext}_{i}{file_ext}", image_cropped)

        # show message box
        msg_box = Qtw.QMessageBox(Qtw.QMessageBox.Information, "Info",  "Finish!", Qtw.QMessageBox.Ok, self)
        msg_box.show()

    def set_text_to_lineedit(self, textedit: Qtw.QLineEdit) -> None:
        """
        Set the selected directory path to the specified line edit.
        
        Parameters
        ----------
        textedit : QLineEdit
            Line edit widget to update with selected path
        """
        selected_dirpath = self.show_folder_browser_dialog("Select Directory")
        textedit.setText(selected_dirpath)

    def show_folder_browser_dialog(self, caption: str) -> str:
        """
        Show a folder selection dialog.
        
        Parameters
        ----------
        caption : str
            Dialog window title
            
        Returns
        -------
        str
            Selected directory path or empty string if cancelled
        """
        options = Qtw.QFileDialog.Options()
        options |= Qtw.QFileDialog.ReadOnly
        dirpath = Qtw.QFileDialog.getExistingDirectory(
            self, caption, options=options)
        return dirpath
