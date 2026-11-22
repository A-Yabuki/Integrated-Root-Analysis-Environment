"""Editable class-definition dialog used by the project workspace."""

from __future__ import annotations

from collections.abc import Iterable

from PySide6.QtCore import Qt
from PySide6.QtGui import QColor
from PySide6.QtWidgets import (
    QColorDialog,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QMessageBox,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
)

from annotator.classes import ClassDefinition
from annotator.i18n import tr
from annotator.ui.screen_geometry import fit_window_to_available_screen


class ClassEditorDialog(QDialog):
    """Create and edit semantic classes embedded in a project profile.

    Parameters
    ----------
    classes:
        Initial class definitions.
    parent:
        Optional owning Qt widget.
    """

    def __init__(self, classes: Iterable[ClassDefinition], parent=None) -> None:
        super().__init__(parent)
        self.setModal(True)
        fit_window_to_available_screen(self, 760, 420, minimum_width=480, minimum_height=300)
        self._table = QTableWidget(0, 6)
        self._table.setHorizontalHeaderLabels(
            [tr("class_id"), tr("class_name"), tr("class_value"), tr("class_weight"), tr("ignore_class"), tr("class_color")]
        )
        self._table.cellDoubleClicked.connect(self._select_color)
        for item in classes:
            self._add_class(item)

        add_button = QPushButton(tr("add_class"))
        add_button.clicked.connect(self._add_default_class)
        remove_button = QPushButton(tr("remove_class"))
        remove_button.clicked.connect(self._remove_selected_class)
        buttons = QDialogButtonBox(QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel)
        buttons.accepted.connect(self._accept_if_valid)
        buttons.rejected.connect(self.reject)

        controls = QHBoxLayout()
        controls.addWidget(add_button)
        controls.addWidget(remove_button)
        controls.addStretch(1)
        layout = QVBoxLayout(self)
        layout.addWidget(self._table)
        layout.addLayout(controls)
        layout.addWidget(buttons)

    def classes(self) -> list[ClassDefinition]:
        """Return class definitions represented by the table.

        Returns
        -------
        list[ClassDefinition]
            Definitions in table order.

        Raises
        ------
        ValueError
            If a table row cannot be converted to a definition.
        """
        return [self._class_from_row(row) for row in range(self._table.rowCount())]

    def _add_default_class(self) -> None:
        """Append a class using the first unused mask value."""
        values = [int(self._table.item(row, 2).text()) for row in range(self._table.rowCount())]
        next_value = next((value for value in range(256) if value not in values), 0)
        self._add_class(
            ClassDefinition(
                id=self._table.rowCount(),
                name=f"class-{next_value}",
                value=next_value,
                weight=1,
                ignore=False,
                color="#808080",
            )
        )

    def _add_class(self, item: ClassDefinition) -> None:
        """Append a class definition to the editable table.

        Parameters
        ----------
        item:
            Class definition to display.
        """
        row = self._table.rowCount()
        self._table.insertRow(row)
        for column, value in enumerate((item.id, item.name, item.value, item.weight, item.ignore, item.color)):
            table_item = QTableWidgetItem(str(value) if column != 4 else "")
            if column == 4:
                table_item.setCheckState(Qt.CheckState.Checked if item.ignore else Qt.CheckState.Unchecked)
            self._table.setItem(row, column, table_item)

    def _remove_selected_class(self) -> None:
        """Remove the currently selected class row when one is selected."""
        row = self._table.currentRow()
        if row >= 0:
            self._table.removeRow(row)

    def _select_color(self, row: int, column: int) -> None:
        """Open the color picker for a table color cell.

        Parameters
        ----------
        row, column:
            Zero-based table coordinates of the activated cell.
        """
        if column != 5:
            return
        item = self._table.item(row, column)
        color = QColor(item.text()) if item is not None else QColor()
        selected = QColorDialog.getColor(color, self, tr("select_color"))
        if selected.isValid() and item is not None:
            item.setText(selected.name(QColor.NameFormat.HexRgb))

    def _class_from_row(self, row: int) -> ClassDefinition:
        """Convert an editable table row to a class definition.

        Parameters
        ----------
        row:
            Zero-based table row.

        Returns
        -------
        ClassDefinition
            Parsed class definition.

        Raises
        ------
        ValueError
            If required cells are missing or contain invalid values.
        """
        try:
            return ClassDefinition(
                id=int(self._table.item(row, 0).text()),
                name=self._table.item(row, 1).text().strip(),
                value=int(self._table.item(row, 2).text()),
                weight=int(self._table.item(row, 3).text()),
                ignore=self._table.item(row, 4).checkState() == Qt.CheckState.Checked,
                color=self._table.item(row, 5).text().strip(),
            )
        except (AttributeError, ValueError) as exc:
            raise ValueError(f"Invalid class row {row + 1}.") from exc

    def _accept_if_valid(self) -> None:
        """Validate all class rows before accepting the dialog."""
        try:
            classes = self.classes()
            if not classes:
                raise ValueError("At least one class is required.")
            values = [item.value for item in classes]
            if len(values) != len(set(values)) or any(not 0 <= value < 256 for value in values):
                raise ValueError("Class values must be unique integers from 0 to 255.")
            if any(not item.name or item.weight < 1 for item in classes):
                raise ValueError("Class names are required and weights must be positive.")
            for item in classes:
                _ = item.bgr
        except ValueError as exc:
            QMessageBox.warning(self, tr("class_definition"), str(exc))
            return
        self.accept()
