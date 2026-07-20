from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClassDefinition:
    """Describe one semantic-segmentation class.

    Parameters
    ----------
    id:
        Stable display identifier.
    name:
        Human-readable class name.
    value:
        Integer value stored in mask images.
    weight:
        Loss weight used during training.
    ignore:
        Whether analysis and training should ignore the class.
    color:
        Display color in ``#RRGGBB`` form.
    """

    id: int
    name: str
    value: int
    weight: int
    ignore: bool
    color: str

    @property
    def bgr(self) -> tuple[int, int, int]:
        """Convert the configured RGB hexadecimal color to OpenCV BGR.

        Returns
        -------
        tuple[int, int, int]
            Blue, green, and red channel values.

        Raises
        ------
        ValueError
            If ``color`` is not a six-digit hexadecimal color.
        """
        hex_color = self.color.lstrip("#")
        if len(hex_color) != 6:
            raise ValueError(f"Invalid color format: {self.color}")
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return b, g, r

    def to_dict(self) -> dict:
        """Serialize this definition to JSON-compatible values.

        Returns
        -------
        dict
            Mapping containing every persisted class field.
        """
        return {
            "id": self.id,
            "name": self.name,
            "value": self.value,
            "weight": self.weight,
            "ignore": self.ignore,
            "color": self.color,
        }

    @classmethod
    def from_dict(cls, data: dict) -> ClassDefinition:
        """Build a class definition from persisted values.

        Parameters
        ----------
        data:
            Mapping containing class fields.

        Returns
        -------
        ClassDefinition
            Parsed class definition.
        """
        return cls(
            id=int(data["id"]),
            name=str(data["name"]),
            value=int(data["value"]),
            weight=int(data.get("weight", 1)),
            ignore=bool(data.get("ignore", False)),
            color=str(data["color"]),
        )


def load_classes(path: Path) -> list[ClassDefinition]:
    """Load class definitions from a JSON file.

    Parameters
    ----------
    path:
        Source JSON path.

    Returns
    -------
    list[ClassDefinition]
        Parsed definitions in file order.

    Raises
    ------
    ValueError
        If the file defines no classes.
    """
    with path.open(encoding="utf-8") as fp:
        payload = json.load(fp)
    classes = [ClassDefinition.from_dict(item) for item in payload["classes"]]
    if not classes:
        raise ValueError("At least one class is required.")
    return classes


def save_classes(path: Path, classes: list[ClassDefinition]) -> None:
    """Write class definitions to a JSON file.

    Parameters
    ----------
    path:
        Destination JSON path.
    classes:
        Definitions to persist.
    """
    payload = {"classes": [cls.to_dict() for cls in classes]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)


def default_classes() -> list[ClassDefinition]:
    """Load the application's bundled default class definitions.

    Returns
    -------
    list[ClassDefinition]
        Default semantic classes.
    """
    return load_classes(Path(__file__).resolve().parents[2] / "config" / "classes.example.json")
