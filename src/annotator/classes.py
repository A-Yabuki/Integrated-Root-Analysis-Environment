from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ClassDefinition:
    id: int
    name: str
    value: int
    weight: int
    ignore: bool
    color: str

    @property
    def bgr(self) -> tuple[int, int, int]:
        hex_color = self.color.lstrip("#")
        if len(hex_color) != 6:
            raise ValueError(f"Invalid color format: {self.color}")
        r = int(hex_color[0:2], 16)
        g = int(hex_color[2:4], 16)
        b = int(hex_color[4:6], 16)
        return b, g, r

    def to_dict(self) -> dict:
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
        return cls(
            id=int(data["id"]),
            name=str(data["name"]),
            value=int(data["value"]),
            weight=int(data.get("weight", 1)),
            ignore=bool(data.get("ignore", False)),
            color=str(data["color"]),
        )


def load_classes(path: Path) -> list[ClassDefinition]:
    with path.open(encoding="utf-8") as fp:
        payload = json.load(fp)
    classes = [ClassDefinition.from_dict(item) for item in payload["classes"]]
    if not classes:
        raise ValueError("At least one class is required.")
    return classes


def save_classes(path: Path, classes: list[ClassDefinition]) -> None:
    payload = {"classes": [cls.to_dict() for cls in classes]}
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as fp:
        json.dump(payload, fp, indent=2, ensure_ascii=False)


def default_classes() -> list[ClassDefinition]:
    return load_classes(Path(__file__).resolve().parents[2] / "config" / "classes.example.json")
