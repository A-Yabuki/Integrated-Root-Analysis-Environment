import json

import numpy as np

from annotator.classes import ClassDefinition
from annotator.script_plugins import ScriptPluginRegistry, create_invocation


def _classes() -> list[ClassDefinition]:
    return [
        ClassDefinition(id=0, name="background", value=0, weight=1, ignore=False, color="#000000"),
        ClassDefinition(id=1, name="object", value=2, weight=1, ignore=False, color="#FFFFFF"),
    ]


def test_registered_script_is_persisted(tmp_path) -> None:
    script_path = tmp_path / "plugin.py"
    script_path.write_text("print('plugin')\n", encoding="utf-8")

    registry = ScriptPluginRegistry(tmp_path / "config")
    registered = registry.register(script_path)

    assert registry.list_plugins() == [registered]


def test_script_output_mask_is_validated_and_loaded(tmp_path) -> None:
    script_path = tmp_path / "plugin.py"
    script_path.write_text("print('plugin')\n", encoding="utf-8")
    plugin = ScriptPluginRegistry(tmp_path / "config").register(script_path)
    mask = np.zeros((4, 5), dtype=np.uint8)

    invocation = create_invocation(
        plugin,
        image_path=tmp_path / "image.png",
        label_path=tmp_path / "label.png",
        mask=mask,
        classes=_classes(),
    )
    output = np.full(mask.shape, 2, dtype=np.uint8)
    np.save(invocation.output_mask_path, output, allow_pickle=False)
    invocation.output_result_path.write_text(json.dumps({"message": "done"}), encoding="utf-8")

    result = invocation.collect_result()

    assert result.message == "done"
    assert np.array_equal(result.mask, output)
