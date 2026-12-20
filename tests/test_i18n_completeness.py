import ast
import unittest
from pathlib import Path

from annotator import i18n
from rootstats.img.preprocessing import available_preprocessing


class I18nCompletenessTests(unittest.TestCase):
    def test_ui_literal_translation_keys_exist_in_all_languages(self) -> None:
        ui_dir = Path(__file__).parents[1] / "src" / "annotator" / "ui"
        keys: set[str] = set()
        for source_path in (
            ui_dir / "main_window.py",
            ui_dir / "model_settings.py",
            ui_dir / "preprocessing_settings.py",
            ui_dir / "registration_tool.py",
            ui_dir / "registration_preview.py",
            ui_dir / "training_resources.py",
        ):
            tree = ast.parse(source_path.read_text(encoding="utf-8"))
            keys.update(
                node.args[0].value
                for node in ast.walk(tree)
                if isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "tr"
                and node.args
                and isinstance(node.args[0], ast.Constant)
                and isinstance(node.args[0].value, str)
            )

        for language, messages in i18n._MESSAGES.items():
            with self.subTest(language=language):
                self.assertEqual(keys - messages.keys(), set())

    def test_preprocessing_dynamic_translation_keys_exist_in_all_languages(self) -> None:
        keys: set[str] = set()
        for descriptor in available_preprocessing():
            keys.add(f"preprocessing_{descriptor.name}")
            keys.add(f"tooltip_preprocessing_{descriptor.name}")
            for option in descriptor.options:
                keys.add(f"preprocessing_option_{option.name}")
                keys.add(f"tooltip_preprocessing_option_{option.name}")

        for language, messages in i18n._MESSAGES.items():
            with self.subTest(language=language):
                self.assertEqual(keys - messages.keys(), set())


if __name__ == "__main__":
    unittest.main()
