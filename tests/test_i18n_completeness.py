import ast
import unittest
from pathlib import Path

from annotator import i18n


class I18nCompletenessTests(unittest.TestCase):
    def test_main_window_literal_translation_keys_exist_in_all_languages(self) -> None:
        source_path = Path(__file__).parents[1] / "src" / "annotator" / "ui" / "main_window.py"
        tree = ast.parse(source_path.read_text(encoding="utf-8"))
        keys = {
            node.args[0].value
            for node in ast.walk(tree)
            if isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "tr"
            and node.args
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
        }

        for language, messages in i18n._MESSAGES.items():
            with self.subTest(language=language):
                self.assertEqual(keys - messages.keys(), set())


if __name__ == "__main__":
    unittest.main()
