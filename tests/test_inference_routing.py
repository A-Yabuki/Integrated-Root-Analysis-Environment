"""Architecture checks for annotation-tool inference routing."""

from __future__ import annotations

import ast
from pathlib import Path


def test_main_window_routes_predictions_through_the_shared_cache_method() -> None:
    """Ensure UI workflows cannot bypass shared preprocessing and caching."""
    source_path = Path(__file__).parents[1] / "src" / "annotator" / "ui" / "main_window.py"
    tree = ast.parse(source_path.read_text(encoding="utf-8"))
    enclosing_functions: list[str] = []
    direct_callers: list[str] = []

    class Visitor(ast.NodeVisitor):
        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            enclosing_functions.append(node.name)
            self.generic_visit(node)
            enclosing_functions.pop()

        def visit_Call(self, node: ast.Call) -> None:
            if isinstance(node.func, ast.Attribute) and node.func.attr == "predict_result":
                direct_callers.append(enclosing_functions[-1] if enclosing_functions else "<module>")
            self.generic_visit(node)

    Visitor().visit(tree)

    assert direct_callers == ["_prediction_result_for_entry"]
