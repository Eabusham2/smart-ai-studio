"""The opt-in EAGLE-4 guide must reach every desktop source bundle."""
import ast
from pathlib import Path

import pytest


ROOT = Path(__file__).resolve().parents[2]


def source_bundle_items(function_name):
    """Read the actual copy-loop inputs without invoking native build tools."""
    tree = ast.parse((ROOT / "build_app.py").read_text(encoding="utf-8"))
    constants = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and isinstance(node.value, (ast.Tuple, ast.List)):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    constants[target.id] = ast.literal_eval(node.value)
    function = next(node for node in tree.body
                    if isinstance(node, ast.FunctionDef) and node.name == function_name)
    for node in ast.walk(function):
        if not (isinstance(node, ast.For) and isinstance(node.target, ast.Name)
                and node.target.id == "item" and isinstance(node.iter, ast.List)):
            continue
        items = []
        for item in node.iter.elts:
            if isinstance(item, ast.Starred) and isinstance(item.value, ast.Name):
                items.extend(constants[item.value.id])
            else:
                items.append(ast.literal_eval(item))
        if "app_gui.py" in items:
            return items
    raise AssertionError("No application source copy loop found")


@pytest.mark.parametrize("builder", [
    "create_macos_bundle", "create_windows_bundle", "create_linux_bundle",
])
def test_eagle4_documentation_is_shipped_with_existing_engines(builder):
    items = source_bundle_items(builder)
    assert "docs/eagle4-acceleration.md" in items
    assert {"core", "config", "docs/ternary-speedups.md", "docs/bonsai25-models.md"} <= set(items)
    assert (ROOT / "docs/eagle4-acceleration.md").is_file()
