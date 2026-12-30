"""The firewall between the method and gold: no module of checked_reasons imports cr_eval, directly or by name.

Gold is read only by cr_eval (behind the openings); the method package must not be able to reach it, so a
correction can never rest on a label. Checked on the source with an AST walk, so an import inside a function, a
relative import that climbs out of the package, an importlib call with a literal name, and a string that names
the package or a path into it (for loading a file by its path) are all caught.
"""
from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
PACKAGE = REPO / "checked_reasons"
FORBIDDEN = "cr_eval"


def modules() -> list[Path]:
    return sorted(p for p in PACKAGE.rglob("*.py") if "__pycache__" not in p.parts)


def _resolve_relative(path: Path, level: int, module: str | None) -> str:
    """The absolute dotted name a relative import in `path` refers to."""
    package = list(path.relative_to(REPO).with_suffix("").parts)[:-1]   # a module's package, or an __init__'s
    base = package[:max(len(package) - (level - 1), 0)]
    return ".".join(base + ([module] if module else []))


def imported_names(path: Path) -> list[tuple[int, str]]:
    """(line, dotted module name) of every import and literal dynamic import in a source file."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    out: list[tuple[int, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [(node.lineno, a.name) for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = _resolve_relative(path, node.level, node.module)
            else:
                base = node.module or ""
            out.append((node.lineno, base))
            out += [(node.lineno, f"{base}.{a.name}" if base else a.name) for a in node.names]
        elif isinstance(node, ast.Call):
            fn = node.func
            name = fn.attr if isinstance(fn, ast.Attribute) else fn.id if isinstance(fn, ast.Name) else ""
            if name in ("import_module", "__import__") and node.args:
                arg = node.args[0]
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    out.append((node.lineno, arg.value))
    return out


def _is_forbidden(name: str) -> bool:
    return name == FORBIDDEN or name.startswith(FORBIDDEN + ".")


_NAMED = re.compile(r"(?:^|[/\\])" + re.escape(FORBIDDEN) + r"(?:$|[/\\.])")


def _names_forbidden(text: str) -> bool:
    """A string constant that names the package, a module of it, or a path into it."""
    return bool(_NAMED.search(text.strip()))


def _code_strings(tree: ast.AST) -> list[ast.Constant]:
    """String constants of a module that are not docstrings."""
    docstrings = set()
    for node in ast.walk(tree):
        if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            body = getattr(node, "body", [])
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                docstrings.add(id(body[0].value))
    return [n for n in ast.walk(tree) if isinstance(n, ast.Constant) and isinstance(n.value, str)
            and id(n) not in docstrings]


def test_the_package_has_modules():
    names = {p.name for p in modules()}
    assert {"loop.py", "conditions.py", "critique_only.py", "critic.py", "apply.py"} <= names


@pytest.mark.parametrize("path", modules(), ids=lambda p: p.relative_to(REPO).as_posix())
def test_no_module_imports_cr_eval(path):
    bad = [(line, name) for line, name in imported_names(path) if _is_forbidden(name)]
    assert not bad, f"{path.relative_to(REPO)} imports {bad}"


def test_no_module_names_cr_eval_in_code():
    """A string holding the package name or a path into it, outside docstrings and comments (for example built
    for importlib or for loading a file by its path)."""
    for path in modules():
        for node in _code_strings(ast.parse(path.read_text(encoding="utf-8"))):
            assert not _names_forbidden(node.value), f"{path.name}:{node.lineno} names {node.value!r}"


@pytest.mark.parametrize("source,caught", [
    ("p = 'cr_eval'\n", True),
    ("p = 'cr_eval.reference'\n", True),
    ("p = ROOT / 'cr_eval/reference.py'\n", True),
    ("p = str(ROOT) + '/cr_eval'\n", True),
    ('def f():\n    """Read only by cr_eval."""\n', False),
    ("p = 'cr_evaluation_notes'\n", False),
    ("p = ROOT / 'results/cr_evaluation.json'\n", False),
])
def test_the_string_check_catches_names_and_paths(source, caught):
    found = [n.value for n in _code_strings(ast.parse(source)) if _names_forbidden(n.value)]
    assert bool(found) is caught, (source, found)


# --------------------------------------------------------------------------- the walk itself

def _write(tmp_path: Path, rel: str, text: str) -> Path:
    p = tmp_path / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
    return p


@pytest.mark.parametrize("source", [
    "import cr_eval\n",
    "import cr_eval.reference as r\n",
    "from cr_eval import reference\n",
    "from cr_eval.score import score_item\n",
    "def f():\n    from cr_eval import reference\n    return reference\n",
    "import importlib\nm = importlib.import_module('cr_eval.reference')\n",
    "m = __import__('cr_eval')\n",
])
def test_the_walk_catches_every_form(source, tmp_path):
    p = _write(tmp_path, "checked_reasons/mod.py", source)
    names = [n for _, n in imported_names_at(p, tmp_path)]
    assert any(_is_forbidden(n) for n in names), names


def test_a_relative_import_climbing_out_is_caught(tmp_path):
    p = _write(tmp_path, "checked_reasons/sub/mod.py", "from ...cr_eval import reference\n")
    names = [n for _, n in imported_names_at(p, tmp_path)]
    assert any(_is_forbidden(n) for n in names), names


def test_ordinary_imports_pass(tmp_path):
    p = _write(tmp_path, "checked_reasons/mod.py",
               "from . import config\nfrom .types import Error\nimport json\nfrom checked_reasons import llm\n")
    names = [n for _, n in imported_names_at(p, tmp_path)]
    assert not any(_is_forbidden(n) for n in names)
    assert "checked_reasons.config" in names and "checked_reasons.types" in names


def imported_names_at(path: Path, root: Path) -> list[tuple[int, str]]:
    """imported_names with relative imports resolved against another root (for the walk's own tests)."""
    global REPO
    saved = REPO
    REPO = root
    try:
        return imported_names(path)
    finally:
        REPO = saved
