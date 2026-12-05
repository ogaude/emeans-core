"""API.md stays in step with the code: every public name, every signature, every run report key."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import re
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import emeans_core
from emeans_core import _backend

DOC = (Path(__file__).resolve().parents[1] / "API.md").read_text(encoding="utf-8")
SECTION = re.compile(r"^### `([^`]+)`\n(.*?)(?=^### |^## |\Z)", re.MULTILINE | re.DOTALL)
SECTIONS = {m.group(1): m.group(2) for m in SECTION.finditer(DOC)}


def _documented_signature(name: str) -> ast.arguments | None:
    block = re.search(r"```python\n(.*?)\n```", SECTIONS[name], re.DOTALL)
    if block is None:
        return None
    line = block.group(1).strip()
    assert line.startswith(name + "("), f"{name}: the signature block shows {line[:40]!r}"
    tree = ast.parse(f"def {line}: pass")
    func = tree.body[0]
    assert isinstance(func, ast.FunctionDef)
    return func.args


def _value(node: ast.expr) -> Any:
    try:
        return ast.literal_eval(node)
    except ValueError:  # np.float32 and the like
        return ast.unparse(node)


def _code_value(value: Any) -> Any:
    if isinstance(value, type) and issubclass(value, np.generic):
        return f"np.{value.__name__}"
    return value


def test_every_public_name_is_documented() -> None:
    missing = [name for name in emeans_core.__all__ if name not in SECTIONS]
    assert missing == []


@pytest.mark.parametrize(
    "name", [n for n in emeans_core.__all__ if n in SECTIONS and "```python" in SECTIONS.get(n, "")]
)
def test_documented_signatures_match_the_code(name: str) -> None:
    args = _documented_signature(name)
    assert args is not None
    obj = getattr(emeans_core, name)
    params = [p for p in inspect.signature(obj).parameters.values() if not p.name.startswith("_")]
    positional = args.posonlyargs + args.args
    doc_params = [(a.arg, inspect.Parameter.POSITIONAL_OR_KEYWORD) for a in positional]
    doc_params += [(a.arg, inspect.Parameter.KEYWORD_ONLY) for a in args.kwonlyargs]
    if args.vararg is not None:
        doc_params.insert(len(positional), (args.vararg.arg, inspect.Parameter.VAR_POSITIONAL))
    if args.kwarg is not None:
        doc_params.append((args.kwarg.arg, inspect.Parameter.VAR_KEYWORD))
    assert doc_params == [(p.name, p.kind) for p in params], f"{name}: parameter names or kinds differ"
    doc_defaults: dict[str, Any] = {}
    for a, d in zip(positional[len(positional) - len(args.defaults) :], args.defaults, strict=True):
        doc_defaults[a.arg] = _value(d)
    for a, d in zip(args.kwonlyargs, args.kw_defaults, strict=True):
        if d is not None:
            doc_defaults[a.arg] = _value(d)
    code_defaults = {p.name: _code_value(p.default) for p in params if p.default is not inspect.Parameter.empty}
    assert doc_defaults == code_defaults, f"{name}: defaults differ"


@pytest.mark.parametrize("name", [n for n in emeans_core.__all__ if dataclasses.is_dataclass(getattr(emeans_core, n))])
def test_every_dataclass_field_is_documented(name: str) -> None:
    fields = [f.name for f in dataclasses.fields(getattr(emeans_core, name))]
    missing = [f for f in fields if f"`{f}`" not in SECTIONS[name]]
    assert missing == [], f"{name}: fields not described"


def test_the_run_report_lists_every_key() -> None:
    report = DOC.split("### Run report", 1)[1].split("\n### ", 1)[0]
    missing = [key for key in _backend.INFO_KEYS if f"`{key}`" not in report]
    assert missing == []


def test_the_defaults_quoted_in_prose_match_the_code() -> None:
    quoted = re.match(r"`([^`]+)`", SECTIONS["DEFAULT_GPU_THRESHOLD"].strip())
    assert quoted is not None and float(quoted.group(1)) == emeans_core.DEFAULT_GPU_THRESHOLD
    assert f'`"{emeans_core.__version__}"`' in SECTIONS["__version__"]
    assert f"`{_backend.CENTER_SAMPLE_ROWS:,}`".replace("`", "") in SECTIONS["fit"]
