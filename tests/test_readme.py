"""Every Python block of README.md runs, in order, and prints what the following ``text`` block shows."""

from __future__ import annotations

import contextlib
import io
import re
from pathlib import Path

import pytest

README = Path(__file__).resolve().parents[1] / "README.md"
BLOCK = re.compile(r"```(\w+)\n(.*?)```", re.DOTALL)


def _blocks() -> list[tuple[str, str]]:
    return [(lang, body) for lang, body in BLOCK.findall(README.read_text(encoding="utf-8"))]


def test_readme_python_blocks_print_what_they_claim() -> None:
    if not README.exists():
        pytest.skip("README.md not present")
    blocks = _blocks()
    namespace: dict[str, object] = {"__name__": "readme"}
    checked = 0
    for i, (lang, body) in enumerate(blocks):
        if lang != "python":
            continue
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            exec(compile(body, f"README.md block {i}", "exec"), namespace)
        expected = blocks[i + 1][1] if i + 1 < len(blocks) and blocks[i + 1][0] == "text" else None
        if expected is not None:
            assert out.getvalue() == expected, f"README block {i} printed:\n{out.getvalue()}"
            checked += 1
    assert checked == 4
