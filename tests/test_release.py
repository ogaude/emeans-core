"""The files that name the current version agree: a release that forgets one of them fails here.

These tests check that the version is there, not that the text about it is complete."""

from __future__ import annotations

import re
import tomllib
from itertools import pairwise
from pathlib import Path

import pytest

from emeans_core import __version__

ROOT = Path(__file__).resolve().parents[1]
REPO = "https://github.com/ogaude/emeans-core"


def _read(name: str) -> str:
    path = ROOT / name
    if not path.exists():  # uv.lock is not in the source distribution
        pytest.skip(f"{name} not present")
    return path.read_text(encoding="utf-8")


def _released() -> list[str]:
    """The versions of the CHANGELOG sections, newest first."""
    return re.findall(r"^## \[(\d+\.\d+\.\d+)\]", _read("CHANGELOG.md"), re.MULTILINE)


def test_the_package_and_the_lock_file_have_the_same_version() -> None:
    assert tomllib.loads(_read("pyproject.toml"))["project"]["version"] == __version__
    packages = tomllib.loads(_read("uv.lock"))["package"]
    assert [p["version"] for p in packages if p["name"] == "emeans-core"] == [__version__]


def test_the_newest_changelog_section_is_this_version() -> None:
    headings = re.findall(r"^## (.*)$", _read("CHANGELOG.md"), re.MULTILINE)
    assert headings[0] == "[Unreleased]"
    assert re.fullmatch(rf"\[{re.escape(__version__)}\] - \d{{4}}-\d{{2}}-\d{{2}}", headings[1]), headings[1]


def test_every_changelog_section_links_to_its_changes() -> None:
    versions = _released()
    links = dict(re.findall(r"^\[([^\]]+)\]: (\S+)$", _read("CHANGELOG.md"), re.MULTILINE))
    expected = {"Unreleased": f"{REPO}/compare/v{versions[0]}...HEAD"}
    expected |= {new: f"{REPO}/compare/v{old}...v{new}" for new, old in pairwise(versions)}
    expected[versions[-1]] = f"{REPO}/releases/tag/v{versions[-1]}"
    assert links == expected


def test_the_readme_status_line_has_this_version() -> None:
    assert re.findall(r"^Status: \w+ \(([^)]+)\)", _read("README.md"), re.MULTILINE) == [__version__]


def test_the_readme_version_table_has_every_release_of_this_minor_version() -> None:
    """One row per release after ``x.y.0``, oldest first: what a user gets by raising the floor to it."""
    section = _read("README.md").split("\n### Versioning\n", 1)[1].split("\n## ", 1)[0]
    rows = re.findall(r"^\| `>=(\d+\.\d+\.\d+)` \| \S", section, re.MULTILINE)
    minor = __version__.rsplit(".", 1)[0]
    assert rows == [v for v in reversed(_released()) if v.startswith(minor + ".") and v != f"{minor}.0"]


def test_the_parity_recipe_pins_the_locked_versions() -> None:
    pins = dict(re.findall(r'"(numpy|faiss-cpu)==([^"]+)"', _read("CONTRIBUTING.md")))
    assert set(pins) == {"numpy", "faiss-cpu"}
    for name, version in pins.items():  # numpy has one version per range of Python versions: the newest is pinned
        locked = [p["version"] for p in tomllib.loads(_read("uv.lock"))["package"] if p["name"] == name]
        assert version == max(locked, key=lambda v: tuple(map(int, v.split("."))))
