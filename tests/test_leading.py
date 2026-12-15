"""The cheaper first comparison of ``connected_pairs`` on the CPU: same pairs and groups, whatever the data."""

from __future__ import annotations

import tracemalloc
from typing import Any

import numpy as np
import pytest

from emeans_core import _leading, _pairs, connected_pairs, l2_normalize
from emeans_core._blocks import BlockSimilarities
from emeans_core._vectors import EXACT_VALUES


def _pairs_near(rng: np.random.Generator, n: int, d: int, cut: float) -> np.ndarray:
    """Rows in pairs whose cosine is within 1e-5 of ``cut``."""
    a = rng.standard_normal((n // 2, d))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = rng.standard_normal(a.shape)
    b -= (a * b).sum(axis=1, keepdims=True) * a
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    c = np.clip(cut + rng.uniform(-1e-5, 1e-5, (n // 2, 1)), -1, 1)
    return np.concatenate([a, c * a + np.sqrt(1 - c * c) * b])


def _data(kind: str, n: int, d: int, cut: float) -> np.ndarray:
    rng = np.random.default_rng(3)
    x = _pairs_near(rng, n, d, cut)
    if kind == "uneven":
        x = x * np.logspace(0, -4, d)
    elif kind == "flat":  # in as many directions as the bound keeps: nothing is left out but rounding
        basis = np.linalg.qr(rng.standard_normal((d, 16)))[0]
        x = _pairs_near(rng, n, 16, cut) @ basis.T + 1e-7 * rng.standard_normal((n, d))
    elif kind == "copies":
        x[n // 4 : n // 2] = x[: n // 4]
        x[-n // 8 :] = -x[: n // 8]
    return l2_normalize(x.astype(np.float32))


@pytest.fixture
def small(monkeypatch: pytest.MonkeyPatch) -> pytest.MonkeyPatch:
    """Sizes that use the bound on small inputs, in many blocks."""
    monkeypatch.setattr(_leading, "DIRECTIONS", 16)
    monkeypatch.setattr(_leading, "MIN_ROWS", 100)
    monkeypatch.setattr(_leading, "_TILE", 100)
    monkeypatch.setattr(_pairs, "_MAX_ELEMENTS", 1 << 16)
    return monkeypatch


def _without(x: np.ndarray, cut: float, **kw: Any) -> _pairs.PairGroups:
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(_pairs, "worthwhile", lambda n, d: False)
        return connected_pairs(x, cut, device="cpu", list_pairs_up_to=None, **kw)


def _watch(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
    """Per group of blocks, whether the bound decided it."""
    used: list[bool] = []
    real = _leading.LeadingBound.pairs

    def pairs(self: _leading.LeadingBound, rows: np.ndarray, cols: np.ndarray) -> Any:
        out = real(self, rows, cols)
        used.append(out is not None)
        return out

    monkeypatch.setattr(_leading.LeadingBound, "pairs", pairs)
    return used


def _same(got: _pairs.PairGroups, expected: _pairs.PairGroups) -> None:
    np.testing.assert_array_equal(got.group, expected.group)
    assert (got.pair_count, got.comparisons) == (expected.pair_count, expected.comparisons)
    for side in (0, 1):
        np.testing.assert_array_equal(got.pairs[side], expected.pairs[side])
    for a, b in ((got.pairs[2], expected.pairs[2]), (got.highest, expected.highest), (got.lowest, expected.lowest)):
        np.testing.assert_allclose(a, b, rtol=0, atol=2e-6)


@pytest.mark.parametrize("unit_rows", [False, True])
@pytest.mark.parametrize("cut", [0.5, 0.92, 0.99])
@pytest.mark.parametrize("kind", ["even", "uneven", "flat", "copies"])
def test_no_pair_is_lost(small: pytest.MonkeyPatch, kind: str, cut: float, unit_rows: bool) -> None:
    small.setattr(_leading, "_LEFT", 1.0)  # never given back to the full product
    x = _data(kind, 1000, 64, cut)
    if unit_rows:  # norms as far from 1 as accepted
        x *= 1 + np.random.default_rng(0).uniform(-8e-7, 8e-7, (len(x), 1)).astype(np.float32)
    used = _watch(small)
    got = connected_pairs(x, cut, device="cpu", list_pairs_up_to=None, unit_rows=unit_rows)
    assert len(used) > 3
    assert all(used)
    assert got.pair_count > 0
    _same(got, _without(x, cut, unit_rows=unit_rows))


def test_the_bound_is_never_below_the_product() -> None:
    for kind in ("even", "uneven", "flat", "copies"):
        x = _data(kind, 600, 512, 0.9)
        rows = np.arange(len(x))
        directions = _leading._directions(x, rows, np.random.default_rng(0))
        np.testing.assert_allclose(directions.T @ directions, np.eye(_leading.DIRECTIONS), atol=1e-12)
        h = _leading._describe(x, rows, directions).astype(np.float64)
        exact = x.astype(np.float64) @ x.astype(np.float64).T
        assert (h @ h.T - exact).min() > -1e-6


def test_useless_bound_gives_the_same_bits_as_without(small: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(0)
    x = l2_normalize((1 + 0.1 * rng.standard_normal((800, 64))).astype(np.float32))  # one pile
    used = _watch(small)
    got, expected = connected_pairs(x, 0.9, device="cpu", list_pairs_up_to=None), _without(x, 0.9)
    assert used
    assert not any(used)
    for name in ("group", "highest", "partner", "lowest"):
        np.testing.assert_array_equal(getattr(got, name), getattr(expected, name))
    np.testing.assert_array_equal(got.pairs[2], expected.pairs[2])


def test_blocks_with_many_pairs_go_back_to_the_full_product(small: pytest.MonkeyPatch) -> None:
    """A pile the trial misses: its blocks are given back, the others are not, and the result is the same."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((3000, 16)) @ np.linalg.qr(rng.standard_normal((64, 16)))[0].T
    x[:120] = x[0] + 0.02 * rng.standard_normal((120, 64))
    x = l2_normalize(x.astype(np.float32))
    used = _watch(small)
    got = connected_pairs(x, 0.9, device="cpu", list_pairs_up_to=None)
    assert any(used)
    assert not all(used)
    _same(got, _without(x, 0.9))


def test_zero_rows_are_kept_apart(small: pytest.MonkeyPatch) -> None:
    x = _data("even", 600, 64, 0.95)
    x[[0, 5, 599]] = 0
    used = _watch(small)
    got = connected_pairs(x, 0.9, device="cpu", list_pairs_up_to=None, zero_rows="keep")
    assert any(used)
    assert np.isnan(got.highest[[0, 5, 599]]).all()
    _same(got, _without(x, 0.9, zero_rows="keep"))


def test_only_large_calls_on_all_pairs_use_it(small: pytest.MonkeyPatch) -> None:
    x = _data("even", 600, 64, 0.95)
    used = _watch(small)
    labels = np.arange(600) % 3
    connected_pairs(x, 0.9, device="cpu", blocking=(labels, x[:3]))
    connected_pairs(x, 0.9, device="cpu", types=[str(v) for v in labels])
    connected_pairs(x[:99], 0.9, device="cpu")
    connected_pairs(x[:, :32], 0.9, device="cpu")  # not more than twice the directions
    assert not used
    connected_pairs(x, 0.9, device="cpu")
    assert used


def test_limits() -> None:
    assert _leading.worthwhile(10_000, 768)
    assert not _leading.worthwhile(9_999, 768)
    assert not _leading.worthwhile(10_000, 384)


def test_not_used_on_the_gpu_path(small: pytest.MonkeyPatch) -> None:
    """The sink asks for the bound only when the similarities are computed with numpy."""
    x = _data("even", 200, 64, 0.9)
    zeros = np.zeros(200, dtype=np.int64)
    stats = _pairs._PairStats(x, np.float32(0.9), zeros, zeros[:, None], None, np.arange(200))
    sims = BlockSimilarities(x, 0.9)
    sims.torch = object()
    with pytest.raises(AttributeError):  # goes straight to the product, which this stand-in lacks
        stats.add_block(sims, np.arange(200)[None], np.arange(200)[None])
    assert stats.bound is None


def test_padding_is_no_row(small: pytest.MonkeyPatch) -> None:
    """Padding reads no row: row 0, which every other row is close to here, must not appear for it."""
    small.setattr(_leading, "_LEFT", 1.0)
    rng = np.random.default_rng(0)
    x = l2_normalize((1 + 0.01 * rng.standard_normal((200, 64))).astype(np.float32))
    found = _leading.LeadingBound(x, np.arange(200), 0.9).pairs(
        np.array([[3, 4, -1], [7, 8, 9]]), np.array([[4, 5, 6], [9, -1, -1]])
    )
    assert found is not None
    i, j, _ = found
    assert sorted(zip(i.tolist(), j.tolist(), strict=True)) == [(3, 4), (3, 5), (3, 6), (4, 5), (4, 6), (7, 9), (8, 9)]


def test_zero_rows_are_neither_sampled_nor_described(small: pytest.MonkeyPatch) -> None:
    """Mostly zero rows: they would make any bound look useful, and cost memory for nothing."""
    rows = np.sort(np.random.default_rng(0).permutation(5000)[:600])
    x = np.zeros((5000, 64), dtype=np.float32)
    x[rows] = _data("flat", 600, 64, 0.95)
    seen: list[_leading.LeadingBound] = []
    real = _leading.LeadingBound.pairs
    small.setattr(_leading.LeadingBound, "pairs", lambda self, r, c: (seen.append(self), real(self, r, c))[1])
    got = connected_pairs(x, 0.9, device="cpu", list_pairs_up_to=None, zero_rows="keep")
    assert seen[0].described is not None
    assert len(seen[0].described) == 600
    assert got.pair_count > 0
    _same(got, _without(x, 0.9, zero_rows="keep"))
    seen.clear()  # a pile: the bound is useless, however many zero rows there are
    x[rows] = l2_normalize((1 + 0.1 * np.random.default_rng(0).standard_normal((600, 64))).astype(np.float32))
    connected_pairs(x, 0.9, device="cpu", zero_rows="keep")
    assert seen[0].described is None


@pytest.mark.parametrize("where", ["_directions", "_describe", "pairs"])
@pytest.mark.parametrize("error", [MemoryError, np.linalg.LinAlgError])
def test_a_bound_that_fails_leaves_the_full_product(
    small: pytest.MonkeyPatch, where: str, error: type[Exception]
) -> None:
    x = _data("even", 600, 64, 0.95)
    calls: list[int] = []

    def fail(*args: Any) -> Any:
        calls.append(1)
        raise error("no")

    small.setattr(_leading.LeadingBound if where == "pairs" else _leading, where, fail)
    got = connected_pairs(x, 0.9, device="cpu", list_pairs_up_to=None)
    assert calls == [1]  # not tried again
    expected = _without(x, 0.9)
    _same(got, expected)
    np.testing.assert_array_equal(got.pairs[2], expected.pairs[2])


def test_describing_wide_rows_takes_bounded_steps() -> None:
    """The float64 copies follow ``EXACT_VALUES``, not the dimension."""
    d = 4096
    x = np.ones((6000, d), dtype=np.float32) / 64
    directions = np.linalg.qr(np.random.default_rng(0).standard_normal((d, 8)))[0]
    tracemalloc.start()
    try:
        _leading._describe(x, np.arange(len(x)), directions)
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert peak < 2.5 * 8 * EXACT_VALUES  # two steps at most at a time; all the rows take 5.9 times one
