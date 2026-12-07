from __future__ import annotations

import numpy as np
import pytest

from emeans_core import _vectors


def _whole_matrix(x: np.ndarray) -> np.ndarray:
    """The unchunked formula: scale by the row maximum, then divide by the row norm."""
    peak = np.max(np.abs(x), axis=1, keepdims=True)
    scaled = x / peak
    return (scaled / np.linalg.norm(scaled, axis=1, keepdims=True)).astype(np.float32)


@pytest.mark.parametrize("scale", [1.0, 1e-30, 1e30])
def test_chunked_normalisation_is_bit_identical(scale: float, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_vectors, "_CHUNK", 7)  # many chunks and a partial last one
    x = (np.random.default_rng(0).standard_normal((50, 9)) * scale).astype(np.float32)
    got = _vectors.l2_normalize(x)
    assert got.dtype == np.float32 and got.flags.c_contiguous
    assert np.array_equal(got, _whole_matrix(x))


def test_zero_rows_in_later_chunks_are_all_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_vectors, "_CHUNK", 4)
    x = np.ones((12, 3), dtype=np.float32)
    x[[2, 5, 11]] = 0
    with pytest.raises(ValueError, match=r"\[2, 5, 11\]"):
        _vectors.l2_normalize(x)


def test_non_finite_rows_in_later_chunks_are_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_vectors, "_CHUNK", 4)
    rows = [[1.0, 2.0]] * 10
    rows[9] = [float("nan"), 1.0]
    with pytest.raises(ValueError, match=r"\[9\]"):
        _vectors.as_matrix(rows)


@pytest.mark.parametrize("layout", ["C", "F", "strided"])
@pytest.mark.parametrize("shape", [(40_000, 9), (700, 768), (3, 300_000)])
def test_small_blocks_are_bit_identical(shape: tuple[int, int], layout: str) -> None:
    n, d = shape
    if layout == "strided":
        x = np.random.default_rng(0).standard_normal((n, 2 * d), dtype=np.float32)[:, ::2]
    else:
        x = np.asarray(np.random.default_rng(0).standard_normal(shape, dtype=np.float32), order=layout)
    want = np.concatenate([_whole_matrix(x[c : c + _vectors._CHUNK]) for c in range(0, n, _vectors._CHUNK)])
    assert np.array_equal(_vectors.l2_normalize(x), want)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_zero_rows_can_be_kept(monkeypatch: pytest.MonkeyPatch, dtype: type) -> None:
    monkeypatch.setattr(_vectors, "_CHUNK", 4)
    x = np.random.default_rng(0).standard_normal((12, 3)).astype(np.float32)
    zero = [2, 5, 11]
    rest = np.setdiff1d(np.arange(12), zero)
    x[zero] = 0
    with np.errstate(all="raise"):  # no 0 / 0 on the way
        out = _vectors.l2_normalize(x, dtype=dtype, zero_rows="keep")
    assert not out[zero].any()
    assert np.array_equal(out[rest], _vectors.l2_normalize(x[rest], dtype=dtype))
    with pytest.raises(ValueError, match="zero_rows must be one of"):
        _vectors.l2_normalize(x, zero_rows="drop")


@pytest.mark.parametrize("shape", [(), (8,), (2, 3, 4), (3, 0)])
def test_input_that_is_not_2d_is_named(shape: tuple[int, ...]) -> None:
    x = np.ones(shape, dtype=np.float32)
    for call in (_vectors.l2_normalize, lambda v: _vectors.prepare(v, True)):
        with pytest.raises(ValueError, match="must be a 2-D matrix of non-empty rows, got shape"):
            call(x)
    assert _vectors.l2_normalize(np.zeros(0, dtype=np.float32)).size == 0  # no rows: still fine
