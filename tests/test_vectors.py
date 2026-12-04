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
