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
    rows = np.ascontiguousarray(x)  # every layout gives the C-contiguous copy's result
    want = np.concatenate([_whole_matrix(rows[c : c + _vectors._CHUNK]) for c in range(0, n, _vectors._CHUNK)])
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


def _exact(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return x64 / np.linalg.norm(x64, axis=1, keepdims=True)


def _within_two_roundings(got: np.ndarray, exact: np.ndarray) -> bool:
    """One over the norm and the product are each rounded to FP32 once: 2^-24 of the value each."""
    return bool((np.abs(got - exact) <= 1.01 * 2.0**-23 * np.abs(exact)).all())


@pytest.mark.parametrize("d", [3, 384, 768, 3072])
def test_direct_normalisation_is_closer_to_the_exact_result(d: int) -> None:
    rng = np.random.default_rng(d)
    x = (rng.standard_normal((2000, d)) * rng.uniform(1e-3, 1e3, (2000, 1))).astype(np.float32)
    direct = _vectors.l2_normalize(x, method="direct")
    scaled = _vectors.l2_normalize(x)
    assert direct.dtype == np.float32 and direct.flags.c_contiguous
    exact = _exact(x)
    assert np.abs(direct - exact).max() <= np.abs(scaled - exact).max()
    assert _within_two_roundings(direct, exact)
    assert np.abs(np.linalg.norm(direct.astype(np.float64), axis=1) - 1).max() < 1e-7


def test_direct_normalisation_scales_rows_out_of_its_range() -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((9, 16)).astype(np.float32)
    x[1] *= np.float32(1e-38)  # subnormal entries: one over the norm leaves the FP32 range
    x[2] = 0
    x[2, 5] = np.float32(1e-45)  # the smallest subnormal
    x[3] *= np.float32(1e37)  # one over the norm would be subnormal
    x[4] = np.float32(3e38)  # its squares overflow FP32
    x[5] = 0
    x[6, 0] = np.nan
    x[7, 3] = np.inf
    with np.errstate(invalid="ignore"):
        direct = _vectors.l2_normalize(x, method="direct", zero_rows="keep")
        scaled = _vectors.l2_normalize(x, zero_rows="keep")
    for row in (1, 2, 3, 4, 5, 6, 7):  # the scaled path, bit for bit
        np.testing.assert_array_equal(direct[row], scaled[row], err_msg=str(row))
    assert _within_two_roundings(direct[[0, 8]], _exact(x[[0, 8]]))
    assert np.isfinite(direct[[0, 1, 2, 3, 4, 5, 8]]).all()
    with pytest.raises(ValueError, match=r"all-zero embedding\(s\) at document index\(es\) \[5\]"):
        _vectors.l2_normalize(x[:6], method="direct")


@pytest.mark.parametrize("values", [7, 1 << 18])
def test_direct_normalisation_does_not_depend_on_the_blocks(values: int, monkeypatch: pytest.MonkeyPatch) -> None:
    x = np.random.default_rng(0).standard_normal((3000, 384)).astype(np.float32)
    x[[10, 2999]] = 0
    whole = _vectors.l2_normalize(x, method="direct", zero_rows="keep")
    monkeypatch.setattr(_vectors, "_NORMALIZE_VALUES", values)
    assert np.array_equal(_vectors.l2_normalize(x, method="direct", zero_rows="keep"), whole)


def test_direct_normalisation_arguments() -> None:
    x = np.ones((2, 3), dtype=np.float32)
    with pytest.raises(ValueError, match="method must be one of"):
        _vectors.l2_normalize(x, method="fast")
    with pytest.raises(ValueError, match="float32 arithmetic only"):
        _vectors.l2_normalize(x, method="direct", dtype=np.float64)


@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_reused_buffers_give_numpys_own_results(dtype: type) -> None:
    # The scaled method works in buffers reused by every block (faster: no new pages per block); its
    # results must stay those of numpy's allocating operations, bit for bit (the parity with
    # emeans-langchain 0.1.1 depends on it).
    rng = np.random.default_rng(11)
    x = rng.standard_normal((5000, 333)).astype(dtype) * rng.uniform(1e-3, 1e3, (5000, 1)).astype(dtype)
    x[::17] = 0
    x[1::13] *= 1e30
    got = _vectors.l2_normalize(x, dtype=dtype, zero_rows="keep")
    step = max(1, _vectors._NORMALIZE_VALUES // x.shape[1])
    want = np.concatenate(
        [_vectors._scaled(x[c0 : c0 + step], np.arange(c0, c0 + step), "keep", []) for c0 in range(0, len(x), step)]
    ).astype(np.float32)
    np.testing.assert_array_equal(got.view(np.uint32), want.view(np.uint32))


@pytest.mark.parametrize(("method", "dtype"), [("scaled", np.float32), ("scaled", np.float64), ("direct", np.float32)])
def test_result_does_not_depend_on_the_layout(method: str, dtype: type) -> None:
    rng = np.random.default_rng(0)
    for d in (1, 7, 64, 1536):
        wide = rng.standard_normal((700, 2 * d)).astype(np.float32)
        wide[3] = 0
        wide[5] *= np.float32(1e-35)  # the direct method's scaled path
        for x in (np.asfortranarray(wide[:, :d]), wide[:, ::2], wide[::-1, :d], np.asfortranarray(wide)[10:90, :d]):
            before = x.copy()
            want = _vectors.l2_normalize(np.ascontiguousarray(x), method=method, dtype=dtype, zero_rows="keep")
            got = _vectors.l2_normalize(x, method=method, dtype=dtype, zero_rows="keep")
            assert np.array_equal(got.view(np.uint32), want.view(np.uint32))
            assert np.array_equal(x, before)


def test_fortran_ordered_long_rows_have_accurate_norms() -> None:
    x = np.asfortranarray(np.random.default_rng(0).standard_normal((500, 3072)).astype(np.float32))
    assert np.abs(np.linalg.norm(_vectors.l2_normalize(x).astype(np.float64), axis=1) - 1).max() < 4e-7
