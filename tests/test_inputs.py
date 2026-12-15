"""Non-finite and malformed inputs raise ValueError in every public entry point."""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from emeans_core import (
    EmbeddingCache,
    as_matrix,
    dedup,
    fit,
    l2_normalize,
    make_assigner,
    match_external,
    nearest_centroids,
    prepare,
)
from tests.conftest import blobs


def _with_nan(x: np.ndarray, row: int = 3) -> np.ndarray:
    y = x.copy()
    y[row, 1] = np.nan
    return y


def test_match_external_rejects_non_finite_candidates() -> None:
    # A NaN candidate used to win argmax and hide a real match (similarity 0.99995).
    x = np.array([[1.0, 0.0, 0.0]], dtype=np.float32)
    candidates = [np.array([[1.0, 0.01, 0.0], [np.nan, 0.0, 0.0]], dtype=np.float32)]
    with pytest.raises(ValueError, match=r"row 0 has candidate vectors with NaN or infinite values at \[1\]"):
        match_external(x, candidates, [["a", "b"]], 0.9)


def test_fit_rejects_non_finite_rows() -> None:
    x = prepare(blobs(4, 25), True)
    with pytest.raises(ValueError, match=r"x contains NaN or infinite values at row\(s\) \[3\]"):
        fit(_with_nan(x), 4, spherical=True)
    x[7, 0] = np.inf
    with pytest.raises(ValueError, match=r"\[7\]"):
        fit(x, 4, spherical=False, init="sample")


def test_nearest_centroids_rejects_non_finite_or_mismatched_inputs() -> None:
    x = prepare(blobs(4, 25), True)
    with pytest.raises(ValueError, match=r"x contains NaN.*\[3\]"):
        nearest_centroids(_with_nan(x), x[:4])
    with pytest.raises(ValueError, match="centroids contains NaN"):
        nearest_centroids(x, _with_nan(x[:4], row=0))
    with pytest.raises(ValueError, match="dimension"):
        nearest_centroids(x[:, :-1], x[:4], metric="l2")
    rows = [list(r) for r in _with_nan(x)]  # a sequence of rows is checked too
    with pytest.raises(ValueError, match=r"\[3\]"):
        nearest_centroids(rows, x[:4])


def test_assigner_rejects_non_finite_or_mismatched_rows() -> None:
    x = prepare(blobs(4, 25), True)
    assigner = make_assigner(x[:4], spherical=True)
    with pytest.raises(ValueError, match=r"x contains NaN.*\[3\]"):
        assigner.assign(_with_nan(x))
    with pytest.raises(ValueError, match="dimension"):
        assigner.assign(x[:, :-1])


def test_dedup_rejects_a_wrong_external() -> None:
    with pytest.raises(ValueError, match="external must be ExternalMatches"):
        dedup(blobs(2, 5), external=[1, 2])  # type: ignore[arg-type]


def test_cache_returns_copies() -> None:
    cache = EmbeddingCache()
    cache.put_many(["a"], [[1.0, 2.0]])
    got = cache.get_many(["a"])[0]
    assert got is not None
    got[0] = 99.0
    assert cache.get_many(["a"])[0] == [1.0, 2.0]


def test_shape_errors_name_the_shape() -> None:
    x = prepare(blobs(4, 25), True)
    with pytest.raises(ValueError, match=r"got shape \(3,\)"):
        nearest_centroids(np.array([1.0, 0.0, 0.0]), x[:4])
    with pytest.raises(ValueError, match=r"got shape \(\d+,\)"):
        make_assigner(x[:4], spherical=True).assign(x[0])


def test_values_beyond_float32_raise_value_error_without_warning() -> None:
    x = prepare(blobs(4, 25), True).astype(np.float64)
    x[5, 0] = 1e39  # finite in float64, inf in float32
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match=r"\[5\]"):
            nearest_centroids(x, x[:4])
        with pytest.raises(ValueError, match=r"\[5\]"):
            make_assigner(x[:4].astype(np.float32), spherical=True).assign(x)
        with pytest.raises(ValueError, match=r"\[5\]"):
            fit(x, 4, spherical=True)


@pytest.mark.parametrize("d", [1, 7, 64, 771])
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
@pytest.mark.parametrize("one_thread", [False, True])
def test_nonfinite_rows_sees_a_bad_value_in_any_column(d: int, value: float, one_thread: bool) -> None:
    from emeans_core._backend import nonfinite_rows

    x = np.ones((2 * d + 1, d), dtype=np.float32)
    x[2 * np.arange(d) + 1, np.arange(d)] = value  # every other row, each in its own column
    assert nonfinite_rows(x, one_thread=one_thread).tolist() == list(range(1, 2 * d, 2))
    assert nonfinite_rows(np.asfortranarray(x), one_thread=one_thread).tolist() == list(range(1, 2 * d, 2))
    assert nonfinite_rows(x[::2], one_thread=one_thread).size == 0


def test_nonfinite_rows_with_opposite_infinities_and_overflowing_sums() -> None:
    from emeans_core._backend import nonfinite_rows

    x = np.zeros((4, 64), dtype=np.float32)
    x[1, [3, 40]] = np.inf, -np.inf
    x[2] = np.finfo(np.float32).max  # finite, though its sum is not
    x[3] = -np.finfo(np.float32).max
    assert nonfinite_rows(x).tolist() == [1]
    assert nonfinite_rows(x, one_thread=True).tolist() == [1]


def test_nonfinite_rows_finds_every_bad_row_and_only_those() -> None:
    from emeans_core._backend import nonfinite_rows

    rng = np.random.default_rng(3)
    x = rng.standard_normal((70_000, 33)).astype(np.float32)  # crosses the 65,536-row chunk
    bad = {0: np.nan, 65_535: np.inf, 65_536: -np.inf, 69_999: np.nan}
    for row, value in bad.items():
        x[row, row % 33] = value
    x[100, :2] = [np.inf, -np.inf]  # sums to NaN
    x[200, :] = 3e38  # finite values whose sum overflows: not reported
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert nonfinite_rows(x).tolist() == sorted([*bad, 100])
        assert nonfinite_rows(x[:, :0]).tolist() == []
        assert nonfinite_rows(np.asfortranarray(x[:1000])).tolist() == [0, 100]
        with pytest.raises(ValueError, match=r"\[0, 100, 65535\]"):
            fit(x[:65_536], 4, spherical=False)
    with pytest.raises(ValueError, match=r"\[0, 1\]"):  # offsets: rows counted across chunks
        nearest_centroids(x[65_535:65_540], x[1:3])


def test_put_many_with_mismatched_counts_stores_nothing() -> None:
    cache = EmbeddingCache(maxsize=2)
    cache.put_many(["x"], [[0.0]])
    with pytest.raises(ValueError, match="3 texts but 2 vectors"):
        cache.put_many(["a", "b", "c"], [[1.0], [2.0]])
    with pytest.raises(ValueError):  # a value that is not a number, after two good pairs
        cache.put_many(["a", "b", "c"], [[1.0], [2.0], ["bad"]])
    assert len(cache) == 1  # nothing stored, and never above maxsize
    assert cache.get_many(["a"]) == [None]


def test_put_many_takes_any_iterables() -> None:
    cache = EmbeddingCache()
    cache.put_many((t for t in ["a", "b"]), map(list, [[1.0], [2.0]]))
    assert cache.get_many(["a", "b"]) == [[1.0], [2.0]]


_BAD = {
    "keep-longest": ({"keep": "longest"}, "needs the text lengths"),
    "ref-count": ("count", "3 vectors but 1 ids"),
    "ref-dimension": ("dimension", "ReferenceVectors: reference vectors have dimension 5 but documents have 8"),
    "ref-nan": ("nan", "ReferenceVectors: embeddings contain NaN or infinite values at .*ref-1"),
    "ref-inf": ("inf", "ReferenceVectors: embeddings contain NaN or infinite values at .*ref-1"),
    "ref-zero": ("zero", "ReferenceVectors: all-zero .*ref-1"),
    "ref-ragged": ("ragged", "ReferenceVectors: mixed embedding dimensions"),
}


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("case", list(_BAD))
def test_bad_arguments_are_rejected_before_clustering(
    monkeypatch: pytest.MonkeyPatch, case: str, normalize: bool
) -> None:
    from emeans_core import ReferenceVectors, _dedup

    def no_clustering(*args: object, **kw: object) -> None:
        raise AssertionError("clustering ran before the arguments were checked")

    monkeypatch.setattr(_dedup, "_block", no_clustering)
    x = blobs(4, 50, dim=8)
    refs = {
        "count": ReferenceVectors(x[:3], ["a"]),
        "dimension": ReferenceVectors(np.ones((1, 5), dtype=np.float32), ["a"]),
        "nan": ReferenceVectors(np.full((1, 8), np.nan, dtype=np.float32), ["ref-1"]),
        "inf": ReferenceVectors(np.full((1, 8), np.inf, dtype=np.float32), ["ref-1"]),
        "zero": ReferenceVectors(np.zeros((1, 8), dtype=np.float32), ["ref-1"]),
        "ragged": ReferenceVectors([[1.0] * 8, [1.0] * 7], ["ref-1", "ref-2"]),
    }
    kwargs, message = _BAD[case]
    if isinstance(kwargs, str):
        kwargs = {"reference": refs[kwargs]}
    with pytest.raises(ValueError, match=message):
        dedup(x, normalize=normalize, **kwargs)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("kind", ["float32", "float64", "fortran", "list", "rows", "tuple"])
def test_valid_references_are_converted_once(monkeypatch: pytest.MonkeyPatch, kind: str, normalize: bool) -> None:
    from emeans_core import ReferenceVectors, _dedup

    monkeypatch.setattr(_dedup, "_CHUNK", 7)  # several chunks and a partial last one
    x = blobs(4, 50, dim=8)
    ref = x[:30] * 1.5
    given = {
        "float32": ref,
        "float64": ref.astype(np.float64),
        "fortran": np.asfortranarray(ref),
        "list": ref.tolist(),
        "rows": list(ref),
        "tuple": tuple(ref.tolist()),
    }[kind]
    before = np.array(given, copy=True)
    calls: list[str] = []
    convert, cluster = _dedup._reference_rows, _dedup._block
    monkeypatch.setattr(_dedup, "_reference_rows", lambda *a: calls.append("convert") or convert(*a))
    monkeypatch.setattr(_dedup, "_block", lambda *a: calls.append("cluster") or cluster(*a))
    ids = [f"ref-{i}" for i in range(30)]
    report = dedup(x, threshold=0.9, normalize=normalize, device="cpu", reference=ReferenceVectors(given, ids))
    assert calls == ["cluster", "convert"]
    assert {d.index for d in report.drops if d.reference_id is not None} >= set(range(30))
    assert np.array_equal(np.array(given), before)


@pytest.mark.parametrize("normalize", [True, False])
def test_references_not_of_unit_norm_are_rejected_before_clustering(
    monkeypatch: pytest.MonkeyPatch, normalize: bool
) -> None:
    from emeans_core import ReferenceVectors, _dedup
    from emeans_core._vectors import l2_normalize

    def no_clustering(*args: object, **kw: object) -> None:
        raise AssertionError("clustering ran before the arguments were checked")

    monkeypatch.setattr(_dedup, "_block", no_clustering)
    x = l2_normalize(blobs(4, 50, dim=8))
    ref = ReferenceVectors(x[:2] * np.float32(1.5), ["ref-0", "ref-1"])
    with pytest.raises(ValueError, match=r"ReferenceVectors: rows given as unit-norm .*ref-1"):
        dedup(x, normalize=normalize, unit_rows=True, reference=ref)


@pytest.mark.parametrize("normalize", [True, False])
@pytest.mark.parametrize("kind", ["float32", "float64", "list"])
def test_valid_unit_references_are_converted_once(monkeypatch: pytest.MonkeyPatch, kind: str, normalize: bool) -> None:
    from emeans_core import ReferenceVectors, _dedup
    from emeans_core._vectors import l2_normalize

    monkeypatch.setattr(_dedup, "_CHUNK", 7)  # several chunks and a partial last one
    x = l2_normalize(blobs(4, 50, dim=8))
    ref = x[:30].copy()
    given = {"float32": ref, "float64": ref.astype(np.float64), "list": ref.tolist()}[kind]
    before = np.array(given, copy=True)
    calls: list[str] = []
    convert, cluster = _dedup._reference_rows, _dedup._block
    monkeypatch.setattr(_dedup, "_reference_rows", lambda *a: calls.append("convert") or convert(*a))
    monkeypatch.setattr(_dedup, "_block", lambda *a: calls.append("cluster") or cluster(*a))
    ids = [f"ref-{i}" for i in range(30)]
    report = dedup(
        x, threshold=0.9, normalize=normalize, device="cpu", unit_rows=True, reference=ReferenceVectors(given, ids)
    )
    assert calls == ["cluster", "convert"]
    assert {d.index for d in report.drops if d.reference_id is not None} >= set(range(30))
    assert np.array_equal(np.array(given), before)


def test_a_bad_reference_row_in_a_later_chunk_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    from emeans_core import ReferenceVectors, _dedup

    monkeypatch.setattr(_dedup, "_CHUNK", 7)
    monkeypatch.setattr(_dedup, "_block", None)  # never reached
    x = blobs(4, 50, dim=8)
    ids = [f"ref-{i}" for i in range(30)]
    for value, message in [(0.0, "all-zero .*ref-20"), (np.nan, "NaN or infinite .*ref-20"), (1e300, "NaN .*ref-20")]:
        ref = x[:30].astype(np.float64)
        ref[20] = value
        with np.errstate(over="ignore"), pytest.raises(ValueError, match=message):
            dedup(x, reference=ReferenceVectors(ref, ids))


def test_put_many_rejects_strings() -> None:
    cache = EmbeddingCache()
    with pytest.raises(ValueError, match="not strings"):
        cache.put_many(["a"], ["12"])  # would be stored as [1.0, 2.0]
    with pytest.raises(ValueError, match="not a single string"):
        cache.put_many("ab", [[1.0], [2.0]])  # would store the texts "a" and "b"
    assert len(cache) == 0


@pytest.mark.parametrize("dtype", [np.uint8, np.uint32, np.uint64, np.int32, np.float64])
def test_keep_longest_with_any_numeric_lengths(dtype: type) -> None:
    x = np.repeat(blobs(1, 1, dim=8), 3, axis=0)  # three identical rows
    report = dedup(x, keep="longest", lengths=np.array([0, 5, 10], dtype=dtype), device="cpu")
    assert report.kept == [2]  # the longest text, whatever the dtype of lengths


@pytest.mark.parametrize("shape", [(), (8,), (1, 2, 4)])
def test_references_that_are_not_2d_raise_value_error(shape: tuple[int, ...]) -> None:
    from emeans_core import ReferenceVectors

    with pytest.raises(ValueError, match="ReferenceVectors: malformed vectors but 1 ids"):
        dedup(blobs(4, 50, dim=8), device="cpu", reference=ReferenceVectors(np.ones(shape), ["a"]))


def test_references_as_an_object_array_of_rows() -> None:
    from emeans_core import ReferenceVectors

    x = blobs(4, 50, dim=8)
    column = np.empty(3, dtype=object)
    for i in range(3):
        column[i] = x[i]
    ids = ["a", "b", "c"]
    got = dedup(x, device="cpu", reference=ReferenceVectors(column, ids))
    want = dedup(x, device="cpu", reference=ReferenceVectors(list(x[:3]), ids))
    assert got.drops == want.drops
    assert any(d.reference_id is not None for d in got.drops)


class _Wrapper:
    """An array-like that hands out its own buffer."""

    def __init__(self, x: np.ndarray) -> None:
        self.x = x

    def __len__(self) -> int:
        return len(self.x)

    def __array__(self, dtype: object = None, copy: bool | None = None) -> np.ndarray:
        return self.x


def test_the_reference_matrix_is_the_callers_to_change() -> None:
    from emeans_core import ReferenceVectors

    x = blobs(1, 4, dim=8)
    before = x.copy()
    for given in (x, x.view(), _Wrapper(x), np.asfortranarray(x), x.astype(np.float64), x.tolist()):
        m = ReferenceVectors(given, list("abcd")).matrix()
        assert np.array_equal(m, before)
        assert m.flags.c_contiguous
        m /= 2  # writable, and never the caller's memory
        assert np.array_equal(x, before)


@pytest.mark.parametrize("missing", [None, float("nan")])
@pytest.mark.parametrize("as_list", [True, False])
def test_a_missing_reference_embedding_is_named(missing: object, as_list: bool) -> None:
    from emeans_core import ReferenceVectors

    x = blobs(4, 50, dim=8)
    column = np.empty(5, dtype=object)
    for i in range(5):
        column[i] = x[i]
    column[3] = missing
    given = list(column) if as_list else column
    with pytest.raises(ValueError, match=r"ReferenceVectors: missing or scalar .*ref-3"):
        dedup(x, device="cpu", reference=ReferenceVectors(given, [f"ref-{i}" for i in range(5)]))


def test_empty_vectors_are_named() -> None:
    with pytest.raises(ValueError, match=r"non-empty rows, got shape \(3, 0\)"):
        dedup([[], [], []], device="cpu")


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("metric", ["ip", "l2"])
def test_nearest_centroids_without_rows_is_empty(device: Any, metric: Any) -> None:
    centroids = np.eye(3, 4, dtype=np.float32)
    for x in (as_matrix([]), np.zeros((0, 4), np.float32), np.zeros((0, 7)), []):
        for m, columns in ((1, 1), (2, 2), (9, 3), (0, 1)):
            got = nearest_centroids(x, centroids, m, metric=metric, device=device)  # type: ignore[arg-type]
            assert (got.shape, got.dtype) == ((0, columns), np.int64)
    with pytest.raises(ValueError, match="centroids must not be empty"):
        nearest_centroids(as_matrix([]), centroids[:0])


def test_l2_normalize_returns_input_without_values_empty() -> None:
    for shape in ((0,), (0, 0), (0, 4), (0, 3, 4)):
        got = l2_normalize(np.zeros(shape))
        assert (got.shape, got.dtype) == (shape, np.float32)


def test_nearest_centroids_does_not_convert_a_list_to_see_whether_it_is_empty() -> None:
    conversions: list[int] = []

    class Rows(list):  # type: ignore[type-arg]
        def __array__(self, dtype: Any = None, copy: Any = None) -> np.ndarray:
            conversions.append(1)
            return np.array(list(self), dtype=dtype)

    x = np.eye(3, 4, dtype=np.float32)
    assert nearest_centroids(Rows(x), x)[:, 0].tolist() == [0, 1, 2]  # type: ignore[arg-type]
    assert len(conversions) == 1
    with pytest.raises(ValueError, match="2-D matrix of rows"):
        nearest_centroids(np.float32(1), x)  # type: ignore[arg-type]


def test_only_multi_threaded_faiss_calls_check_on_one_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    """Right before a multi-threaded faiss call, numpy's threads would slow faiss's down; elsewhere
    (single-threaded faiss, GPU, no faiss call) they are the faster way."""
    from emeans_core import _backend, connected_pairs, find_probes, nearest_centroids

    x = np.random.default_rng(0).standard_normal((60, 8)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    labels = nearest_centroids(x, x[:4], 1)[:, 0]
    assigner = make_assigner(x[:4], spherical=True)
    used: list[bool] = []
    real = _backend.nonfinite_rows

    def spy(rows: np.ndarray, *, one_thread: bool = False) -> np.ndarray:
        used.append(one_thread)
        return real(rows, one_thread=one_thread)

    def check(calls: tuple[Callable[[], object], ...], expected: bool) -> None:
        for call in calls:
            used.clear()
            call()
            assert used
            assert all(flag is expected for flag in used)

    monkeypatch.setattr(_backend, "nonfinite_rows", spy)
    lookups = (  # faiss.knn runs on all its threads whatever the size
        lambda: nearest_centroids(x, x[:4], 1),
        lambda: nearest_centroids(x, x[:4], 1, metric="l2"),
        lambda: nearest_centroids(x, x[:4], 1, metric="l2", device="gpu"),  # l2 always runs on the CPU
        lambda: find_probes(x, labels, x[:4]),
    )
    sized = (lambda: assigner.assign(x), lambda: fit(x, 4, spherical=True, device="cpu"))
    check(lookups, True)
    check(sized, False)  # small: cpu_threads_for runs faiss on one thread
    check((lambda: connected_pairs(x, 0.9, device="cpu"),), False)
    monkeypatch.setattr(_backend, "SINGLE_THREAD_MAX_WORK", 0.0)
    check(sized, True)


@pytest.mark.parametrize("d", [1, 2, 4, 5, 8])
@pytest.mark.parametrize("one_thread", [False, True])
def test_nonfinite_rows_every_way_of_summing(d: int, one_thread: bool) -> None:
    from emeans_core import _backend

    x = np.random.default_rng(1).standard_normal((50, d)).astype(np.float32)
    x[3, -1] = np.nan
    x[7, 0] = np.inf
    x[11, :] = np.finfo(np.float32).max  # a finite row whose sum overflows: not reported
    x[20, d // 2] = -np.inf
    assert _backend.nonfinite_rows(x, one_thread=one_thread).tolist() == [3, 7, 20]


def test_nonfinite_rows_checks_suspects_in_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    from emeans_core import _backend

    x = np.random.default_rng(2).standard_normal((100, 16)).astype(np.float32)
    x[::3, 5] = np.nan
    x[1::3, :] = np.finfo(np.float32).max  # suspect, but finite
    expected = np.arange(0, 100, 3)
    for block_rows in (1, 7, 1000):
        monkeypatch.setattr(_backend, "_SUSPECT_BLOCK_BYTES", block_rows * 16 * 4)
        assert np.array_equal(_backend.nonfinite_rows(x), expected)


@pytest.mark.parametrize("device", ["gpu", "rocm", "cuda", "auto"])
def test_fit_rejects_bad_rows_before_choosing_a_backend(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    """NaN rows raise the same ValueError whatever the device, with no GPU probe or selection first."""
    from emeans_core import _select

    def no_selection(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("backend selection ran before the row check")

    monkeypatch.setattr(_select, "select_backend", no_selection)
    monkeypatch.setattr(_select, "cpu_for_vendor", no_selection)
    x = np.random.default_rng(3).standard_normal((50, 8)).astype(np.float32)
    x[4, 2] = np.nan
    with pytest.raises(ValueError, match=r"NaN or infinite values at row\(s\) \[4\]"):
        fit(x, 4, spherical=True, device=device, gpu_threshold=0.0)
