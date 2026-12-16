"""The ``unit_rows`` option (rows given as unit-norm are checked, then used as given) and the public
``find_probes``."""

from __future__ import annotations

import dataclasses
import warnings
from typing import Any, Literal

import numpy as np
import pytest

from emeans_core import (
    PairGroups,
    ReferenceVectors,
    _backend,
    _dedup,
    _pairs,
    connected_pairs,
    dedup,
    find_probes,
    fit,
    match_external,
)
from emeans_core._vectors import UNIT_TOLERANCE, checked_unit, l2_normalize
from tests.conftest import blobs, near_duplicates

# --- the unit-norm check ---


def _unit(n: int, d: int, seed: int = 0) -> np.ndarray:
    return l2_normalize(np.random.default_rng(seed).standard_normal((n, d), dtype=np.float32))


def test_unit_tolerance_constant() -> None:
    assert UNIT_TOLERANCE == 1e-6


def test_not_unit_rows_raise_naming_ids() -> None:
    x = _unit(3, 64)
    x[1] = (x[1].astype(np.float64) * (1 + 2e-6)).astype(np.float32)
    with pytest.raises(ValueError, match=r"unit_rows=True.*1e-0?6.*document id\(s\) \['b'\]"):
        checked_unit(x, ids=["a", "b", "c"])
    with pytest.raises(ValueError, match=r"unit_rows=True.*1e-0?6.*document index\(es\) \[1\]"):
        checked_unit(x)


@pytest.mark.parametrize("d", [64, 4096])
def test_tolerance_edges(d: int) -> None:
    rng = np.random.default_rng(d)
    targets = [1 + 5e-7, 1 - 5e-7, 1 + 3e-6, 1 - 3e-6]
    rejected = 0
    for k, target in enumerate(targets):
        row = rng.standard_normal(d)
        row = (row / np.linalg.norm(row) * target).astype(np.float32)[None, :]
        off = abs(float(np.linalg.norm(row.astype(np.float64))) - 1) > 1e-6
        if off:
            rejected += 1
            with pytest.raises(ValueError, match="unit_rows=True"):
                checked_unit(row)
        else:
            assert checked_unit(row) is row, (k, target)
    assert rejected == 2  # the cast to FP32 keeps the targets on their side of the tolerance


@pytest.mark.parametrize("method", ["scaled", "direct"])
@pytest.mark.parametrize("d", [64, 384, 768, 1024, 4096])
def test_accepts_l2_normalize_outputs(d: int, method: str) -> None:
    rng = np.random.default_rng(d)
    n = max(8, 200_000 // d)
    gauss = rng.standard_normal((n, d), dtype=np.float32)
    positive = rng.random((n, d), dtype=np.float32) + np.float32(1e-3)
    spiky = rng.standard_normal((n, d), dtype=np.float32) * np.float32(1e-3)
    spiky[np.arange(n), rng.integers(0, d, n)] = np.float32(1e3)
    for x in (gauss, positive, spiky):
        unit = l2_normalize(x, method=method)
        assert checked_unit(unit) is unit


def test_zero_rows_raise_with_l2_normalize_message() -> None:
    x = _unit(4, 16)
    x[2] = 0
    with pytest.raises(ValueError, match=r"all-zero embedding\(s\) at document index\(es\) \[2\]"):
        checked_unit(x)
    with pytest.raises(ValueError, match=r"all-zero embedding\(s\) at document index\(es\) \[2\]"):
        l2_normalize(x)  # the same wording
    kept = checked_unit(x, zero_rows="keep")
    assert np.array_equal(kept, x)


def test_off_norm_error_wins_over_zero_row() -> None:
    x = _unit(4, 16)
    x[0] = 0
    x[3] *= np.float32(1.01)
    for zero_rows in ("raise", "keep"):
        with pytest.raises(ValueError, match=r"unit_rows=True.*\[3\]"):
            checked_unit(x, zero_rows=zero_rows)


def test_bits_unchanged_and_same_object() -> None:
    x = _unit(100, 32)
    before = x.view(np.uint32).copy()
    got = checked_unit(x)
    assert got is x
    assert np.array_equal(got.view(np.uint32), before)


def test_read_only_input_is_copied_bits_unchanged() -> None:
    x = _unit(100, 32)
    before = x.view(np.uint32).copy()
    x.flags.writeable = False
    got = checked_unit(x)
    assert got is not x
    assert got.flags.writeable and got.flags.c_contiguous and got.dtype == np.float32
    assert np.array_equal(got.view(np.uint32), before)
    assert np.array_equal(x.view(np.uint32), before)


def test_fp16_stored_rows_can_be_rejected() -> None:
    x = _unit(50, 64).astype(np.float16).astype(np.float32)
    with pytest.raises(ValueError, match=r"unit_rows=True.*document index\(es\) \["):
        checked_unit(x)


# --- connected_pairs(unit_rows=) ---


def _raw_rows(n: int = 400, d: int = 16, seed: int = 3) -> np.ndarray:
    """Clustered rows of assorted norms, so that normalising them matters."""
    rng = np.random.default_rng(seed)
    unit = blobs(8, n // 8, dim=d, spread=0.08, seed=seed)
    return (unit * rng.uniform(0.5, 3.0, size=(len(unit), 1))).astype(np.float32)


def _blocking(x: np.ndarray, k: int = 6, seed: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Hand-made labels, and centroids not of unit norm (connected_pairs divides them by their norms)."""
    rng = np.random.default_rng(seed)
    centroids = (rng.standard_normal((k, x.shape[1])) * rng.uniform(0.5, 4.0, size=(k, 1))).astype(np.float32)
    labels = np.argmax(l2_normalize(x, zero_rows="keep") @ l2_normalize(centroids).T, axis=1).astype(np.int64)
    return labels, centroids


def _same_groups(a: PairGroups, b: PairGroups) -> None:
    for name in ("group", "highest", "partner", "lowest"):
        assert np.array_equal(getattr(a, name), getattr(b, name), equal_nan=name in ("highest", "lowest")), name
    assert a.pair_count == b.pair_count
    assert a.comparisons == b.comparisons
    for left, right in zip(a.pairs, b.pairs, strict=True):
        assert np.array_equal(left, right)
    assert a.info == b.info


def _record_probes(monkeypatch: pytest.MonkeyPatch) -> list[dict[str, Any]]:
    """Calls of the internal lookup by ``connected_pairs``: its ``unit`` rows and the probes returned."""
    calls: list[dict[str, Any]] = []
    real = _pairs._find_probes

    def recording(unit: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        probes = real(unit, *args, **kwargs)
        calls.append({"unit": unit.copy(), "probes": probes.copy()})
        return probes

    monkeypatch.setattr(_pairs, "_find_probes", recording)
    return calls


@pytest.mark.parametrize(
    "case", ["plain", "blocking-1", "blocking-2", "fit-blocking", "types", "ids", "keep-zero", "all-pairs"]
)
def test_connected_pairs_identity(case: str) -> None:
    raw = _raw_rows()
    kw: dict[str, Any] = {"device": "cpu", "list_pairs_up_to": 10}
    zero_rows: Literal["raise", "keep"] = "raise"
    if case.startswith("blocking"):
        kw["blocking"] = _blocking(raw)
        kw["neighbor_clusters"] = int(case[-1])
    elif case == "fit-blocking":
        out = fit(l2_normalize(raw), 5, spherical=True, device="cpu")
        kw["blocking"] = (out.labels, out.centroids)
    elif case == "types":
        kw["blocking"] = _blocking(raw)
        kw["types"] = [str(i % 3) for i in range(len(raw))]
    elif case == "ids":
        kw["ids"] = [f"r{i}" for i in range(len(raw))]
    elif case == "keep-zero":
        raw[7] = 0
        zero_rows = "keep"
        kw["blocking"] = _blocking(raw)
    elif case == "all-pairs":
        kw["list_pairs_up_to"] = None
    left = connected_pairs(raw, 0.9, zero_rows=zero_rows, **kw)
    right = connected_pairs(l2_normalize(raw, zero_rows=zero_rows), 0.9, zero_rows=zero_rows, unit_rows=True, **kw)
    _same_groups(left, right)
    assert left.pair_count > 0


def test_connected_pairs_not_unit_raises() -> None:
    unit = l2_normalize(_raw_rows(40))
    unit[4] *= np.float32(1.01)
    ids = [f"r{i}" for i in range(len(unit))]
    with pytest.raises(ValueError, match=r"unit_rows=True.*document id\(s\) \['r4'\]"):
        connected_pairs(unit, 0.9, unit_rows=True, ids=ids, device="cpu")
    connected_pairs(unit, 0.9, ids=ids, device="cpu")  # normalised again by default


def test_connected_pairs_zero_rows_with_unit_rows() -> None:
    unit = l2_normalize(_raw_rows(40))
    unit[2] = 0
    with pytest.raises(ValueError, match=r"all-zero embedding\(s\) at document index\(es\) \[2\]"):
        connected_pairs(unit, 0.9, unit_rows=True, device="cpu")
    got = connected_pairs(unit, 0.9, unit_rows=True, zero_rows="keep", device="cpu")
    assert got.partner[2] == -1


def test_connected_pairs_uses_the_given_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _raw_rows()
    unit = l2_normalize(raw)
    unit = l2_normalize(unit)  # normalised twice: last bits differ from one normalisation of these rows
    before = unit.view(np.uint32).copy()
    calls = _record_probes(monkeypatch)
    connected_pairs(unit, 0.9, blocking=_blocking(raw), unit_rows=True, device="cpu")
    assert len(calls) == 1
    assert np.array_equal(calls[0]["unit"].view(np.uint32), before)
    assert np.array_equal(unit.view(np.uint32), before)


def test_connected_pairs_read_only_input() -> None:
    raw = _raw_rows()
    unit = l2_normalize(raw)
    blocking = _blocking(raw)
    expected = connected_pairs(unit, 0.9, blocking=blocking, unit_rows=True, device="cpu", list_pairs_up_to=None)
    frozen = unit.copy()
    frozen.flags.writeable = False
    got = connected_pairs(frozen, 0.9, blocking=blocking, unit_rows=True, device="cpu", list_pairs_up_to=None)
    _same_groups(expected, got)


@pytest.mark.gpu
def test_connected_pairs_read_only_input_gpu() -> None:
    raw = _raw_rows()
    unit = l2_normalize(raw)
    unit.flags.writeable = False
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = connected_pairs(unit, 0.9, blocking=_blocking(raw), unit_rows=True, device="gpu")
    assert got.info["check_device"] == "gpu"
    assert got.pair_count > 0


def test_internal_helper_renamed() -> None:
    assert hasattr(_dedup, "_find_probes")


# --- find_probes ---


def _probes_of_connected_pairs(monkeypatch: pytest.MonkeyPatch, x: np.ndarray, **kw: Any) -> np.ndarray:
    calls = _record_probes(monkeypatch)
    connected_pairs(x, 0.9, **kw)
    assert len(calls) == 1
    monkeypatch.undo()
    return calls[0]["probes"]


@pytest.mark.parametrize("m", [0, 1, 2, 5])
@pytest.mark.parametrize("given", ["raw", "unit", "keep-zero"])
def test_find_probes_matches_connected_pairs(monkeypatch: pytest.MonkeyPatch, m: int, given: str) -> None:
    raw = _raw_rows()
    zero_rows: Literal["raise", "keep"] = "raise"
    if given == "keep-zero":
        raw[11] = 0
        zero_rows = "keep"
    labels, centroids = _blocking(raw)
    x = l2_normalize(raw, zero_rows=zero_rows) if given == "unit" else raw
    unit_rows = given == "unit"
    expected = _probes_of_connected_pairs(
        monkeypatch,
        x,
        blocking=(labels, centroids),
        neighbor_clusters=m,
        unit_rows=unit_rows,
        zero_rows=zero_rows,
        device="cpu",
    )
    got = find_probes(x, labels, centroids, m, unit_rows=unit_rows, zero_rows=zero_rows)
    assert got.dtype == np.int64
    assert np.array_equal(got, expected)


@pytest.mark.gpu
@pytest.mark.parametrize("m", [1, 2])
def test_find_probes_gpu_matches_connected_pairs(monkeypatch: pytest.MonkeyPatch, m: int) -> None:
    raw = _raw_rows(2000, 64)
    labels, centroids = _blocking(raw, k=20)
    expected = _probes_of_connected_pairs(
        monkeypatch, raw, blocking=(labels, centroids), neighbor_clusters=m, device="gpu"
    )
    got = find_probes(raw, labels, centroids, m, device="gpu")
    assert np.array_equal(got, expected)


def _drift_rows() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Unit rows whose components 0 and 1 are near-tied, and centroids e0, e1, -e2."""
    rng = np.random.default_rng(0)
    d = 16
    r = rng.standard_normal((5000, d)).astype(np.float32)
    r[:, 1] = np.nextafter(r[:, 0], np.float32(10))
    r[:, :2] = np.abs(r[:, :2]) + 1
    c = np.zeros((3, d), np.float32)
    c[0, 0] = 1
    c[1, 1] = 1
    c[2, 2] = -1
    return l2_normalize(r), np.full(len(r), 2), c


def test_find_probes_drift_and_fix(monkeypatch: pytest.MonkeyPatch) -> None:
    u, labels, c = _drift_rows()
    given = find_probes(u, labels, c, 1, unit_rows=True)
    again = find_probes(u, labels, c, 1)  # normalised once more: the last bits move
    assert (given != again).any(axis=1).sum() > 0
    calls = _record_probes(monkeypatch)
    connected_pairs(u, 0.99, blocking=(labels, c), neighbor_clusters=1, unit_rows=True, device="cpu")
    assert np.array_equal(calls[0]["unit"].view(np.uint32), u.view(np.uint32))
    assert np.array_equal(given, calls[0]["probes"])


def test_find_probes_shape() -> None:
    raw = _raw_rows()
    labels, centroids = _blocking(raw, k=6)
    labels = (labels + 1) % 6  # column 0 is the label, even where another centroid is nearer
    for m, width in ((0, 1), (2, 3), (5, 6), (9, 6)):
        got = find_probes(raw, labels, centroids, m)
        assert got.dtype == np.int64 and got.shape == (len(raw), width)
        assert np.array_equal(got[:, 0], labels)
        if width > 1:
            assert not (got[:, 1:] == labels[:, None]).any()
    empty = find_probes(np.zeros((0, raw.shape[1]), np.float32), np.zeros(0, np.int64), centroids, 2)
    assert empty.dtype == np.int64 and empty.shape == (0, 3)
    padded = find_probes(raw[:3], np.zeros(3, np.int64), centroids[:1], 2)
    assert padded.shape == (3, 1)


def test_find_probes_zero_norm_centroid(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _raw_rows()
    labels, centroids = _blocking(raw)
    centroids[3] = 0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        got = find_probes(raw, labels, centroids, 2)
    expected = _probes_of_connected_pairs(
        monkeypatch, raw, blocking=(labels, centroids), neighbor_clusters=2, device="cpu"
    )
    assert np.array_equal(got, expected)


def test_find_probes_device_and_precision_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    raw = _raw_rows(40)
    labels, centroids = _blocking(raw)
    bad: list[dict[str, Any]] = [
        {"device": "tpu"},
        {"precision": "fp8"},
        {"precision": "fp16", "device": "cpu"},
        {"zero_rows": "drop"},
    ]
    for kw in bad:
        with pytest.raises(ValueError):
            find_probes(raw, labels, centroids, 2, **kw)
    with pytest.raises(ValueError, match="device must be"):
        find_probes(raw, labels, centroids, 2, device="tpu")
    with pytest.raises(ValueError, match="precision='fp16' needs a GPU device"):
        find_probes(raw, labels, centroids, 2, precision="fp16")
    with pytest.raises(ValueError, match="neighbor_clusters must be >= 0"):
        find_probes(raw, labels, centroids, -1)
    monkeypatch.setattr(_backend, "gpu_problem", lambda device: "no GPU here")
    with pytest.raises(RuntimeError, match="no GPU here"):
        find_probes(raw, labels, centroids, 2, device="gpu")


def test_find_probes_bad_rows() -> None:
    raw = _raw_rows(40)
    labels, centroids = _blocking(raw)
    nan = raw.copy()
    nan[5, 0] = np.nan
    with pytest.raises(ValueError, match=r"NaN or infinite values at document index\(es\) \[5\]"):
        find_probes(nan, labels, centroids)
    off = l2_normalize(raw)
    off[6] *= np.float32(1.01)
    with pytest.raises(ValueError, match=r"unit_rows=True.*\[6\]"):
        find_probes(off, labels, centroids, unit_rows=True)
    zero = raw.copy()
    zero[7] = 0
    with pytest.raises(ValueError, match=r"all-zero embedding\(s\) at document index\(es\) \[7\]"):
        find_probes(zero, labels, centroids)
    with pytest.raises(ValueError, match="vectors must be a 2-D matrix"):
        find_probes(raw[0], labels, centroids)
    with pytest.raises(ValueError, match="blocking centroids must be a"):
        find_probes(raw, labels, centroids[:, :3])
    with pytest.raises(ValueError, match="blocking labels must be"):
        find_probes(raw, labels[:5], centroids)
    with pytest.raises(ValueError, match=r"blocking labels must be in \[0, 6\)"):
        find_probes(raw, labels + 6, centroids)


# --- dedup(unit_rows=) ---


def _dup_rows(seed: int = 11) -> np.ndarray:
    """Near-duplicate rows of assorted norms, so that normalising them matters."""
    x, _ = near_duplicates(300, 0.4, 32, 0.15, seed)
    rng = np.random.default_rng(seed)
    return (x * rng.uniform(0.5, 3.0, size=(len(x), 1))).astype(np.float32)


def _same_report(a: _dedup.DedupReport, b: _dedup.DedupReport) -> None:
    assert a.kept == b.kept
    assert [(d.index, d.score, d.kept_index, d.reference_id) for d in a.drops] == [
        (d.index, d.score, d.kept_index, d.reference_id) for d in b.drops
    ]
    assert a.cluster_ids == b.cluster_ids
    assert a.num_clusters == b.num_clusters
    assert a.backend == b.backend
    timings = {key for key in a.info if key.endswith("_ns")}  # wall-clock times differ between runs
    assert {k: v for k, v in a.info.items() if k not in timings} == {
        k: v for k, v in b.info.items() if k not in timings
    }
    assert set(a.info) == set(b.info)


@pytest.mark.parametrize(
    "case", ["leader", "components", "blocking", "types", "ids", "longest", "reference", "exact", "small"]
)
def test_dedup_identity(case: str) -> None:
    raw = _dup_rows()
    n = len(raw)
    kw: dict[str, Any] = {"threshold": 0.9, "device": "cpu", "num_clusters": 8}
    left_kw: dict[str, Any] = {}
    right_kw: dict[str, Any] = {}
    if case == "components":
        kw["grouping"] = "components"
    elif case == "blocking":
        del kw["num_clusters"]
        kw["blocking"] = _blocking(l2_normalize(raw))
    elif case == "types":
        kw["types"] = [i % 3 for i in range(n)]
    elif case == "ids":
        kw["ids"] = [f"r{i}" for i in range(n)]
    elif case == "longest":
        kw["keep"] = "longest"
        kw["lengths"] = np.random.default_rng(1).integers(1, 50, n)
    elif case == "reference":
        ref = raw[:40] * np.float32(1.7)
        ids = [f"ref-{i}" for i in range(40)]
        left_kw["reference"] = _dedup.ReferenceVectors(ref, ids)
        right_kw["reference"] = _dedup.ReferenceVectors(l2_normalize(ref), ids)
    elif case == "exact":
        del kw["num_clusters"]
        kw["exact"] = True
    elif case == "small":
        del kw["num_clusters"]
    left = _dedup.dedup(raw, **kw, **left_kw)
    right = _dedup.dedup(l2_normalize(raw), unit_rows=True, **kw, **right_kw)
    _same_report(left, right)
    assert left.drops
    if case == "reference":
        assert any(d.reference_id is not None for d in left.drops)


def test_dedup_not_unit_raises_naming_ids(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_clustering(*args: object, **kw: object) -> None:
        raise AssertionError("clustering ran before the arguments were checked")

    monkeypatch.setattr(_dedup, "_block", no_clustering)
    unit = l2_normalize(_dup_rows())
    unit[9] *= np.float32(1.01)
    ids = [f"r{i}" for i in range(len(unit))]
    with pytest.raises(ValueError, match=r"unit_rows=True.*document id\(s\) \['r9'\]"):
        _dedup.dedup(unit, unit_rows=True, ids=ids, num_clusters=8, device="cpu")


def test_dedup_zero_row_raises_with_unit_rows() -> None:
    unit = l2_normalize(_dup_rows())
    unit[5] = 0
    with pytest.raises(ValueError, match=r"all-zero embedding\(s\) at document index\(es\) \[5\]"):
        _dedup.dedup(unit, unit_rows=True, num_clusters=8, device="cpu")


def test_dedup_normalize_false_unit_rows() -> None:
    unit = l2_normalize(_dup_rows())
    unit = np.vstack([unit, unit[[3, 17, 40]]])  # exact copies at the end
    n = len(unit)
    report = _dedup.dedup(unit, normalize=False, unit_rows=True, num_clusters=8, device="cpu")
    dropped = {d.index: d for d in report.drops}
    for i in range(n - 3, n):
        assert i in dropped
        assert dropped[i].score == pytest.approx(1.0, abs=1e-6)


def test_dedup_uses_the_given_bits(monkeypatch: pytest.MonkeyPatch) -> None:
    unit = l2_normalize(l2_normalize(_dup_rows()))  # normalised twice: not what one normalisation gives
    before = unit.view(np.uint32).copy()
    seen: list[np.ndarray] = []
    real = _dedup._probes

    def recording(s: Any, u: np.ndarray, *args: Any) -> np.ndarray:
        seen.append(u.copy())
        return real(s, u, *args)

    monkeypatch.setattr(_dedup, "_probes", recording)
    expected = _dedup.dedup(unit, unit_rows=True, num_clusters=8, device="cpu")
    assert len(seen) == 1
    assert np.array_equal(seen[0].view(np.uint32), before)
    assert np.array_equal(unit.view(np.uint32), before)
    frozen = unit.copy()
    frozen.flags.writeable = False
    got = _dedup.dedup(frozen, unit_rows=True, num_clusters=8, device="cpu")
    _same_report(expected, got)
    assert np.array_equal(frozen.view(np.uint32), before)


def test_dedup_reference_bits_unchanged() -> None:
    unit = l2_normalize(_dup_rows())
    ref = unit[:40].copy()
    before = ref.view(np.uint32).copy()
    ids = [f"ref-{i}" for i in range(40)]
    report = _dedup.dedup(
        unit, unit_rows=True, num_clusters=8, device="cpu", reference=_dedup.ReferenceVectors(ref, ids)
    )
    assert {d.index for d in report.drops if d.reference_id is not None} >= set(range(40))
    assert np.array_equal(ref.view(np.uint32), before)


# --- match_external(unit_rows=) ---


def _external(seed: int = 21) -> tuple[np.ndarray, list[np.ndarray], list[list[str]]]:
    """Raw rows of assorted norms and per-row candidate sets: some empty, some holding near copies."""
    rng = np.random.default_rng(seed)
    x = _raw_rows(60, 24, seed)
    candidates: list[np.ndarray] = []
    for i in range(len(x)):
        if i % 5 == 0:
            candidates.append(np.zeros((0, x.shape[1]), dtype=np.float32))
            continue
        others = rng.standard_normal((4, x.shape[1])).astype(np.float32)
        if i % 2:
            others[2] = x[i] * np.float32(2.5) + np.float32(0.02) * rng.standard_normal(x.shape[1]).astype(np.float32)
        candidates.append((others * rng.uniform(0.5, 3.0, size=(4, 1))).astype(np.float32))
    ids = [[f"c{i}-{j}" for j in range(len(c))] for i, c in enumerate(candidates)]
    return x, candidates, ids


def _same_matches(a: _dedup.ExternalMatches, b: _dedup.ExternalMatches) -> None:
    assert np.array_equal(a.matched, b.matched)
    assert np.array_equal(a.scores.view(np.uint32), b.scores.view(np.uint32))
    assert list(a.ids) == list(b.ids)


def _unit_candidates(candidates: list[np.ndarray]) -> list[np.ndarray]:
    return [l2_normalize(c) if len(c) else c for c in candidates]


def test_match_external_identity() -> None:
    x, candidates, ids = _external()
    left = match_external(x, candidates, ids, 0.9)
    right = match_external(l2_normalize(x), _unit_candidates(candidates), ids, 0.9, unit_rows=True)
    _same_matches(left, right)
    assert left.matched.sum() > 0


def test_match_external_not_unit_rows_raise() -> None:
    x, candidates, ids = _external()
    unit, cands = l2_normalize(x), _unit_candidates(candidates)
    off = unit.copy()
    off[4] *= np.float32(1.01)
    with pytest.raises(ValueError, match=r"^match_external: rows given as unit-norm .*document index\(es\) \[4\]"):
        match_external(off, cands, ids, 0.9, unit_rows=True)
    bad = list(cands)
    bad[3] = bad[3].copy()
    bad[3][1] *= np.float32(1.01)
    with pytest.raises(
        ValueError, match=r"^match_external: row 3 candidate vectors: rows given as unit-norm .*index\(es\) \[1\]"
    ):
        match_external(unit, bad, ids, 0.9, unit_rows=True)


def test_match_external_zero_with_unit_rows() -> None:
    x, candidates, ids = _external()
    unit, cands = l2_normalize(x), _unit_candidates(candidates)
    raw_zero, unit_zero = x.copy(), unit.copy()
    raw_zero[6] = 0
    unit_zero[6] = 0
    with pytest.raises(ValueError) as default:
        match_external(raw_zero, candidates, ids, 0.9)
    with pytest.raises(ValueError) as given:
        match_external(unit_zero, cands, ids, 0.9, unit_rows=True)
    assert str(given.value) == str(default.value)
    assert str(given.value).startswith("all-zero embedding(s)")
    raw_c, unit_c = list(candidates), list(cands)
    raw_c[3] = raw_c[3].copy()
    unit_c[3] = unit_c[3].copy()
    raw_c[3][2] = 0
    unit_c[3][2] = 0
    with pytest.raises(ValueError) as default:
        match_external(x, raw_c, ids, 0.9)
    with pytest.raises(ValueError) as given:
        match_external(unit, unit_c, ids, 0.9, unit_rows=True)
    assert str(given.value) == str(default.value)


def test_match_external_bits() -> None:
    x, candidates, ids = _external()
    unit, cands = l2_normalize(x), _unit_candidates(candidates)
    before_rows = unit.view(np.uint32).copy()
    before_cands = [c.view(np.uint32).copy() for c in cands]
    expected = match_external(unit, cands, ids, 0.9, unit_rows=True)
    assert np.array_equal(unit.view(np.uint32), before_rows)
    for c, b in zip(cands, before_cands, strict=True):
        assert np.array_equal(c.view(np.uint32), b)
    n, d = unit.shape
    buf = np.zeros((n, 2 * d), dtype=np.float32)
    buf[:, :d] = unit
    strided = buf[:, :d]
    assert not strided.flags.c_contiguous
    _same_matches(expected, match_external(strided, cands, ids, 0.9, unit_rows=True))
    frozen = unit.copy()
    frozen.flags.writeable = False
    _same_matches(expected, match_external(frozen, cands, ids, 0.9, unit_rows=True))


def test_match_external_fortran_input(monkeypatch: pytest.MonkeyPatch) -> None:
    x, candidates, ids = _external()
    expected = match_external(x, candidates, ids, 0.9)
    fortran = np.asfortranarray(x)
    assert not fortran.flags.c_contiguous
    got = match_external(fortran, [np.asfortranarray(c) for c in candidates], ids, 0.9)
    _same_matches(expected, got)
    seen: list[np.ndarray] = []
    real = _dedup.l2_normalize

    def recording(rows: np.ndarray, *args: Any, **kwargs: Any) -> np.ndarray:
        out = real(rows, *args, **kwargs)
        seen.append(out.copy())
        return out

    monkeypatch.setattr(_dedup, "l2_normalize", recording)
    match_external(fortran, candidates, ids, 0.9)
    from_match = seen[0]
    seen.clear()
    _dedup.dedup(fortran, threshold=0.9, device="cpu")
    assert np.array_equal(from_match.view(np.uint32), seen[0].view(np.uint32))


# --- documented recipe ---


@pytest.mark.parametrize("order", ["C", "F"])
@pytest.mark.parametrize("centroid_dtype", [np.float32, np.float64])
@pytest.mark.parametrize("m", [1, 2])
def test_documented_recipe_reproduces_find_probes(centroid_dtype: Any, m: int, order: Any) -> None:
    """API.md's ``nearest_centroids`` recipe gives ``find_probes``'s clusters exactly (CPU)."""
    from emeans_core import nearest_centroids

    rng = np.random.default_rng(40 + m)
    n, d, k = 3000, 48, 12
    x = np.asfortranarray(rng.standard_normal((n, d)))  # float64, Fortran-ordered
    centroids = (rng.standard_normal((k, d)) * 3).astype(centroid_dtype, order=order)
    centroids[5] = 0  # an all-zero centroid stays zero
    x[7] = 0  # kept
    labels = rng.integers(0, k, n)

    c32 = np.ascontiguousarray(centroids, dtype=np.float32)
    norms = np.linalg.norm(c32, axis=1, keepdims=True)
    uc = c32 / np.where(norms > 0, norms, 1)
    used = _dedup.unit_centroids(_dedup._check_blocking((labels, centroids), x.shape)[1])
    assert np.array_equal(uc.view(np.int32), used.view(np.int32))
    u = l2_normalize(np.ascontiguousarray(x, dtype=np.float32), zero_rows="keep")
    near = nearest_centroids(u, uc, m + 1)
    expected = np.empty((n, m + 1), dtype=np.int64)
    for i in range(n):
        others = [c for c in near[i] if c != labels[i]][:m]
        expected[i] = [labels[i], *others, *[labels[i]] * (m - len(others))]

    assert np.array_equal(find_probes(x, labels, centroids, m, zero_rows="keep"), expected)


def test_documented_recipe_needs_the_float32_cast() -> None:
    """Each centroid step of the recipe is needed: casting float64 centroids to float32 before dividing
    them by their norms gives the unit centroids ``find_probes`` uses, bit for bit; dividing in float64
    and casting at the end does not. On random rows the change (a few ulp per value) is too small to move
    a probe, so the test above alone would also pass without the cast."""
    rng = np.random.default_rng(46)
    centroids = rng.standard_normal((12, 48)) * 3
    centroids[5] = 0

    used = _dedup.unit_centroids(np.ascontiguousarray(centroids, dtype=np.float32))
    c32 = np.asarray(centroids, dtype=np.float32)
    norms = np.linalg.norm(c32, axis=1, keepdims=True)
    documented = c32 / np.where(norms > 0, norms, 1)
    norms64 = np.linalg.norm(centroids, axis=1, keepdims=True)
    without_cast = (centroids / np.where(norms64 > 0, norms64, 1)).astype(np.float32)

    assert documented.dtype == np.float32
    assert np.array_equal(documented.view(np.int32), used.view(np.int32))
    assert not np.array_equal(without_cast.view(np.int32), used.view(np.int32))
    assert not without_cast[5].any() and not used[5].any()  # an all-zero centroid stays zero either way


# --- rows at the edge of the unit-norm tolerance ---


def _edge_copies(n: int = 60, d: int = 64, off: float = -9e-7, copies: int = 2) -> np.ndarray:
    """``n`` distinct rows of norm about ``1 + off`` (accepted by the check), then exact copies of them."""
    rows = np.random.default_rng(7).standard_normal((n, d))
    rows *= (1 + off) / np.linalg.norm(rows, axis=1, keepdims=True)
    x = np.tile(rows.astype(np.float32), (copies, 1))
    norms = np.linalg.norm(x.astype(np.float64), axis=1)
    assert (np.abs(norms - 1 - off) < 9e-8).all()
    assert (np.abs(norms - 1) <= UNIT_TOLERANCE).all()
    return x


def _assert_copies_score(scores: np.ndarray, off: float) -> None:
    """Copies score their squared norm (at most 1), to FP32 rounding."""
    assert np.abs(scores - min(1.0, (1 + off) ** 2)).max() < 4e-7


_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("grouping", ["leader", "components"])
@pytest.mark.parametrize("off", [-9e-7, -5.2e-7, -3.4e-7, 3.4e-7, 9e-7])  # the first two miss 1 - 1e-6
@pytest.mark.parametrize("copies", [2, 40])  # 40: more than a candidate list holds, searched by _KeptSearch
def test_dedup_drops_exact_copies_at_the_tolerance_edge(
    copies: int, off: float, grouping: Literal["leader", "components"], device: Literal["cpu", "gpu"]
) -> None:
    x = _edge_copies(off=off, copies=copies)
    report = _dedup.dedup(x, threshold=1.0, exact=True, grouping=grouping, device=device, unit_rows=True)
    assert report.kept == list(range(60))
    assert "check_fallback_code" not in report.info
    _assert_copies_score(np.array([drop.score for drop in report.drops]), off)


@pytest.mark.parametrize("grouping", ["leader", "components"])
def test_dedup_matches_exact_reference_copies_at_the_tolerance_edge(
    grouping: Literal["leader", "components"],
) -> None:
    x = _edge_copies(copies=1)
    reference = _dedup.ReferenceVectors(vectors=x.copy(), ids=[str(i) for i in range(len(x))])
    report = _dedup.dedup(x, threshold=1.0, reference=reference, grouping=grouping, device="cpu", unit_rows=True)
    assert report.kept == []
    assert [drop.reference_id for drop in report.drops] == [str(i) for i in range(len(x))]


def test_match_external_matches_exact_copies_at_the_tolerance_edge() -> None:
    x = _edge_copies(copies=1)
    got = match_external(x, [row[None, :] for row in x], [[str(i)] for i in range(len(x))], 1.0, unit_rows=True)
    assert got.matched.all()
    _assert_copies_score(got.scores, -9e-7)


@pytest.mark.parametrize("scalar", [np.float16, np.float32, np.float64])
def test_numpy_scalar_thresholds_keep_the_margin(scalar: Any) -> None:
    x = np.random.default_rng(0).standard_normal((200, 768)).astype(np.float32)
    assert _dedup.dedup(np.vstack([x, x]), threshold=scalar(1.0), exact=True, device="cpu").kept == list(range(200))
    assert match_external(x, [row[None] for row in x], [["a"]] * len(x), scalar(1.0)).matched.all()


@pytest.mark.parametrize("unit_rows", [False, True])
@pytest.mark.parametrize("threshold", [1.1, 2.0, -1.5, float("nan"), float("inf")])
def test_match_external_rejects_a_threshold_out_of_range(threshold: float, unit_rows: bool) -> None:
    x = _unit(3, 8)
    for rows, n in ((x, 3), (x[:0], 0)):
        with pytest.raises(ValueError, match=r"threshold must be in \[-1, 1\]"):
            match_external(rows, [x] * n, [["a", "b", "c"]] * n, threshold, unit_rows=unit_rows)


def test_threshold_is_lowered_only_for_copies_that_would_miss_it() -> None:
    low = _edge_copies(copies=1)
    for threshold in (-1.0, 0.5, 0.92, 0.999998):
        assert _dedup._copies_threshold(threshold, low) == threshold
    assert 1 - 1.1e-6 < _dedup._copies_threshold(1.0, low) < 1 - 7e-7
    assert _dedup._copies_threshold(1.0, _edge_copies(off=-3.4e-7, copies=1)) == 1.0
    assert _dedup._copies_threshold(1.0, low[:0]) == 1.0


# --- shapes ---


def test_match_external_empty_batch() -> None:
    for x in ([], np.zeros((0, 8), dtype=np.float32)):
        for unit_rows in (False, True):
            got = match_external(x, [], [], 0.9, unit_rows=unit_rows)  # type: ignore[arg-type]
            assert (got.matched.shape, got.scores.shape, list(got.ids)) == ((0,), (0,), [])


@pytest.mark.parametrize("shape", [(8,), (2, 3, 4), (3, 0)])
def test_unit_rows_reject_the_shapes_l2_normalize_rejects(shape: tuple[int, ...]) -> None:
    x = np.ones(shape, dtype=np.float32)
    n = len(x)
    message = r"vectors must be a 2-D matrix of non-empty rows"
    with pytest.raises(ValueError, match=message):
        checked_unit(x, zero_rows="keep")
    for unit_rows in (False, True):
        with pytest.raises(ValueError, match=message):
            match_external(x, [[]] * n, [[]] * n, 0.9, unit_rows=unit_rows)


def test_connected_pairs_rejects_rows_without_values() -> None:
    with pytest.raises(ValueError, match="non-empty rows"):
        connected_pairs(np.zeros((3, 0), dtype=np.float32), 0.9, unit_rows=True, zero_rows="keep")


# --- find_probes on a GPU that cannot do the lookup ---


def test_find_probes_reports_every_fallback(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    x = _raw_rows()
    labels, centroids = _blocking(x)
    want = find_probes(x, labels, centroids)
    lookup = _backend.nearest_centroids

    def broken(*args: Any, **kwargs: Any) -> np.ndarray:
        if kwargs.get("backend") == "gpu":
            msg = "broken driver"
            raise RuntimeError(msg)
        return lookup(*args, **kwargs)

    monkeypatch.setattr(_backend, "gpu_problem", lambda device: None)
    monkeypatch.setattr(_backend, "check_memory_refusal", lambda *args, **kwargs: None)
    monkeypatch.setattr(_backend, "release_gpu_memory", lambda: None)
    monkeypatch.setattr(_backend, "nearest_centroids", broken)
    for _ in range(2):  # the warning comes once per process, the info record every time
        caplog.clear()
        with caplog.at_level("INFO", logger="emeans_core"):
            assert np.array_equal(find_probes(x, labels, centroids, device="gpu"), want)
        told = [r for r in caplog.records if r.levelname == "INFO" and "find_probes" in r.getMessage()]
        assert len(told) == 1
        assert "broken driver" in told[0].getMessage()


def test_find_probes_over_budget_stays_on_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """As ``connected_pairs`` with a GPU ``device`` and the default ``cpu_fallback``."""
    budgets: list[_backend.MemoryBudget] = []

    def refusal(step: str, need: Any, budget: _backend.MemoryBudget, op: str) -> None:
        budgets.append(budget)

    x = _raw_rows()
    labels, centroids = _blocking(x)
    lookup = _backend.nearest_centroids
    monkeypatch.setattr(_backend, "gpu_problem", lambda device: None)
    monkeypatch.setattr(_backend, "check_memory_refusal", refusal)
    monkeypatch.setattr(_backend, "release_gpu_memory", lambda: None)
    monkeypatch.setattr(_backend, "nearest_centroids", lambda u, c, m, **kwargs: lookup(u, c, m))
    find_probes(x, labels, centroids, device="gpu")
    assert budgets == [_dedup.check_budget("gpu", None, 1.0, False)]
    assert not budgets[0].allow_cpu


# --- the documented recipe, followed to the letter ---


def test_recipe_keeps_only_neighbor_clusters_others() -> None:
    """The own cluster is often outside the ``m + 1`` nearest: then one cluster too many comes back."""
    rng = np.random.default_rng(0)
    x, centroids = rng.standard_normal((1000, 16)), rng.standard_normal((12, 16))
    labels, m = rng.integers(0, 12, 1000), 2
    c32 = centroids.astype(np.float32)
    norms = np.linalg.norm(c32, axis=1, keepdims=True)
    unit = l2_normalize(np.ascontiguousarray(x, dtype=np.float32))
    near = _backend.nearest_centroids(unit, c32 / np.where(norms > 0, norms, 1), m + 1)
    others = [[c for c in row if c != own] for row, own in zip(near.tolist(), labels.tolist(), strict=True)]
    assert any(len(row) > m for row in others)
    want = [[own, *row[:m]] for row, own in zip(others, labels.tolist(), strict=True)]
    assert find_probes(x, labels, centroids, m).tolist() == want


def test_find_probes_empty_batch_with_list_labels() -> None:
    centroids = _unit(5, 8)
    assert find_probes(np.zeros((0, 8)), [], centroids).shape == (0, 3)
    with pytest.raises(ValueError, match="centroids"):
        find_probes(np.zeros((0, 8)), [], centroids[:, :4])


# --- rows with one dominant value: normalising leaves their norms furthest from 1 ---


def _dominant_rows(n: int = 200, d: int = 128) -> np.ndarray:
    rng = np.random.default_rng(0)
    x = rng.choice([-1.0, 1.0], (n, d)) * 2.3e-4 * rng.uniform(0.9, 1.1, (n, 1))
    x[:, 0] = 1
    x = x.astype(np.float32)
    norms = np.linalg.norm(l2_normalize(x).astype(np.float64), axis=1)
    assert np.abs(norms - 1).max() > 4e-7
    return x


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("grouping", ["leader", "components"])
@pytest.mark.parametrize("threshold", [0.9, 0.999998, 1.0])
def test_dedup_identity_with_dominant_values(
    threshold: float, grouping: Literal["leader", "components"], device: Literal["cpu", "gpu"]
) -> None:
    rows = _dominant_rows()
    x = np.vstack([np.random.default_rng(1).standard_normal((200, 128)).astype(np.float32), rows, rows])
    want, got = (
        _dedup.dedup(given, threshold=threshold, exact=True, grouping=grouping, device=device, unit_rows=unit_rows)
        for given, unit_rows in ((x, False), (l2_normalize(x), True))
    )
    assert len(want.drops) >= 200
    assert got.kept == want.kept
    assert got.drops == want.drops


def test_match_external_identity_with_dominant_values() -> None:
    x = _dominant_rows()
    unit = l2_normalize(x)
    ids = [[str(i) for i in range(len(x))]] * len(x)
    want = match_external(x, [x] * len(x), ids, 0.9)
    got = match_external(unit, [unit] * len(x), ids, 0.9, unit_rows=True)
    assert want.matched.all()
    assert np.array_equal(got.scores, want.scores)
    assert list(got.ids) == list(want.ids)


def _copies_that_missed(d: int = 127) -> np.ndarray:
    """Rows with one dominant value whose normalised copies have an inner product below 1 - 1e-6."""
    x = np.repeat(np.linspace(2e-4, 3e-4, 400, dtype=np.float32)[:, None], d, axis=1)
    x[:, 0] = 1
    unit = l2_normalize(x)
    x = x[np.einsum("ij,ij->i", unit, unit, dtype=np.float64) < 1 - 1.02e-6]
    assert len(x) > 10
    return x


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("grouping", ["leader", "components"])
def test_default_finds_exact_copies_of_dominant_values(
    grouping: Literal["leader", "components"], device: Literal["cpu", "gpu"]
) -> None:
    for row in _copies_that_missed()[:10]:
        x = np.stack([row, row])
        assert _dedup.dedup(x, threshold=1.0, exact=True, grouping=grouping, device=device).kept == [0]
        reference = _dedup.ReferenceVectors(vectors=x[:1], ids=["r"])
        one = _dedup.dedup(x[:1], threshold=1.0, reference=reference, exact=True, grouping=grouping, device=device)
        assert one.kept == []


def test_match_external_default_finds_exact_copies_of_dominant_values() -> None:
    x = _copies_that_missed()
    for row in x:
        assert match_external(row[None], [row[None]], [["a"]], 1.0).matched.all()
    assert match_external(x, [row[None] for row in x], [["a"]] * len(x), 1.0).matched.all()


def test_larger_norm_can_win_over_the_exact_copy() -> None:
    """The documented limit: candidates within about 2e-6 rank by inner product, and the row still matches."""
    rng = np.random.default_rng(11)
    a, o = rng.standard_normal((2, 64))
    a /= np.linalg.norm(a)
    o -= (o @ a) * a
    o /= np.linalg.norm(o)
    angle = np.sqrt(2 * 5e-7)
    row = (a * (1 - 9e-7)).astype(np.float32)[None]
    near = ((a * np.cos(angle) + o * np.sin(angle)) * (1 + 9e-7)).astype(np.float32)[None]
    for threshold in (0.9, 1.0):
        got = match_external(row, [np.vstack([row, near])], [["exact", "near"]], threshold, unit_rows=True)
        assert got.matched.all()
        assert got.ids[0] == "near"
        assert match_external(row, [row], [["exact"]], threshold, unit_rows=True).matched.all()


@pytest.mark.parametrize("neighbor_clusters", [2, 3, 7])
def test_recipe_clamps_to_the_number_of_other_clusters(neighbor_clusters: int) -> None:
    rng = np.random.default_rng(1)
    k = 3
    x, centroids = rng.standard_normal((500, 16)), rng.standard_normal((k, 16)).astype(np.float32)
    labels, m = rng.integers(0, k, 500), min(neighbor_clusters, k - 1)
    unit = l2_normalize(np.ascontiguousarray(x, dtype=np.float32))
    near = _backend.nearest_centroids(unit, centroids / np.linalg.norm(centroids, axis=1, keepdims=True), m + 1)
    want = [[own, *[c for c in row if c != own][:m]] for row, own in zip(near.tolist(), labels.tolist(), strict=True)]
    assert find_probes(x, labels, centroids, neighbor_clusters).tolist() == want


@pytest.mark.parametrize("device", _DEVICES)
def test_dedup_blocking_probes_follow_the_check_device(
    device: Literal["cpu", "gpu"], monkeypatch: pytest.MonkeyPatch
) -> None:
    """API.md: the clusters ``dedup(blocking=)`` compares are ``find_probes``'s on the device of the check."""
    rng = np.random.default_rng(0)
    half = rng.standard_normal((16, 32))
    centroids = np.vstack([half, half + 1e-7 * rng.standard_normal(half.shape)]).astype(np.float32)  # near-tied
    x, labels = rng.standard_normal((4000, 32)).astype(np.float32), rng.integers(0, 32, 4000)
    used: list[np.ndarray] = []
    probes = _dedup._probes

    def spy(*args: Any, **kwargs: Any) -> tuple[np.ndarray, bool]:
        got, on_gpu = probes(*args, **kwargs)
        used.append(got.copy())
        return got, on_gpu

    monkeypatch.setattr(_dedup, "_probes", spy)
    report = _dedup.dedup(x, blocking=(labels, centroids), device=device)
    assert report.info["check_device"] == device
    assert "check_fallback_code" not in report.info
    assert len(used) == 1
    assert np.array_equal(used[0], find_probes(x, labels, centroids, device=device))


def _lookups(monkeypatch: pytest.MonkeyPatch, gpu_error: Exception | None = None) -> list[str | None]:
    """Record the backend of every neighbour-cluster lookup; a GPU one raises ``gpu_error`` when given."""
    seen: list[str | None] = []
    real = _backend.nearest_centroids

    def lookup(*args: Any, **kwargs: Any) -> Any:
        seen.append(kwargs.get("backend"))
        if kwargs.get("backend") == "gpu":
            if gpu_error is not None:
                raise gpu_error
            kwargs.pop("backend")
            kwargs.pop("precision", None)
        return real(*args, **kwargs)

    monkeypatch.setattr(_backend, "nearest_centroids", lookup)
    monkeypatch.setattr(_backend, "release_gpu_memory", lambda: None)
    return seen


def test_dedup_blocking_looks_up_on_the_gpu_of_its_check(monkeypatch: pytest.MonkeyPatch, fake_gpu: None) -> None:
    x = blobs(3, 20)
    blocking = (np.repeat([0, 1, 2], 20), x[::20])
    want = dedup(x, blocking=blocking, device="cpu")
    assert want.info["neighbor_device"] == "cpu"
    seen = _lookups(monkeypatch)
    budgets: list[Any] = []

    def refuse_lookup(step: str, need: Any, budget: Any, op: str = "dedup") -> str | None:
        if "neighbour" in step:
            budgets.append(budget)
            return "over budget; used the CPU"
        return None

    monkeypatch.setattr(_backend, "check_memory_refusal", refuse_lookup)
    # strict and no CPU fallback: the lookup still goes to the CPU instead of raising, as before 0.2.10
    over = dedup(x, blocking=blocking, device="gpu", gpu_memory_strict=True, cpu_fallback=False)
    assert seen == [None]
    assert [(b.allow_cpu, b.strict) for b in budgets] == [(True, False)]
    assert over.info["neighbor_device"] == "cpu"
    assert over.info["neighbor_fallback_reason"] == "over budget; used the CPU"
    assert [(d.index, d.kept_index) for d in over.drops] == [(d.index, d.kept_index) for d in want.drops]
    monkeypatch.setattr(_backend, "check_memory_refusal", lambda *args: None)
    seen.clear()
    got = dedup(x, blocking=blocking, device="gpu", cpu_fallback=True)  # the check may fall back without a GPU
    assert seen == ["gpu"]
    assert got.info["neighbor_device"] == "gpu"
    assert "neighbor_fallback_reason" not in got.info
    seen.clear()
    assert dedup(x, blocking=blocking, device="cpu").info["neighbor_device"] == "cpu"
    assert seen == [None]


def test_dedup_blocking_gpu_lookup_failure_uses_the_cpu(monkeypatch: pytest.MonkeyPatch, fake_gpu: None) -> None:
    x = blobs(3, 20)
    blocking = (np.repeat([0, 1, 2], 20), x[::20])
    want = dedup(x, blocking=blocking, device="cpu")
    monkeypatch.setattr(_backend, "check_memory_refusal", lambda *args: None)
    seen = _lookups(monkeypatch, RuntimeError("HIP error: invalid device function"))
    got = dedup(x, blocking=blocking, device="gpu", cpu_fallback=True)
    assert seen == ["gpu", None]
    assert got.info["neighbor_device"] == "cpu"
    assert "invalid device function" in got.info["neighbor_fallback_reason"]
    assert [(d.index, d.kept_index) for d in got.drops] == [(d.index, d.kept_index) for d in want.drops]


def test_dedup_blocking_reference_rows_use_the_lookup_device(monkeypatch: pytest.MonkeyPatch, fake_gpu: None) -> None:
    x = blobs(3, 20)
    blocking = (np.repeat([0, 1, 2], 20), x[::20])
    reference = ReferenceVectors(x[:5].copy(), [f"r{i}" for i in range(5)])
    monkeypatch.setattr(_backend, "check_memory_refusal", lambda *args: None)
    seen = _lookups(monkeypatch)
    got = dedup(x, blocking=blocking, device="gpu", cpu_fallback=True, reference=reference)
    assert seen == ["gpu", "gpu"]  # the rows' neighbour clusters, then the reference rows' clusters
    assert set(range(5)) <= {d.index for d in got.drops if d.reference_id}  # blobs rows are near-copies too
    seen = _lookups(monkeypatch, RuntimeError("HIP error: invalid device function"))
    got = dedup(x, blocking=blocking, device="gpu", cpu_fallback=True, reference=reference)
    assert seen == ["gpu", None, None]  # the rows' lookup fell back: the references follow it to the CPU
    assert got.info["neighbor_device"] == "cpu"


def test_dedup_clustered_on_the_gpu_files_reference_rows_there(monkeypatch: pytest.MonkeyPatch, fake_gpu: None) -> None:
    x = blobs(3, 20)
    reference = ReferenceVectors(x[:5].copy(), [f"r{i}" for i in range(5)])
    real_fit = _dedup._fit

    def gpu_fit(s: Any, data: np.ndarray, k: int, seed: int, warned: Any = ()) -> Any:
        return dataclasses.replace(real_fit(dataclasses.replace(s, device="cpu"), data, k, seed, warned), backend="gpu")

    monkeypatch.setattr(_dedup, "_fit", gpu_fit)
    monkeypatch.setattr(_backend, "check_memory_refusal", lambda *args: None)
    seen = _lookups(monkeypatch)
    dedup(x, num_clusters=3, device="gpu", cpu_fallback=True, reference=reference)
    assert seen == ["gpu", "gpu"]  # the rows' neighbour clusters, then the reference rows'
    seen = _lookups(monkeypatch, RuntimeError("HIP error: invalid device function"))
    got = dedup(x, num_clusters=3, device="gpu", cpu_fallback=True, reference=reference)
    assert seen == ["gpu", None, None]  # the rows' lookup fell back: the references follow it to the CPU
    assert got.info["check_device"] == "cpu"


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("probes", [1, 2])
@pytest.mark.parametrize("path", ["given", "clustered"])
def test_dedup_finds_reference_copies_of_rows_in_near_tied_clusters(
    path: str, probes: int, device: Literal["cpu", "gpu"]
) -> None:
    """Pairs of centroids within FP32 rounding of each other: every row meets its own reference copy. From 0.2.10
    lookups of any shape rank such pairs alike (float64 products), so this holds with 1 neighbour cluster too; with
    2, both clusters of a pair are compared anyway."""
    rng = np.random.default_rng(3)
    half = rng.standard_normal((16, 32))
    centroids = np.vstack([half, half + 1e-7 * rng.standard_normal(half.shape)]).astype(np.float32)
    x = (centroids[rng.integers(0, 16, 4000)] + 0.05 * rng.standard_normal((4000, 32))).astype(np.float32)
    copies = np.arange(0, 4000, 7)  # fewer reference rows than rows: another lookup shape
    reference = ReferenceVectors(x[copies].copy(), [str(i) for i in copies])
    given = {"blocking": (rng.integers(0, 32, 4000), centroids)} if path == "given" else {"num_clusters": 32}
    got = dedup(x, device=device, reference=reference, neighbor_clusters=probes, threshold=0.9999, **given)
    assert got.info["check_device"] == device
    own = {d.index for d in got.drops if d.reference_id == str(d.index)}  # rows absorbed by their own copy
    assert own == set(copies.tolist())


# --- centroids of extreme norms ---

_EXTREME = [1e-40, 1e-30, 1e-23, 1e-22, 1e-13, 1e18, 1e19, 1e30, 5e37]


def _scaled_centroids(factor: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows, labels, centroids, and the same centroids times ``factor``: their directions are the same."""
    rng = np.random.default_rng(0)
    x = rng.standard_normal((2000, 64)).astype(np.float32)
    centroids = rng.standard_normal((20, 64)).astype(np.float32)
    scaled = (centroids.astype(np.float64) * factor).astype(np.float32)
    assert np.isfinite(scaled).all() and scaled.any(axis=1).all()
    return x, rng.integers(0, 20, 2000), centroids, scaled


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("factor", _EXTREME)
def test_centroid_norms_do_not_change_the_clusters(factor: float, device: Literal["cpu", "gpu"]) -> None:
    x, labels, centroids, scaled = _scaled_centroids(factor)
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)  # numpy's overflow warnings
        got = find_probes(x, labels, scaled, 2, device=device)
        pairs = connected_pairs(x, 0.3, blocking=(labels, scaled), device=device, list_pairs_up_to=None)
        report = _dedup.dedup(x, threshold=0.3, blocking=(labels, scaled), device=device)
    assert np.array_equal(got, find_probes(x, labels, centroids, 2, device=device))
    _same_groups(pairs, connected_pairs(x, 0.3, blocking=(labels, centroids), device=device, list_pairs_up_to=None))
    assert pairs.pair_count > 0
    want = _dedup.dedup(x, threshold=0.3, blocking=(labels, centroids), device=device)
    assert report.kept == want.kept
    assert report.drops == want.drops
    assert report.drops


def test_unit_centroids_changes_only_extreme_norms() -> None:
    """Ordinary centroids keep the bits of the plain division, also next to extreme and all-zero ones."""
    rng = np.random.default_rng(3)
    for d in (16, 768):
        for scale in (1e-9, 1.0, 1e15):
            c = (rng.standard_normal((50, d)) * scale).astype(np.float32)
            plain = c / np.linalg.norm(c, axis=1, keepdims=True)
            assert np.array_equal(_dedup.unit_centroids(c).view(np.int32), plain.view(np.int32))
            mixed = c.copy()
            mixed[1], mixed[2], mixed[3] = 0, 1e30, 1e-30
            got = _dedup.unit_centroids(mixed)
            assert got.dtype == np.float32 and got.flags.c_contiguous
            others = np.r_[0, 4:50]
            assert np.array_equal(got[others].view(np.int32), plain[others].view(np.int32))
            assert not got[1].any()
            assert np.allclose(got[2:4], 1 / np.sqrt(d), rtol=1e-6, atol=0)
