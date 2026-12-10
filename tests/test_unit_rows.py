"""The ``unit_rows`` option (rows given as unit-norm are checked, then used as given) and the public
``find_probes``."""

from __future__ import annotations

import warnings
from typing import Any, Literal

import numpy as np
import pytest

from emeans_core import PairGroups, _dedup, _pairs, connected_pairs, fit
from emeans_core._vectors import UNIT_TOLERANCE, checked_unit, l2_normalize
from tests.conftest import blobs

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
