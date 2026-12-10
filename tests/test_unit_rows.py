"""The ``unit_rows`` option (rows given as unit-norm are checked, then used as given) and the public
``find_probes``."""

from __future__ import annotations

import numpy as np
import pytest

from emeans_core._vectors import UNIT_TOLERANCE, checked_unit, l2_normalize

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
