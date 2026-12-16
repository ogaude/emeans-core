"""Neighbour-cluster ranking that does not depend on the device, the path or the batch (0.2.10).

``nearest_centroids`` (inner product, FP32) ranks by float64 products of the FP32 inputs, equal products by lowest
centroid id. Rows whose FP32 scores are within twice the FP32 rounding bound are ranked again in float64; the rest
keep the FP32 order, which is then that order already.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
import pytest

from emeans_core import _backend, _certified, l2_normalize

_DEVICES = ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)]


def _exact(x: np.ndarray, c: np.ndarray, m: int) -> np.ndarray:
    """Reference: float64 products of the FP32 inputs, equal ones by lowest id."""
    p = x.astype(np.float64) @ c.astype(np.float64).T
    ids = np.broadcast_to(np.arange(len(c)), p.shape)
    return np.lexsort((ids, -p), axis=1)[:, :m]


def _near_tied(n: int, d: int, k: int, eps: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Unit rows around pairs of centroids ``eps`` apart (k/2 pairs)."""
    rng = np.random.default_rng(seed)
    half = rng.standard_normal((k // 2, d))
    c = l2_normalize(np.vstack([half, half + eps * rng.standard_normal(half.shape)]).astype(np.float32))
    x = l2_normalize((c[rng.integers(0, k // 2, n)] + 0.05 * rng.standard_normal((n, d))).astype(np.float32))
    return x, c


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("m", [1, 2, 3, 4])
def test_near_ties_rank_by_float64_products(device: Literal["cpu", "gpu"], m: int) -> None:
    x, c = _near_tied(3000, 64, 40, 1e-7)
    got = _backend.nearest_centroids(x, c, m, backend=device)
    want = _exact(x, c, m)
    # Products within the float64 rounding of each other are not ranked here: none in this data.
    assert np.array_equal(got, want)


@pytest.mark.parametrize("device", _DEVICES)
def test_the_rank_does_not_depend_on_the_batch(device: Literal["cpu", "gpu"]) -> None:
    x, c = _near_tied(6000, 32, 64, 1e-6)
    full = _backend.nearest_centroids(x, c, 3, backend=device)
    assert np.array_equal(_backend.nearest_centroids(x[::7].copy(), c, 3, backend=device), full[::7])
    assert np.array_equal(_backend.nearest_centroids(x[3:4].copy(), c, 3, backend=device), full[3:4])
    assert np.array_equal(_backend.nearest_centroids(x[1000:1013].copy(), c, 3, backend=device), full[1000:1013])


@pytest.mark.gpu
def test_cpu_and_gpu_rank_alike() -> None:
    for d, eps in ((16, 1e-7), (384, 1e-7), (768, 1e-6)):
        x, c = _near_tied(4000, d, 100, eps, seed=d)
        for m in (1, 2, 3, 4):
            assert np.array_equal(
                _backend.nearest_centroids(x, c, m, backend="cpu"), _backend.nearest_centroids(x, c, m, backend="gpu")
            )


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("m", [1, 3])
def test_equal_products_go_to_the_lowest_id(device: Literal["cpu", "gpu"], m: int) -> None:
    rng = np.random.default_rng(1)
    base = l2_normalize(rng.standard_normal((10, 16)).astype(np.float32))
    c = np.vstack([base, base, base])[rng.permutation(30)]  # each centroid three times, in shuffled places
    x = l2_normalize((base[rng.integers(0, 10, 500)] + 0.1 * rng.standard_normal((500, 16))).astype(np.float32))
    got = _backend.nearest_centroids(x, c, m, backend=device)
    assert np.array_equal(got, _exact(x, c, m))
    for row in got:  # the copies of the nearest centroid, lowest id first
        copies = np.flatnonzero((c == c[row[0]]).all(axis=1))
        assert list(row[: min(m, 3)]) == list(copies[: min(m, 3)])


def test_rows_whose_candidates_may_miss_one_take_every_centroid() -> None:
    """Many centroids tied with the m-th: more than the m + 2 fetched, and more than m + 8."""
    rng = np.random.default_rng(2)
    base = l2_normalize(rng.standard_normal((1, 8)).astype(np.float32))
    c = np.vstack([l2_normalize(rng.standard_normal((20, 8)).astype(np.float32)), np.repeat(base, 12, axis=0)])
    c = c[rng.permutation(len(c))]
    x = np.repeat(base, 5, axis=0)
    for m in (1, 2, 3):
        assert np.array_equal(_backend.nearest_centroids(x, c, m), _exact(x, c, m))


def test_rank_near_ties_corrects_a_swapped_fp32_order() -> None:
    """Candidates handed over in the wrong order within the rounding bound: ranked again; far apart: kept."""
    rng = np.random.default_rng(4)
    x, c = _near_tied(400, 48, 20, 1e-8)
    want = _exact(x, c, 3)
    p = x.astype(np.float64) @ c.astype(np.float64).T
    ids = np.argsort(-p, axis=1)[:, :5]
    swap = rng.random(len(x)) < 0.5
    ids[swap, :2] = ids[swap, 1::-1]  # pairs 1e-8 apart: within the bound
    scores = np.take_along_axis(p, ids, axis=1).astype(np.float32)
    assert np.array_equal(_backend.rank_near_ties(x, c, ids, scores, 3), want)


@pytest.mark.gpu
def test_the_certified_path_ranks_alike(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("triton")
    x, c = _near_tied(5000, 64, 40, 1e-7)
    for m in (1, 3):
        plain = _backend.nearest_centroids(x, c, m, backend="gpu")
        monkeypatch.setattr(_certified, "MIN_WORK", 0)
        monkeypatch.setattr(_certified, "MIN_WORK_ONE", 0)
        certified = _backend.nearest_centroids(x, c, m, backend="gpu")
        monkeypatch.undo()
        assert np.array_equal(certified, plain)
        assert np.array_equal(certified, _exact(x, c, m))


@pytest.mark.parametrize("device", _DEVICES)
def test_all_zero_rows_take_the_lowest_ids_quickly(device: Literal["cpu", "gpu"]) -> None:
    """Every product of an all-zero row is 0: its first m ids, without ranking every centroid in float64."""
    rng = np.random.default_rng(5)
    c = l2_normalize(rng.standard_normal((5000, 64)).astype(np.float32))
    x = l2_normalize(rng.standard_normal((300, 64)).astype(np.float32))
    x[::3] = 0
    got = _backend.nearest_centroids(x, c, 3, backend=device)
    assert np.array_equal(got, _exact(x, c, 3))
    assert (got[::3] == [0, 1, 2]).all()


def test_ties_wider_than_the_candidates_are_ranked_in_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
    """Many copies of the nearest centroid, ranked against every centroid in blocks smaller than k."""
    monkeypatch.setattr(_backend, "_TIE_BYTES", 4096)
    rng = np.random.default_rng(6)
    base = l2_normalize(rng.standard_normal((1, 8)).astype(np.float32))
    c = np.vstack([l2_normalize(rng.standard_normal((200, 8)).astype(np.float32)), np.repeat(base, 30, axis=0)])
    c = c[rng.permutation(len(c))]
    x = np.vstack([np.repeat(base, 4, axis=0), l2_normalize(rng.standard_normal((20, 8)).astype(np.float32))])
    for m in (1, 4, 12):
        assert np.array_equal(_backend.nearest_centroids(x, c, m), _exact(x, c, m))


@pytest.mark.parametrize("device", _DEVICES)
@pytest.mark.parametrize("m", [20, 99, 100])
def test_many_neighbours_rank_exactly(device: Literal["cpu", "gpu"], m: int) -> None:
    x, c = _near_tied(1500, 32, 100, 1e-7)
    assert np.array_equal(_backend.nearest_centroids(x, c, m, backend=device), _exact(x, c, m))
