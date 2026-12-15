"""k-means++ by pools: the law of each step, the size rule, determinism and edge cases."""

from __future__ import annotations

import itertools
from collections import Counter

import numpy as np
import pytest

from emeans_core import _backend
from tests.conftest import blobs


def _unit(n: int, d: int, seed: int = 0) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _rows(x: np.ndarray, centers: np.ndarray) -> list[int]:
    return [int(np.flatnonzero((x == c).all(axis=1))[0]) for c in centers]


def _exact_second(x: np.ndarray, first: int, trials: int) -> np.ndarray:
    """Exact law of the second centre: ``trials`` draws by squared distance, the best of them kept."""
    d2 = ((x[:, None].astype(np.float64) - x[None]) ** 2).sum(-1)
    weights = d2[first] / d2[first].sum()
    law = np.zeros(len(x))
    for draws in itertools.product(range(len(x)), repeat=trials):
        p = float(np.prod(weights[list(draws)]))
        if p:
            potentials = [np.minimum(d2[first], d2[c]).sum() for c in draws]
            law[draws[int(np.argmin(potentials))]] += p
    return law


def test_pools_follow_the_law_of_a_step() -> None:
    """Points with no tied candidates (seed 22): the second centre of pooled seeding follows the exact law."""
    x = np.random.default_rng(22).standard_normal((12, 3)).astype(np.float32)
    x[:4] *= 0.2
    trials = _backend._kmeans_plusplus_trials(6)
    picks = [_rows(x, _backend._kmeans_plusplus_pools(x, 6, seed, 8))[:2] for seed in range(12000)]
    for first in (0, 5, 9):
        seen = Counter(second for f, second in picks if f == first)
        total = sum(seen.values())
        observed = np.array([seen[i] / total for i in range(len(x))])
        assert 0.5 * np.abs(observed - _exact_second(x, first, trials)).sum() < 0.05


def test_pools_and_greedy_give_the_same_potentials() -> None:
    """Over many seeds, the potential left after seeding has the same mean (rejection keeps the law)."""
    x = np.random.default_rng(5).standard_normal((40, 4)).astype(np.float32)
    d2 = ((x[:, None].astype(np.float64) - x[None]) ** 2).sum(-1)

    def potential(centers: np.ndarray) -> float:
        return float(d2[_rows(x, centers)].min(axis=0).sum())

    greedy = np.array([potential(_backend._kmeans_plusplus_greedy(x, 8, s)) for s in range(3000)])
    pools = np.array([potential(_backend._kmeans_plusplus_pools(x, 8, s, 8)) for s in range(3000)])
    se = np.sqrt(greedy.var() / len(greedy) + pools.var() / len(pools))
    assert abs(pools.mean() - greedy.mean()) < 4 * se


def test_size_rule_picks_the_method(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[str] = []
    monkeypatch.setattr(_backend, "_kmeans_plusplus_pools", lambda x, k, seed, pool: calls.append("pools") or x[:k])
    monkeypatch.setattr(_backend, "_kmeans_plusplus_greedy", lambda x, k, seed: calls.append("greedy") or x[:k])
    x = np.zeros((5000, 2), dtype=np.float32)
    _backend.kmeans_plusplus(x, 99, 0)  # n * k = 495,000
    _backend.kmeans_plusplus(x, 100, 0)  # 500,000
    assert calls == ["greedy", "pools"]


def test_below_the_rule_seeds_are_unchanged() -> None:
    """Below ``KMEANS_PP_POOL_MIN_WORK`` the greedy code runs as before (the 0.1.1 comparison relies on it)."""
    x = _unit(2000, 16)
    assert np.array_equal(_backend.kmeans_plusplus(x, 20, 3), _backend._kmeans_plusplus_greedy(x, 20, 3))


def test_pools_are_deterministic_and_seeded() -> None:
    x = _unit(6000, 32, seed=1)
    a = _backend.kmeans_plusplus(x, 100, 11)
    assert np.array_equal(a, _backend.kmeans_plusplus(x, 100, 11))
    assert not np.array_equal(a, _backend.kmeans_plusplus(x, 100, 12))
    assert a.dtype == np.float32
    assert a.shape == (100, 32)
    assert a.flags.c_contiguous
    assert len({tuple(r) for r in a}) == 100  # distinct rows: no centre drawn twice


@pytest.mark.parametrize("extra", [0, 1, 64])
def test_pools_running_out_still_give_k_distinct_centres(extra: int) -> None:
    """A pool of one step's candidates (``extra=0``) runs out at every step; the others now and then."""
    x = _unit(500, 8, seed=2)
    out = _backend._kmeans_plusplus_pools(x, 30, 0, _backend._kmeans_plusplus_trials(30) + extra)
    assert len({tuple(r) for r in out}) == 30


def test_pools_with_identical_rows() -> None:
    """Every row the same: the potential is zero after the first centre, any rows will do."""
    x = np.ones((600, 4), dtype=np.float32)
    out = _backend._kmeans_plusplus_pools(x, 50, 0, 64)
    assert out.shape == (50, 4)
    assert np.array_equal(out, x[:50])


def test_pools_with_fewer_distinct_rows_than_k() -> None:
    x = np.repeat(_unit(5, 8, seed=3), 200, axis=0)
    out = _backend._kmeans_plusplus_pools(x, 10, 1, 64)
    assert len({tuple(r) for r in out}) == 5


def test_pool_size_is_capped_by_memory() -> None:
    assert _backend._pool_size(10_000, 9) == _backend._KMEANS_PP_POOL
    big = 4_000_000
    assert _backend._pool_size(big, 9) * 4 * big <= _backend._KMEANS_PP_POOL_BYTES
    assert _backend._pool_size(10**9, 9) == 9  # never fewer than one step's candidates


def test_fit_uses_pools_above_the_rule() -> None:
    x = blobs(100, 60, seed=4)
    a = _backend.fit(x, 100, spherical=True, device="cpu", init="k-means++", seed=5)
    b = _backend.fit(x, 100, spherical=True, device="cpu", init="k-means++", seed=5)
    assert np.array_equal(a.centroids, b.centroids)
    assert a.info["init"] == "k-means++"


_HUGE_ROWS = """
import warnings
import numpy as np
from emeans_core import _backend

warnings.simplefilter("ignore", RuntimeWarning)
rng = np.random.default_rng(0)
x = rng.standard_normal((6000, 8)).astype(np.float32)
x[17] *= np.float32(1e19)  # squared norm above float32's range: a weight of inf
y = rng.standard_normal((6000, 8)).astype(np.float32) * np.float32(1e24)  # products of inf, distances of NaN
for rows in (x, y):
    for pool in (64, _backend._kmeans_plusplus_trials(100)):
        out = _backend._kmeans_plusplus_pools(rows, 100, 0, pool)
        assert out.shape == (100, 8)
    try:
        _backend.fit(rows, 100, spherical=False, device="cpu", init="auto")  # n * k = 6e5: pools
    except ValueError:
        pass  # faiss finds no nearest centroid, as after the greedy seeding
print("done")
"""


def test_pools_end_with_weights_of_inf_or_nan() -> None:
    """Every pool's first step takes its draws without the rejection test, which never holds for a weight of
    inf or NaN: seeding ends after at most ``k - 1`` pools instead of drawing new ones forever."""
    import subprocess
    import sys

    done = subprocess.run([sys.executable, "-c", _HUGE_ROWS], capture_output=True, text=True, timeout=120, check=False)
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "done"
