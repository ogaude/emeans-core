"""Leader-rule engine tests moved from emeans-langchain 0.1.1 (tests/test_dedup.py)."""

from __future__ import annotations

import tracemalloc

import numpy as np

from emeans_core._dedup_core import leader_dedup
from tests.conftest import near_duplicates


def test_single_probe_paths_agree() -> None:
    """The vectorised per-cluster path and the per-row path give the same answer with one cluster."""
    x, _ = near_duplicates(800, 0.3, dim=16, noise=0.2, seed=1)
    order = np.arange(len(x))
    a, sa = leader_dedup(x, order, np.zeros((len(x), 1), dtype=np.int64), 0.9, block=64)
    b, sb = leader_dedup(x, order, np.zeros((len(x), 2), dtype=np.int64), 0.9)
    assert np.array_equal(a, b)
    np.testing.assert_allclose(sa, sb, atol=1e-6)


def test_memory_is_bounded_no_n_by_n_matrix() -> None:
    n, d = 12_000, 8
    x = np.random.default_rng(0).standard_normal((n, d)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    tracemalloc.start()
    leader_dedup(x, np.arange(n), np.zeros((n, 1), dtype=np.int64), 0.9999, block=512, tile=2048)
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert peak < n * n * 4 / 10  # an N x N float32 matrix would be 576 MB; we stay far below
