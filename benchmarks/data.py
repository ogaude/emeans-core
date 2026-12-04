"""Benchmark inputs: synthetic vectors with injected near-duplicates.

Moved from emeans-langchain 0.1.1 (``benchmarks/data.py``, synthetic part, unchanged). The real
chunked corpus stays in emeans-langchain, with the workloads that run through its components.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class Synthetic:
    x: np.ndarray
    group: np.ndarray
    """Origin of each row: rows with the same group are injected near-duplicates of each other."""
    dup_rate: float
    noise: tuple[float, float]


def synthetic(
    n: int, d: int, dup_rate: float = 0.1, seed: int = 0, noise: tuple[float, float] = (0.1, 0.35)
) -> Synthetic:
    """``n`` unit rows; ``dup_rate * n`` are noisy copies of random originals (cosine about 0.94-0.995).

    Built in place in float32 to keep peak memory near one copy of the matrix.
    """
    rng = np.random.default_rng(seed)
    n_dup = round(n * dup_rate)
    n_base = n - n_dup
    x = np.empty((n, d), dtype=np.float32)
    for b0 in range(0, n_base, 65536):
        b1 = min(n_base, b0 + 65536)
        x[b0:b1] = rng.standard_normal((b1 - b0, d), dtype=np.float32)
    src = rng.integers(0, n_base, n_dup)
    scale = rng.uniform(noise[0], noise[1], n_dup).astype(np.float32)
    for b0 in range(0, n_dup, 65536):
        b1 = min(n_dup, b0 + 65536)
        noise_rows = rng.standard_normal((b1 - b0, d), dtype=np.float32)
        noise_rows *= (scale[b0:b1] / np.sqrt(d))[:, None]
        base = x[src[b0:b1]]
        base /= np.linalg.norm(base, axis=1, keepdims=True)
        x[n_base + b0 : n_base + b1] = base + noise_rows
    for b0 in range(0, n, 65536):
        rows = x[b0 : b0 + 65536]
        rows /= np.linalg.norm(rows, axis=1, keepdims=True)
    group = np.concatenate([np.arange(n_base), src])
    perm = rng.permutation(n)
    x[:] = x[perm]
    return Synthetic(x, group[perm], dup_rate, noise)
