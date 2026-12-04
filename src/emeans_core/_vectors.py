"""Matrix conversion, validation and normalisation shared by every component."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from emeans_core._backend import warn_once


def as_matrix(vectors: Sequence[Any]) -> np.ndarray:
    """Stack vectors into float32, raising a clear error for mixed dimensions or non-finite values."""
    if len(vectors) == 0:
        return np.zeros((0, 0), dtype=np.float32)
    dims = {len(v) for v in vectors}
    if len(dims) > 1:
        msg = f"mixed embedding dimensions: {sorted(dims)}; every document must use the same embedding model"
        raise ValueError(msg)
    x = np.asarray(vectors, dtype=np.float32)
    if x.ndim != 2 or x.shape[1] == 0:
        msg = f"embeddings must be non-empty 1-D vectors, got array of shape {x.shape}"
        raise ValueError(msg)
    bad = np.concatenate(
        [c0 + np.flatnonzero(~np.isfinite(x[c0 : c0 + _CHUNK]).all(axis=1)) for c0 in range(0, len(x), _CHUNK)]
    )
    if bad.size:
        msg = f"embeddings contain NaN or infinite values at document index(es) {bad[:10].tolist()}"
        raise ValueError(msg)
    return x


_CHUNK = 16384
"""Rows per step of the whole-matrix passes: their temporaries stay small (a 1M x 1024 matrix is
4 GB; whole-matrix temporaries would need several times that)."""


def l2_normalize(x: np.ndarray) -> np.ndarray:
    """Return unit-norm FP32 rows; all-zero rows raise ``ValueError`` (they have no direction).

    Rows go ``_CHUNK`` at a time into one output array; each row's arithmetic does not depend on
    the chunking."""
    x = np.asarray(x, dtype=np.float32)
    out = np.empty(x.shape, dtype=np.float32)
    zero: list[np.ndarray] = []
    for c0 in range(0, len(x), _CHUNK):
        rows = x[c0 : c0 + _CHUNK]
        # Scale by the max first so that very large or tiny values do not overflow or underflow.
        peak = np.max(np.abs(rows), axis=1, keepdims=True)
        is_zero = peak[:, 0] == 0
        if is_zero.any():
            zero.append(c0 + np.flatnonzero(is_zero))
            continue
        scaled = rows / peak
        out[c0 : c0 + len(rows)] = scaled / np.linalg.norm(scaled, axis=1, keepdims=True)
    if zero:
        idx = np.concatenate(zero)
        msg = f"all-zero embedding(s) at document index(es) {idx[:10].tolist()}: they have no direction to compare"
        raise ValueError(msg)
    return out


def prepare(x: np.ndarray, normalize: bool) -> np.ndarray:
    """Normalised copy when ``normalize``; otherwise the FP32 input unchanged (all-zero rows allowed)."""
    if normalize:
        return l2_normalize(x)
    return np.ascontiguousarray(x, dtype=np.float32)


def clamp_k(k: int, n: int, *, what: str) -> int:
    """Clamp ``k`` to ``n`` with a warning (used everywhere except the drop-in filter)."""
    if k > n:
        warn_once(f"clamp:{what}", "%s: k=%d is larger than the %d documents; using k=%d", what, k, n, n)
        return n
    return k
