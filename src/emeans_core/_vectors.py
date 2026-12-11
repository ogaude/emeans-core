"""Matrix conversion, validation and normalisation shared by every component."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np

from emeans_core._backend import warn_once


def where(rows: np.ndarray, ids: Sequence[Any] | None) -> str:
    """Name the first 10 offending rows in an error: their ids when given, else their indexes."""
    first = [int(i) for i in np.asarray(rows)[:10]]
    if ids is None:
        return f"document index(es) {first}"
    return f"document id(s) {[ids[i] for i in first]}"


def _check_ids(ids: Sequence[Any] | None, n: int) -> None:
    if ids is not None and len(ids) != n:
        msg = f"ids has {len(ids)} entries for {n} rows"
        raise ValueError(msg)


def as_matrix(vectors: Sequence[Any], *, ids: Sequence[Any] | None = None) -> np.ndarray:
    """Stack vectors into float32, raising a clear error for mixed dimensions or non-finite values.

    ``ids`` (one per vector) makes errors name document ids instead of indexes."""
    _check_ids(ids, len(vectors))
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
        msg = f"embeddings contain NaN or infinite values at {where(bad, ids)}"
        raise ValueError(msg)
    return x


_CHUNK = 16384
"""Rows per step of the whole-matrix passes: their temporaries stay small (a 1M x 1024 matrix is
4 GB; whole-matrix temporaries would need several times that)."""

_NORMALIZE_VALUES = 1 << 18
"""Values per step of ``l2_normalize``: its working arrays then stay in the CPU cache, which makes it
about twice as fast as steps of ``_CHUNK`` rows at 300,000 x 768. They are allocated once per call: a
block-sized temporary (1 MB) is above glibc's initial mmap threshold, and where glibc does not raise it
(held at 128 KiB), new pages for every block made the scaled method 2.9 times slower (0.94 s against
0.32 s at 300,000 x 768); where it does, the speed is the same."""

_SQUARES = (2.0**-200, 2.0**200)
"""Squared norms outside which ``method="direct"`` takes the scaled path for a row: one over its norm would
leave the FP32 range, or lose bits as a subnormal."""

ZERO_ROWS: tuple[str, ...] = ("raise", "keep")
"""Values of ``l2_normalize``'s ``zero_rows``."""

METHODS: tuple[str, ...] = ("scaled", "direct")
"""Values of ``l2_normalize``'s ``method``."""


EXACT_VALUES = 1 << 22
"""Values per side gathered at a time to compute similarities again in float64."""


def product_error(d: int) -> float:
    """Bound on the difference between an FP32 inner product of two unit rows and their cosine similarity:
    ``d`` roundings of at most 2^-24 each, whatever the order of the sum, and the rounding of the norms.
    Products on a GPU come within a factor of 10 of it for rows with entries of equal size."""
    return 1.01 * d * 2.0**-24 + 2e-6


def _check_matrix(x: np.ndarray) -> None:
    if x.ndim == 0 or (len(x) and (x.ndim != 2 or x.shape[1] == 0)):
        msg = f"vectors must be a 2-D matrix of non-empty rows, got shape {x.shape}"
        raise ValueError(msg)


def l2_normalize(
    x: np.ndarray,
    *,
    dtype: type[np.floating[Any]] | np.dtype[Any] = np.float32,
    ids: Sequence[Any] | None = None,
    zero_rows: str = "raise",
    method: str = "scaled",
) -> np.ndarray:
    """Return unit-norm FP32 rows. All-zero rows have no direction: they raise ``ValueError``, or stay
    zero with ``zero_rows="keep"`` (their similarity to every row is then 0).

    ``method="scaled"`` (default) divides each row by its largest absolute value, then by its norm: the
    results of emeans-langchain 0.1.1, bit for bit. ``method="direct"`` (FP32 arithmetic only) multiplies
    each row by one over its norm, whose squares are summed in float64: faster (about 1.1 to 1.2 times
    at 500,000 x 768 and at 10,000) and closer to the exact result, but different in the last bits.
    Rows with a norm below 2^-100 or above 2^100, or with NaN or infinite values, take the scaled path.

    ``dtype`` is the arithmetic's precision: ``np.float32`` (default) works on the FP32 input;
    ``np.float64`` reads the input as float64, computes in float64 and casts the result to FP32
    (emeans-haystack's steps, bit for bit). ``ids`` (one per row) makes errors name document ids
    instead of indexes.

    Rows go a block at a time into one output array. For C-contiguous input a row's result does not
    depend on the blocks; in other layouts, a row alone in its block can differ in the last bits."""
    if zero_rows not in ZERO_ROWS:
        msg = f"zero_rows must be one of {ZERO_ROWS}, got {zero_rows!r}"
        raise ValueError(msg)
    if method not in METHODS:
        msg = f"method must be one of {METHODS}, got {method!r}"
        raise ValueError(msg)
    work = np.dtype(dtype)
    if work not in (np.float32, np.float64):
        msg = f"dtype must be float32 or float64, got {work}"
        raise ValueError(msg)
    if method == "direct" and work != np.float32:
        msg = f"method='direct' works in float32 arithmetic only, got dtype {work}"
        raise ValueError(msg)
    x = np.asarray(x, dtype=work)
    _check_matrix(x)
    _check_ids(ids, len(x))
    out = np.empty(x.shape, dtype=np.float32)
    zero: list[np.ndarray] = []
    step = _CHUNK
    if x.flags.c_contiguous and x.size:  # other layouts sum a row in an order that a one-row block would change
        step = min(_CHUNK, max(1, _NORMALIZE_VALUES // x.shape[1]))
    buffers = None
    if method == "scaled" and x.size and x.flags.c_contiguous:  # other layouts keep numpy's own temporaries
        # Working arrays reused by every block; float64 work needs its own result array before the cast.
        shape = (min(step, len(x)), x.shape[1])
        buffers = (np.empty(shape, dtype=work), None if work == np.float32 else np.empty(shape, dtype=work))
    for c0 in range(0, len(x), step):
        rows = x[c0 : c0 + step]
        if method == "direct":
            # Squares summed in float64: no FP32 value overflows or underflows there.
            sq = np.einsum("ij,ij->i", rows, rows, dtype=np.float64)
            plain = (sq >= _SQUARES[0]) & (sq <= _SQUARES[1])  # False for NaN
            if plain.all():
                np.multiply(rows, (1.0 / np.sqrt(sq)).astype(np.float32)[:, None], out=out[c0 : c0 + len(rows)])
                continue
            at = np.flatnonzero(plain)
            out[c0 + at] = rows[at] * (1.0 / np.sqrt(sq[at])).astype(np.float32)[:, None]
            rest = np.flatnonzero(~plain)  # zero, tiny, huge or non-finite rows
            out[c0 + rest] = _scaled(rows[rest], c0 + rest, zero_rows, zero)
            continue
        if buffers is None:  # their layout decides the order of the sums
            out[c0 : c0 + len(rows)] = _scaled(rows, c0 + np.arange(len(rows)), zero_rows, zero)
            continue
        work_rows, result = buffers
        dst = out[c0 : c0 + len(rows)] if result is None else result[: len(rows)]
        _scaled(rows, c0 + np.arange(len(rows)), zero_rows, zero, dst=dst, work=work_rows[: len(rows)])
        if result is not None:
            out[c0 : c0 + len(rows)] = dst
    if zero:
        idx = np.concatenate(zero)
        msg = f"all-zero embedding(s) at {where(idx, ids)}: they have no direction to compare"
        raise ValueError(msg)
    return out


def _scaled(
    rows: np.ndarray,
    index: np.ndarray,
    zero_rows: str,
    zero: list[np.ndarray],
    *,
    dst: np.ndarray | None = None,
    work: np.ndarray | None = None,
) -> np.ndarray:
    """Unit rows, each divided by its largest absolute value first so that very large or tiny values do
    not overflow or underflow. All-zero rows are appended to ``zero`` (by ``index``) with
    ``zero_rows="raise"``, and stay zero otherwise.

    With ``dst`` and ``work`` (C-contiguous, the shape of ``rows``, in ``rows``' dtype; ``rows`` C-contiguous
    too) the result goes into ``dst`` and ``work`` holds the absolute values, then the squares: the
    operations of ``np.max(np.abs(rows))``, ``rows / peak`` and ``np.linalg.norm`` (which sums the squares
    with ``np.add.reduce``), done in place, with the same results bit for bit. Without them numpy allocates
    its temporaries, in a layout that follows ``rows``' (which decides the order of the sums)."""
    in_place = dst is not None and work is not None
    peak = np.max(np.abs(rows, out=work) if in_place else np.abs(rows), axis=1, keepdims=True)
    is_zero = peak[:, 0] == 0
    any_zero = bool(is_zero.any())
    if any_zero:
        if zero_rows == "raise":
            zero.append(index[is_zero])
        peak[is_zero] = 1
    scaled: np.ndarray
    if in_place:
        scaled = np.divide(rows, peak, out=dst)
        norm = np.sqrt(np.add.reduce(np.multiply(scaled, scaled, out=work), axis=1, keepdims=True))
    else:
        scaled = rows / peak
        norm = np.linalg.norm(scaled, axis=1, keepdims=True)
    if any_zero:
        norm[is_zero] = 1
    scaled /= norm
    return scaled


def exact_similarities(a: np.ndarray, b: np.ndarray, *, cosine: bool = False) -> np.ndarray:
    """Inner products in float64 of the rows of ``a`` with those of ``b`` (or with ``b``, one row). ``cosine``
    divides them by the norms, for rows given as unit-norm: they may be off 1 by ``UNIT_TOLERANCE``, and
    the product of two copies then off 1 by twice that."""
    dot: np.ndarray = np.einsum("ij,ij->i" if b.ndim == 2 else "ij,j->i", a, b, dtype=np.float64)
    if cosine:
        squares = np.einsum("...j,...j->...", b, b, dtype=np.float64)
        dot /= np.sqrt(np.einsum("ij,ij->i", a, a, dtype=np.float64) * squares)
    return dot


def row_norms(x: np.ndarray) -> np.ndarray:
    """The rows' norms, computed in float64 a block of rows at a time and rounded to float32."""
    out = np.empty(len(x), dtype=np.float32)
    for c0 in range(0, len(x), _CHUNK):
        rows = x[c0 : c0 + _CHUNK]
        out[c0 : c0 + _CHUNK] = np.sqrt(np.einsum("ij,ij->i", rows, rows, dtype=np.float64))
    return out


UNIT_TOLERANCE = 1e-6
"""Largest ``|norm - 1|`` a row given as unit-norm (``unit_rows=True``) may have, its norm computed in float64."""


FP32_NORM_ERROR = 4e-7
"""Above the ``|norm - 1|`` that normalising in FP32 leaves (2.7e-7 at most, measured). Up to it, the inner
product of two copies stays within ``dedup``'s tolerance of 1, and rows given as unit-norm are compared as
rows normalised here are, with the same results bit for bit. Beyond it, similarities need the norms."""


def needs_norms(x: np.ndarray) -> bool:
    """Whether a row of ``x``, given as unit-norm, has a norm off 1 by more than ``FP32_NORM_ERROR``."""
    return bool((np.abs(row_norms(x).astype(np.float64) - 1.0) > FP32_NORM_ERROR).any())


def unit_problems(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Indexes of the rows of the FP32 matrix ``x`` whose float64 norm is off 1 by more than
    ``UNIT_TOLERANCE``, and of its all-zero rows (int64, in row order). The squares are summed in float64
    a block of rows at a time, with no copy of the rows."""
    n = len(x)
    if n == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    step = min(_CHUNK, max(1, _NORMALIZE_VALUES // max(1, x.shape[1])))
    off: list[np.ndarray] = []
    zero: list[np.ndarray] = []
    for c0 in range(0, n, step):
        rows = x[c0 : c0 + step]
        sq = np.einsum("ij,ij->i", rows, rows, dtype=np.float64)
        is_zero = sq == 0
        off.append(c0 + np.flatnonzero(~is_zero & (np.abs(np.sqrt(sq) - 1.0) > UNIT_TOLERANCE)))
        zero.append(c0 + np.flatnonzero(is_zero))
    return np.concatenate(off).astype(np.int64), np.concatenate(zero).astype(np.int64)


def checked_unit(x: np.ndarray, *, ids: Sequence[Any] | None = None, zero_rows: str = "raise") -> np.ndarray:
    """Rows given as unit-norm (``unit_rows=True``), checked and returned with their bits unchanged.

    ``x`` must already be FP32, C-contiguous and finite; its shape is checked as in ``l2_normalize``. A row
    whose norm, computed in float64, is off 1 by more than ``UNIT_TOLERANCE`` raises ``ValueError`` naming it
    (its id when ``ids`` are given); this is checked before all-zero rows, which follow ``zero_rows`` as in
    ``l2_normalize`` (``"raise"`` with the same message, or ``"keep"``). ``x`` is never written to: it is
    returned itself when writeable, else as a writeable copy with the same bits (so that
    ``torch.from_numpy`` on the GPU paths does not warn)."""
    if zero_rows not in ZERO_ROWS:
        msg = f"zero_rows must be one of {ZERO_ROWS}, got {zero_rows!r}"
        raise ValueError(msg)
    _check_matrix(x)
    off, zero = unit_problems(x)
    if off.size:
        msg = (
            f"rows given as unit-norm (unit_rows=True) have norms off 1 by more than {UNIT_TOLERANCE} at "
            f"{where(off, ids)}; pass unit_rows=False to normalise them"
        )
        raise ValueError(msg)
    if zero_rows == "raise" and zero.size:
        msg = f"all-zero embedding(s) at {where(zero, ids)}: they have no direction to compare"
        raise ValueError(msg)
    return x if x.flags.writeable else np.array(x)


def prepare(
    x: np.ndarray,
    normalize: bool,
    *,
    normalize_dtype: type[np.floating[Any]] | np.dtype[Any] = np.float32,
    ids: Sequence[Any] | None = None,
) -> np.ndarray:
    """Normalised copy when ``normalize`` (``l2_normalize`` with ``dtype=normalize_dtype``);
    otherwise the FP32 input unchanged (all-zero rows allowed)."""
    if normalize:
        return l2_normalize(x, dtype=normalize_dtype, ids=ids)
    return np.ascontiguousarray(x, dtype=np.float32)


def clamp_k(k: int, n: int, *, what: str) -> int:
    """Clamp ``k`` to ``n``, with a one-time warning naming ``what``."""
    if k > n:
        warn_once(f"clamp:{what}", "%s: k=%d is larger than the %d documents; using k=%d", what, k, n, n)
        return n
    return k
