"""Faster per-cluster sums for the CPU engine, with the same bits.

faiss's ``NumpyEmeans`` adds each batch's rows to their cluster's sum with ``np.add.at``, which took
about half the time of a CPU fit. ``add_at`` does the same additions in the same order, one cluster at a
time, so the sums are identical. ``with_fast_sums`` gives the engine that uses it, as a subclass: faiss's
own class is not changed for the rest of the process.
"""

from __future__ import annotations

import types
from typing import Any

import numpy as np

# Where grouping pays, measured on a 10-core CPU for 16 to 1,536 dimensions, 16 to 40,000 rows and 1 to
# 16,000 clusters. Each cluster costs about 1 microsecond, whatever its rows.
_MIN_DIM = 64
_MIN_VALUES = 4096
_MIN_VALUES_PER_CLUSTER = 512
# Rows gathered at a time: bounds the copy (a cluster can hold the whole batch) and keeps it in cache.
_BLOCK_ROWS = 256


def _pays(rows: int, d: int, k: int) -> bool:
    """Whether grouping is the faster way to add ``rows`` rows of ``d`` values to ``k`` sums."""
    return d >= _MIN_DIM and rows * d >= max(_MIN_VALUES, _MIN_VALUES_PER_CLUSTER * min(rows, k))


def add_at(sums: Any, labels: Any, rows: Any) -> None:
    """``np.add.at(sums, labels, rows)``, bit for bit; grouped by label where that is faster."""
    if (
        isinstance(sums, np.ndarray)
        and isinstance(labels, np.ndarray)
        and isinstance(rows, np.ndarray)
        and sums.ndim == rows.ndim == 2
        and labels.ndim == 1
        and labels.dtype.kind == "i"
        and sums.shape[1] == rows.shape[1]
        and len(labels) == len(rows)
        and sums.dtype == rows.dtype
        and _pays(len(rows), rows.shape[1], len(sums))
        and labels.min() >= 0  # -1 and the last label are the same row of sums
    ):
        _add_grouped(sums, labels, rows)
    else:
        np.add.at(sums, labels, rows)


def _add_grouped(sums: np.ndarray, labels: np.ndarray, rows: np.ndarray) -> None:
    """Each cluster's sum so far, then its rows in input order, added by one reduction over the first
    axis. With two columns or more numpy runs it row after row, which is the order of ``np.add.at``
    (a single column is summed pairwise)."""
    order = np.argsort(labels, kind="stable")
    ordered = labels[order]
    starts = np.flatnonzero(np.concatenate(([True], ordered[1:] != ordered[:-1])))
    ends = np.append(starts[1:], len(ordered))
    buffer = np.empty((min(int(np.max(ends - starts)), _BLOCK_ROWS) + 1, rows.shape[1]), dtype=rows.dtype)
    for label, start, end in zip(ordered[starts].tolist(), starts.tolist(), ends.tolist(), strict=True):
        total = sums[label]
        for begin in range(start, end, _BLOCK_ROWS):
            count = min(end - begin, _BLOCK_ROWS)
            buffer[0] = total
            # mode="clip" writes straight into ``out`` (the default buffers it); every index is valid.
            np.take(rows, order[begin : begin + count], axis=0, out=buffer[1 : count + 1], mode="clip")
            # initial=None: start from the sum itself. Starting from 0 would turn a sum of -0.0 into 0.0.
            np.add.reduce(buffer[: count + 1], axis=0, out=total, initial=None)


class _Add:
    """``np.add`` with another ``at``."""

    at = staticmethod(add_at)

    def __getattr__(self, name: str) -> Any:
        return getattr(np.add, name)

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return np.add(*args, **kwargs)


class _Numpy:
    """``numpy`` with another ``np.add.at``."""

    add = _Add()

    def __getattr__(self, name: str) -> Any:
        return getattr(np, name)


def with_fast_sums(engine: Any) -> Any:
    """A subclass of ``engine`` (faiss's ``NumpyEmeans``) whose sums use ``add_at``.

    Its ``_accumulate_core`` runs faiss's own function, given a ``np`` whose ``add.at`` is ``add_at``; a
    batch too small to gain runs the function as it is. It is a private method: when a faiss release no
    longer has it, or it no longer calls ``np.add.at``, ``engine`` is returned unchanged, slower and with
    the same results.
    """
    method = vars(engine).get("_accumulate_core")
    if (
        not isinstance(method, types.FunctionType)
        or method.__globals__.get("np") is not np
        or method.__closure__ is not None
        or method.__code__.co_varnames[:3] != ("self", "x", "index")
        or not {"np", "add", "at"} <= set(method.__code__.co_names)
    ):
        return engine
    patched = types.FunctionType(
        method.__code__, {**method.__globals__, "np": _Numpy()}, method.__name__, method.__defaults__
    )
    patched.__kwdefaults__ = method.__kwdefaults__

    def _accumulate_core(self: Any, x: Any, index: Any = None, *args: Any, **kwargs: Any) -> Any:
        # When the whole batch is too small, so is each chunk of it.
        run = patched if _pays(len(x if index is None else index), self.d, self.k) else method
        return run(self, x, index, *args, **kwargs)

    return type(engine.__name__, (engine,), {"__doc__": engine.__doc__, "_accumulate_core": _accumulate_core})
