"""Nearest-centroid assignment: reusable assigners, and FP32-exact GPU ranking under reduced precision.

When the host process lets torch run FP32 matrix products in reduced precision (TF32 and the
like, see ``_backend.fp32_matmul_reduced``), a product can put a row on the wrong side of a near-tie
between two centroids. GPU labels then come from ``exact_top``: the (possibly reduced) product only
picks candidates, which are ranked again in FP32 with element-wise products (not affected by those
settings); rows where a centroid left out could still win are ranked on the CPU.
"""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np

from emeans_core import _backend

MARGIN = 2e-2
"""Bound on the reduced-precision error of a product, relative to ``|x| * max |c|`` (TF32 errs by
about 1e-3 on unit vectors, bf16 by about 8e-3, as in the duplicate check)."""

EXTRA_CANDIDATES = 8
"""Candidates taken beyond the ``m`` needed before the exact ranking."""

EXACT_BYTES = 1 << 28
"""Bound on each float32 temporary of the exact ranking (256 MiB): the ``(rows, k)`` coarse
products and the ``(rows, candidates, d)`` gathers. Rows are ranked in slices that fit it,
whatever chunk the caller uploaded."""


class Assigner(Protocol):
    """Assigns rows to the nearest centroid of a fixed set of centroids, built once, called many times."""

    def assign(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """``(scores, labels)`` for each row: float32 scores (cosine similarity when spherical,
        otherwise squared L2 distance) and int64 centroid ids, from an FP32 assignment."""
        ...


def _coarse(rows: Any, c: Any) -> Any:
    """The product that only picks candidates (separate so tests can emulate reduced precision)."""
    return rows @ c.T


def _exact_cpu(x: np.ndarray, centroids: np.ndarray, m: int, spherical: bool) -> tuple[np.ndarray, np.ndarray]:
    """FP32 top ``m`` on the CPU, ties to the lowest centroid id: (scores, ids)."""
    x = np.ascontiguousarray(x, dtype=np.float32)
    ip = x @ centroids.T
    key = ip if spherical else 2.0 * ip - np.einsum("ij,ij->i", centroids, centroids)[None, :]
    ids = np.argsort(-key, axis=1, kind="stable")[:, :m]
    if spherical:
        scores = np.take_along_axis(ip, ids, axis=1)
    else:
        diff = x[:, None, :] - centroids[ids]
        scores = np.einsum("ijk,ijk->ij", diff, diff)
    return scores.astype(np.float32), ids.astype(np.int64)


def exact_top(
    torch: Any, rows: Any, c: Any, m: int, *, spherical: bool, centroids_np: np.ndarray, rows_np: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """FP32-exact top ``m`` centroids of GPU ``rows``: ``(scores, ids)`` as numpy arrays, best first.

    ``spherical``: largest inner product (scores are inner products); otherwise smallest squared
    L2 distance (scores are squared distances). Ties go to the lowest centroid id. Rows are ranked
    in slices so that no temporary exceeds ``EXACT_BYTES``.
    """
    k, d = c.shape
    t = min(k, m + EXTRA_CANDIDATES)
    step = max(1, EXACT_BYTES // (4 * max(t * max(1, d), k)))
    if len(rows) <= step:
        return _exact_top_slice(torch, rows, c, m, spherical=spherical, centroids_np=centroids_np, rows_np=rows_np)
    parts = [
        _exact_top_slice(
            torch,
            rows[b : b + step],
            c,
            m,
            spherical=spherical,
            centroids_np=centroids_np,
            rows_np=rows_np[b : b + step],
        )
        for b in range(0, len(rows), step)
    ]
    return np.concatenate([p[0] for p in parts]), np.concatenate([p[1] for p in parts])


def _exact_top_slice(
    torch: Any, rows: Any, c: Any, m: int, *, spherical: bool, centroids_np: np.ndarray, rows_np: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    k = c.shape[0]
    t = min(k, m + EXTRA_CANDIDATES)
    ip = _coarse(rows, c)
    c_sq = (c * c).sum(dim=1)
    key = ip if spherical else 2.0 * ip - c_sq[None, :]
    coarse_key, cand = torch.topk(key, t, dim=1)
    del ip, key  # the largest temporaries when k is large: not needed next to the gathers below
    cand, _ = torch.sort(cand, dim=1)  # by id, so the stable sort below breaks ties by the lowest id
    picked = c[cand]
    if spherical:
        exact = (rows[:, None, :] * picked).sum(dim=2)
        exact_key = exact
    else:
        diff = rows[:, None, :] - picked
        del picked
        exact = (diff * diff).sum(dim=2)
        exact_key = -exact
    order = torch.sort(exact_key, dim=1, descending=True, stable=True).indices[:, :m]
    ids = cand.gather(1, order)
    scores = exact.gather(1, order)
    ids_np = ids.cpu().numpy().astype(np.int64)
    scores_np = scores.float().cpu().numpy().astype(np.float32)
    if t < k:
        # A centroid left out has a coarse key at most coarse_key[:, -1]; its exact key is at most that
        # plus the error bound. If that could beat the m-th exact key, rank the row on the CPU.
        bound = MARGIN * rows.norm(dim=1) * c.norm(dim=1).max() * (1.0 if spherical else 2.0)
        mth = exact_key.gather(1, order[:, -1:]).squeeze(1)
        if not spherical:
            # exact_key is -|x - c|^2 = 2 x.c - |c|^2 - |x|^2: put it on the coarse key's scale.
            mth = mth + (rows * rows).sum(dim=1)
        unsafe = (coarse_key[:, -1] + bound >= mth).nonzero(as_tuple=True)[0].cpu().numpy()
        if unsafe.size:
            s_cpu, i_cpu = _exact_cpu(rows_np[unsafe], centroids_np, m, spherical)
            scores_np[unsafe], ids_np[unsafe] = s_cpu, i_cpu
    return scores_np, ids_np


def reduced_precision() -> bool:
    """Whether GPU products may run in reduced precision in this process (torch already loaded)."""
    return _backend.fp32_matmul_reduced(_backend._torch())


# ---------------------------------------------------------------------------- assigners


class _CpuAssigner:
    def __init__(self, centroids: np.ndarray, *, spherical: bool) -> None:
        k, d = centroids.shape
        self._em = _backend.cpu_engine()(d, k, spherical=spherical, unused_threshold=_backend.unused_threshold(d))
        self._em.centroids = centroids

    def assign(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(over="ignore"):  # float64 beyond the float32 range: inf, reported below
            x = np.ascontiguousarray(x, dtype=np.float32)
        work = float(x.size) * len(self._em.centroids)
        _backend.check_rows(x, self._em.centroids.shape[1], what="x", one_thread=_backend.faiss_threaded(work))
        with _backend.cpu_threads_for(work):
            score, labels = self._em.assign(x)
        return np.asarray(score, dtype=np.float32), np.asarray(labels, dtype=np.int64)


class _GpuAssigner:
    """FP32 assignment on the GPU through the chosen rung's engine; exact ranking when reduced."""

    def __init__(self, centroids: np.ndarray, *, spherical: bool, backend: Any, chunk: int = 65536) -> None:
        self._torch = _backend._torch()
        module = _backend.gpu_engine(backend.engine)
        k, d = centroids.shape
        self._spherical = spherical
        self._chunk = chunk
        self._centroids = centroids
        extra = {"assignment_backend": backend.assignment_backend}
        self._em = module.QuantizedEmeans(
            d, k, spherical=spherical, quantizer=None, unused_threshold=_backend.unused_threshold(d), **extra
        )
        self._c = self._torch.from_numpy(centroids).to("cuda")
        self._em.centroids = self._c

    def assign(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        with np.errstate(over="ignore"):  # float64 beyond the float32 range: inf, reported below
            x = np.ascontiguousarray(x, dtype=np.float32)
        _backend.check_rows(x, self._centroids.shape[1], what="x")
        scores = np.empty(len(x), dtype=np.float32)
        labels = np.empty(len(x), dtype=np.int64)
        reduced = reduced_precision()
        for begin in range(0, len(x), self._chunk):
            part = x[begin : begin + self._chunk]
            rows = self._torch.from_numpy(part).to("cuda")
            try:
                if reduced:
                    s, i = exact_top(
                        self._torch,
                        rows,
                        self._c,
                        1,
                        spherical=self._spherical,
                        centroids_np=self._centroids,
                        rows_np=part,
                    )
                    scores[begin : begin + len(part)], labels[begin : begin + len(part)] = s[:, 0], i[:, 0]
                else:
                    s, i = self._em.assign(rows)
                    scores[begin : begin + len(part)] = s.float().cpu().numpy()
                    labels[begin : begin + len(part)] = i.cpu().numpy()
            finally:
                del rows
        return scores, labels


def make_assigner(centroids: np.ndarray, *, spherical: bool, backend: Any = None) -> Assigner:
    """An assigner for fixed ``(k, d)`` centroids on ``backend`` (a ``Backend`` from
    ``select_backend``; ``None`` or a CPU backend gives the CPU assigner).

    Its ``assign(x)`` returns ``(scores, labels)``: float32 cosine similarities (``spherical=True``,
    for unit rows) or squared L2 distances, and int64 centroid ids. Labels always come from an FP32
    assignment: when the host lets torch run FP32 products in reduced precision (TF32), the GPU
    assigner ranks candidates again exactly. Build it once per set of centroids and reuse it.
    """
    c = np.ascontiguousarray(centroids, dtype=np.float32)
    if c.ndim != 2 or len(c) == 0:
        msg = f"centroids must be a non-empty (k, d) matrix, got shape {c.shape}"
        raise ValueError(msg)
    if not np.isfinite(c).all():
        msg = "centroids contain NaN or infinite values"
        raise ValueError(msg)
    if backend is None or backend.assignment_backend is None:
        return _CpuAssigner(c, spherical=spherical)
    return _GpuAssigner(c, spherical=spherical, backend=backend)
