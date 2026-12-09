"""Triton kernel of the certified neighbour-cluster lookup (``_certified``): the 8 largest inner products
of every row with all centroids, float16 inputs summed in FP32, without writing the score matrix.

Imported only when a lookup uses it: importing it needs Triton (shipped with ROCm and CUDA builds of torch).
"""

from __future__ import annotations

from typing import Any

import triton
import triton.language as tl

SLOTS = 8
"""Candidates kept per row."""
_BM, _BN, _BK, _WARPS = 64, 256, 64, 8
"""Rows and centroids per tile, values per step, warps: the fastest of those tried on an RX 9060 XT."""
_BR, _RK = 32, 128
"""Rows and values per step when rescoring."""


@triton.jit
def _insert(v, i, v0, i0, v1, i1, v2, i2, v3, i3, v4, i4, v5, i5, v6, i6, v7, i7):  # pragma: no cover - GPU
    """Insert (v, i) per row into the sorted slots (strict ``>``: an equal value stays after)."""
    g0 = v > v0
    g1 = v > v1
    g2 = v > v2
    g3 = v > v3
    g4 = v > v4
    g5 = v > v5
    g6 = v > v6
    g7 = v > v7
    w0 = tl.where(g0, v, v0)
    j0 = tl.where(g0, i, i0)
    w1 = tl.where(g0, v0, tl.where(g1, v, v1))
    j1 = tl.where(g0, i0, tl.where(g1, i, i1))
    w2 = tl.where(g1, v1, tl.where(g2, v, v2))
    j2 = tl.where(g1, i1, tl.where(g2, i, i2))
    w3 = tl.where(g2, v2, tl.where(g3, v, v3))
    j3 = tl.where(g2, i2, tl.where(g3, i, i3))
    w4 = tl.where(g3, v3, tl.where(g4, v, v4))
    j4 = tl.where(g3, i3, tl.where(g4, i, i4))
    w5 = tl.where(g4, v4, tl.where(g5, v, v5))
    j5 = tl.where(g4, i4, tl.where(g5, i, i5))
    w6 = tl.where(g5, v5, tl.where(g6, v, v6))
    j6 = tl.where(g5, i5, tl.where(g6, i, i6))
    w7 = tl.where(g6, v6, tl.where(g7, v, v7))
    j7 = tl.where(g6, i6, tl.where(g7, i, i7))
    return w0, j0, w1, j1, w2, j2, w3, j3, w4, j4, w5, j5, w6, j6, w7, j7


@triton.jit
def _top_kernel(  # pragma: no cover - GPU
    x_ptr, c_ptr, ids_ptr, vals_ptr, n, k, d, sx, sc, bm: tl.constexpr, bn: tl.constexpr, bk: tl.constexpr
):
    """The 8 largest products of ``bm`` rows with all centroids (float16 inputs, FP32 sums)."""
    rows = tl.program_id(0) * bm + tl.arange(0, bm)
    live = rows < n
    v0 = tl.full([bm], float("-inf"), tl.float32)
    i0 = tl.full([bm], -1, tl.int32)
    v1 = tl.full([bm], float("-inf"), tl.float32)
    i1 = tl.full([bm], -1, tl.int32)
    v2 = tl.full([bm], float("-inf"), tl.float32)
    i2 = tl.full([bm], -1, tl.int32)
    v3 = tl.full([bm], float("-inf"), tl.float32)
    i3 = tl.full([bm], -1, tl.int32)
    v4 = tl.full([bm], float("-inf"), tl.float32)
    i4 = tl.full([bm], -1, tl.int32)
    v5 = tl.full([bm], float("-inf"), tl.float32)
    i5 = tl.full([bm], -1, tl.int32)
    v6 = tl.full([bm], float("-inf"), tl.float32)
    i6 = tl.full([bm], -1, tl.int32)
    v7 = tl.full([bm], float("-inf"), tl.float32)
    i7 = tl.full([bm], -1, tl.int32)
    span = tl.arange(0, bn)
    ks = tl.arange(0, bk)
    for n0 in range(0, k, bn):
        cols = n0 + span
        valid = cols < k
        acc = tl.zeros([bm, bn], dtype=tl.float32)
        for k0 in range(0, d, bk):
            kk = k0 + ks
            a = tl.load(x_ptr + rows[:, None] * sx + kk[None, :], mask=live[:, None] & (kk[None, :] < d), other=0.0)
            b = tl.load(c_ptr + cols[None, :] * sc + kk[:, None], mask=valid[None, :] & (kk[:, None] < d), other=0.0)
            acc = tl.dot(a, b, acc)
        acc = tl.where(valid[None, :], acc, float("-inf"))
        best = tl.max(acc, axis=1)
        need = tl.max((best > v7).to(tl.int32), axis=0)  # a row of the block takes one of this tile
        taken = 0
        while need > 0:
            at = tl.argmax(acc, axis=1).to(tl.int32)  # the lowest column among equal values
            v0, i0, v1, i1, v2, i2, v3, i3, v4, i4, v5, i5, v6, i6, v7, i7 = _insert(
                best, at + n0, v0, i0, v1, i1, v2, i2, v3, i3, v4, i4, v5, i5, v6, i6, v7, i7
            )
            acc = tl.where(span[None, :] == at[:, None], float("-inf"), acc)
            taken += 1
            best = tl.max(acc, axis=1)
            need = tl.where(taken < 8, tl.max((best > v7).to(tl.int32), axis=0), 0)
    tl.store(ids_ptr + rows * 8 + 0, i0, mask=live)
    tl.store(vals_ptr + rows * 8 + 0, v0, mask=live)
    tl.store(ids_ptr + rows * 8 + 1, i1, mask=live)
    tl.store(vals_ptr + rows * 8 + 1, v1, mask=live)
    tl.store(ids_ptr + rows * 8 + 2, i2, mask=live)
    tl.store(vals_ptr + rows * 8 + 2, v2, mask=live)
    tl.store(ids_ptr + rows * 8 + 3, i3, mask=live)
    tl.store(vals_ptr + rows * 8 + 3, v3, mask=live)
    tl.store(ids_ptr + rows * 8 + 4, i4, mask=live)
    tl.store(vals_ptr + rows * 8 + 4, v4, mask=live)
    tl.store(ids_ptr + rows * 8 + 5, i5, mask=live)
    tl.store(vals_ptr + rows * 8 + 5, v5, mask=live)
    tl.store(ids_ptr + rows * 8 + 6, i6, mask=live)
    tl.store(vals_ptr + rows * 8 + 6, v6, mask=live)
    tl.store(ids_ptr + rows * 8 + 7, i7, mask=live)
    tl.store(vals_ptr + rows * 8 + 7, v7, mask=live)


def top_slots(x16: Any, c16: Any) -> tuple[Any, Any]:
    """``(ids, values)`` of the ``SLOTS`` largest products per row, largest first: int32 and float32
    ``(n, SLOTS)`` tensors. Equal values keep the lower centroid first. ``x16`` and ``c16`` are
    contiguous float16 CUDA tensors, ``(n, d)`` and ``(k, d)``."""
    import torch

    n, d = x16.shape
    k = c16.shape[0]
    ids = torch.empty((n, SLOTS), dtype=torch.int32, device=x16.device)
    values = torch.empty((n, SLOTS), dtype=torch.float32, device=x16.device)
    _top_kernel[(triton.cdiv(n, _BM),)](
        x16, c16, ids, values, n, k, d, x16.stride(0), c16.stride(0), bm=_BM, bn=_BN, bk=_BK, num_warps=_WARPS
    )
    return ids, values


@triton.jit
def _rescore_kernel(  # pragma: no cover - GPU
    x_ptr, c_ptr, ids_ptr, out_ptr, norms_ptr, n, d, sx, sc, slots: tl.constexpr, br: tl.constexpr, bk: tl.constexpr
):
    """float64 products of ``br`` FP32 rows with their candidates, and the rows' float64 norms."""
    rows = tl.program_id(0) * br + tl.arange(0, br)
    live = rows < n
    ks = tl.arange(0, bk)
    sq = tl.zeros([br], dtype=tl.float64)
    for k0 in range(0, d, bk):
        kk = k0 + ks
        a = tl.load(x_ptr + rows[:, None] * sx + kk[None, :], mask=live[:, None] & (kk[None, :] < d), other=0.0)
        a = a.to(tl.float64)
        sq += tl.sum(a * a, axis=1)
    tl.store(norms_ptr + rows, tl.sqrt(sq), mask=live)
    for t in tl.static_range(slots):
        at = tl.load(ids_ptr + rows * slots + t, mask=live, other=0).to(tl.int64)
        acc = tl.zeros([br], dtype=tl.float64)
        for k0 in range(0, d, bk):
            kk = k0 + ks
            inside = live[:, None] & (kk[None, :] < d)
            a = tl.load(x_ptr + rows[:, None] * sx + kk[None, :], mask=inside, other=0.0).to(tl.float64)
            b = tl.load(c_ptr + at[:, None] * sc + kk[None, :], mask=inside, other=0.0).to(tl.float64)
            acc += tl.sum(a * b, axis=1)  # FP32 products are exact in float64
        tl.store(out_ptr + rows * slots + t, acc, mask=live)


def rescore(x32: Any, c32: Any, ids: Any) -> tuple[Any, Any]:
    """``(products, norms)``: float64 ``(n, SLOTS)`` products of FP32 rows ``x32`` with centroids
    ``c32[ids]``, and float64 ``(n,)`` row norms. Contiguous CUDA tensors."""
    import torch

    n, d = x32.shape
    out = torch.empty((n, SLOTS), dtype=torch.float64, device=x32.device)
    norms = torch.empty(n, dtype=torch.float64, device=x32.device)
    _rescore_kernel[(triton.cdiv(n, _BR),)](
        x32, c32, ids, out, norms, n, d, x32.stride(0), c32.stride(0), slots=SLOTS, br=_BR, bk=_RK, num_warps=4
    )
    return out, norms
