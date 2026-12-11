"""Certified neighbour-cluster lookup on the GPU: exact inner-product ranking at float16 cost.

A fused kernel (``_topk_kernel.top_slots``) keeps the 8 largest products of every row with the
centroids, from float16 inputs summed in FP32. Each such product is within a bound ``B`` of the exact one
(``error_bound``). A second kernel (``_topk_kernel.rescore``) computes the 8 candidates' products in float64,
and they are sorted. When the ``m``-th of them is above ``a_8 + B`` (``a_8``: the kernel's 8th value), no
centroid outside the 8 can enter: the first ``m`` are the exact ``m`` nearest, in the exact order. The other
rows (a handful on real data) take their 8 best by FP32 brute force, ranked again by float64 products.

Exact here means the float64 order of the FP32 inputs (FP32 brute force for the rows of step 3); exactly
equal products have no fixed order.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

SLOTS = 8
"""Candidates per row: the kernel's width (``_topk_kernel.SLOTS``)."""
MAX_M = 4
"""Most neighbours looked up this way: rows are certified by the spare slots, and with fewer than four
spare most rows of spread data were not (on Gaussian rows, 74% at m = 7; at m = 3,
0.02% of 200,000 x 384 with 2,000 centroids and 0.20% of 500,000 x 768 with 50,000)."""
MIN_CELLS = 1 << 27
"""Smallest ``n * k`` that uses the kernel: below it the plain products are as fast, and the kernel's first
compilation in a process (about a second, cached on disk by Triton) would not pay."""
_ROWS = 32768
"""Rows per chunk: their float16 and FP32 copies take 150 MB at 768 dimensions."""
_BRUTE_BYTES = 256 << 20
"""FP32 products of the rows left to brute force, at a time."""


def error_bound(d: int, row_norms: Any, centroid_norm: float) -> Any:
    """Bound on ``|FP32 sum of float16-rounded products - exact product|`` per row (works on numpy
    arrays and torch tensors). Rounding to float16 changes a value by 2^-11 of it, or by 2^-25 when it is
    subnormal there (or flushed to zero); the FP32 sum of ``d`` terms adds ``d`` roundings of 2^-24 at most.
    By Cauchy-Schwarz the terms sum to at most ``|x| |c|``, and ``|x|_1 <= sqrt(d) |x|``. Twice that,
    as a margin for the order and the internal precision of the matrix units."""
    rel = 2.0**-10 + 2.0**-22 + d * 2.0**-24
    return 2.02 * (rel * row_norms * centroid_norm + 2.0**-25 * math.sqrt(d) * (row_norms + centroid_norm))


def gpu_bytes(n: int, d: int, k: int) -> int:
    """Bound on the GPU memory ``nearest`` allocates: FP32 and float16 centroids; a chunk of rows in FP32
    and float16; per row, the candidates' ids, values, float64 products, order and picks; FP32 products of
    the rows left to brute force, and those rows."""
    rows = min(n, _ROWS)
    return 6 * k * d + rows * (6 * d + 64 * SLOTS) + _BRUTE_BYTES + 4 * d * (_BRUTE_BYTES // (4 * k) + 1)


def usable(torch: Any, n: int, k: int, m: int) -> bool:
    """Whether a lookup of ``m`` nearest among ``k`` centroids for ``n`` rows takes this path: ROCm (the
    hardware it was measured on), at most ``MAX_M`` neighbours, enough work, and Triton importable."""
    if getattr(getattr(torch, "version", None), "hip", None) is None or not m <= MAX_M < SLOTS < k or n * k < MIN_CELLS:
        return False
    try:
        import triton  # noqa: F401
    except Exception:
        return False
    return True


def nearest(torch: Any, x: Any, centroids: np.ndarray, m: int, rows_of: Any, fallback: Any) -> np.ndarray:
    """The ``m`` nearest centroids of every row by inner product, nearest first, int64 ``(n, m)``.

    ``rows_of(begin, end)`` gives FP32 rows ``begin:end`` of ``x`` as a C-contiguous numpy array (checked
    there for a public call). ``fallback(rows_np, count)`` gives their ``count`` nearest by FP32 brute force
    on the GPU. Rows and
    centroids must fit float16 (``_fp16_safe``)."""
    from emeans_core._topk_kernel import rescore, top_slots

    c_np = np.ascontiguousarray(centroids, dtype=np.float32)
    c32 = torch.from_numpy(c_np).to("cuda")
    c16 = c32.half()
    d = c_np.shape[1]
    c_norm = float(np.sqrt(np.einsum("ij,ij->i", c_np, c_np, dtype=np.float64).max()))
    n = len(x)
    out = np.empty((n, m), dtype=np.int64)
    for begin in range(0, n, _ROWS):
        part = rows_of(begin, min(begin + _ROWS, n))
        rows = torch.from_numpy(part).to("cuda")
        ids, approx = top_slots(rows.half(), c16)
        exact, norms = rescore(rows, c32, ids)
        order = torch.argsort(-exact, dim=1, stable=True)[:, :m]  # equal products keep the kernel's order
        pick = torch.gather(ids, 1, order).long()
        # No centroid outside the 8 can enter: its product is at most a_8 + B.
        mth = torch.gather(exact, 1, order[:, m - 1 :])[:, 0]
        left = torch.nonzero(mth <= approx[:, -1].double() + error_bound(d, norms, c_norm)).flatten()
        if left.numel():
            at = left.cpu().numpy()
            step = max(1, _BRUTE_BYTES // (4 * len(c_np)))
            for s in range(0, at.size, step):
                sel = at[s : s + step]
                # Their 8 best by FP32 products, ranked by float64 ones: FP32 rounding cannot swap near-ties.
                best = torch.from_numpy(fallback(part[sel], SLOTS)).to("cuda").int().contiguous()
                exact, _ = rescore(rows[torch.from_numpy(sel).to("cuda")].contiguous(), c32, best)
                order = torch.argsort(-exact, dim=1, stable=True)[:, :m]
                pick[torch.from_numpy(sel).to("cuda")] = torch.gather(best, 1, order).long()
        out[begin : begin + len(part)] = pick.cpu().numpy()
    return out
