"""Batched cosine similarities over padded index blocks, and connected-pairs grouping.

``BlockSimilarities`` computes ``x[rows[b, r]] . x[cols[b, c]]`` for padded blocks of row indexes
(``-1`` pads), on the CPU (numpy) or a torch GPU. When the host process lets torch run FP32
products in reduced precision (TF32, bf16; see ``fp32_matmul_reduced``), every GPU similarity at or
above ``threshold - margin`` is recomputed on the CPU, so the cells a caller keeps are FP32
similarities. Adapted from emeans-lightrag's entity dedup.

``components`` groups every pair of rows whose similarity reaches the threshold (within the
blocking), with a union-find: memory stays linear in the rows, however many pairs there are.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator, Sequence
from typing import Any, Protocol, TypeVar

import numpy as np

from emeans_core import _backend
from emeans_core._vectors import EXACT_VALUES, exact_similarities, product_error, row_norms

KEPT = -1
CHECK_NAMES = {"dedup": "the duplicate check", "connected_pairs": "the pair comparison"}
"""What messages call the comparison each public function makes."""
_CELL_BYTES = 64
"""Bound on the bytes per cell of a GPU block: similarities and masks (about 8) and, if every cell is a
pair, two sets of three int64 indexes (48) and the values read back (4)."""
_GPU_FIXED_BYTES = 128 << 20
"""Kernel workspaces and small index tensors."""


class BlockSimilarities:
    """Cosine similarities of padded index blocks of ``x``, FP32 at and above ``threshold - margin``.

    Args:
        x: ``(n, d)`` rows (unit norm for cosine similarities); copied to FP32.
        threshold: The similarity callers test against; GPU cells at or above
            ``threshold - margin`` are made exact when products may run in reduced precision.
        device: ``"cpu"`` (numpy) or a GPU device, ``"gpu"``, ``"rocm"`` or ``"cuda"`` (torch;
            ``RuntimeError`` naming the reason when no GPU of that kind is usable).
        verify: Force the reduced-precision recomputation on or off; ``None`` reads the host's
            torch settings (``fp32_matmul_reduced``).

    ``x`` is uploaded whole when it takes at most ``whole_bytes`` or ``vram_share`` of the free GPU
    memory; otherwise each block uploads only the rows it uses.
    """

    margin = 2e-2
    whole_bytes = 64 << 20
    vram_share = 0.25
    _recompute_rows = 1 << 14

    def __init__(self, x: np.ndarray, threshold: float, *, device: str = "cpu", verify: bool | None = None) -> None:
        if device != "cpu" and device not in _backend.GPU_DEVICES:
            msg = f"device must be 'cpu' or one of {_backend.GPU_DEVICES}, got {device!r}"
            raise ValueError(msg)
        self.x = np.ascontiguousarray(x, dtype=np.float32)
        if self.x.ndim != 2:
            msg = f"x must be a 2-D matrix, got shape {self.x.shape}"
            raise ValueError(msg)
        self.threshold = float(threshold)
        self.device = device
        self.torch: Any = None
        self.whole: Any = None
        self.reduced = False
        if device in _backend.GPU_DEVICES:
            problem = _backend.gpu_problem(device)
            if problem is not None:
                raise RuntimeError(problem)
            self.torch = _backend._torch()
            self.reduced = _backend.fp32_matmul_reduced(self.torch) if verify is None else bool(verify)
            if self._fits_whole():
                self.whole = self.torch.from_numpy(self.x).to("cuda")

    def _fits_whole(self) -> bool:
        return self._uploads_whole(self.torch, self.x.nbytes)

    @classmethod
    def _uploads_whole(cls, torch: Any, nbytes: int) -> bool:
        if nbytes <= cls.whole_bytes:
            return True
        try:
            free, _ = torch.cuda.mem_get_info()
        except Exception:
            return False
        return bool(nbytes <= free * cls.vram_share)

    def _rows(self, idx: np.ndarray) -> Any:
        torch = self.torch
        if self.whole is not None:
            return self.whole[torch.from_numpy(idx).to("cuda")]
        uniq, inv = np.unique(idx, return_inverse=True)
        part = torch.from_numpy(self.x[uniq]).to("cuda")
        return part[torch.from_numpy(inv.reshape(idx.shape)).to("cuda")]

    def _product(self, a: Any, b: Any) -> Any:
        """The batched GPU product (separate so tests can emulate reduced precision)."""
        return self.torch.bmm(a, b.transpose(1, 2))

    def similarities(self, rows: np.ndarray, cols: np.ndarray) -> Any:
        """``sims[b, r, c] = x[rows[b, r]] . x[cols[b, c]]``: a numpy array on the CPU, a torch
        tensor on the GPU, shape ``(b, m, n)``.

        Padding (``-1``) reads row 0, and those cells and the self-pairs (``rows == cols``) are left
        out of the recomputation: callers mask them (``pairs`` does).
        """
        rows, cols = _check_blocks(rows, cols, len(self.x))
        rc, cc = np.maximum(rows, 0), np.maximum(cols, 0)
        if self.torch is None:
            return np.matmul(self.x[rc], self.x[cc].transpose(0, 2, 1))
        torch = self.torch
        sims = self._product(self._rows(rc), self._rows(cc))
        if self.reduced:
            rt, ct = torch.from_numpy(rows).to("cuda"), torch.from_numpy(cols).to("cuda")
            real = (rt >= 0)[:, :, None] & (ct >= 0)[:, None, :] & (rt[:, :, None] != ct[:, None, :])
            near = torch.nonzero((sims >= self.threshold - self.margin) & real, as_tuple=True)
            b, r, c = (t.cpu().numpy() for t in near)
            exact = np.empty(b.size, dtype=np.float32)
            for s in range(0, b.size, self._recompute_rows):
                e = slice(s, s + self._recompute_rows)
                exact[e] = np.einsum("ij,ij->i", self.x[rc[b[e], r[e]]], self.x[cc[b[e], c[e]]], dtype=np.float64)
            sims[near] = torch.from_numpy(exact).to("cuda", sims.dtype)
        return sims

    def pairs(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """``(i, j, sim)`` of the cells whose similarity is at least ``threshold``, padding and
        self-pairs excluded: int64 row indexes of ``x`` and float32 similarities."""
        rows, cols = _check_blocks(rows, cols, len(self.x))
        sims = self.similarities(rows, cols)
        if self.torch is None:
            hit = sims >= self.threshold
            for real in ((rows >= 0)[:, :, None], (cols >= 0)[:, None, :]):
                if not real.all():
                    hit &= real
            at = np.flatnonzero(hit)  # many times faster than nonzero on three dimensions
            b, r, c = np.unravel_index(at, hit.shape)
            vals = sims.reshape(-1)[at]
        else:
            torch = self.torch
            rt, ct = torch.from_numpy(rows).to("cuda"), torch.from_numpy(cols).to("cuda")
            hit = (sims >= self.threshold) & (rt >= 0)[:, :, None] & (ct >= 0)[:, None, :]
            b, r, c = (t.cpu().numpy() for t in torch.nonzero(hit, as_tuple=True))
            vals = sims[hit].float().cpu().numpy()
        i, j = rows[b, r], cols[b, c]
        keep = i != j
        return i[keep].astype(np.int64), j[keep].astype(np.int64), np.asarray(vals[keep], dtype=np.float32)


def _check_blocks(rows: np.ndarray, cols: np.ndarray, n: int) -> tuple[np.ndarray, np.ndarray]:
    rows, cols = np.asarray(rows, dtype=np.int64), np.asarray(cols, dtype=np.int64)
    if rows.ndim != 2 or cols.ndim != 2 or len(rows) != len(cols):
        msg = f"rows and cols must be (b, m) and (b, n) index blocks, got shapes {rows.shape} and {cols.shape}"
        raise ValueError(msg)
    for name, idx in (("rows", rows), ("cols", cols)):
        if idx.size and (idx.min() < -1 or idx.max() >= n):
            msg = f"{name} must hold row indexes in [0, {n}) or -1 for padding"
            raise ValueError(msg)
    return rows, cols


# ---------------------------------------------------------------------------- padded groups


Parts = tuple[np.ndarray, ...]
"""A block's index list as views of existing arrays, concatenated only when its group is packed."""


def _size(parts: Parts) -> int:
    return sum(a.size for a in parts)


def _pad(blocks: Sequence[Parts], width: int) -> np.ndarray:
    out = np.full((len(blocks), width), -1, dtype=np.int64)
    for b, parts in enumerate(blocks):
        at = 0
        for a in parts:
            out[b, at : at + a.size] = a
            at += a.size
    return out


def _pack(
    blocks_v: Sequence[Parts], blocks_h: Sequence[Parts], d: int, max_elements: int
) -> Iterator[tuple[np.ndarray, np.ndarray]]:
    """(visitors, filed) blocks padded with ``-1``, sorted by size and packed into groups of one
    padded shape while a group (and its gathered vectors) stays within ``max_elements``. Blocks are
    views until their group is padded, so memory stays bounded by one group whatever the count."""
    sizes = [(_size(h), _size(v)) for h, v in zip(blocks_h, blocks_v, strict=True)]
    live = sorted((c for c, (h, v) in enumerate(sizes) if h and v), key=lambda c: (sizes[c][1], sizes[c][0]))
    start = 0
    while start < len(live):
        end = start + 1
        vmax, hmax = sizes[live[start]][1], sizes[live[start]][0]
        while end < len(live):
            v2, h2 = max(vmax, sizes[live[end]][1]), max(hmax, sizes[live[end]][0])
            count = end - start + 1
            if count * v2 * h2 > max_elements or count * (v2 + h2) * d > max_elements:
                break
            vmax, hmax, end = v2, h2, end + 1
        group = live[start:end]
        start = end
        yield _pad([blocks_v[c] for c in group], vmax), _pad([blocks_h[c] for c in group], hmax)


def _cluster_blocks(
    refs: np.ndarray, members: np.ndarray, others: np.ndarray, d: int, max_elements: int
) -> tuple[list[Parts], list[Parts]]:
    """The (visitors, filed) blocks of one cluster, as views. Visitors from other clusters
    (``others``) meet every filed row; a chunk of the cluster's own members (sorted) meets the
    reference rows and the members from the chunk's first one on: a pair of members is computed
    once, not twice. The filed rows of a large cluster are split too: with all of them in each
    block, few visitors fit, and gathering the filed rows costs more than the product."""
    blocks_v: list[Parts] = []
    blocks_h: list[Parts] = []
    filed_size = refs.size + members.size
    if filed_size == 0:
        return blocks_v, blocks_h
    side = max(1, min(math.isqrt(max_elements), max_elements // (2 * d)))
    step = max(1, min(max_elements // min(filed_size, side), max_elements // (2 * d)))

    def add(visitors: np.ndarray, filed: Parts) -> None:
        if filed_size <= side:
            blocks_v.append((visitors,))
            blocks_h.append(filed)
            return
        for part in filed:
            for h0 in range(0, part.size, side):
                blocks_v.append((visitors,))
                blocks_h.append((part[h0 : h0 + side],))

    for s0 in range(0, others.size, step):
        add(others[s0 : s0 + step], (refs, members))
    for s0 in range(0, members.size, step):
        add(members[s0 : s0 + step], (refs, members[s0:]))
    return blocks_v, blocks_h


def _pairs_bytes(
    torch: Any, x: np.ndarray, blocks_v: Sequence[Parts], blocks_h: Sequence[Parts], max_elements: int
) -> int:
    """Bound on the GPU memory ``BlockSimilarities.pairs`` allocates over the packed blocks, from the
    sizes of its tensors. ``_pack`` keeps a group within ``max_elements`` unless one block exceeds it."""
    d = x.shape[1]
    sizes = [(_size(v), _size(h)) for v, h in zip(blocks_v, blocks_h, strict=True)]
    sizes = [(nv, nh) for nv, nh in sizes if nv and nh]
    if not sizes:
        return 0
    # A group pads its blocks to its largest one, so it never exceeds (blocks) x (largest block).
    count, widest_v, widest_h = len(sizes), max(nv for nv, _ in sizes), max(nh for _, nh in sizes)
    cells = max(max(nv * nh for nv, nh in sizes), min(max_elements, count * widest_v * widest_h))
    vectors = max(max((nv + nh) * d for nv, nh in sizes), min(max_elements, count * (widest_v + widest_h) * d))
    uploaded = x.nbytes if BlockSimilarities._uploads_whole(torch, x.nbytes) else 0
    # The gathered vectors, and the distinct rows they are gathered from when x is not uploaded whole.
    return int(uploaded + (4 if uploaded else 8) * vectors + _CELL_BYTES * cells + _GPU_FIXED_BYTES)


# ---------------------------------------------------------------------------- components


class _Forest:
    """Union-find over row indexes, merged in vectorised batches of edges (roots hook under the
    smallest root they share an edge with)."""

    def __init__(self, n: int) -> None:
        self.parent = np.arange(n, dtype=np.int64)

    def find(self, idx: np.ndarray) -> np.ndarray:
        root = self.parent[idx]
        while True:
            up = self.parent[root]
            if np.array_equal(up, root):
                break
            root = up
        self.parent[idx] = root
        return np.asarray(root, dtype=np.int64)

    def union(self, a: np.ndarray, b: np.ndarray) -> None:
        while a.size:
            ra, rb = self.find(a), self.find(b)
            differ = ra != rb
            if not differ.any():
                return
            a, b, ra, rb = a[differ], b[differ], ra[differ], rb[differ]
            np.minimum.at(self.parent, np.maximum(ra, rb), np.minimum(ra, rb))


class PairSink(Protocol):
    """Takes the pairs of a scan, one batch at a time."""

    def add(self, i: np.ndarray, j: np.ndarray, s: np.ndarray) -> None: ...


_Sink = TypeVar("_Sink", bound=PairSink)


def scan_pairs(
    x: np.ndarray,
    cut: float,
    blocks_v: Sequence[Parts],
    blocks_h: Sequence[Parts],
    start: Callable[[], _Sink],
    *,
    device: str,
    max_elements: int,
    notes: dict[str, Any] | None,
    budget: _backend.MemoryBudget | None,
    op: str = "dedup",
) -> _Sink:
    """Give every pair of the blocks at or above ``cut`` to a sink from ``start()``, and return it. A
    GPU scan over the memory budget, or that fails, runs on the CPU from the beginning, with a new sink
    (``notes`` gets the reason). Running out of host memory raises: the CPU scan needs as much."""

    def scan(sims: BlockSimilarities) -> _Sink:
        sink = start()
        block = getattr(sink, "add_block", None)  # a sink that reduces whole blocks itself
        for vi, hi in _pack(blocks_v, blocks_h, x.shape[1], max_elements):
            if block is not None:
                block(sims, vi, hi)
                continue
            i, j, s = sims.pairs(vi, hi)
            if i.size:
                sink.add(i, j, s)
        return sink

    if device == "gpu":
        refused = _backend.check_memory_refusal(
            CHECK_NAMES[op],
            lambda torch: _pairs_bytes(torch, x, blocks_v, blocks_h, max_elements),
            budget,
            op,
        )
        if refused is not None:
            if notes is not None:
                notes["check_fallback_code"], notes["check_fallback_reason"] = "gpu_memory", refused
        else:
            try:
                return scan(BlockSimilarities(x, cut, device="gpu"))
            except Exception as error:  # out of memory, broken driver...: the CPU gives the same groups
                host_memory = _backend.host_memory_message(error)
                if host_memory is None:
                    _backend.warn_once(f"gpu-components:{op}", "GPU pair check failed (%s); using the CPU", error)
                    if notes is not None:
                        notes["check_fallback_code"] = _backend.check_error_code(error)
                        notes["check_fallback_reason"] = f"GPU pair check failed ({type(error).__name__}: {error})"
            _backend.release_gpu_memory()  # outside the except block, whose traceback holds the check's tensors
            if host_memory is not None:  # the CPU needs as much
                raise MemoryError(host_memory)
    return scan(BlockSimilarities(x, cut))


class _Groups:
    """The sink of ``components``: the groups, and each row's highest similarity. The scan goes down to
    ``cut - band``. A pair within ``band`` of ``cut`` is decided by its similarity in float64, unless its
    rows already share a group: the pair then changes no group, and a pile of rows costs few of them."""

    def __init__(self, x: np.ndarray, cut: np.float32, *, cosine: bool = False) -> None:
        self.x, self.cut, self.band, self.cosine = x, cut, product_error(x.shape[1]), cosine
        self.norms = row_norms(x) if cosine else None  # every similarity is then divided by them
        self.forest = _Forest(len(x))
        self.row_max = np.full(len(x), -np.inf, dtype=np.float32)

    def add(self, i: np.ndarray, j: np.ndarray, s: np.ndarray) -> None:
        if self.norms is not None:
            s = s / (self.norms[i] * self.norms[j])
        near = s <= self.cut + self.band  # down to the scan's limit, which rounding can put just below the band
        if not near.any():
            self._join(i, j, s)
            return
        self._join(i[~near], j[~near], s[~near])
        i, j, s = i[near], j[near], s[near]
        chunk = max(1, EXACT_VALUES // self.x.shape[1])
        step = chunk  # doubles, so the remaining pairs are looked up a few times only
        while i.size:
            apart = self.forest.find(i) != self.forest.find(j)
            same = ~apart & (s >= self.cut)
            self._raise(i[same], j[same], s[same])
            i, j, s = i[apart], j[apart], s[apart]
            for at in range(0, min(step, i.size), chunk):
                a, b = i[at : min(at + chunk, step)], j[at : min(at + chunk, step)]
                exact = exact_similarities(self.x[a], self.x[b], cosine=self.cosine).astype(np.float32)
                ok = exact >= self.cut
                self._join(a[ok], b[ok], exact[ok])
            i, j, s = i[step:], j[step:], s[step:]
            step *= 2

    def _join(self, i: np.ndarray, j: np.ndarray, s: np.ndarray) -> None:
        self.forest.union(i, j)
        self._raise(i, j, s)

    def _raise(self, i: np.ndarray, j: np.ndarray, s: np.ndarray) -> None:
        np.maximum.at(self.row_max, i, s)
        np.maximum.at(self.row_max, j, s)


def components(
    x: np.ndarray,
    order: np.ndarray,
    probes: np.ndarray,
    threshold: float,
    *,
    ref_x: np.ndarray | None = None,
    ref_labels: np.ndarray | None = None,
    device: str = "cpu",
    max_elements: int = 1 << 24,
    notes: dict[str, Any] | None = None,
    budget: _backend.MemoryBudget | None = None,
    cosine: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Connected-pairs grouping: ``(absorber, score)`` for every row of ``x``, as ``leader_dedup``
    encodes them.

    Rows in ``order`` are compared, cluster by cluster, with the rows filed in their probe clusters
    (column 0 of ``probes`` is a row's own cluster) and with the reference rows filed there (by
    ``ref_labels``). Every pair at or above ``threshold`` joins two rows into one group. A group
    keeps its earliest member: a reference row (lowest index) if it has one, otherwise the earliest
    row in ``order``; every other member drops, absorbed by that one, with its highest similarity
    to any member of the group as its score (its similarity to the kept row can be lower, since
    groups are transitive). Pairs between reference rows are not compared. ``notes``, ``budget``
    and ``cosine``: as in ``leader_dedup``.
    """
    from emeans_core._dedup_core import TOL, encode_ref

    n, d = x.shape
    absorber = np.full(n, KEPT, dtype=np.int64)
    score = np.zeros(n, dtype=np.float32)
    if len(order) == 0:
        return absorber, score
    n_ref = 0 if ref_x is None or ref_labels is None else len(ref_x)
    if n_ref:
        assert ref_x is not None
        assert ref_labels is not None
        both = np.concatenate([np.asarray(ref_x, dtype=np.float32), x])
        ref_own = np.asarray(ref_labels, dtype=np.int64)
    else:
        both, ref_own = x, np.zeros(0, dtype=np.int64)
    rows = np.asarray(order, dtype=np.int64) + n_ref  # combined indexes: references first
    own = probes[order, 0].astype(np.int64)
    filed_rows = np.concatenate([np.arange(n_ref, dtype=np.int64), rows])
    filed_lab = np.concatenate([ref_own, own])
    k = int(max(filed_lab.max(initial=0), probes[order].max(initial=0))) + 1
    srt = np.argsort(filed_lab, kind="stable")
    bounds = np.searchsorted(filed_lab[srt], np.arange(k + 1))
    home = [np.sort(filed_rows[srt[bounds[c] : bounds[c + 1]]]) for c in range(k)]
    visits = probes[order].astype(np.int64)
    keys = np.unique(visits.ravel() * (n + n_ref) + np.repeat(rows, visits.shape[1]))
    v_lab, v_row = keys // (n + n_ref), keys % (n + n_ref)
    vb = np.searchsorted(v_lab, np.arange(k + 1))
    blocks_v: list[Parts] = []
    blocks_h: list[Parts] = []
    for c in range(k):
        filed_c, visitors_c = home[c], v_row[vb[c] : vb[c + 1]]  # both sorted
        refs_c, members_c = filed_c[filed_c < n_ref], filed_c[filed_c >= n_ref]
        others_c = np.setdiff1d(visitors_c, members_c, assume_unique=True)
        bv, bh = _cluster_blocks(refs_c, members_c, others_c, d, max_elements)
        blocks_v += bv
        blocks_h += bh

    cut = np.float32(threshold - TOL)
    groups = scan_pairs(
        both,
        float(cut) - product_error(d),
        blocks_v,
        blocks_h,
        lambda: _Groups(both, cut, cosine=cosine),
        device=device,
        max_elements=max_elements,
        notes=notes,
        budget=budget,
    )
    forest, row_max = groups.forest, groups.row_max

    members = np.concatenate([np.arange(n_ref, dtype=np.int64), rows])
    roots = forest.find(members)
    rank = np.arange(len(members), dtype=np.int64)  # references (by index), then keep order
    lead_rank = np.full(n + n_ref, np.iinfo(np.int64).max, dtype=np.int64)
    np.minimum.at(lead_rank, roots, rank)
    leader = members[lead_rank[roots]]
    inputs = slice(n_ref, None)
    m_in, l_in = members[inputs], leader[inputs]
    drop = (m_in != l_in) & np.isfinite(row_max[m_in])
    i = m_in[drop] - n_ref
    lead = l_in[drop]
    absorber[i] = np.where(lead < n_ref, encode_ref(lead), lead - n_ref)
    score[i] = np.clip(row_max[m_in[drop]], -1.0, 1.0)
    return absorber, score
