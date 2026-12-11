"""Leader-rule near-duplicate detection over clustered unit vectors (NumPy, FP32; optional torch GPU products).

Rows are visited in keep order. A row is dropped when its best cosine similarity to an
earlier kept row (or to a reference row, which counts as earlier than every input row) in
one of its probe clusters is at least ``threshold``; that kept row absorbs it. Only rows that
are kept can absorb, so every drop is backed by an FP32 similarity >= threshold. A
near-duplicate in a cluster that was not probed is missed (kept), never wrongly dropped.
Similarities within the rounding of an FP32 product of the threshold are computed again in float64, so
the CPU and the GPU decide them the same way.

Memory is bounded: similarities are computed block by block against tiles of kept rows,
never as an N x N matrix.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from emeans_core._vectors import EXACT_VALUES, exact_similarities, product_error, row_norms

if TYPE_CHECKING:
    from emeans_core._backend import MemoryBudget

TOL = 1e-6
GPU_BLOCK = 4096
"""Fewest rows per block of a GPU check."""
_REFS_UPLOAD_BYTES = 2**26
"""Reference rows of a cluster up to this size are uploaded once, larger ones tile by tile."""
_TILE_CELL_BYTES = 48
"""Bound on the bytes per (query, filed row) cell of a GPU tile: similarities, masks and, when every
query has more than ``top`` candidates, the masked copy, its negation and a stable sort. Measured up
to about 45 on ROCm (a pile of near-identical rows)."""
_GPU_FIXED_BYTES = 128 << 20
"""Kernel workspaces and small index tensors."""
TIE_BREAKS: tuple[str, ...] = ("probe", "index")
KEPT = -1
"""``absorber`` value of a kept row. Values >= 0 are input rows; values <= -2 encode reference row ``-(v + 2)``."""


def encode_ref(r: np.ndarray | int) -> np.ndarray | int:
    return -(np.asarray(r) + 2) if isinstance(r, np.ndarray) else -(r + 2)


def decode_ref(v: int) -> int:
    return -v - 2


class _Kept:
    """Growable per-cluster matrix of kept vectors and their absorber codes."""

    __slots__ = ("codes", "count", "mat")

    def __init__(self, d: int, capacity: int = 16) -> None:
        self.mat = np.empty((capacity, d), dtype=np.float32)
        self.codes = np.empty(capacity, dtype=np.int64)
        self.count = 0

    def extend(self, rows: np.ndarray, codes: np.ndarray) -> None:
        need = self.count + len(rows)
        if need > len(self.mat):
            cap = max(need, 2 * len(self.mat))
            mat = np.empty((cap, self.mat.shape[1]), dtype=np.float32)
            mat[: self.count] = self.mat[: self.count]
            new_codes = np.empty(cap, dtype=np.int64)
            new_codes[: self.count] = self.codes[: self.count]
            self.mat, self.codes = mat, new_codes
        self.mat[self.count : need] = rows
        self.codes[self.count : need] = codes
        self.count = need

    def best(self, rows: np.ndarray, tile: int, *, cosine: bool = False) -> tuple[np.ndarray, np.ndarray]:
        """Best similarity and absorber code of each row against kept vectors, tile by tile (divided by the
        norms with ``cosine``)."""
        own = row_norms(rows) if cosine else None
        best = np.full(len(rows), -np.inf, dtype=np.float32)
        code = np.full(len(rows), KEPT, dtype=np.int64)
        for t0 in range(0, self.count, tile):
            t1 = min(self.count, t0 + tile)
            sims = rows @ self.mat[t0:t1].T
            if own is not None:
                sims /= row_norms(self.mat[t0:t1])
                sims /= own[:, None]
            arg = sims.argmax(axis=1)
            val = sims[np.arange(len(rows)), arg]
            better = val > best
            best[better] = val[better]
            code[better] = self.codes[t0:t1][arg[better]]
        return best, code


def _seed_reference(kept: dict[int, _Kept], d: int, ref_x: np.ndarray | None, ref_labels: np.ndarray | None) -> None:
    if ref_x is None or ref_labels is None or len(ref_x) == 0:
        return
    order = np.argsort(ref_labels, kind="stable")
    labels = ref_labels[order]
    bounds = np.flatnonzero(np.diff(labels)) + 1
    for group in np.split(order, bounds):
        c = int(ref_labels[group[0]])
        kept.setdefault(c, _Kept(d, max(16, len(group)))).extend(ref_x[group], np.asarray(encode_ref(group)))


def leader_dedup(
    x: np.ndarray,
    order: np.ndarray,
    probes: np.ndarray,
    threshold: float,
    *,
    ref_x: np.ndarray | None = None,
    ref_labels: np.ndarray | None = None,
    block: int = 1024,
    tile: int = 8192,
    device: str = "cpu",
    notes: dict[str, Any] | None = None,
    tie_break: str = "probe",
    budget: MemoryBudget | None = None,
    cosine: bool = False,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``(absorber, score)`` for every row of ``x``.

    Args:
        x: Unit-norm FP32 rows, shape ``(n, d)``.
        order: Keep order, a permutation of ``range(n)``: earlier rows win.
        probes: ``(n, p)`` cluster ids; column 0 is the row's own cluster (where it is stored
            when kept), the others are extra clusters searched for an absorber.
        threshold: Cosine similarity at or above which a row is a duplicate.
        ref_x: Optional unit-norm reference rows (already indexed), earlier than every row.
        ref_labels: Own cluster of each reference row.
        block: Rows processed together. Peak extra memory is a few times ``block * tile`` floats,
            however many pairs pass the threshold; a GPU uses blocks of at least 4096 rows.
        tile: Kept rows compared per matrix product.
        device: ``"gpu"`` computes the candidate similarities on the GPU (FP32, torch; any probe
            count); the CPU is used otherwise, and if the GPU fails.
        notes: When given, receives ``check_fallback_code`` and ``check_fallback_reason`` if the GPU
            check failed or was over ``budget`` and the CPU did it.
        tie_break: Which kept row absorbs a row when several are equally similar: ``"probe"``, the
            one in the earliest probe column, then the earliest filed; ``"index"``, the earliest in
            keep order (reference rows first, by reference index). Which rows drop never changes.
        budget: GPU memory the check may need (``None``: not checked).
        cosine: Divide the similarities of the pairs that can match by the rows' norms: for rows given as
            unit-norm with norms off 1 by more than ``FP32_NORM_ERROR``. Candidates are then ranked and
            scored as cosines, whatever their norms.
    """
    if tie_break not in TIE_BREAKS:
        msg = f"tie_break must be one of {TIE_BREAKS}, got {tie_break!r}"
        raise ValueError(msg)
    n, d = x.shape
    absorber = np.full(n, KEPT, dtype=np.int64)
    score = np.zeros(n, dtype=np.float32)
    if n == 0:
        return absorber, score
    cut = np.float32(threshold - TOL)
    kept: dict[int, _Kept] = {}
    _seed_reference(kept, d, ref_x, ref_labels)
    _by_row(
        x,
        order,
        probes,
        cut,
        kept,
        absorber,
        score,
        block=block,
        tile=tile,
        device=device,
        notes=notes,
        by_index=tie_break == "index",
        budget=budget,
        cosine=cosine,
    )
    np.clip(score, -1.0, 1.0, out=score)
    return absorber, score


def _by_cluster(
    x: np.ndarray,
    order: np.ndarray,
    own: np.ndarray,
    cut: np.float32,
    kept: dict[int, _Kept],
    absorber: np.ndarray,
    score: np.ndarray,
    block: int,
    tile: int,
) -> None:
    """One probe per row, cluster by cluster with blocked products and a row loop inside each block
    (reference for ``_by_row`` with a single probe; slower)."""
    d = x.shape[1]
    labels = own[order]
    grouped = np.argsort(labels, kind="stable")  # keep order preserved inside each cluster
    bounds = np.flatnonzero(np.diff(labels[grouped])) + 1
    for group in np.split(grouped, bounds):
        if len(group) == 0:
            continue
        rows_idx = order[group]
        c = int(own[rows_idx[0]])
        store = kept.setdefault(c, _Kept(d, min(len(rows_idx), 1024)))
        for b0 in range(0, len(rows_idx), block):
            idx = rows_idx[b0 : b0 + block]
            blk = x[idx]
            best, code = (
                store.best(blk, tile)
                if store.count
                else (
                    np.full(len(idx), -np.inf, dtype=np.float32),
                    np.full(len(idx), KEPT, dtype=np.int64),
                )
            )
            dup = best >= cut
            absorber[idx[dup]] = code[dup]
            score[idx[dup]] = best[dup]
            rest = np.flatnonzero(~dup)
            if len(rest) == 0:
                continue
            gram = blk[rest] @ blk[rest].T
            local: list[int] = []
            for r in range(len(rest)):
                j = int(idx[rest[r]])
                b_sim, b_code = float(best[rest[r]]), int(code[rest[r]])
                if local:
                    sims = gram[r, local]
                    a = int(sims.argmax())
                    if sims[a] > b_sim:
                        b_sim, b_code = float(sims[a]), int(idx[rest[local[a]]])
                if b_sim >= cut:
                    absorber[j], score[j] = b_code, b_sim
                else:
                    local.append(r)
            if local:
                keep_rows = idx[rest[local]]
                store.extend(x[keep_rows], keep_rows)


def _by_row(
    x: np.ndarray,
    order: np.ndarray,
    probes: np.ndarray,
    cut: np.float32,
    kept: dict[int, _Kept],
    absorber: np.ndarray,
    score: np.ndarray,
    block: int = 2048,
    tile: int = 8192,
    top: int = 8,
    device: str = "cpu",
    notes: dict[str, Any] | None = None,
    by_index: bool = False,
    budget: MemoryBudget | None = None,
    cosine: bool = False,
) -> None:
    """The leader rule in two passes (one or several probes per row).

    1. Candidates, with matrix products. For every cluster ``c``, the rows probing ``c`` are compared
       with the rows filed in ``c`` (its reference rows, then its input rows in keep order). A pair
       is a candidate when its similarity is at least ``cut`` and the filed row comes first. Each
       (row, cluster) list keeps its best ``top`` candidates, ranked as the leader rule ranks them:
       higher similarity, then earlier filed position.
    2. Resolution, in keep order, over the rows that have candidates. A row is absorbed by its best
       candidate that is still kept (similarity, then earlier probe column, then earlier filed
       position); rows without candidates are kept. When no listed candidate of a truncated
       (row, cluster) list is kept, that cluster is searched again against its kept rows.

    Every drop is backed by an FP32 similarity >= ``cut``, as in ``_by_row_loop``; both agree except
    where two similarities differ by float rounding only (matrix products and matrix-vector
    products may round differently). Rows whose leader is the most similar kept row are the same.
    With ``device="gpu"`` the candidate products run on the GPU in FP32; rows with more than
    ``top`` candidates are ranked with a stable sort, so ties are broken the same way.

    Truncated lists with no kept candidate, and dense clusters (a block of rows probing it where
    most candidate lists overflow ``top``, as with piles of near-identical vectors, which leave the
    candidate pass), are resolved against the cluster's kept rows only: a ``_KeptSearch`` compares
    the rows that may need it with the kept rows by matrix products, in batches, as the resolution
    pass files kept rows in keep order. Piles of near-duplicates therefore cost about as much as
    the same number of distinct rows.
    """
    n = x.shape[0]
    m = len(order)
    if m == 0:
        return
    pos = np.full(n, m, dtype=np.int64)
    pos[order] = np.arange(m)
    own = probes[:, 0]

    def rank(codes: np.ndarray) -> np.ndarray:
        """Global keep rank of absorber codes: reference rows first (by index), then keep order."""
        return np.where(codes >= 0, pos[np.maximum(codes, 0)], -codes - 2 - (1 << 40))

    p = probes.shape[1]

    # Input rows filed in each cluster, in keep order.
    mem_rows = order[np.argsort(own[order], kind="stable")]
    mem_lab = own[mem_rows]
    # Rows probing each cluster with the first column naming it (repeated cluster ids are merged).
    q_rows = np.repeat(order, p)
    q_lab = probes[order].reshape(-1)
    q_col = np.tile(np.arange(p, dtype=np.int64), m)
    srt = np.lexsort((q_col, pos[q_rows], q_lab))  # inside a cluster: keep order, then probe column
    q_rows, q_lab, q_col = q_rows[srt], q_lab[srt], q_col[srt]
    first = np.ones(len(q_rows), dtype=bool)
    first[1:] = (q_lab[1:] != q_lab[:-1]) | (q_rows[1:] != q_rows[:-1])
    q_rows, q_lab, q_col = q_rows[first], q_lab[first], q_col[first]

    clusters = np.unique(q_lab)
    m_lo, m_hi = np.searchsorted(mem_lab, clusters, "left"), np.searchsorted(mem_lab, clusters, "right")
    q_lo, q_hi = np.searchsorted(q_lab, clusters, "left"), np.searchsorted(q_lab, clusters, "right")

    index = _ClusterIndex(clusters, mem_rows, m_lo, m_hi, q_rows, q_col, q_lo, q_hi, pos)
    found: _Found | None = None
    # False when the lists were cut to ``top`` by reduced-precision GPU products, or by products not yet
    # divided by the norms.
    exact_lists = not cosine
    if device == "gpu":
        from emeans_core import _backend

        gpu_block = max(block, GPU_BLOCK)
        refused = _backend.check_memory_refusal(
            "the duplicate check", lambda torch: _check_bytes(torch, x, kept, index, gpu_block, tile), budget
        )
        if refused is not None:
            if notes is not None:
                notes["check_fallback_code"], notes["check_fallback_reason"] = "gpu_memory", refused
        else:
            gpu: _GpuSims | None = None
            host_memory: str | None = None
            try:
                gpu = _GpuSims(x)
                found = _candidate_pass(x, kept, index, cut, gpu_block, tile, top, cosine, gpu)
                exact_lists = exact_lists and not gpu.verify
            except Exception as error:  # out of memory, broken driver...: the CPU gives the same answer
                host_memory = _backend.host_memory_message(error)
                if host_memory is None:
                    _backend.warn_once("gpu-dedup", "GPU duplicate check failed (%s); using the CPU", error)
                    if notes is not None:
                        notes["check_fallback_code"] = _backend.check_error_code(error)
                        notes["check_fallback_reason"] = f"GPU duplicate check failed ({type(error).__name__}: {error})"
            gpu = None  # the resolution pass runs on the CPU: free the uploaded rows before it
            if found is None:  # outside the except block, whose traceback holds the check's tensors
                _backend.release_gpu_memory()
            if host_memory is not None:  # the CPU needs as much
                raise MemoryError(host_memory)
    if found is None:
        found = _candidate_pass(x, kept, index, cut, block, tile, top, cosine, None)
    parts, trunc, dense = found
    if not parts and not dense and not trunc:  # a truncated list can lose all it holds to ``_verify``
        return

    group_lo = np.full(n, -1, dtype=np.int64)
    group_hi = np.full(n, -1, dtype=np.int64)
    visit = np.zeros(n, dtype=bool)
    row = code = col = sim = mem = np.empty(0, dtype=np.int64)
    if parts:
        row, code, key, col, sim, mem = (np.concatenate(z) for z in zip(*parts, strict=True))
        # By row in keep order, then the leader rule's ranking (with by_index, the earliest kept row
        # wins ties across probe columns too).
        srt = np.lexsort((col, rank(code), -sim, pos[row])) if by_index else np.lexsort((key, col, -sim, pos[row]))
        row, code, col, sim, mem = row[srt], code[srt], col[srt], sim[srt], mem[srt]
        bounds = np.r_[0, np.flatnonzero(np.diff(row)) + 1, len(row)]
        group_lo[row[bounds[:-1]]] = bounds[:-1]
        group_hi[row[bounds[:-1]]] = bounds[1:]
        visit[row] = True

    # Clusters searched against their kept rows, and the rows that may search each of them.
    t_rows = np.concatenate([t[0] for t in trunc]) if trunc else np.empty(0, dtype=np.int64)
    t_labs = np.concatenate([t[1] for t in trunc]) if trunc else np.empty(0, dtype=np.int64)
    truncated = set(zip(t_rows.tolist(), t_labs.tolist(), strict=True))
    d = x.shape[1]
    searchers: dict[int, _KeptSearch] = {}
    for c in sorted(dense | set(t_labs.tolist())):
        if c in dense:
            ci = int(np.searchsorted(index.clusters, c))
            queue = index.q_rows[index.q_lo[ci] : index.q_hi[ci]]  # in keep order
        else:
            queue = t_rows[t_labs == c]
            queue = queue[np.argsort(pos[queue], kind="stable")]
        searchers[c] = _KeptSearch(x, kept.setdefault(c, _Kept(d)), queue, pos, tile, cut, cosine=cosine)
    searcher_rows = np.zeros(n, dtype=bool)
    if searchers:
        searched = np.fromiter(searchers, dtype=np.int64)
        searcher_rows[order[np.isin(probes[order], searched).any(axis=1)]] = True
        visit[searcher_rows] = True
        files = np.zeros(n, dtype=bool)  # rows filed in a searched cluster: stored there when kept
        files[order[np.isin(own[order], searched)]] = True
        visit[files] = True
    else:
        files = searcher_rows

    dropped = np.zeros(n, dtype=bool)
    for j in order[visit[order]].tolist():
        a, b = int(group_lo[j]), int(group_hi[j])
        b_sim, b_code, b_col = -np.inf, KEPT, p
        alive: np.ndarray = np.zeros(0, dtype=bool)
        if a >= 0:
            mems = mem[a:b]
            alive = (mems < 0) | ~dropped[mems]  # mems < 0 indexes from the end, masked by the first term
            if alive.any():
                hit = a + int(np.argmax(alive))
                b_sim, b_code, b_col = float(sim[hit]), int(code[hit]), int(col[hit])
        if searcher_rows[j]:
            cols = col[a:b] if a >= 0 else np.empty(0, dtype=np.int64)
            seen: set[int] = set()
            for c_col, c in enumerate(probes[j].tolist()):
                if c in seen:
                    continue
                seen.add(c)
                listed = c not in dense and ((j, c) not in truncated or (exact_lists and alive[cols == c_col].any()))
                if listed:
                    continue  # the list holds this cluster's best kept candidate
                s, k_code = searchers[c].best(j)
                # On a tie in the same column the search wins: it has the earliest filed row.
                if s > b_sim or (
                    s == b_sim
                    and (
                        int(rank(np.array([k_code]))[0]) < int(rank(np.array([b_code]))[0])
                        if by_index and b_code != KEPT
                        else c_col <= b_col
                    )
                ):
                    b_sim, b_code, b_col = s, k_code, c_col
        if b_sim >= cut:
            dropped[j] = True
            absorber[j], score[j] = b_code, b_sim
        elif files[j]:
            searchers[int(own[j])].store.extend(x[j][None, :], np.array([j]))


class _KeptSearch:
    """Best kept row of one cluster for the rows that search it, visited in keep order.

    The store holds the cluster's reference rows, then its kept input rows in keep order (the
    resolution pass appends them), so it only holds rows that lead every later row. The next
    ``batch`` searching rows are compared with the whole store in one tiled matrix product (a
    snapshot); rows stored since the snapshot are compared one searching row at a time, until more
    than ``refresh`` of them call for a new snapshot. A best similarity too near ``cut`` for an FP32
    product to decide is computed again in float64, with every kept row that near."""

    __slots__ = (
        "band",
        "batch",
        "best_code",
        "best_sim",
        "cosine",
        "cut",
        "pos",
        "queue",
        "queue_pos",
        "refresh",
        "snap",
        "store",
        "tile",
        "x",
    )

    def __init__(
        self,
        x: np.ndarray,
        store: _Kept,
        queue: np.ndarray,
        pos: np.ndarray,
        tile: int,
        cut: np.float32,
        batch: int = 256,
        *,
        cosine: bool = False,
    ) -> None:
        self.cut, self.band = float(cut), product_error(x.shape[1])
        self.x, self.store, self.queue, self.pos, self.tile = x, store, queue, pos, tile
        self.queue_pos = pos[queue]
        self.batch, self.refresh, self.cosine = batch, 4 * batch, cosine
        self.snap = 0
        self.best_sim: dict[int, float] = {}
        self.best_code: dict[int, int] = {}

    def best(self, j: int) -> tuple[float, int]:
        store = self.store
        if j not in self.best_sim or store.count - self.snap > self.refresh:
            i = int(np.searchsorted(self.queue_pos, self.pos[j]))
            rows = self.queue[i : i + self.batch]
            sims, codes = store.best(self.x[rows], self.tile, cosine=self.cosine)
            self.best_sim = dict(zip(rows.tolist(), sims.tolist(), strict=True))
            self.best_code = dict(zip(rows.tolist(), codes.tolist(), strict=True))
            self.snap = store.count
        s, k_code = self.best_sim[j], self.best_code[j]
        if store.count > self.snap:
            sims = store.mat[self.snap : store.count] @ self.x[j]
            if self.cosine:
                sims /= row_norms(store.mat[self.snap : store.count]) * row_norms(self.x[j][None, :])
            k = int(np.argmax(sims))
            if float(sims[k]) > s:  # later rows win only when strictly better
                s, k_code = float(sims[k]), int(store.codes[self.snap + k])
        if abs(s - self.cut) <= self.band:
            # Another product can round otherwise: twice the band holds every row that could reach the cut.
            sims = store.mat[: store.count] @ self.x[j]
            near = np.flatnonzero(sims >= self.cut - 2 * self.band)
            if near.size:
                exact = exact_similarities(store.mat[near], self.x[j], cosine=self.cosine).astype(np.float32)
                k = int(np.argmax(exact))
                s, k_code = float(exact[k]), int(store.codes[near[k]])
        return s, k_code


_Found = tuple[list[tuple[np.ndarray, ...]], list[tuple[np.ndarray, np.ndarray]], set[int]]


class _ClusterIndex:
    """Filed (member) and probing (query) rows of every probed cluster, as sorted slices."""

    __slots__ = ("clusters", "m_hi", "m_lo", "mem_rows", "pos", "q_col", "q_hi", "q_lo", "q_rows")

    def __init__(self, *arrays: np.ndarray) -> None:
        (
            self.clusters,
            self.mem_rows,
            self.m_lo,
            self.m_hi,
            self.q_rows,
            self.q_col,
            self.q_lo,
            self.q_hi,
            self.pos,
        ) = arrays


def _check_bytes(torch: Any, x: np.ndarray, kept: dict[int, _Kept], index: _ClusterIndex, block: int, tile: int) -> int:
    """Bound on the GPU memory ``_candidate_pass`` allocates, from the sizes of its tensors."""
    d = x.shape[1]
    refs = max((store.count for store in kept.values()), default=0)
    filed = int((index.m_hi - index.m_lo).max(initial=0)) + refs
    rows = min(block, int((index.q_hi - index.q_lo).max(initial=0)))
    cols = min(tile, filed)
    uploaded = x.nbytes if _GpuSims.uploads_whole(torch, x) else 0
    # A block's query rows (the next block's are made before the last ones are freed), a tile's filed
    # rows (pieces and their concatenation), and the reference rows of two clusters, likewise.
    vectors = 4 * d * (2 * rows + 2 * cols) + 2 * min(4 * d * refs, _REFS_UPLOAD_BYTES)
    positions = 8 * (2 * filed + 2 * rows)
    return int(uploaded + vectors + positions + _TILE_CELL_BYTES * rows * cols + _GPU_FIXED_BYTES)


def _candidate_pass(
    x: np.ndarray,
    kept: dict[int, _Kept],
    index: _ClusterIndex,
    cut: np.float32,
    block: int,
    tile: int,
    top: int,
    cosine: bool,
    gpu: _GpuSims | None,
) -> _Found:
    """Candidate pairs of every probed cluster: ``(row, code, filed position, column, similarity,
    input row)`` parts, the (row, cluster) lists that were truncated to ``top``, and the dense
    clusters, left to the resolution pass."""
    pos = index.pos
    low = np.float32(float(cut) - product_error(x.shape[1]))  # ``_verify`` applies the cut
    parts: list[tuple[np.ndarray, ...]] = []
    trunc: list[tuple[np.ndarray, np.ndarray]] = []
    dense: set[int] = set()
    for ci, c in enumerate(index.clusters.tolist()):
        store = kept.get(c)
        members = index.mem_rows[index.m_lo[ci] : index.m_hi[ci]]
        codes, mem_input, mem_pos = _filed_meta(store, members, pos)
        if len(codes) == 0:
            continue
        mat: Any = _GpuFiled(gpu, store, members) if gpu is not None else _filed(x, store, members, pos)[0]
        mem_key: Any = gpu.tensor(mem_pos) if gpu is not None else mem_pos
        queries = index.q_rows[index.q_lo[ci] : index.q_hi[ci]]
        cols = index.q_col[index.q_lo[ci] : index.q_hi[ci]]
        c_parts: list[tuple[np.ndarray, ...]] = []
        c_trunc: list[tuple[np.ndarray, np.ndarray]] = []
        for b0 in range(0, len(queries), block):
            qi = queries[b0 : b0 + block]
            # Filed rows are in keep order: only those before the block's last query can lead it.
            limit = int(np.searchsorted(mem_pos, pos[qi[-1]]))
            if limit == 0:
                continue
            if gpu is not None:
                q_args = (gpu.rows(qi), gpu.tensor(pos[qi]))
                r, j, sv, total = _candidates(*q_args, mat, mem_key, limit, low, tile, top, gpu)
            else:
                r, j, sv, total = _candidates(x[qi], pos[qi], mat, mem_key, limit, low, tile, top)
            if len(r):
                every = cosine or (gpu is not None and gpu.verify)
                r, j, sv = _verify(x, qi, r, j, sv, store, mem_input, cut, every=every, cosine=cosine)
            over = np.flatnonzero(total > top)
            if len(queries) > block and 4 * len(over) > len(qi):
                # Most lists overflow: a pile of near-identical rows. Comparing every pair would be
                # quadratic; the resolution pass compares these rows with kept rows only.
                dense.add(c)
                c_parts, c_trunc = [], []
                break
            if len(r):
                c_parts.append((qi[r], codes[j], j, cols[b0 : b0 + block][r], sv, mem_input[j]))
            if len(over):
                c_trunc.append((qi[over], np.full(len(over), c, dtype=np.int64)))
        parts += c_parts
        trunc += c_trunc
    return parts, trunc, dense


def _verify(
    x: np.ndarray,
    qi: np.ndarray,
    r: np.ndarray,
    j: np.ndarray,
    sv: np.ndarray,
    store: _Kept | None,
    mem_input: np.ndarray,
    cut: np.float32,
    *,
    every: bool,
    cosine: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute the similarities near ``cut`` again in float64 (``every`` one when torch may run
    reduced-precision matrix products, such as TF32, or with ``cosine``, which divides them by the norms)
    and drop the pairs below ``cut``."""
    near = np.arange(len(r)) if every else np.flatnonzero(np.abs(sv - cut) <= product_error(x.shape[1]))
    sv = sv.astype(np.float32)  # a copy
    chunk = max(1, EXACT_VALUES // x.shape[1])
    for c0 in range(0, len(near), chunk):
        at = near[c0 : c0 + chunk]
        jj = j[at]
        rows = mem_input[jj]
        filed = x[np.maximum(rows, 0)]
        if store is not None and (rows < 0).any():
            filed[rows < 0] = store.mat[jj[rows < 0]]
        sv[at] = exact_similarities(x[qi[r[at]]], filed, cosine=cosine)
    keep = sv >= cut
    return r[keep], j[keep], sv[keep]


class _GpuFiled:
    """Rows filed in one cluster, gathered on the GPU one tile at a time (reference rows first)."""

    def __init__(self, gpu: _GpuSims, store: _Kept | None, members: np.ndarray) -> None:
        self.gpu = gpu
        self.members = members
        self.n_ref = store.count if store is not None else 0
        self.ref_mat = store.mat[: self.n_ref] if store is not None else np.empty((0, 0), dtype=np.float32)
        small = self.ref_mat.nbytes <= _REFS_UPLOAD_BYTES
        self.refs = gpu.tensor(self.ref_mat) if small and self.n_ref else None  # else uploaded per tile

    def rows(self, t0: int, t1: int) -> Any:
        n_ref = self.n_ref
        pieces = []
        if t0 < n_ref:
            if self.refs is not None:
                pieces.append(self.refs[t0 : min(t1, n_ref)])
            else:
                pieces.append(self.gpu.tensor(self.ref_mat[t0 : min(t1, n_ref)]))
        if t1 > n_ref:
            pieces.append(self.gpu.rows(self.members[max(t0 - n_ref, 0) : t1 - n_ref]))
        return pieces[0] if len(pieces) == 1 else self.gpu.torch.cat(pieces)


class _GpuSims:
    """FP32 similarity tiles on the GPU (torch). The input rows are uploaded once when they fit in
    a third of the free memory, otherwise per cluster."""

    def __init__(self, x: np.ndarray) -> None:
        from emeans_core._backend import _torch, fp32_matmul_reduced

        torch = _torch()
        self.torch = torch
        self.x = x
        self.xg = torch.from_numpy(np.ascontiguousarray(x)).to("cuda") if self.uploads_whole(torch, x) else None
        # Reduced-precision FP32 products (TF32 and the like) could put a pair on the wrong side of
        # the threshold: then similarities are recomputed on the CPU.
        self.verify = fp32_matmul_reduced(torch)
        # Then pairs are kept down to ``cut - margin`` on the GPU (TF32 errs by about 1e-3, bf16 by
        # about 8e-3 on unit vectors), and ``_verify`` applies the exact cut.
        self.margin = 2e-2 if self.verify else 0.0

    @staticmethod
    def uploads_whole(torch: Any, x: np.ndarray) -> bool:
        free, _ = torch.cuda.mem_get_info()
        return bool(x.nbytes <= free / 3)

    def tensor(self, a: np.ndarray) -> Any:
        return self.torch.from_numpy(np.ascontiguousarray(a)).to("cuda")

    def rows(self, idx: np.ndarray) -> Any:
        if self.xg is not None:
            return self.xg.index_select(0, self.tensor(idx))
        return self.tensor(self.x[idx])

    def tile(
        self, qx: Any, q_pos: Any, mat: Any, mem_pos: Any, cut: np.float32, top: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Candidates of one tile: (query, filed row, similarity) and the per-query counts."""
        sims = qx @ mat.T
        ok = (sims >= float(cut) - self.margin) & (mem_pos[None, :] < q_pos[:, None])
        count = ok.sum(dim=1)
        heavy = (count > top).nonzero(as_tuple=True)[0]
        rh = jh = None
        sh = None
        if len(heavy):  # rank on the GPU; a stable sort keeps the earlier filed row on ties
            torch = self.torch
            masked = torch.where(ok[heavy], sims[heavy], torch.tensor(float("-inf"), device=sims.device))
            best = torch.sort(-masked, dim=1, stable=True).indices[:, :top]
            rh = heavy[:, None].expand(-1, top).reshape(-1).cpu().numpy()
            jh = best.reshape(-1).cpu().numpy()
            sh = sims[heavy].gather(1, best).reshape(-1).cpu().numpy()
            ok[heavy] = False
        r_t, j_t = ok.nonzero(as_tuple=True)
        sv = sims[r_t, j_t].cpu().numpy()
        r, j = r_t.cpu().numpy(), j_t.cpu().numpy()
        if rh is not None:
            r, j, sv = np.concatenate([r, rh]), np.concatenate([j, jh]), np.concatenate([sv, sh])
        return r, j, sv, count.cpu().numpy()


def _truncate(sims: np.ndarray, ok: np.ndarray, rows: np.ndarray, top: int, chunk: int = 128) -> None:
    """In place: keep, in each listed row of ``ok`` (each with more than ``top`` entries), only its
    ``top`` most similar entries, earlier column on ties. Linear time (a partition, not a sort);
    rows go ``chunk`` at a time, so the ranking needs little memory."""
    for r0 in range(0, len(rows), chunk):
        rr = rows[r0 : r0 + chunk]
        o = ok[rr]
        neg = np.where(o, sims[rr], np.float32(-np.inf))
        np.negative(neg, out=neg)  # smallest first; entries not in ``ok`` are +inf
        kth = np.partition(neg, top - 1, axis=1)[:, top - 1 : top]  # the top-th smallest value
        keep = neg < kth
        tie = neg == kth
        room = top - keep.sum(axis=1, keepdims=True)
        keep |= tie & (np.cumsum(tie, axis=1) <= room)  # earliest columns among the tied entries
        keep &= o
        ok[rr] = keep


def _filed_meta(store: _Kept | None, members: np.ndarray, pos: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Absorber codes, input rows (-1 for a reference row) and keep positions (-1 for a reference
    row, earlier than every input row) of the rows filed in one cluster, in leader order."""
    n_ref = store.count if store is not None else 0
    if n_ref == 0:
        return members, members, pos[members]
    assert store is not None
    neg = np.full(n_ref, -1, dtype=np.int64)
    return (
        np.concatenate([store.codes[:n_ref], members]),
        np.concatenate([neg, members]),
        np.concatenate([neg, pos[members]]),
    )


def _filed(
    x: np.ndarray, store: _Kept | None, members: np.ndarray, pos: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows filed in one cluster in leader order: reference rows first, then input rows.

    Returns the vectors, their absorber codes, their input row (-1 for a reference row) and their
    keep position (-1 for a reference row, earlier than every input row)."""
    codes, mem_input, mem_pos = _filed_meta(store, members, pos)
    n_ref = store.count if store is not None else 0
    mat = x[members] if n_ref == 0 else np.concatenate([store.mat[:n_ref], x[members]])  # type: ignore[union-attr]
    return mat, codes, mem_input, mem_pos


def _candidates(
    qx: Any,
    q_pos: Any,
    mat: Any,
    mem_pos: Any,
    limit: int,
    cut: np.float32,
    tile: int,
    top: int,
    gpu: _GpuSims | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Candidate pairs (query, filed row among the first ``limit``) with similarity >= ``cut`` and
    the filed row first.

    At most ``top`` per query, the most similar (earlier filed row on ties). Also returns each
    query's total number of candidates before truncation. Memory stays about one query block by
    one tile, however many pairs pass the threshold."""
    total = np.zeros(len(qx), dtype=np.int64)
    rs: list[np.ndarray] = []
    js: list[np.ndarray] = []
    ss: list[np.ndarray] = []
    for t0 in range(0, limit, tile):
        t1 = min(t0 + tile, limit)
        if gpu is not None:
            r, j, s, count = gpu.tile(qx, q_pos, mat.rows(t0, t1), mem_pos[t0:t1], cut, top)
        else:
            sims = qx @ mat[t0:t1].T
            above = sims >= cut
            if np.count_nonzero(above) <= 4 * top * len(qx):  # few pairs: filter and rank only them
                r, j = np.nonzero(above)
                first = mem_pos[t0 + j] < q_pos[r]
                r, j = r[first], j[first]
                s = sims[r, j]
                count = np.bincount(r, minlength=len(qx))
                if (count > top).any():
                    r, j, s = _best_per_row(r, j, s, top)
            else:  # dense tile: rank inside the tile so at most ``top`` pairs per query come out
                ok = above
                ok &= mem_pos[None, t0:t1] < q_pos[:, None]
                count = ok.sum(axis=1)
                heavy = np.flatnonzero(count > top)
                if len(heavy):
                    _truncate(sims, ok, heavy, top)
                r, j = np.nonzero(ok)
                s = sims[r, j]
        total += count
        rs.append(r)
        js.append(j + t0)
        ss.append(s)
    r, j, sv = np.concatenate(rs), np.concatenate(js), np.concatenate(ss)
    if limit > tile and len(r):  # merge tiles: best ``top`` per query again
        r, j, sv = _best_per_row(r, j, sv, top)
    return r, j, sv, total


def _best_per_row(r: np.ndarray, j: np.ndarray, s: np.ndarray, top: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep the ``top`` most similar pairs of each row (earlier filed row ``j`` on ties)."""
    srt = np.lexsort((j, -s, r))
    r, j, s = r[srt], j[srt], s[srt]
    start = np.r_[0, np.flatnonzero(np.diff(r)) + 1]
    rank = np.arange(len(r)) - np.repeat(start, np.diff(np.r_[start, len(r)]))
    keep = rank < top
    return r[keep], j[keep], s[keep]


def _by_row_loop(
    x: np.ndarray,
    order: np.ndarray,
    probes: np.ndarray,
    cut: np.float32,
    kept: dict[int, _Kept],
    absorber: np.ndarray,
    score: np.ndarray,
) -> None:
    """Row-by-row leader rule with several probes per row (reference for ``_by_row``; slow)."""
    d = x.shape[1]
    for j in order:
        j = int(j)
        row = x[j]
        b_sim, b_code = -np.inf, KEPT
        for c in probes[j]:
            store = kept.get(int(c))
            if store is None or store.count == 0:
                continue
            sims = store.mat[: store.count] @ row
            a = int(sims.argmax())
            if sims[a] > b_sim:
                b_sim, b_code = float(sims[a]), int(store.codes[a])
        if b_sim >= cut:
            absorber[j], score[j] = b_code, b_sim
        else:
            own = int(probes[j, 0])
            kept.setdefault(own, _Kept(d)).extend(row[None, :], np.array([j]))


def exact_leader_dedup(
    x: np.ndarray, order: np.ndarray, threshold: float, block: int = 1024
) -> tuple[np.ndarray, np.ndarray]:
    """Reference implementation without blocking (every row compared with every earlier kept row)."""
    probes = np.zeros((len(x), 1), dtype=np.int64)
    return leader_dedup(x, order, probes, threshold, block=block)
