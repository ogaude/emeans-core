"""Groups of rows connected by similar pairs, with what a merge plan shows about them."""

from __future__ import annotations

import hashlib
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from emeans_core import _backend
from emeans_core._blocks import BlockSimilarities, Parts, _cluster_blocks, _Forest, scan_pairs
from emeans_core._dedup import (
    _check_blocking,
    _find_probes,
    check_budget,
    choose_check_device,
    type_codes,
    unit_centroids,
)
from emeans_core._leading import LeadingBound, worthwhile
from emeans_core._vectors import EXACT_VALUES, ZERO_ROWS, checked_unit, l2_normalize, product_error, where

_OP = "connected_pairs"
_MAX_ELEMENTS = 1 << 24
"""Cells per batch of similarities, as in ``components``."""
_HELD_PAIRS = 1 << 20
"""Listed pairs held before those of groups that have grown too large are first dropped."""

_CHECKED_CELLS = 1 << 20
"""Values gathered at a time to find the pairs that come twice: one per cluster a row is compared in."""
_DENSE_CELLS = 1 << 22
"""Cells of a block reduced at a time when most of them are pairs: bounds the masks of a dense chunk."""
_DENSE_SHARE = 16
"""A chunk is dense, and reduced where it lies, when at least one cell in this many is a candidate pair."""
_BAND = 2e-5
"""Similarities this close to the threshold, or within ``product_error`` when that is more, are computed
again: the rounding of an FP32 product depends on the device and on the position of the rows in their block."""


def _band(d: int) -> float:
    return max(_BAND, product_error(d))


@dataclass
class PairGroups:
    """Result of ``connected_pairs``. Rows are indexes of ``x``."""

    group: np.ndarray
    """int64, per row: the lowest row of its group (itself when nothing is similar to it)."""
    highest: np.ndarray
    """float32, per row: its highest similarity among its pairs, NaN without one."""
    partner: np.ndarray
    """int64, per row: the row that gives ``highest`` (the lowest one when computed similarities are
    equal; rounding can tell identical rows apart), -1 without one."""
    lowest: np.ndarray
    """float32, per row: its lowest similarity among its pairs (all at or above the threshold), NaN without one."""
    pair_count: int
    """Distinct pairs at or above the threshold."""
    comparisons: int
    """Distinct pairs of rows compared."""
    pairs: tuple[np.ndarray, np.ndarray, np.ndarray]
    """``(i, j, similarity)`` of the listed pairs (``list_pairs_up_to``), ``i < j``, sorted by ``i`` then ``j``."""
    info: dict[str, Any] = field(default_factory=dict)
    """Where the comparison ran, and why not on the GPU (documented in API.md)."""


class _PairStats:
    """The sink of ``connected_pairs``. The blocks can hold a pair twice: in a chunk of one cluster, or
    in both rows' clusters when each visits the other's. ``add`` keeps one of the two, so that every
    figure comes from the same similarity. The scan goes down to ``cut - band``, and the pairs near
    ``cut`` are decided by a similarity computed again in float64, the same for (i, j) and (j, i).
    ``add_block`` takes whole blocks: their dense parts give the same figures without reading the pairs.
    ``compared``: the rows the blocks hold; with them, most pairs are ruled out on the CPU by a cheaper product
    first (``_leading``)."""

    def __init__(
        self,
        x: np.ndarray,
        cut: np.float32,
        own: np.ndarray,
        probes: np.ndarray,
        limit: int | None,
        compared: np.ndarray | None = None,
    ) -> None:
        n = len(own)
        self.compared = compared
        self.bound: LeadingBound | None = None
        self.x, self.cut, self.band = x, cut, _band(x.shape[1])
        self.squares = np.full(n, np.nan)  # squared norms in float64, computed when needed
        self.content: np.ndarray | None = None
        self.recomputed = 0
        self.own, self.probes, self.limit = own, probes, limit
        self.forest = _Forest(n)
        self.highest = np.full(n, -np.inf, dtype=np.float32)
        self.lowest = np.full(n, np.inf, dtype=np.float32)
        self.partner = np.full(n, n, dtype=np.int64)  # n: none
        self.count = 0
        self.listed: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
        self.held = 0
        self.prune_at = _HELD_PAIRS

    def add(self, i: np.ndarray, j: np.ndarray, s: np.ndarray) -> None:
        # i visits j's cluster. With i > j, the pair also comes as (j, i) when they share a cluster or
        # j visits i's: that one is kept.
        back = np.flatnonzero(i > j)
        keep = np.ones(i.size, dtype=bool)
        step = max(1, _CHECKED_CELLS // self.probes.shape[1])
        for at in range(0, back.size, step):
            part = back[at : at + step]
            keep[part] = ~(self.probes[j[part]] == self.own[i[part]][:, None]).any(axis=1)
        i, j, s = i[keep], j[keep], s[keep]
        near = np.flatnonzero(np.abs(s - self.cut) <= self.band)
        s[near] = self._cosines(i[near], j[near])
        np.clip(s, -1.0, 1.0, out=s)
        keep = s >= self.cut
        i, j, s = i[keep], j[keep], s[keep]
        if i.size == 0:
            return
        self.count += i.size
        self.forest.union(i, j)
        self._merge(np.concatenate([i, j]), np.concatenate([s, s]), np.concatenate([s, s]), np.concatenate([j, i]))
        self._list(i, j, s)

    def add_block(self, sims: BlockSimilarities, rows: np.ndarray, cols: np.ndarray) -> None:
        """The pairs of a packed group of blocks, by chunks of at most ``_DENSE_CELLS`` cells. A chunk with
        few candidate pairs goes through ``add``; a dense one (a pile of similar rows) is reduced where it
        lies, so that memory and host transfers follow its rows, not its pairs."""
        pairs = self._by_bound(sims, rows, cols)
        if pairs is not None:
            if pairs[0].size:
                self.add(*pairs)
            return
        s = sims.similarities(rows, cols)
        dev = _Device(sims.torch)
        real_r, real_c = dev.put(rows >= 0), dev.put(cols >= 0)
        r, c = dev.put(rows), dev.put(cols)
        for bs, vs in _chunks(rows.shape[0], rows.shape[1], cols.shape[1]):
            sc = s[bs, vs]
            cand = (sc >= sims.threshold) & real_r[bs, vs][:, :, None] & real_c[bs][:, None, :]
            cand &= r[bs, vs][:, :, None] != c[bs][:, None, :]
            found = dev.count(cand)
            if found == 0:
                continue
            if found * _DENSE_SHARE < dev.size(cand):
                b, v, h = dev.nonzero(cand)
                self.add(rows[bs, vs][b, v], cols[bs][b, h], dev.host(sc[cand]).astype(np.float32))
                continue
            self._dense(dev, sc, cand, rows[bs, vs], cols[bs], r[bs, vs], c[bs])

    def _by_bound(
        self, sims: BlockSimilarities, rows: np.ndarray, cols: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """The candidate pairs of the blocks found with ``LeadingBound``, ``None`` to compute the full product."""
        if self.compared is None or sims.torch is not None:
            return None
        try:
            if self.bound is None:
                self.bound = LeadingBound(sims.x, self.compared, sims.threshold)
            return self.bound.pairs(rows, cols)
        except (MemoryError, np.linalg.LinAlgError):  # only a shortcut: the full product needs neither
            self.compared = self.bound = None
            return None

    def _dense(self, dev: _Device, s: Any, cand: Any, rows: np.ndarray, cols: np.ndarray, r: Any, c: Any) -> None:
        """``add`` for a dense chunk: the same pairs, kept and decided by the same rules, reduced per row."""
        n = len(self.own)
        # The pair (i, j) with i > j also comes as (j, i) when j's probes hold i's cluster: drop this one.
        own_r = dev.put(self.own[np.maximum(rows, 0)])
        probes_c = dev.put(self.probes[np.maximum(cols, 0)])
        later = r[:, :, None] > c[:, None, :]
        for p in range(self.probes.shape[1]):
            cand &= ~(later & (own_r[:, :, None] == probes_c[:, None, :, p]))
        del later
        near = cand & (dev.abs(s - self.cut) <= self.band)
        if dev.count(near):
            b, v, h = dev.nonzero(near)
            s[dev.index(b, v, h)] = dev.put(self._cosines(rows[b, v], cols[b, h]))
        del near
        dev.clip(s)
        hit = cand & (s >= self.cut)
        del cand
        found = dev.count(hit)
        if found == 0:
            return
        self.count += found
        cidx, ridx = c[:, None, :], r[:, :, None]
        for axis, idx, own_rows in ((2, cidx, rows), (1, ridx, cols)):
            top = dev.amax(dev.where(hit, s, -np.inf), axis)
            low = dev.amin(dev.where(hit, s, np.inf), axis)
            best = hit & (s == (top[:, :, None] if axis == 2 else top[:, None, :]))
            partner = dev.amin(dev.where(best, idx, n), axis)
            del best
            first = dev.amin(dev.where(hit, idx, n), axis)  # the lowest row it pairs with
            top, low, partner, first = (dev.host(a).ravel() for a in (top, low, partner, first))
            seen = partner < n
            flat = own_rows.ravel()[seen]
            self._merge(flat, top[seen], low[seen], partner[seen])
            self.forest.union(flat, first[seen])
        # The edges left that join two groups: few once the first rows of a pile share one.
        root_r = dev.put(self._roots(rows))
        root_c = dev.put(self._roots(cols))
        apart = hit & (root_r[:, :, None] != root_c[:, None, :])
        if dev.count(apart):
            b, v, h = dev.nonzero(apart)
            self.forest.union(rows[b, v], cols[b, h])
        del apart
        if self.limit is not None and self.limit < 2:
            return
        listed = hit
        if self.limit is not None:  # only rows whose group, as far as this chunk shows, is small enough
            listed = hit & dev.put(self._small(rows, cols))[:, :, None]
            if not dev.count(listed):
                return
        b, v, h = dev.nonzero(listed)
        i, j = rows[b, v], cols[b, h]
        self._list(i, j, dev.host(s[dev.index(b, v, h)]).astype(np.float32))

    def _roots(self, idx: np.ndarray) -> np.ndarray:
        """The group of each row of a block; -1 for padding, which no hit holds."""
        out = np.full(idx.shape, -1, dtype=np.int64)
        real = idx >= 0
        out[real] = self.forest.find(idx[real])
        return out

    def _small(self, rows: np.ndarray, cols: np.ndarray) -> np.ndarray:
        """Per visitor row: whether its group holds at most ``limit`` of the chunk's rows. A group with more
        will end above the limit, so its pairs are never listed."""
        assert self.limit is not None
        members = np.unique(np.concatenate([rows[rows >= 0], cols[cols >= 0]]))
        roots, counts = np.unique(self.forest.find(members), return_counts=True)
        out = np.zeros(rows.shape, dtype=bool)
        real = rows >= 0
        at = np.searchsorted(roots, self.forest.find(rows[real]))
        out[real] = counts[at] <= self.limit
        return out

    def _merge(self, rows: np.ndarray, top: np.ndarray, low: np.ndarray, partner: np.ndarray) -> None:
        """Fold per-row candidates into ``highest``, ``lowest`` and ``partner`` (rows may repeat)."""
        np.minimum.at(self.lowest, rows, low)
        before = self.highest[rows]
        np.maximum.at(self.highest, rows, top)
        after = self.highest[rows]
        self.partner[rows[after > before]] = len(self.partner)
        best = top == after
        np.minimum.at(self.partner, rows[best], partner[best])

    def _list(self, i: np.ndarray, j: np.ndarray, s: np.ndarray) -> None:
        if self.limit is not None and self.limit < 2:
            return
        self.listed.append((np.minimum(i, j), np.maximum(i, j), s))
        self.held += i.size
        if self.limit is not None and self.held >= self.prune_at:
            self._prune()
            self.prune_at = max(_HELD_PAIRS, 2 * self.held)

    def _cosines(self, i: np.ndarray, j: np.ndarray) -> np.ndarray:
        """Cosine similarities in float64, rounded to float32: 1 for identical rows."""
        out = np.ones(i.size, dtype=np.float32)
        self.recomputed += i.size
        todo = np.arange(i.size)
        if self.recomputed > len(self.x):  # many: a pile of identical rows, perhaps
            if self.content is None:
                self.content = _same_content(self.x)
            todo = np.flatnonzero(self.content[i] != self.content[j])
        rows = np.unique(np.concatenate([i[todo], j[todo]]))
        rows = rows[np.isnan(self.squares[rows])]
        step = max(1, EXACT_VALUES // self.x.shape[1])
        for at in range(0, rows.size, step):
            a = self.x[rows[at : at + step]].astype(np.float64)
            self.squares[rows[at : at + step]] = np.einsum("ij,ij->i", a, a)
        for at in range(0, todo.size, step):
            part = todo[at : at + step]
            dot = np.einsum("ij,ij->i", self.x[i[part]], self.x[j[part]], dtype=np.float64)
            out[part] = dot / np.sqrt(self.squares[i[part]] * self.squares[j[part]])
        return out

    def _prune(self) -> None:
        """Drop the pairs of groups above the limit. Groups only grow, so none of them is needed later,
        and what stays is at most ``limit - 1`` pairs for every two rows."""
        i, j, s = self._all()
        if self.limit is not None and i.size:
            root = self.forest.find(np.arange(len(self.own), dtype=np.int64))
            keep = np.bincount(root, minlength=len(root))[root[i]] <= self.limit
            i, j, s = i[keep], j[keep], s[keep]
        self.listed, self.held = [(i, j, s)], i.size

    def _all(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self.listed:
            return _no_pairs()
        i, j, s = (np.concatenate(part) for part in zip(*self.listed, strict=True))
        return i, j, s

    def pairs(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        self._prune()
        i, j, s = self._all()
        order = np.lexsort((j, i))
        return i[order], j[order], s[order]


def _chunks(b: int, v: int, h: int) -> Iterator[tuple[slice, slice]]:
    """Slices of a ``(b, v, h)`` block of at most ``_DENSE_CELLS`` cells (or one row of one block)."""
    if v * h <= _DENSE_CELLS:
        step = max(1, _DENSE_CELLS // max(1, v * h))
        for b0 in range(0, b, step):
            yield slice(b0, b0 + step), slice(None)
        return
    rows = max(1, _DENSE_CELLS // max(1, h))
    for b0 in range(b):
        for v0 in range(0, v, rows):
            yield slice(b0, b0 + 1), slice(v0, v0 + rows)


class _Device:
    """The few array operations of a dense chunk, on numpy arrays (CPU) or torch tensors (GPU)."""

    def __init__(self, torch: Any) -> None:
        self.t = torch

    def put(self, a: np.ndarray) -> Any:
        return a if self.t is None else self.t.from_numpy(np.ascontiguousarray(a)).to("cuda")

    def host(self, a: Any) -> np.ndarray:
        return np.asarray(a) if self.t is None else a.cpu().numpy()

    def count(self, mask: Any) -> int:
        return int(np.count_nonzero(mask)) if self.t is None else int(mask.sum())

    def size(self, a: Any) -> int:
        return int(a.size) if self.t is None else int(a.numel())

    def nonzero(self, mask: Any) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        if self.t is None:
            b, v, h = np.unravel_index(np.flatnonzero(mask), mask.shape)  # faster than nonzero in 3-D
            return b, v, h
        b, v, h = (t.cpu().numpy() for t in self.t.nonzero(mask, as_tuple=True))
        return b, v, h

    def index(self, b: np.ndarray, v: np.ndarray, h: np.ndarray) -> Any:
        return (b, v, h) if self.t is None else tuple(self.t.from_numpy(a).to("cuda") for a in (b, v, h))

    def abs(self, a: Any) -> Any:
        return np.abs(a) if self.t is None else a.abs()

    def clip(self, a: Any) -> None:
        if self.t is None:
            np.clip(a, -1.0, 1.0, out=a)
        else:
            a.clamp_(-1.0, 1.0)

    def where(self, mask: Any, a: Any, other: float | int) -> Any:
        if self.t is None:
            return np.where(mask, a, np.asarray(other, dtype=np.asarray(a).dtype))
        return self.t.where(mask, a, other)

    def amax(self, a: Any, axis: int) -> Any:
        return a.max(axis=axis) if self.t is None else a.amax(dim=axis)

    def amin(self, a: Any, axis: int) -> Any:
        return a.min(axis=axis) if self.t is None else a.amin(dim=axis)


def _same_content(x: np.ndarray) -> np.ndarray:
    """A number per row, equal for rows with the same bytes."""
    seen: dict[bytes, int] = {}
    digests = (hashlib.blake2b(row, digest_size=16).digest() for row in x)
    return np.fromiter((seen.setdefault(digest, len(seen)) for digest in digests), dtype=np.int64, count=len(x))


def _no_pairs() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.float32)


def _count_comparisons(own: np.ndarray, probes: np.ndarray) -> int:
    """Distinct pairs of rows the blocks compare: those of one cluster, and each visitor with the rows of
    the other clusters it visits, less the pairs whose two rows visit each other's cluster."""
    if not len(own):
        return 0
    k = int(probes.max()) + 1  # a visited cluster may have no rows left (all-zero rows are not compared)
    sizes = np.bincount(own, minlength=k)
    total = int((sizes * (sizes - 1) // 2).sum())
    if probes.shape[1] == 1:
        return total
    home = np.repeat(own, probes.shape[1] - 1)
    visited = probes[:, 1:].ravel()
    away = visited != home
    keys, counts = np.unique(home[away] * k + visited[away], return_counts=True)
    a, b = keys // k, keys % k
    total += int((counts * sizes[b]).sum())
    back = b * k + a
    at = np.minimum(np.searchsorted(keys, back), max(len(keys) - 1, 0))
    both = (a < b) & (keys[at] == back) if len(keys) else np.zeros(0, dtype=bool)
    return total - int((counts[both] * counts[at[both]]).sum())


def _split_types(types: Sequence[Any], probes: np.ndarray) -> tuple[np.ndarray, int]:
    """``probes`` with every cluster split by type, renumbered from 0, and the number of types. A visit to
    a cluster without rows of the visitor's type becomes one to its own cluster."""
    codes, names = type_codes(types)
    split = codes[:, None] * (int(probes.max()) + 1) + probes
    homes, own = np.unique(split[:, 0], return_inverse=True)
    at = np.minimum(np.searchsorted(homes, split), len(homes) - 1)
    return np.where(homes[at] == split, at, own.reshape(-1, 1)), len(names)


def _blocks_of(rows: np.ndarray, own: np.ndarray, probes: np.ndarray, d: int) -> tuple[list[Parts], list[Parts]]:
    """The (visitors, filed) blocks of every cluster, for the given rows (sorted)."""
    k = int(own.max(initial=-1)) + 1
    none = np.zeros(0, dtype=np.int64)
    by_home = rows[np.argsort(own[rows], kind="stable")]
    home_at = np.searchsorted(own[by_home], np.arange(k + 1))
    visitor = np.repeat(rows, probes.shape[1] - 1)
    visited = probes[rows, 1:].ravel()
    away = visited != own[visitor]
    visitor, visited = visitor[away], visited[away]
    by_visit = np.argsort(visited, kind="stable")
    visitor, visited = visitor[by_visit], visited[by_visit]
    visit_at = np.searchsorted(visited, np.arange(k + 1))
    blocks_v: list[Parts] = []
    blocks_h: list[Parts] = []
    for c in range(k):
        members = by_home[home_at[c] : home_at[c + 1]]
        others = visitor[visit_at[c] : visit_at[c + 1]]
        v, h = _cluster_blocks(none, members, others, d, _MAX_ELEMENTS)
        blocks_v += v
        blocks_h += h
    return blocks_v, blocks_h


def connected_pairs(
    x: Any,
    threshold: float,
    *,
    blocking: tuple[Any, Any] | None = None,
    neighbor_clusters: int = 2,
    neighbor_precision: Literal["fp32", "fp16"] = "fp32",
    types: Sequence[Any] | None = None,
    list_pairs_up_to: int | None = 0,
    zero_rows: Literal["raise", "keep"] = "raise",
    device: Literal["auto", "cpu", "gpu", "cuda", "rocm"] = "auto",
    gpu_threshold: float = _backend.DEFAULT_GPU_THRESHOLD,
    cpu_fallback: bool | None = None,
    gpu_memory_fraction: float = 1.0,
    gpu_memory_strict: bool = False,
    ids: Sequence[Any] | None = None,
    unit_rows: bool = False,
) -> PairGroups:
    """Group the rows of ``x`` connected by pairs whose FP32 cosine similarity is at least ``threshold``.

    Groups are transitive: in a chain a ~ b ~ c, a and c share a group even when they are not similar.
    Nothing is dropped or merged: the result describes the groups and their pairs. Time follows the
    number of pairs compared; memory follows the rows, plus the listed pairs.

    Args:
        x: ``(n, d)`` embeddings, normalised here unless ``unit_rows``.
        threshold: Used as given, without ``dedup``'s tolerance of 1e-6. Similarities near it are computed
            again in float64, so identical rows reach 1.
        blocking: ``(labels, centroids)``, for example from ``fit``: rows are compared within their
            cluster and their nearest other clusters. ``None`` compares every pair.
        neighbor_clusters: How many other clusters, with ``blocking``.
        neighbor_precision: ``"fp16"`` finds them in float16 on the GPU (near-ties may swap). The CPU
            always uses FP32.
        types: One value per row, compared as strings: only rows of the same type are compared.
        list_pairs_up_to: List the pairs of groups of at most this many rows; ``None`` lists every
            pair, whose number can grow with the square of a group's size.
        zero_rows: ``"keep"``: all-zero rows are compared with nothing, instead of raising.
        device, gpu_threshold, cpu_fallback, gpu_memory_fraction, gpu_memory_strict: As for the
            duplicate check of ``dedup``.
        ids: One id per row, named in errors.
        unit_rows: ``True``: the rows are already of unit norm. They are checked (norms computed in
            float64 must be within 1e-6 of 1, else ``ValueError``) and used as given, bits unchanged.
            Scores are then inner products of the given rows, which can differ from cosines by about 2e-6;
            those computed again near ``threshold`` are cosines. So between pairs whose similarities are that
            close, which one is ``highest`` or ``partner`` can depend on the norms; which pairs join does not.
    """
    if not -1.0 <= threshold <= 1.0:
        msg = f"threshold must be in [-1, 1], got {threshold}"
        raise ValueError(msg)
    if neighbor_clusters < 0:
        msg = f"neighbor_clusters must be >= 0, got {neighbor_clusters}"
        raise ValueError(msg)
    if neighbor_precision not in ("fp32", "fp16"):
        msg = f"neighbor_precision must be 'fp32' or 'fp16', got {neighbor_precision!r}"
        raise ValueError(msg)
    if list_pairs_up_to is not None and list_pairs_up_to < 0:
        msg = f"list_pairs_up_to must be >= 0 or None, got {list_pairs_up_to}"
        raise ValueError(msg)
    if zero_rows not in ZERO_ROWS:
        msg = f"zero_rows must be one of {ZERO_ROWS}, got {zero_rows!r}"
        raise ValueError(msg)
    if not 0.0 < float(gpu_memory_fraction) <= 1.0:
        msg = f"gpu_memory_fraction must be in (0, 1], got {gpu_memory_fraction}"
        raise ValueError(msg)
    _backend.check_device(device)
    with np.errstate(over="ignore"):  # float64 beyond the float32 range becomes inf, reported below
        raw = np.ascontiguousarray(x, dtype=np.float32)
    if raw.ndim != 2:
        msg = f"vectors must be a 2-D matrix, got shape {raw.shape}"
        raise ValueError(msg)
    n, d = raw.shape
    for name, values in (("ids", ids), ("types", types)):
        if values is not None and len(values) != n:
            msg = f"{name} has {len(values)} entries for {n} rows"
            raise ValueError(msg)
    if n == 0:
        none = np.zeros(0, dtype=np.int64)
        low = np.zeros(0, dtype=np.float32)
        info0 = {"check_device": "cpu", "neighbor_clusters": 0}
        return PairGroups(none, low, none.copy(), low.copy(), 0, 0, _no_pairs(), info0)
    given = None if blocking is None else _check_blocking(blocking, raw.shape)
    bad = _backend.nonfinite_rows(raw)
    if bad.size:
        msg = f"embeddings contain NaN or infinite values at {where(bad, ids)}"
        raise ValueError(msg)
    if unit_rows:  # checked, then used as given: the caller's bits and neighbour clusters
        unit = checked_unit(raw, ids=ids, zero_rows=zero_rows)
    else:
        unit = l2_normalize(raw, ids=ids, zero_rows=zero_rows)
    del raw

    cut = np.float32(threshold)
    if float(cut) < threshold:  # 0.9 rounds down: the lowest float32 at or above it
        cut = np.nextafter(cut, np.float32(2))
    info: dict[str, Any] = {}
    work = float(n) * (n if given is None else len(given[1]))
    choose_check_device(device, cpu_fallback, gpu_threshold, work, info, _OP)
    budget = check_budget(device, cpu_fallback, gpu_memory_fraction, gpu_memory_strict)
    started = info["check_device"] == "gpu"
    try:
        if given is None:
            info["exact"] = True
            probes = np.zeros((n, 1), dtype=np.int64)
        else:
            info["blocking"] = "given"
            labels, space = given
            centroids = unit_centroids(space)
            probes = _find_probes(
                unit, labels, centroids, neighbor_clusters, started, budget, info, neighbor_precision, _OP
            )
        info["neighbor_clusters"] = int(probes.shape[1] - 1)
        if types is not None:
            probes, info["types"] = _split_types(types, probes)
        own = probes[:, 0]
        rows = np.flatnonzero(unit.any(axis=1)) if zero_rows == "keep" else np.arange(n, dtype=np.int64)
        blocks_v, blocks_h = _blocks_of(rows, own, probes, d)
        compared = rows if given is None and types is None and worthwhile(len(rows), d) else None
        stats = scan_pairs(
            unit,
            float(cut) - _band(d),
            blocks_v,
            blocks_h,
            lambda: _PairStats(unit, cut, own, probes, list_pairs_up_to, compared),
            device=info["check_device"],
            max_elements=_MAX_ELEMENTS,
            notes=info,
            budget=budget,
            op=_OP,
        )
    finally:
        if started:  # a long-lived process must not keep the check's memory
            _backend.release_gpu_memory()
    if info.get("check_fallback_reason"):
        info["check_device"] = "cpu"
    alone = stats.partner == n
    stats.partner[alone] = -1
    stats.highest[alone] = stats.lowest[alone] = np.nan
    return PairGroups(
        stats.forest.find(np.arange(n, dtype=np.int64)),
        stats.highest,
        stats.partner,
        stats.lowest,
        stats.count,
        _count_comparisons(own[rows], probes[rows]),
        stats.pairs(),
        info,
    )
