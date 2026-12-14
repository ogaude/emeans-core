"""A cheaper first comparison of all pairs of rows on the CPU, for ``connected_pairs``.

Each row is described by its coordinates along a few leading directions of the data and the norm of what they
leave out. The product of two such descriptions bounds the product of the rows from above (Cauchy-Schwarz on
the part left out), so a pair whose bound is below the threshold needs no other look. The bound holds for any
orthonormal directions: how they are found changes the speed, never which pairs are found."""

from __future__ import annotations

import numpy as np

from emeans_core._vectors import EXACT_VALUES, product_error

DIRECTIONS = 192
MIN_ROWS = 10_000
"""Below, finding the directions and describing the rows costs about what it saves. When the trial finds the
bound useless, it has cost about 50 ms, whatever the number of rows (768 dimensions, 10-core CPU)."""
_SAMPLE = 4000
"""Rows the directions are fitted on."""
_TRIAL = 1024
"""Rows on each side of the trial that decides whether the bound is worth using."""
_LEFT = 3e-3
"""Share of the pairs the bound may leave. Looking at a pair left costs some hundred times a cell of the full
product, which the bound saves most of."""
_LONGEST_WAIT = 64
"""Most groups of blocks skipped after one where the bound left too many pairs."""
_TILE = 1024
"""Rows whose bounds are computed at a time: the results of more leave the processor's cache, at twice the time."""
_PAIRS = 4096


def worthwhile(n: int, d: int) -> bool:
    return n >= MIN_ROWS and d > 2 * DIRECTIONS


def _directions(x: np.ndarray, rows: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """``(d, DIRECTIONS)`` float64 orthonormal columns near the leading ones of a sample of ``rows``: two rounds
    of subspace iteration, whose cost grows with ``d``, not with its cube."""
    sample = x[rng.choice(rows, min(len(rows), _SAMPLE), replace=False)]
    q = rng.standard_normal((x.shape[1], DIRECTIONS + 16), dtype=np.float32)
    for _ in range(2):
        q = np.linalg.qr(sample.T @ (sample @ q))[0]
    part = sample @ q
    _, turn = np.linalg.eigh((part.T @ part).astype(np.float64))
    out: np.ndarray = np.linalg.qr(q.astype(np.float64) @ turn[:, ::-1][:, :DIRECTIONS])[0]
    return out


def _describe(x: np.ndarray, rows: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """``(len(rows), DIRECTIONS + 1)`` float32, for ``x[rows]``: the coordinates, then the norm of the rest,
    computed in float64."""
    d, p = directions.shape
    out = np.empty((len(rows), p + 1), dtype=np.float32)
    step = max(1, EXACT_VALUES // d)
    for at in range(0, len(rows), step):
        part = _rows(x, rows[at : at + step]).astype(np.float64)
        along = part @ directions
        rest = np.einsum("ij,ij->i", part, part) - np.einsum("ij,ij->i", along, along)
        out[at : at + step, :p] = along
        out[at : at + step, p] = np.sqrt(np.maximum(rest, 0.0) + d * 2.0**-50)  # never below the exact norm
    return out


def _rows(x: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``x[idx]`` for distinct ``idx``, without a copy when they follow each other."""
    if idx.size and idx[-1] - idx[0] == idx.size - 1 and (idx[1:] > idx[:-1]).all():
        first = int(idx[0])
        return x[first : first + idx.size]
    out: np.ndarray = x[idx]
    return out


class LeadingBound:
    """Finds the pairs of blocks of ``x`` at or above ``threshold``, or leaves a group of blocks to the full
    product when the bound does not rule out enough pairs. ``rows``: the rows of unit norm that the blocks
    hold, increasing; the others (all-zero ones) are not looked at."""

    def __init__(self, x: np.ndarray, rows: np.ndarray, threshold: float) -> None:
        self.x, self.rows, self.threshold = x, rows, threshold
        # The full product is within product_error(d) of the exact one, and the bound's within product_error(p + 1):
        # every pair that the full product puts at or above the threshold has its bound at or above ``low``.
        low = np.float32(threshold - product_error(x.shape[1]) - product_error(DIRECTIONS + 1))
        self.low = np.nextafter(low, np.float32(-2))
        self.wait, self.next_wait = 0, 1
        self.cells = np.empty(0, dtype=np.float32)
        rng = np.random.default_rng(0)
        directions = _directions(x, rows, rng)
        picked = rng.choice(rows, min(len(rows), 2 * _TRIAL), replace=False)
        half = len(picked) // 2
        a, b = _describe(x, picked[:half], directions), _describe(x, picked[half:], directions)
        self.described = None
        if np.count_nonzero(a @ b.T >= self.low) <= _LEFT * len(a) * len(b):
            self.described = _describe(x, rows, directions)

    def _described(self, idx: np.ndarray) -> np.ndarray:
        assert self.described is not None
        return _rows(self.described, idx if len(self.rows) == len(self.x) else np.searchsorted(self.rows, idx))

    def pairs(self, rows: np.ndarray, cols: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray] | None:
        """``(i, j, similarity)`` of the pairs of padded ``(b, v)`` and ``(b, h)`` blocks of increasing rows,
        ``None`` to use the full product for them."""
        if self.described is None:
            return None
        if self.wait:
            self.wait -= 1
            return None
        found: list[tuple[np.ndarray, np.ndarray]] = []
        for r, c in zip(rows, cols, strict=True):
            r, c = r[r >= 0], c[c >= 0]
            filed = self._described(c).T
            for at in range(0, r.size, _TILE):
                part = r[at : at + _TILE]
                size = part.size * c.size
                if self.cells.size < size:
                    self.cells = np.empty(size, dtype=np.float32)
                bound = self.cells[:size].reshape(part.size, c.size)
                np.matmul(self._described(part), filed, out=bound)
                left = np.flatnonzero(bound >= self.low)
                if left.size > part.size + _LEFT * size:  # a row meets itself at most once
                    self.wait, self.next_wait = self.next_wait, min(_LONGEST_WAIT, 2 * self.next_wait)
                    return None
                v, h = np.divmod(left, c.size)
                found.append((part[v], c[h]))
        self.next_wait = 1
        i, j = (np.concatenate(part) for part in zip(*found, strict=True))
        apart = i != j
        i, j = i[apart], j[apart]
        s = np.empty(i.size, dtype=np.float32)
        for at in range(0, i.size, _PAIRS):
            some = slice(at, at + _PAIRS)
            s[some] = np.einsum("ij,ij->i", self.x[i[some]], self.x[j[some]])
        keep = s >= self.threshold
        return i[keep], j[keep], s[keep]
