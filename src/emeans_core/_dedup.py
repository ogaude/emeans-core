"""Near-duplicate removal: e-means blocking, then an FP32 cosine check inside clusters.

The blocking, probing and analysis code is ``EMeansDedupTransformer``'s from emeans-langchain
0.1.1, moved here unchanged apart from taking its settings as arguments, the k-clamp warning
now saying "dedup", and a check that ``lengths`` has one entry per row.
"""

from __future__ import annotations

import math
from collections.abc import Collection, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from emeans_core import _backend
from emeans_core._blocks import CHECK_NAMES, components
from emeans_core._dedup_core import KEPT, TIE_BREAKS, TOL, decode_ref, leader_dedup
from emeans_core._vectors import (
    _CHUNK,
    UNIT_TOLERANCE,
    ZERO_ROWS,
    as_matrix,
    checked_unit,
    clamp_k,
    l2_normalize,
    lowest_square,
    product_error,
    unit_problems,
    where,
)

_MAX_RESPLIT_ROUNDS = 4
_SMALL_NORM = 1e-12
"""Centroid norm up to which ``unit_centroids`` scales first. The squares of values below about 1e-19 are
subnormal in FP32; at this norm they are too small a part of the sum to matter."""


@dataclass
class ReferenceVectors:
    """Vectors already indexed, to check new documents against (incremental ingestion).

    Args:
        vectors: ``(m, d)`` array-like of embeddings from the same model as the new documents.
        ids: One identifier per vector, reported as the absorber of a dropped document.
        types: Optional type of each vector, for ``dedup(types=...)``: a document is then only
            compared with reference vectors of its own type.
    """

    vectors: Any
    ids: Sequence[str]
    types: Sequence[Any] | None = None

    def matrix(self) -> np.ndarray:
        """The vectors as a checked float32 matrix, always a copy."""
        return np.array(self._shared_matrix())

    def _shared_matrix(self) -> np.ndarray:
        """``matrix()`` without the copy: it can be the caller's own memory, so it must not be written to."""
        try:
            vectors = np.asarray(self.vectors, dtype=np.float32)
        except (TypeError, ValueError):  # an object array of rows, or ragged rows: as_matrix names the dimensions
            rows = list(self.vectors)
            missing = np.flatnonzero([not hasattr(row, "__len__") for row in rows])
            if missing.size and len(rows) == len(self.ids):
                msg = f"ReferenceVectors: missing or scalar embedding(s) at {where(missing, list(self.ids))}"
                raise ValueError(msg) from None
            try:
                vectors = as_matrix(rows, ids=list(self.ids))
            except ValueError as error:
                msg = f"ReferenceVectors: {error}"
                raise ValueError(msg) from error
        count = 0 if vectors.size == 0 else (len(vectors) if vectors.ndim == 2 else -1)
        if count != len(self.ids):
            msg = f"ReferenceVectors: {count if count >= 0 else 'malformed'} vectors but {len(self.ids)} ids"
            raise ValueError(msg)
        if not count:
            return np.zeros((0, 0), dtype=np.float32)
        bad = _backend.nonfinite_rows(vectors)
        if bad.size:
            msg = f"ReferenceVectors: embeddings contain NaN or infinite values at {where(bad, list(self.ids))}"
            raise ValueError(msg)
        return np.ascontiguousarray(vectors)


@dataclass(frozen=True)
class DuplicateDrop:
    """One proposed drop: document ``index`` duplicates a kept document or a reference entry."""

    index: int
    score: float
    """FP32 cosine similarity to the absorber (with ``unit_rows=True``, the inner product of the given rows);
    with ``grouping="components"``, the row's highest similarity to any member of its group (groups are
    transitive)."""
    kept_index: int | None = None
    """Index of the kept input document that absorbs it, or ``None`` for a reference or external match."""
    reference_id: str | None = None
    """Id of the reference entry (converted with ``str``) or of the external match (as given) that
    absorbs it, or ``None`` for an in-batch match."""


@dataclass
class DedupReport:
    """What a near-duplicate check keeps and drops, with similarity scores."""

    kept: list[int]
    drops: list[DuplicateDrop]
    cluster_ids: list[int]
    num_clusters: int
    backend: str
    info: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ExternalMatches:
    """Rows already found to duplicate content outside the batch, such as a vector store's hits.

    ``dedup`` drops these rows first, with the given scores and ids, and does not compare them
    with the batch. Build it with ``match_external``.
    """

    matched: np.ndarray
    """``(n,)`` booleans: whether row ``i`` duplicates external content."""
    scores: np.ndarray
    """``(n,)`` FP32 cosine similarity to the matched entry (0 where unmatched); with ``unit_rows=True``, the
    inner product of the given vectors."""
    ids: Sequence[str | None]
    """Id of the matched entry per row (``None`` where unmatched)."""


def match_external(
    x: np.ndarray,
    candidates: Sequence[Any],
    candidate_ids: Sequence[Sequence[str]],
    threshold: float,
    *,
    unit_rows: bool = False,
) -> ExternalMatches:
    """Compare each row with its own external candidates, by FP32 cosine similarity.

    Row ``i`` matches when its best similarity to ``candidates[i]`` (an ``(m_i, d)`` matrix, possibly
    empty: typically the vectors a vector store returned for that row) is at least ``threshold``,
    up to FP32 rounding (``threshold - 1e-6``, and similarities near it are computed again in float64, as
    in ``dedup``). Ties go to the earlier candidate. Exact copies match at any ``threshold``, as in ``dedup``.

    Args:
        x: ``(n, d)`` finite rows (raw: they are normalised here); NaN or infinite values raise.
        candidates: One matrix of candidate vectors per row.
        candidate_ids: One id per candidate vector, per row.
        threshold: Cosine similarity at or above which a row duplicates a candidate, in [-1, 1].
        unit_rows: ``True``: the rows and the candidate vectors are already of unit norm. They are checked
            (norms computed in float64 must be within 1e-6 of 1, else ``ValueError``) and used as given,
            their bits unchanged; similarities are then their inner products, which can differ from cosines by
            about 2e-6.
    """
    threshold = float(threshold)  # a float16 scalar would absorb the margin
    if not -1.0 <= threshold <= 1.0:
        msg = f"threshold must be in [-1, 1], got {threshold}"
        raise ValueError(msg)
    with np.errstate(over="ignore"):  # float64 beyond the float32 range becomes inf, reported below
        raw = np.ascontiguousarray(x, dtype=np.float32)
    if len(candidates) != len(raw) or len(candidate_ids) != len(raw):
        msg = f"match_external: {len(raw)} rows but {len(candidates)} candidate sets and {len(candidate_ids)} id sets"
        raise ValueError(msg)
    if raw.size and not np.isfinite(raw).all():
        bad = np.flatnonzero(~np.isfinite(raw).all(axis=tuple(range(1, raw.ndim))))[:10].tolist()
        msg = f"match_external: rows contain NaN or infinite values at row(s) {bad}"
        raise ValueError(msg)
    n = len(raw)
    matched = np.zeros(n, dtype=bool)
    sims = np.zeros(n, dtype=np.float32)
    ids: list[str | None] = [None] * n
    if n == 0:
        return ExternalMatches(matched, sims, ids)
    unit = l2_normalize(raw) if not unit_rows else _given_unit(raw, "match_external: ")
    threshold = _copies_threshold(threshold, unit)
    cut, band = np.float32(threshold - TOL), product_error(unit.shape[1])
    for i, found in enumerate(candidates):
        with np.errstate(over="ignore"):  # float64 beyond the float32 range becomes inf, reported below
            vecs = np.ascontiguousarray(found, dtype=np.float32)
        if vecs.size == 0:
            continue
        if len(candidate_ids[i]) != len(vecs):
            msg = f"match_external: row {i} has {len(vecs)} candidate vectors but {len(candidate_ids[i])} ids"
            raise ValueError(msg)
        if vecs.ndim != 2 or vecs.shape[1] != unit.shape[1]:
            dim = vecs.shape[1] if vecs.ndim == 2 else vecs.shape
            msg = f"reference store vectors have dimension {dim} but documents have {unit.shape[1]}"
            raise ValueError(msg)
        if not np.isfinite(vecs).all():  # a NaN would win argmax and hide a real match
            bad = np.flatnonzero(~np.isfinite(vecs).all(axis=1))[:10].tolist()
            msg = f"match_external: row {i} has candidate vectors with NaN or infinite values at {bad}"
            raise ValueError(msg)
        # With unit_rows, the error names candidates as "document index(es)": their place in this row's set.
        context = f"match_external: row {i} candidate vectors: "
        cands = l2_normalize(vecs) if not unit_rows else _given_unit(vecs, context)
        s = cands @ unit[i]
        near = np.flatnonzero(np.abs(s - cut) <= band)
        if near.size:
            s[near] = np.einsum("ij,j->i", cands[near], unit[i], dtype=np.float64)
        a = int(s.argmax())
        if s[a] >= cut:
            matched[i] = True
            sims[i] = min(1.0, float(s[a]))
            ids[i] = candidate_ids[i][a]
    return ExternalMatches(matched, sims, ids)


def _copies_threshold(threshold: float, unit: np.ndarray) -> float:
    """``threshold``, lowered (for the whole batch) if an exact copy of one of its rows would miss it. The inner
    product of a row and its copy can be below ``threshold - TOL`` at 1: down to 1 - 2e-6 for rows given as
    unit-norm, and 1 - 1.8e-6 (the lowest measured) for rows with one dominant value normalised here. Other thresholds
    are kept."""
    if threshold - TOL <= (1 - UNIT_TOLERANCE) ** 2 - 1e-7:  # no accepted row can miss it
        return threshold
    low = np.float32(lowest_square(unit))
    return threshold if low >= np.float32(threshold - TOL) else float(np.nextafter(low, np.float32(0))) + TOL


def _given_unit(x: np.ndarray, context: str) -> np.ndarray:
    """``checked_unit(x)``, its off-norm error prefixed with ``context``. The all-zero error is left as
    ``l2_normalize`` words it, so that it reads the same with or without ``unit_rows``."""
    try:
        return checked_unit(x)
    except ValueError as error:
        if x.ndim == 2 and unit_problems(x)[0].size:
            msg = f"{context}{error}"
            raise ValueError(msg) from error
        raise


@dataclass(frozen=True)
class _Settings:
    threshold: float
    keep: str
    num_clusters: int | None
    max_cluster_size: int
    neighbor_clusters: int
    reference: ReferenceVectors | None
    normalize: bool
    device: str
    precision: str
    nepochs: float | None
    init: str
    seed: int
    deterministic: bool
    gpu_threshold: float
    block_size: int
    cpu_fallback: bool | None = None
    unused_threshold: float | None = None
    backend: Any = None
    gpu_memory_fraction: float = 1.0
    gpu_memory_strict: bool = False
    tie_break: str = "probe"
    ids: Sequence[Any] | None = None
    exact: bool = False
    cluster_size: int | None = None
    blocking: tuple[np.ndarray, np.ndarray] | None = None
    grouping: str = "leader"
    types: Sequence[Any] | None = None
    unit_rows: bool = False


GROUPINGS: tuple[str, ...] = ("leader", "components")


def dedup(
    x: Any,
    *,
    threshold: float = 0.92,
    keep: Literal["first", "longest"] = "first",
    lengths: Sequence[int] | np.ndarray | None = None,
    num_clusters: int | None = None,
    max_cluster_size: int = 4096,
    neighbor_clusters: int = 2,
    reference: ReferenceVectors | None = None,
    external: ExternalMatches | None = None,
    normalize: bool = True,
    device: Literal["auto", "cpu", "gpu", "cuda", "rocm"] = "auto",
    precision: Literal["fp32", "bf16", "fp16", "bf16-centered"] = "fp32",
    nepochs: float | None = None,
    init: Literal["auto", "k-means++", "sample"] = "auto",
    seed: int = 1234,
    deterministic: bool = False,
    gpu_threshold: float = _backend.DEFAULT_GPU_THRESHOLD,
    block_size: int = 1024,
    cpu_fallback: bool | None = None,
    unused_threshold: float | None = None,
    backend: Any = None,
    gpu_memory_fraction: float = 1.0,
    gpu_memory_strict: bool = False,
    tie_break: Literal["probe", "index"] = "probe",
    ids: Sequence[Any] | None = None,
    exact: bool = False,
    cluster_size: int | None = None,
    blocking: tuple[Any, Any] | None = None,
    grouping: Literal["leader", "components"] = "leader",
    types: Sequence[Any] | None = None,
    unit_rows: bool = False,
) -> DedupReport:
    """Find near-duplicate rows of an ``(n, d)`` embedding matrix.

    Rows are visited in keep order. A row is dropped when its FP32 cosine similarity to an
    earlier *kept* row (or to a ``reference`` vector) is at least ``threshold``, so every drop is
    a real pair at or above the threshold and there are no chains. e-means splits the rows into
    clusters (blocking); each row is compared within its own cluster and the
    ``neighbor_clusters`` nearest others. Blocking can miss drops, and a missed duplicate that
    stays kept can absorb rows that the exact rule would keep.
    Batches of at most ``max_cluster_size`` rows (with no ``num_clusters``, ``cluster_size`` or
    ``blocking``) skip clustering and are compared exactly, on the CPU; a GPU ``device`` is still
    checked for them (it raises without a usable GPU of that kind unless ``cpu_fallback=True``).

    Args:
        x: ``(n, d)`` array-like of embeddings.
        threshold: Cosine similarity at or above which two rows are duplicates, with a margin of 1e-6 for
            FP32 rounding. Above 0.999998 the margin grows, for the whole batch, if a row's exact copy would
            miss it (up to about 2e-6 with ``unit_rows``), so exact copies match at any threshold.
        keep: Which row of a duplicate group survives: the first, or the longest (needs ``lengths``).
        lengths: Text length of each row, for ``keep="longest"``.
        num_clusters: Blocking clusters; ``None`` uses ``round(sqrt(n))``, and no clustering at all
            when ``n <= max_cluster_size``.
        max_cluster_size: Clusters larger than this are split again with e-means (up to 4 rounds).
        neighbor_clusters: Extra nearest clusters searched for each row (0: own cluster only).
        reference: Already-indexed vectors to check against (incremental ingestion).
        external: Rows already matched outside the batch (see ``match_external``); dropped first.
        normalize: L2-normalise before clustering. Duplicate scores always use normalised FP32 copies.
        device: Where e-means trains: ``"cpu"``, ``"auto"``, or a GPU: ``"gpu"`` (any GPU torch sees),
            ``"rocm"`` (an AMD GPU) or ``"cuda"`` (any GPU in 0.2; deprecated on an AMD GPU, where it
            warns once, and NVIDIA only from 0.3).
        precision: Training precision on a GPU (CPU is always FP32). Duplicate decisions use FP32
            similarities, computed again in float64 near ``threshold``.
        nepochs: e-means passes over the data, can be fractional; ``None``: 20 when ``n * k <= 1e7``, else 5.
        init: Seeding: ``"k-means++"``, ``"sample"`` (e-means' sampled rows), or ``"auto"``
            (k-means++ when ``n * k <= 1e7``; its candidates by pools from ``n * k = 5e5``). k-means++
            runs on the CPU, also when e-means trains on a GPU.
        seed: e-means seed.
        deterministic: On a GPU, request PyTorch deterministic algorithms while training.
        gpu_threshold: With ``device="auto"``, use a GPU only when the work reaches this value:
            ``n * k``, or ``n * n`` with ``exact=True``.
        block_size: Rows compared per matrix product; bounds peak memory, not which rows drop.
            Scores can differ in their last bits, and with them which of two equally similar kept rows is
            reported.
        cpu_fallback: Whether clustering may run on the CPU when the GPU is missing or fails
            (``None``: only with ``device="auto"``); see ``fit``. With ``exact=True`` or
            ``blocking=``, whether a GPU ``device`` may run the check on the CPU when no GPU of that
            kind is usable. Also whether a check over the memory budget goes to the CPU. A GPU duplicate
            check that fails once started is redone on the CPU (the same rows drop; scores can differ in
            their last bits), unless the host ran out of memory (``MemoryError``), and
            reported in ``info["check_fallback_code"]`` and ``info["check_fallback_reason"]``. Fallbacks are
            reported in ``info``.
        unused_threshold: e-means' revival threshold (``None``: 0.1, or 0 when ``d <= 2``).
        backend: A ``Backend`` from ``select_backend`` for every clustering run (``None``: chosen
            per run from ``device`` and ``gpu_threshold``).
        gpu_memory_fraction: Share of the free GPU memory a clustering run (see ``fit``), the duplicate
            check or its neighbour-cluster lookup may need. Over it, the step goes to the CPU when
            ``cpu_fallback`` allows it (from 0.2.10 the lookup of a given ``blocking`` or of ``reference`` rows
            always goes to the CPU alone: ``info["neighbor_fallback_reason"]``).
        gpu_memory_strict: Raise ``GpuMemoryError`` when one of them (a re-split included) needs more
            than that and may not use the CPU, instead of running on the GPU anyway (the lookup of a given
            ``blocking`` or of ``reference`` rows never raises). A check that fails once started is still redone
            on the CPU (but see ``cpu_fallback`` on host memory).
        tie_break: Which kept row a duplicate is reported against when several are exactly as
            similar: ``"probe"`` (default) the one in the row's nearest probed cluster, then the
            earliest; ``"index"`` the earliest in keep order, reference rows first (with
            ``keep="first"``, the lowest index: emeans-dify's rule). Which rows drop never changes.
        ids: One id per row; errors then name ids instead of row indexes.
        exact: Compare every pair, whatever the size (no clustering; ``n * n`` similarities, in
            blocks). The check runs on the GPU with a GPU ``device``, a GPU ``backend``, or
            ``device="auto"`` when ``n * n >= gpu_threshold`` and a GPU is usable; when none is, the CPU
            runs it and ``info["check_fallback_code"]`` is ``"no_gpu"``.
        cluster_size: Target rows per blocking cluster: ``num_clusters = round(n / cluster_size)``
            (at least 1). Not with ``num_clusters``.
        blocking: Precomputed ``(labels, centroids)``: each row's cluster id in ``[0, k)`` and the
            ``(k, d)`` centroids, in the space clustering would use (normalised rows unless
            ``normalize=False``). e-means and re-splitting are skipped; neighbour clusters come
            from these centroids. The check device follows the ``exact`` rule with ``n * k``; from 0.2.10 the
            neighbour clusters are looked up on that device too, or on the CPU when that GPU lookup is over the
            memory budget or fails (``info["neighbor_device"]``; before, always on the CPU).
        grouping: ``"leader"`` (default): a row drops when a kept earlier row is similar enough.
            ``"components"``: every pair at or above ``threshold`` (within the blocking) joins one
            group, which keeps its earliest row (a reference row first); see the README.
        types: One type per row (any values, compared as strings): rows are then only compared
            with rows, and reference vectors, of the same type, in either grouping. Clustering
            still uses every row. With ``reference``, the references need ``types`` too.
        unit_rows: ``True``: the rows (and ``reference`` vectors) are already of unit norm. They are
            checked (norms computed in float64 must be within 1e-6 of 1, else ``ValueError`` naming the
            rows, before clustering) and used as given, their bits unchanged. Independent of
            ``normalize``, which only chooses what clustering sees. Similarities are then inner
            products of the given rows, which can differ from cosines by about 2e-6: between candidates that
            close, the one of larger norm can win.
    """
    threshold = float(threshold)  # a float16 scalar would absorb the margin
    if not -1.0 <= threshold <= 1.0:
        msg = f"threshold must be in [-1, 1], got {threshold}"
        raise ValueError(msg)
    for name, value in (("max_cluster_size", max_cluster_size), ("block_size", block_size)):
        if value < 1:
            msg = f"{name} must be >= 1, got {value}"
            raise ValueError(msg)
    if num_clusters is not None and num_clusters < 1:
        msg = f"num_clusters must be >= 1 or None, got {num_clusters}"
        raise ValueError(msg)
    if neighbor_clusters < 0:
        msg = f"neighbor_clusters must be >= 0, got {neighbor_clusters}"
        raise ValueError(msg)
    if keep not in ("first", "longest"):
        msg = f"keep must be 'first' or 'longest', got {keep!r}"
        raise ValueError(msg)
    if reference is not None and not isinstance(reference, ReferenceVectors):
        msg = f"reference must be ReferenceVectors or None, got {type(reference).__name__}"
        raise ValueError(msg)
    if external is not None and not isinstance(external, ExternalMatches):
        msg = f"external must be ExternalMatches (from match_external) or None, got {type(external).__name__}"
        raise ValueError(msg)
    _backend.check_device(device)
    _backend.check_precision(precision)
    if unused_threshold is not None:
        _backend.resolve_unused_threshold(unused_threshold, 3)  # validates the range only
    if not 0.0 < float(gpu_memory_fraction) <= 1.0:
        msg = f"gpu_memory_fraction must be in (0, 1], got {gpu_memory_fraction}"
        raise ValueError(msg)
    if init not in _backend.INITS:
        msg = f"init must be one of {_backend.INITS}, got {init!r}"
        raise ValueError(msg)
    if tie_break not in TIE_BREAKS:
        msg = f"tie_break must be one of {TIE_BREAKS}, got {tie_break!r}"
        raise ValueError(msg)
    if grouping not in GROUPINGS:
        msg = f"grouping must be one of {GROUPINGS}, got {grouping!r}"
        raise ValueError(msg)
    if cluster_size is not None:
        if cluster_size < 1:
            msg = f"cluster_size must be >= 1 or None, got {cluster_size}"
            raise ValueError(msg)
        if num_clusters is not None:
            msg = "give num_clusters or cluster_size, not both"
            raise ValueError(msg)
    if sum((exact, blocking is not None, num_clusters is not None or cluster_size is not None)) > 1:
        msg = "exact, blocking and num_clusters/cluster_size are alternatives: give one of them"
        raise ValueError(msg)

    raw = x if isinstance(x, np.ndarray) else np.asarray(x, dtype=np.float32)
    if raw.ndim != 2:
        msg = f"vectors must be a 2-D matrix, got shape {raw.shape}"
        raise ValueError(msg)
    if ids is not None and len(ids) != len(raw):
        msg = f"ids has {len(ids)} entries for {len(raw)} rows"
        raise ValueError(msg)
    if len(raw) == 0:
        empty = {"check_device": "cpu", "grouping": grouping, "neighbor_clusters": 0}
        return DedupReport([], [], [], 0, "none", empty)
    given = None if blocking is None else _check_blocking(blocking, raw.shape)
    if types is not None:
        if len(types) != len(raw):
            msg = f"types has {len(types)} entries for {len(raw)} rows"
            raise ValueError(msg)
        if isinstance(reference, ReferenceVectors) and reference.types is None and len(reference.ids):
            msg = "types was given: the reference vectors need types too (ReferenceVectors(types=...))"
            raise ValueError(msg)
        if (
            isinstance(reference, ReferenceVectors)
            and reference.types is not None
            and len(reference.types) != len(reference.ids)
        ):
            msg = f"ReferenceVectors: {len(reference.types)} types but {len(reference.ids)} ids"
            raise ValueError(msg)
    raw = np.ascontiguousarray(raw, dtype=np.float32)
    bad = np.concatenate(
        [c0 + np.flatnonzero(~np.isfinite(raw[c0 : c0 + _CHUNK]).all(axis=1)) for c0 in range(0, len(raw), _CHUNK)]
    )
    if bad.size:
        at = f"row(s) {bad[:10].tolist()}" if ids is None else where(bad, ids)
        msg = f"embeddings contain NaN or infinite values at {at}"
        raise ValueError(msg)
    n = len(raw)
    if lengths is not None and len(lengths) != n:
        msg = f"lengths has {len(lengths)} entries for {n} rows"
        raise ValueError(msg)
    store_match = None
    if external is not None:
        matched = np.asarray(external.matched, dtype=bool)
        if matched.shape != (n,) or len(external.scores) != n or len(external.ids) != n:
            msg = f"external matches must have one entry per row ({n})"
            raise ValueError(msg)
        store_match = (matched, np.asarray(external.scores, dtype=np.float32), list(external.ids))
    settings = _Settings(
        threshold=threshold,
        keep=keep,
        num_clusters=num_clusters,
        max_cluster_size=max_cluster_size,
        neighbor_clusters=neighbor_clusters,
        reference=reference,
        normalize=normalize,
        device=device,
        precision=precision,
        nepochs=nepochs,
        init=init,
        seed=seed,
        deterministic=deterministic,
        gpu_threshold=gpu_threshold,
        block_size=block_size,
        cpu_fallback=cpu_fallback,
        unused_threshold=unused_threshold,
        backend=backend,
        gpu_memory_fraction=gpu_memory_fraction,
        gpu_memory_strict=gpu_memory_strict,
        tie_break=tie_break,
        ids=ids,
        exact=exact,
        cluster_size=cluster_size,
        blocking=given,
        grouping=grouping,
        types=types,
        unit_rows=unit_rows,
    )
    rows = [raw]  # handed over so that _analyse holds the only reference to the converted copy
    del raw
    return _analyse(settings, None if lengths is None else np.asarray(lengths), rows, store_match)


# ---------------------------------------------------------------------------- blocking


def _fit(s: _Settings, data: np.ndarray, k: int, seed: int, warned: Collection[str | None] = ()) -> _backend.FitOutput:
    return _backend.fit(
        data,
        k,
        spherical=s.normalize,
        seed=seed,
        device=s.device,
        precision=s.precision,
        nepochs=s.nepochs,
        deterministic=s.deterministic,
        gpu_threshold=s.gpu_threshold,
        init=s.init,
        cpu_fallback=s.cpu_fallback,
        unused_threshold=s.unused_threshold,
        backend=s.backend,
        gpu_memory_fraction=s.gpu_memory_fraction,
        gpu_memory_strict=s.gpu_memory_strict,
        _checked=True,  # dedup rejected NaN and infinite rows already
        _warned_fallbacks=warned,
    )


def _block(
    s: _Settings, unit: np.ndarray, raw: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, str, dict[str, Any]]:
    """Return own-cluster labels, unit centroids, clustering-space centroids, backend name and info."""
    n, _d = unit.shape
    if s.exact or (
        s.num_clusters is None and s.cluster_size is None and s.blocking is None and n <= s.max_cluster_size
    ):
        mean = unit.mean(axis=0, keepdims=True)
        info0: dict[str, Any] = {"exact": True}
        if s.exact:
            _check_device(s, float(n) * n, info0)
        else:
            _validate_gpu_device(s)
        return np.zeros(n, dtype=np.int64), mean, mean, "none", info0
    if s.blocking is not None:
        given_labels, given_space = s.blocking
        unit_c = unit_centroids(given_space)
        info0 = {"blocking": "given", "resplits": 0}
        _check_device(s, float(n) * len(given_space), info0)
        return given_labels.copy(), unit_c, given_space, "none", info0
    data = unit if s.normalize else raw
    if s.cluster_size is not None:
        k = max(1, round(n / s.cluster_size))
    else:
        k = s.num_clusters if s.num_clusters is not None else max(1, round(math.sqrt(n)))
    k = clamp_k(k, n, what="dedup")
    if k == 1:
        _validate_gpu_device(s)
        labels = np.zeros(n, dtype=np.int64)
        centroids = data.mean(axis=0, keepdims=True)
        backend = "none"
        info: dict[str, Any] = {}
    else:
        result = _fit(s, data, k, s.seed)
        labels, centroids, backend, info = result.labels.copy(), result.centroids, result.backend, dict(result.info)
    centroids_list = [centroids]
    total = len(centroids)
    frozen: set[int] = set()
    warned = {info.get("fallback_code")}  # one warning per kind of failure and call: there can be many re-splits
    splits = 0
    for round_ in range(_MAX_RESPLIT_ROUNDS):
        sizes = np.bincount(labels, minlength=total)
        big = [c for c in np.flatnonzero(sizes > s.max_cluster_size) if int(c) not in frozen]
        if not big:
            break
        for c in big:
            rows = np.flatnonzero(labels == c)
            sub_k = min(len(rows), math.ceil(2 * len(rows) / s.max_cluster_size))
            sub = _fit(s, data[rows], sub_k, s.seed + 7919 * (round_ + 1) + int(c), warned)
            warned.add(sub.info.get("fallback_code"))
            if backend == "none":  # num_clusters=1 but the batch was too large: clustering did run
                backend, info = sub.backend, {**dict(sub.info), **info}
            elif sub.info.get("fallback_code") and not info.get("fallback_code"):  # a re-split fell back
                info["fallback_code"], info["fallback_reason"] = sub.info["fallback_code"], sub.info["fallback_reason"]
            sub_sizes = np.bincount(sub.labels, minlength=sub_k)
            if int(np.max(sub_sizes)) >= len(rows):  # no progress (e.g. identical vectors): compare in tiles
                frozen.add(int(c))
                continue
            splits += 1
            # sub-cluster 0 keeps id c; the others get new ids
            new_ids = np.concatenate([[c], np.arange(total, total + sub_k - 1)])
            labels[rows] = new_ids[sub.labels]
            centroids_list.append(sub.centroids[1:])
            all_c = np.concatenate(centroids_list)
            all_c[c] = sub.centroids[0]
            centroids_list = [all_c]
            total += sub_k - 1
    info["resplits"] = splits
    space = np.ascontiguousarray(np.concatenate(centroids_list), dtype=np.float32)
    centroids = unit_centroids(space)
    return labels, centroids, space, backend, info


def type_codes(types: Sequence[Any]) -> tuple[np.ndarray, dict[str, int]]:
    """Each row's type as a number, and the number of each type, compared as strings. A dict, not a numpy
    string array, which drops trailing NULs and gives every row the width of the longest name."""
    names: dict[str, int] = {}
    return np.asarray([names.setdefault(str(t), len(names)) for t in types], dtype=np.int64), names


def _by_type(
    s: _Settings,
    unit: np.ndarray,
    probes: np.ndarray,
    order: np.ndarray,
    ref_x: np.ndarray | None,
    ref_labels: np.ndarray | None,
    run: Any,
) -> tuple[np.ndarray, np.ndarray]:
    """Run the check once per type, on the rows (and reference rows) of that type only.

    Rows are grouped once, and each type runs on a compact copy of its own rows (vectors and
    probes, in keep order) with the clusters it touches renumbered from 0, so the work per type
    follows its own rows and clusters, not the input's."""
    assert s.types is not None
    n = len(s.types)
    all_codes, names = type_codes(s.types)
    ref_types = [] if ref_x is None or s.reference is None or s.reference.types is None else s.reference.types
    ref_codes = np.asarray([names.get(str(t), -1) for t in ref_types], dtype=np.int64)
    absorber = np.full(n, KEPT, dtype=np.int64)
    score = np.zeros(n, dtype=np.float32)
    codes = all_codes[order]
    by_type = np.argsort(codes, kind="stable")  # keeps keep order within a type
    bounds = np.searchsorted(codes[by_type], np.arange(len(names) + 1))
    ref_by = np.argsort(ref_codes, kind="stable")
    ref_sorted = ref_codes[ref_by]
    for code in range(len(names)):
        rows = order[by_type[bounds[code] : bounds[code + 1]]]
        if not len(rows):  # every row of this type matched elsewhere
            continue
        rx = rl = None
        ref_idx = np.zeros(0, dtype=np.int64)
        if ref_x is not None and ref_labels is not None and len(ref_codes):
            lo, hi = np.searchsorted(ref_sorted, code, "left"), np.searchsorted(ref_sorted, code, "right")
            ref_idx = np.sort(ref_by[lo:hi])
            rx, rl = ref_x[ref_idx], ref_labels[ref_idx]
        local = np.arange(len(rows), dtype=np.int64)
        ps = probes[rows]
        # Renumber the clusters this type touches 0..c-1 (order kept), so work follows the type's
        # own clusters, not the whole clustering.
        touched = np.unique(ps if rl is None else np.concatenate([ps.ravel(), rl]))
        ps = np.searchsorted(touched, ps).astype(probes.dtype)
        if rl is not None:
            rl = np.searchsorted(touched, rl)
        sub_a, sub_s = run(unit[rows], local, ps, rx, rl)
        mapped = sub_a.copy()
        kept_rows = mapped >= 0
        mapped[kept_rows] = rows[mapped[kept_rows]]  # the type's local index -> the input's
        refs = mapped <= -2
        mapped[refs] = -(ref_idx[-mapped[refs] - 2] + 2)  # the type's reference index -> the global one
        absorber[rows], score[rows] = mapped, sub_s
    return absorber, score


def _validate_gpu_device(s: _Settings) -> None:
    """For an input checked on the CPU because it is small (or one cluster): a GPU ``device``
    without a usable GPU of that kind still raises, as everywhere else, unless ``cpu_fallback=True``
    (small inputs are compared on the CPU, faster for them than starting a GPU)."""
    if s.backend is None and s.device in _backend.GPU_DEVICES and not s.cpu_fallback:
        problem = _backend.gpu_problem(s.device)
        if problem is not None:
            raise RuntimeError(problem)


def _check_device(s: _Settings, work: float, info: dict[str, Any]) -> None:
    if s.backend is not None:
        info["check_device"] = "gpu" if s.backend.assignment_backend is not None else "cpu"
    else:
        choose_check_device(s.device, s.cpu_fallback, s.gpu_threshold, work, info)


def choose_check_device(
    device: str,
    cpu_fallback: bool | None,
    gpu_threshold: float,
    work: float,
    info: dict[str, Any],
    op: str = "dedup",
) -> None:
    """Set ``info["check_device"]``: where the duplicate check runs when no clustering chose a
    device (exact or given blocking). A GPU ``device`` without a usable GPU of that kind raises, as in ``fit``,
    unless ``cpu_fallback=True`` (then the CPU runs it and ``check_fallback_reason`` says why). With ``"auto"``,
    work at or above ``gpu_threshold`` without a usable GPU is reported the same way."""
    if device in _backend.GPU_DEVICES:
        problem = _backend.gpu_problem(device)
        if problem is None:
            info["check_device"] = "gpu"
            return
        msg = problem
        if not cpu_fallback:  # None means False with a GPU device, as in fit
            raise RuntimeError(msg)
        _backend.warn_once(f"no-gpu:{op}", "%s; %s runs on the CPU", msg, CHECK_NAMES[op])
        info["check_device"] = "cpu"
        info["check_fallback_code"] = "no_gpu"
        info["check_fallback_reason"] = _backend.fallback_detail(msg)
    elif device == "auto" and work >= gpu_threshold:
        if _backend.gpu_usable():
            info["check_device"] = "gpu"
            return
        info["check_device"] = "cpu"
        info["check_fallback_code"] = "no_gpu"
        info["check_fallback_reason"] = _backend.no_gpu_reason()
    else:
        info["check_device"] = "cpu"


def _memory_budget(s: _Settings) -> _backend.MemoryBudget:
    return check_budget(s.device, s.cpu_fallback, s.gpu_memory_fraction, s.gpu_memory_strict)


def check_budget(device: str, cpu_fallback: bool | None, fraction: float, strict: bool) -> _backend.MemoryBudget:
    """The budget of the duplicate check and its lookup: ``fit``'s rule (the CPU is allowed by
    ``cpu_fallback``, or with ``None`` by ``device="auto"``)."""
    allow_cpu = device == "auto" if cpu_fallback is None else bool(cpu_fallback)
    return _backend.MemoryBudget(float(fraction), allow_cpu, bool(strict))


def _check_blocking(blocking: tuple[Any, Any], shape: tuple[int, ...]) -> tuple[np.ndarray, np.ndarray]:
    try:
        labels_in, centroids_in = blocking
    except (TypeError, ValueError):
        msg = "blocking must be a (labels, centroids) pair"
        raise ValueError(msg) from None
    labels = np.asarray(labels_in)
    if shape[0] == 0 and labels.shape == (0,):  # an empty list is float64
        labels = labels.astype(np.int64)
    centroids = np.ascontiguousarray(centroids_in, dtype=np.float32)
    n, d = shape
    if centroids.ndim != 2 or centroids.shape[1] != d or len(centroids) == 0:
        msg = f"blocking centroids must be a (k, {d}) matrix, got shape {centroids.shape}"
        raise ValueError(msg)
    if labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer):
        msg = f"blocking labels must be {n} integer cluster ids"
        raise ValueError(msg)
    if n and (labels.min() < 0 or labels.max() >= len(centroids)):
        msg = f"blocking labels must be in [0, {len(centroids)})"
        raise ValueError(msg)
    if not np.isfinite(centroids).all():
        msg = "blocking centroids contain NaN or infinite values"
        raise ValueError(msg)
    return labels.astype(np.int64), centroids


def _probes(
    s: _Settings, unit: np.ndarray, labels: np.ndarray, centroids: np.ndarray, backend: str, info: dict[str, Any]
) -> tuple[np.ndarray, bool]:
    """The rows' probes, and whether the rows' clusters came from the GPU (the reference rows follow it)."""
    if info.get("blocking") != "given":
        lookup: dict[str, Any] = {}  # this lookup's own fallback, apart from any reported before it
        probes = _find_probes(unit, labels, centroids, s.neighbor_clusters, backend == "gpu", _memory_budget(s), lookup)
        info.update(lookup)
        return probes, backend == "gpu" and "check_fallback_code" not in lookup
    # A given blocking has no clustering backend: its lookup runs on the check's device. Unlike connected_pairs, a
    # lookup over the memory budget or failing on the GPU runs on the CPU alone (as it always did before 0.2.10):
    # the check keeps its device, its fallback rules and its own (smaller) memory bound.
    gpu = info.get("check_device") == "gpu"
    lookup: dict[str, Any] = {}
    budget = _backend.MemoryBudget(float(s.gpu_memory_fraction), True, False)
    probes = _find_probes(unit, labels, centroids, s.neighbor_clusters, gpu, budget, lookup)
    info["neighbor_device"] = "gpu" if gpu and "check_fallback_code" not in lookup else "cpu"
    if "check_fallback_reason" in lookup:
        info["neighbor_fallback_reason"] = lookup["check_fallback_reason"]
    return probes, info["neighbor_device"] == "gpu"


def _reference_labels(
    s: _Settings, ref_x: np.ndarray, centroids: np.ndarray, gpu: bool, info: dict[str, Any]
) -> np.ndarray:
    """Each reference row's nearest centroid by cosine, on the GPU when the rows' clusters came from it (``gpu``),
    else on the CPU. Not the same call as the rows' lookup (it covers other rows and can take another GPU path), but
    every FP32 path ranks near-ties alike (``_backend.rank_near_ties``), so a reference copy of a row gets its
    cluster."""
    if gpu and len(ref_x):
        n, d = ref_x.shape
        refused = _backend.check_memory_refusal(
            "the reference lookup",
            lambda torch: _backend.lookup_bytes(torch, n, d, len(centroids), 1),
            _backend.MemoryBudget(float(s.gpu_memory_fraction), True, False),
        )
        if refused is None:
            try:
                return _backend.nearest_centroids(ref_x, centroids, 1, backend="gpu")[:, 0]
            except Exception as error:  # the CPU labels them, with the same ranking
                _backend.warn_once(
                    "gpu-reference-lookup", "GPU lookup of the reference rows failed (%s); using the CPU", error
                )
            _backend.release_gpu_memory()
        info["neighbor_fallback_reason"] = refused or "the GPU lookup of the reference rows failed; used the CPU"
    return _backend.nearest_centroids(ref_x, centroids, 1)[:, 0]


def unit_centroids(space: np.ndarray) -> np.ndarray:
    """The FP32 centroids divided by their norms (all-zero ones stay zero). Those whose squares overflow or
    lose their precision in FP32 go through ``l2_normalize``; the others keep the bits of the plain division,
    which the ``nearest_centroids`` recipe of API.md reproduces."""
    with np.errstate(over="ignore"):  # an infinite norm is handled below
        norms = np.linalg.norm(space, axis=1, keepdims=True)
    unit = np.ascontiguousarray(space / np.where(norms > 0, norms, 1), dtype=np.float32)
    extreme = np.flatnonzero((norms[:, 0] <= _SMALL_NORM) | np.isinf(norms[:, 0]))
    if extreme.size:
        unit[extreme] = l2_normalize(space[extreme], zero_rows="keep")
    return unit


def _find_probes(
    unit: np.ndarray,
    labels: np.ndarray,
    centroids: np.ndarray,
    neighbor_clusters: int,
    gpu: bool,
    budget: _backend.MemoryBudget,
    info: dict[str, Any],
    precision: Literal["fp32", "fp16"] = "fp32",
    op: str = "dedup",
) -> np.ndarray:
    """The clusters each row is compared in: its own (column 0), then the nearest others. ``precision``
    is that of a GPU lookup; the CPU's is FP32."""
    k = len(centroids)
    m = min(neighbor_clusters, k - 1)
    if m <= 0:
        return labels[:, None]
    near = None
    refused = None
    if gpu:
        n, d = unit.shape
        refused = _backend.check_memory_refusal(
            "the neighbour-cluster lookup",
            lambda torch: _backend.lookup_bytes(torch, n, d, k, m + 1, precision=precision),
            budget,
            op,
        )
        if refused is not None:
            info["check_device"] = "cpu"
            info["check_fallback_code"], info["check_fallback_reason"] = "gpu_memory", refused
    if gpu and refused is None:
        try:
            near = _backend.nearest_centroids(unit, centroids, m + 1, backend="gpu", precision=precision)
        except Exception as error:  # the CPU takes over, from here on; its lookup needs less host memory too
            what = "GPU neighbour-cluster lookup failed"
            if _backend.host_memory_message(error) is not None:
                what = "the host ran out of memory during the GPU neighbour-cluster lookup"
            code = _backend.check_error_code(error)
            _backend.warn_once(f"gpu-probes:{op}:{code}", "%s (%s); using the CPU", what, error)
            info["check_device"] = "cpu"
            info["check_fallback_code"] = code
            info["check_fallback_reason"] = f"{what} ({type(error).__name__}: {error})"
        if near is None:  # outside the except block, whose traceback holds the lookup's tensors
            _backend.release_gpu_memory()
    if near is None:
        near = _backend.nearest_centroids(unit, centroids, m + 1)
    probes = np.empty((len(unit), m + 1), dtype=np.int64)
    probes[:, 0] = labels
    # The nearest clusters other than the row's own, nearest first; padded with the own cluster.
    other = near != labels[:, None]
    first = np.argsort(~other, axis=1, kind="stable")[:, :m]
    picked = np.take_along_axis(near, first, axis=1)
    probes[:, 1:] = np.where(np.arange(m)[None, :] < other.sum(axis=1)[:, None], picked, labels[:, None])
    return probes


def find_probes(
    x: Any,
    labels: Any,
    centroids: Any,
    neighbor_clusters: int = 2,
    *,
    unit_rows: bool = False,
    zero_rows: Literal["raise", "keep"] = "raise",
    device: Literal["cpu", "gpu", "cuda", "rocm"] = "cpu",
    precision: Literal["fp32", "fp16"] = "fp32",
) -> np.ndarray:
    """The clusters each row of ``x`` is compared in by ``connected_pairs(blocking=(labels, centroids))``.

    Returns an ``(n, m + 1)`` int64 array, ``m = min(neighbor_clusters, k - 1)``: column 0 is the row's own
    cluster (its label), then the nearest other clusters by cosine against the centroids divided by their
    norms (all-zero ones stay zero), nearest first, padded with the own cluster. The rows are normalised
    unless ``unit_rows=True``, in which case they are checked and used as given, as in ``connected_pairs``.
    The result equals the probes ``connected_pairs`` compares, bit for bit, on the same device
    (``connected_pairs`` defaults to ``device="auto"``: pass the same device to both). ``types`` are not
    applied: ``connected_pairs`` splits the clusters by type after this lookup. Unlike
    ``nearest_centroids``, a GPU lookup that fails runs on the CPU, as in ``connected_pairs``: with one warning
    per process for each kind of failure, and a log record at INFO level each time (with ``precision="fp16"``,
    near-tied clusters can then differ from a GPU lookup's; FP32 lookups give the same ones). One whose memory
    estimate exceeds the free GPU memory is still tried on the GPU, as ``connected_pairs`` does with a GPU
    ``device``.
    """
    gpu = device in _backend.GPU_DEVICES
    if device != "cpu" and not gpu:
        msg = f"device must be 'cpu' or one of {_backend.GPU_DEVICES}, got {device!r}"
        raise ValueError(msg)
    if precision not in ("fp32", "fp16"):
        msg = f"precision must be 'fp32' or 'fp16', got {precision!r}"
        raise ValueError(msg)
    if precision == "fp16" and not gpu:
        msg = "precision='fp16' needs a GPU device"
        raise ValueError(msg)
    if neighbor_clusters < 0:
        msg = f"neighbor_clusters must be >= 0, got {neighbor_clusters}"
        raise ValueError(msg)
    if zero_rows not in ZERO_ROWS:
        msg = f"zero_rows must be one of {ZERO_ROWS}, got {zero_rows!r}"
        raise ValueError(msg)
    with np.errstate(over="ignore"):  # float64 beyond the float32 range becomes inf, reported below
        raw = np.ascontiguousarray(x, dtype=np.float32)
    if raw.ndim != 2:
        msg = f"vectors must be a 2-D matrix, got shape {raw.shape}"
        raise ValueError(msg)
    given_labels, space = _check_blocking((labels, centroids), raw.shape)
    if len(raw) == 0:
        return np.zeros((0, max(0, min(neighbor_clusters, len(space) - 1)) + 1), dtype=np.int64)
    bad = _backend.nonfinite_rows(raw, one_thread=not gpu)
    if bad.size:
        msg = f"embeddings contain NaN or infinite values at {where(bad, None)}"
        raise ValueError(msg)
    unit = checked_unit(raw, zero_rows=zero_rows) if unit_rows else l2_normalize(raw, zero_rows=zero_rows)
    unit_c = unit_centroids(space)
    if gpu:
        problem = _backend.gpu_problem(device)
        if problem is not None:
            raise RuntimeError(problem)
    budget = check_budget(device, None, 1.0, False)  # the rule of connected_pairs(device=device)
    info: dict[str, Any] = {}
    try:
        # Fresh int64 either way: a new array, or a view of the copy of the labels made by _check_blocking.
        return _find_probes(unit, given_labels, unit_c, neighbor_clusters, gpu, budget, info, precision, "find_probes")
    finally:
        if "check_fallback_reason" in info:
            _backend.logger.info("find_probes: %s; used the CPU", info["check_fallback_reason"])
        if gpu:  # a long-lived process must not keep the lookup's memory
            _backend.release_gpu_memory()


# ---------------------------------------------------------------------------- core


def _keep_order(s: _Settings, lengths: np.ndarray | None, n: int) -> np.ndarray:
    if s.keep == "longest":
        if lengths is None:
            msg = 'keep="longest" needs the text lengths'
            raise ValueError(msg)
        key = np.asarray(lengths)
        if key.dtype.kind == "u":  # negating unsigned integers wraps: a length of 0 would sort first
            key = key.astype(np.int64)
        return np.lexsort((np.arange(n), -key))
    return np.arange(n)


def _reference_rows(
    reference: ReferenceVectors, d: int, unit_rows: bool = False
) -> tuple[np.ndarray, np.ndarray] | None:
    """The reference rows and their normalised copy (``None`` when there are none), after checking
    their count, dimension, values and norms. With ``unit_rows`` the rows are checked to be of unit
    norm and given back as the second item too (no copy unless they are read-only)."""
    ref_raw = reference._shared_matrix()
    if not len(ref_raw):
        return None
    if ref_raw.shape[1] != d:
        msg = f"ReferenceVectors: reference vectors have dimension {ref_raw.shape[1]} but documents have {d}"
        raise ValueError(msg)
    try:
        if unit_rows:
            return ref_raw, checked_unit(ref_raw, ids=list(reference.ids))
        return ref_raw, l2_normalize(ref_raw, ids=list(reference.ids))
    except ValueError as error:
        msg = f"ReferenceVectors: {error}"
        raise ValueError(msg) from error


def _reference_looks_valid(reference: ReferenceVectors, d: int, unit_rows: bool = False) -> bool:
    """Whether the reference vectors pass ``_reference_rows``' checks, read a chunk at a time without
    building its copies. ``False`` also when this cannot tell (other array types)."""
    vectors, count = reference.vectors, len(reference.ids)
    if not isinstance(vectors, np.ndarray | list | tuple) or (isinstance(vectors, np.ndarray) and vectors.ndim != 2):
        return False
    if len(vectors) != count or count == 0:
        return False
    try:
        for c0 in range(0, count, _CHUNK):
            with np.errstate(over="ignore"):  # float64 beyond the float32 range becomes inf
                part = np.ascontiguousarray(vectors[c0 : c0 + _CHUNK], dtype=np.float32)
            if part.ndim != 2 or part.shape[1] != d or _backend.nonfinite_rows(part).size:
                return False
            if not part.any(axis=1).all():  # an all-zero row
                return False
            if unit_rows and unit_problems(part)[0].size:  # a row off unit norm
                return False
    except (TypeError, ValueError):
        return False
    return True


def _analyse(
    s: _Settings,
    lengths: np.ndarray | None,
    rows: list[np.ndarray],
    store_match: tuple[np.ndarray, np.ndarray, list[str | None]] | None,
) -> DedupReport:
    raw = rows.pop()  # the only reference: rebinding it below frees the converted copy
    n = len(raw)
    # Everything that can reject the arguments runs before clustering, which may take minutes. The
    # reference vectors are converted after it, so their copies do not add to its memory. Before it,
    # they are only read; the conversion runs early just to raise its error (its copies are dropped).
    order = _keep_order(s, lengths, n)
    if isinstance(s.reference, ReferenceVectors) and not _reference_looks_valid(s.reference, raw.shape[1], s.unit_rows):
        _reference_rows(s.reference, raw.shape[1], s.unit_rows)
    unit = checked_unit(raw, ids=s.ids) if s.unit_rows else l2_normalize(raw, ids=s.ids)
    if s.normalize:
        raw = unit  # the raw copy is no longer needed: free it early on large batches
    labels, centroids, space, backend, info = _block(s, unit, raw)
    probes, rows_on_gpu = _probes(s, unit, labels, centroids, backend, info)
    ref_x = ref_labels = None
    ref_ids: Sequence[str] = []
    found = (
        _reference_rows(s.reference, unit.shape[1], s.unit_rows) if isinstance(s.reference, ReferenceVectors) else None
    )
    if found is not None and isinstance(s.reference, ReferenceVectors):
        ref_raw, ref_x = found
        if s.normalize:
            ref_labels = _reference_labels(s, ref_x, centroids, rows_on_gpu, info)
        else:  # input rows were labelled by L2 on raw vectors: file reference rows the same way
            ref_labels = _backend.nearest_centroids(ref_raw, space, 1, metric="l2")[:, 0]
        ref_ids = list(s.reference.ids)
    drops: list[DuplicateDrop] = []
    absorber = np.full(n, KEPT, dtype=np.int64)
    score = np.zeros(n, dtype=np.float32)
    if store_match is not None:
        matched, sims, ids = store_match
        for i in np.flatnonzero(matched):
            drops.append(DuplicateDrop(int(i), float(sims[i]), reference_id=ids[i]))
        order = order[~matched[order]]
        absorber[matched] = -2  # placeholder: handled through store_match
    check = info.get("check_device") or ("gpu" if backend == "gpu" else "cpu")
    info["check_device"] = check
    info["grouping"] = s.grouping
    budget = _memory_budget(s)
    threshold = _copies_threshold(s.threshold, unit)

    def run(
        xs: np.ndarray, rows: np.ndarray, ps: np.ndarray, rx: np.ndarray | None, rl: np.ndarray | None
    ) -> tuple[np.ndarray, np.ndarray]:
        if s.grouping == "components":
            return components(
                xs,
                rows,
                ps,
                threshold,
                ref_x=rx,
                ref_labels=rl,
                device=check,
                notes=info,
                budget=budget,
            )
        return leader_dedup(
            xs,
            rows,
            ps,
            threshold,
            ref_x=rx,
            ref_labels=rl,
            block=s.block_size,
            device=check,
            notes=info,
            tie_break=s.tie_break,
            budget=budget,
        )

    try:
        if s.types is None:
            sub_absorber, sub_score = run(unit, order, probes, ref_x, ref_labels)
        else:
            sub_absorber, sub_score = _by_type(s, unit, probes, order, ref_x, ref_labels, run)
            info["types"] = len(set(map(str, s.types)))
    finally:
        if check == "gpu":  # once, not per type: a long-lived process must not keep the check's memory
            _backend.release_gpu_memory()
    if check == "gpu" and info.get("check_fallback_reason"):
        info["check_device"] = "cpu"  # the GPU check failed or was over budget, and the CPU did it
    visited = np.zeros(n, dtype=bool)
    visited[order] = True
    absorber[visited] = sub_absorber[visited]
    score[visited] = sub_score[visited]
    for i in np.flatnonzero(visited & (absorber != KEPT)):
        code = int(absorber[i])
        if code >= 0:
            drops.append(DuplicateDrop(int(i), float(score[i]), kept_index=code))
        else:
            drops.append(DuplicateDrop(int(i), float(score[i]), reference_id=str(ref_ids[decode_ref(code)])))
    drops.sort(key=lambda drop: drop.index)
    dropped = {drop.index for drop in drops}
    kept = [i for i in range(n) if i not in dropped]
    info["neighbor_clusters"] = int(probes.shape[1] - 1)
    return DedupReport(kept, drops, labels.tolist(), len(centroids), backend, info)
