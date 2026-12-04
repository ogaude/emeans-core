"""Results of a near-duplicate check, and the reference vectors it can compare against."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

import numpy as np

from emeans_core._vectors import as_matrix


@dataclass
class ReferenceVectors:
    """Vectors already indexed, to check new documents against (incremental ingestion).

    Args:
        vectors: ``(m, d)`` array-like of embeddings from the same model as the new documents.
        ids: One identifier per vector, reported as the absorber of a dropped document.
    """

    vectors: Any
    ids: Sequence[str]

    def matrix(self) -> np.ndarray:
        vectors = np.asarray(self.vectors, dtype=np.float32)
        count = 0 if vectors.size == 0 else (len(vectors) if vectors.ndim == 2 else -1)
        if count != len(self.ids):
            msg = f"ReferenceVectors: {count if count >= 0 else 'malformed'} vectors but {len(self.ids)} ids"
            raise ValueError(msg)
        x = as_matrix(list(vectors)) if count else np.zeros((0, 0), dtype=np.float32)
        if len(x) != len(self.ids):
            msg = f"ReferenceVectors: {len(x)} vectors but {len(self.ids)} ids"
            raise ValueError(msg)
        return x


@dataclass(frozen=True)
class DuplicateDrop:
    """One proposed drop: document ``index`` duplicates a kept document or a reference entry."""

    index: int
    score: float
    """FP32 cosine similarity to the absorber."""
    kept_index: int | None = None
    """Index of the kept input document that absorbs it, or ``None`` for a reference match."""
    reference_id: str | None = None
    """Id of the reference entry that absorbs it, or ``None`` for an in-batch match."""


@dataclass
class DedupReport:
    """What ``EMeansDedupTransformer`` keeps and drops, with similarity scores."""

    kept: list[int]
    drops: list[DuplicateDrop]
    cluster_ids: list[int]
    num_clusters: int
    backend: str
    info: dict[str, Any] = field(default_factory=dict)
