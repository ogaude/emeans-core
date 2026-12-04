"""Framework-free e-means clustering backend and near-duplicate removal for the emeans-* integrations.

Importing this package never imports faiss, torch or emeans-rocm: the clustering backend
loads on first use. Everything public is listed in ``__all__``; modules whose name starts with
an underscore are private and may change in any release.
"""

from emeans_core._backend import DEFAULT_GPU_THRESHOLD, FitOutput, fit, reset_backend_cache, warn_once
from emeans_core._dedup import (
    DedupReport,
    DuplicateDrop,
    ExternalMatches,
    ReferenceVectors,
    dedup,
    match_external,
)
from emeans_core._info import backend_info, nearest_centroids
from emeans_core._vectors import as_matrix, clamp_k, l2_normalize, prepare
from emeans_core.cache import EmbeddingCache
from emeans_core.env import collect_env

__version__ = "0.1.0.dev0"

__all__ = [
    "DEFAULT_GPU_THRESHOLD",
    "DedupReport",
    "DuplicateDrop",
    "EmbeddingCache",
    "ExternalMatches",
    "FitOutput",
    "ReferenceVectors",
    "__version__",
    "as_matrix",
    "backend_info",
    "clamp_k",
    "collect_env",
    "dedup",
    "fit",
    "l2_normalize",
    "match_external",
    "nearest_centroids",
    "prepare",
    "reset_backend_cache",
    "warn_once",
]
