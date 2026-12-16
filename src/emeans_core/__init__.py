"""Framework-free e-means clustering backend and near-duplicate removal for the emeans-* integrations.

Importing this package never imports faiss, torch or emeans-rocm: the clustering backend
loads on first use. Everything public is listed in ``__all__``, plus the ``emeans_core.env``
and ``emeans_core.cache`` modules; modules whose name starts with an underscore are private and
may change in any release.
"""

from typing import Any

from emeans_core._assign import Assigner, make_assigner
from emeans_core._backend import (
    DEFAULT_GPU_THRESHOLD,
    FitOutput,
    GpuMemoryError,
    fit,
    reset_backend_cache,
    warn_once,
)
from emeans_core._blocks import BlockSimilarities
from emeans_core._dedup import (
    DedupReport,
    DuplicateDrop,
    ExternalMatches,
    ReferenceVectors,
    dedup,
    find_probes,
    match_external,
)
from emeans_core._info import backend_info, fp32_matmul_reduced, nearest_centroids
from emeans_core._pairs import PairGroups, connected_pairs
from emeans_core._select import (
    Backend,
    EnvInfo,
    GpuRung,
    clear_probe_cache,
    default_rungs,
    detect_environment,
    select_backend,
)
from emeans_core._vectors import as_matrix, clamp_k, l2_normalize, prepare
from emeans_core.cache import EmbeddingCache

__version__ = "0.2.10"

__all__ = [
    "DEFAULT_GPU_THRESHOLD",
    "Assigner",
    "Backend",
    "BlockSimilarities",
    "DedupReport",
    "DuplicateDrop",
    "EmbeddingCache",
    "EnvInfo",
    "ExternalMatches",
    "FitOutput",
    "GpuMemoryError",
    "GpuRung",
    "PairGroups",
    "ReferenceVectors",
    "__version__",
    "as_matrix",
    "backend_info",
    "clamp_k",
    "clear_probe_cache",
    "collect_env",
    "connected_pairs",
    "dedup",
    "default_rungs",
    "detect_environment",
    "find_probes",
    "fit",
    "fp32_matmul_reduced",
    "l2_normalize",
    "make_assigner",
    "match_external",
    "nearest_centroids",
    "prepare",
    "reset_backend_cache",
    "select_backend",
    "warn_once",
]


def __getattr__(name: str) -> Any:
    # Imported on first use, so that ``python -m emeans_core.env`` does not find the module loaded.
    if name == "collect_env":
        from emeans_core.env import collect_env

        return collect_env
    msg = f"module 'emeans_core' has no attribute {name!r}"
    raise AttributeError(msg)


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
