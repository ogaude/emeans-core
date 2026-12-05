"""Public helpers over the backend: nearest centroids with the public device names, and backend facts."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from emeans_core import _backend, _select


def nearest_centroids(
    x: np.ndarray,
    centroids: np.ndarray,
    m: int = 1,
    *,
    metric: Literal["ip", "l2"] = "ip",
    device: Literal["cpu", "cuda"] = "cpu",
) -> np.ndarray:
    """Return the ``m`` nearest centroids of every row as an int64 array, nearest first.

    The result is ``(n, m')`` with ``m'`` = ``m`` clamped to ``[1, len(centroids)]``.

    FP32 throughout. ``metric="ip"``: largest inner product (rank by cosine for unit-norm rows);
    ``metric="l2"``: smallest Euclidean distance. ``device="cuda"`` runs ``"ip"`` on the GPU
    through torch (``RuntimeError`` when torch sees no GPU); ``"l2"`` always runs on the CPU (faiss).
    """
    if device not in ("cpu", "cuda"):
        msg = f"device must be 'cpu' or 'cuda', got {device!r}"
        raise ValueError(msg)
    if metric not in ("ip", "l2"):
        msg = f"metric must be 'ip' or 'l2', got {metric!r}"
        raise ValueError(msg)
    if device == "cuda" and metric == "ip" and not _backend.gpu_available():
        msg = "device='cuda' was requested but no GPU is visible to torch (install a CUDA or ROCm build of torch)"
        raise RuntimeError(msg)
    return _backend.nearest_centroids(x, centroids, m, backend="gpu" if device == "cuda" else "cpu", metric=metric)


def backend_info(*, include_gpu: bool = True) -> dict[str, Any]:
    """Facts about the clustering backends, without running anything.

    ``include_gpu=True`` asks torch whether it sees a GPU, which imports torch when it is
    installed; with ``False``, ``gpu_available`` and ``gpu_problem`` are ``None``. ``gpu_problem``
    explains why a GPU that seems present cannot be used (wrong torch build for the card,
    ``*_VISIBLE_DEVICES`` hiding it, a broken torch install), or is ``None``.
    """
    low, high = _backend.EMEANS_ROCM_SUPPORTED
    env = _select.detect_environment() if include_gpu else None
    return {
        "cpu_engine": f"faiss-cpu {_backend._dist_version('faiss-cpu') or '?'} NumpyEmeans",
        "gpu_available": env.gpu_available if env is not None else None,
        "gpu_problem": env.mismatch_reason if env is not None else None,
        "gpu_device": env.device_name if env is not None else None,
        "gpu_engine": _backend.gpu_engine_source(),
        "emeans_rocm_usable": _backend.emeans_rocm_usable(),
        "emeans_rocm_supported": f">={'.'.join(map(str, low))},<{'.'.join(map(str, high))}",
        "gpu_threshold": _backend.DEFAULT_GPU_THRESHOLD,
    }
