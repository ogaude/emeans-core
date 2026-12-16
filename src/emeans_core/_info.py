"""Public helpers over the backend: nearest centroids with the public device names, and backend facts."""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

from emeans_core import _backend, _select


def _is_empty(x: Any) -> bool:
    """Whether ``x`` has no rows, without converting a sequence of rows to an array."""
    try:
        return len(x) == 0
    except TypeError:  # a scalar or an iterator: rejected with the rows
        return False


def nearest_centroids(
    x: np.ndarray,
    centroids: np.ndarray,
    m: int = 1,
    *,
    metric: Literal["ip", "l2"] = "ip",
    device: Literal["cpu", "gpu", "cuda", "rocm"] = "cpu",
    precision: Literal["fp32", "fp16"] = "fp32",
) -> np.ndarray:
    """Return the ``m`` nearest centroids of every row as an int64 array, nearest first.

    The result is ``(n, m')`` with ``m'`` = ``m`` clamped to ``[1, len(centroids)]``.

    FP32 by default. ``metric="ip"``: largest inner product (rank by cosine for unit-norm rows);
    ``metric="l2"``: smallest Euclidean distance. A GPU ``device`` (``"gpu"``, ``"rocm"``, or
    ``"cuda"``, deprecated on an AMD GPU) runs ``"ip"`` on the GPU through torch (``RuntimeError``
    when no GPU of that kind is usable); ``"l2"`` always runs on the CPU (faiss).
    ``precision="fp16"`` (a GPU ``device`` and ``"ip"`` only) scores in float16 where its own kernel runs (smaller
    inputs, or ``m`` above 4: large ones with ``m`` up to 4 take the exact certified path in both precisions on
    ROCm with Triton); it is faster mainly with many neighbours (see API.md), but rows whose nearest centroids are
    near-ties can get them in another order or get another one. Meant for blocking, where the pairs are checked
    again in FP32. Rows and centroids must be finite and of the same dimension (``ValueError`` otherwise). Without
    rows, the result is empty.

    From 0.2.10, FP32 ``"ip"`` ranks centroids alike on every device, path and batch (near-ties are ranked again by
    float64 products, equal ones by lowest id), and a large CPU ``"ip"`` lookup shares its rows over threads with the
    same result (see API.md).
    """
    gpu = device in _backend.GPU_DEVICES
    if device != "cpu" and not gpu:
        msg = f"device must be 'cpu' or one of {_backend.GPU_DEVICES}, got {device!r}"
        raise ValueError(msg)
    if metric not in ("ip", "l2"):
        msg = f"metric must be 'ip' or 'l2', got {metric!r}"
        raise ValueError(msg)
    if precision not in ("fp32", "fp16"):
        msg = f"precision must be 'fp32' or 'fp16', got {precision!r}"
        raise ValueError(msg)
    if precision == "fp16" and (not gpu or metric != "ip"):
        msg = "precision='fp16' needs a GPU device and metric='ip'"
        raise ValueError(msg)
    _backend.check_rows(centroids, None, what="centroids", one_thread=not (gpu and metric == "ip"))
    if len(centroids) == 0:
        msg = "centroids must not be empty"
        raise ValueError(msg)
    if gpu and metric == "ip":
        problem = _backend.gpu_problem(device)
        if problem is not None:
            raise RuntimeError(problem)
    if _is_empty(x):  # whatever its dimension: ``as_matrix([])`` has shape (0, 0)
        return np.empty((0, max(1, min(m, len(centroids)))), dtype=np.int64)
    return _backend.nearest_centroids(
        x, centroids, m, backend="gpu" if gpu else "cpu", metric=metric, precision=precision, check=True, share=True
    )


def backend_info(*, include_gpu: bool = True) -> dict[str, Any]:
    """Facts about the clustering backends, without running anything.

    ``include_gpu=True`` asks torch whether it sees a GPU, which imports torch when it is
    installed; with ``False``, ``gpu_available``, ``gpu_problem`` and ``gpu_device`` are ``None``. ``gpu_problem``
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


def fp32_matmul_reduced() -> bool:
    """Whether torch may run FP32 matrix products on the GPU in reduced precision (TF32 and the like)
    in this process, as the host's settings stand now.

    Reads ``torch.backends.fp32_precision`` and ``torch.backends.cuda.matmul.fp32_precision``
    (torch >= 2.9), ``torch.get_float32_matmul_precision()`` and ``matmul.allow_tf32``, and the
    ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`` environment variable. When torch has not been imported, its
    flags are at their defaults (full FP32), so only the environment variable counts and torch is
    not imported. emeans-core's own labels (except ``fit(labels="train")``, which returns training's)
    and duplicate decisions stay FP32 either way; this is for integrations that run GPU products of
    their own.
    """
    import sys

    torch = sys.modules.get("torch")
    if torch is None:
        return _backend.tf32_override()
    return _backend.fp32_matmul_reduced(torch)
