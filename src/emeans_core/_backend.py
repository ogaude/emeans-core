"""Clustering backends: e-means on CPU (faiss-cpu's NumpyEmeans) or on a GPU (torch).

Nothing here imports faiss, torch or emeans-rocm at module import time. Engines load on
first use, once per process, under a lock.
"""

from __future__ import annotations

import contextlib
import functools
import importlib
import importlib.metadata
import importlib.util
import logging
import math
import os
import re
import sys
import threading
import time
import types
import warnings
from collections.abc import Callable, Collection, Iterator
from dataclasses import dataclass, field
from typing import Any, Literal, NamedTuple

import numpy as np

logger = logging.getLogger("emeans_core")

Device = Literal["auto", "cpu", "gpu", "cuda", "rocm"]
Precision = Literal["fp32", "bf16", "fp16", "bf16-centered"]
DEVICES: tuple[str, ...] = ("auto", "cpu", "gpu", "cuda", "rocm")
GPU_DEVICES: tuple[str, ...] = ("gpu", "cuda", "rocm")
"""Device names that ask for a GPU: ``"gpu"`` any GPU torch sees, ``"rocm"`` an AMD GPU, ``"cuda"``
any GPU in 0.2 (an NVIDIA GPU from 0.3; on an AMD GPU it warns once, ``FutureWarning``)."""
CUDA_ON_ROCM_WARNING = (
    "device='cuda' on an AMD (ROCm) GPU is deprecated: use device='gpu' (any GPU) or device='rocm'. "
    "From emeans-core 0.3, device='cuda' means an NVIDIA GPU."
)
PRECISIONS: tuple[str, ...] = ("fp32", "bf16", "fp16", "bf16-centered")
CENTER_SAMPLE_ROWS = 100_000
"""Rows the ``"bf16-centered"`` cast is fitted on (the first ones), as emeans-dify does."""
INITS: tuple[str, ...] = ("auto", "k-means++", "sample")

# Same revival setting as emeans-haystack: mass-based revival at 0.1, none for d <= 2.
# emeans-rocm >= 0.2.6 resolves None to cost-based revival, so the value is always passed.
_UNUSED_THRESHOLD = 0.1
_NO_REVIVAL_MAX_D = 2

# emeans-rocm releases this package is tested against; others fall back to stock faiss.
EMEANS_ROCM_SUPPORTED = (0, 2, 5), (0, 3, 0)
# First emeans-rocm whose memory_estimate counts the copy of a max_points_per_centroid subset.
_SUBSET_ESTIMATE_SINCE = (0, 2, 12)
# GPU memory for fitting the bf16-centered cast, next to the uploaded rows: the engine averages the
# sample in FP64. Measured on ROCm for 1 to 100,000 rows and 1 to 4096 dimensions: the FP64 copy, and
# a reduction workspace of up to 2 bytes per value or 64 KiB per dimension. The fixed part covers the
# 32 MiB BLAS workspace torch keeps once any product ran (a backend probe, training).
_CENTER_FIT_BYTES_PER_VALUE = 10
_CENTER_FIT_BYTES_PER_DIM = 64 << 10
_CENTER_FIT_FIXED_BYTES = 64 << 20
# Rows labelled per upload after training, and what labelling needs beyond its tensors (the same BLAS
# workspace, kernel workspaces): measured up to 35 MiB with Triton and 93 MiB otherwise (ROCm).
_LABEL_CHUNK = 65536
_LABEL_FIXED_BYTES = {"triton": 64 << 20}
_LABEL_FIXED_BYTES_OTHER = 128 << 20
# Rows per upload when looking up the nearest centroids.
_LOOKUP_CHUNK = 16384
# Inner-product lookups fetch this many candidates beyond m, with their FP32 scores, to rank near-ties exactly.
_TIE_EXTRA = 2
# Float64 products computed at a time when ranking near-ties (bytes of the gathered centroids).
_TIE_BYTES = 64 << 20
_PAIR_BYTES = 3 << 19
# nonfinite_rows: one-thread row sums column by column up to this dimension; suspect rows checked
# value by value in blocks of this size.
_COLUMN_SUM_MAX_DIM = 4
_SUSPECT_BLOCK_BYTES = 16 << 20

KMEANS_PP_MAX_WORK = 1e7
"""With ``init="auto"``, k-means++ seeding is used when ``n * k`` is at most this value."""

KMEANS_PP_POOL_MIN_WORK = 5e5
"""k-means++ seeding draws its candidates by pools (``kmeans_plusplus``) when ``n * k`` is at least this value.
Below it, seeds are those of emeans-langchain 0.1.1, row for row."""
_KMEANS_PP_POOL = 64
"""Candidates drawn at once by pooled k-means++ seeding, at most."""
_KMEANS_PP_POOL_BYTES = 256 << 20
"""Distances a pool may hold at once (4 bytes per row and candidate); fewer candidates per pool beyond it."""

SINGLE_THREAD_MAX_WORK = 2e8
"""CPU fits with ``n * k * d`` up to this run faiss single-threaded: OpenMP start-up costs several
milliseconds per call, which dominates small (retrieval-sized) problems. On a 10-core CPU, in six
runs of the backend benchmark on 2026-12-15 (three CPU-only, three GPU runs; BENCHMARKS.md shows the last
of each), 50 to 200 rows took 7.0 to 10.0 ms single-threaded against 28.6 to 138.0 ms with OpenMP. Up to
this limit, the median of the single-threaded fits was the lower one at every size, in both kinds of run."""

SMALL_NEPOCHS = 20.0
"""Epochs used by ``nepochs=None`` when ``n * k <= KMEANS_PP_MAX_WORK``."""

DEFAULT_GPU_THRESHOLD = 1e6
"""With ``device="auto"``, a GPU is used only when the work (``n * k``, or ``n * n`` when every pair is
compared) reaches this value. Measured on an RX 9060 XT against a 10-core CPU (BENCHMARKS.md, backend
section), warm process, CPU and GPU fits of the GPU run: the GPU's speed-up over the CPU was 0.21 to
0.31x at ``n * k = 1e3`` and 0.39 to 0.85x at 1.1e4 (the GPU slower), 0.70 to 1.74x at 3.2e4 (the GPU slower
at d=384), 3.80 to 5.60x at 1e6 and 8.59 to 15.2x at 1.1e7 to 3.2e7 (the largest measured), over three runs
on 2026-12-15 with faiss-cpu 1.16.1 and k-means++ by pools, of which the table shows the last. The first
GPU fit in a process takes 1.9 s (torch import, HIP start-up, GPU selection);
retrieval-sized inputs stay on the CPU."""

_lock = threading.RLock()
_deterministic_lock = threading.Lock()
_cache: dict[str, Any] = {}
_logged: set[str] = set()


def unused_threshold(d: int) -> float:
    """Revival threshold passed to every e-means constructor (0 disables revival)."""
    return 0.0 if d <= _NO_REVIVAL_MAX_D else _UNUSED_THRESHOLD


def resolve_unused_threshold(value: float | None, d: int) -> float:
    """``None``: the dimension rule of ``unused_threshold``; otherwise a value in ``[0, 1)``."""
    if value is None:
        return unused_threshold(d)
    value = float(value)
    if not 0.0 <= value < 1.0:
        msg = f"unused_threshold must be in [0, 1) or None, got {value}"
        raise ValueError(msg)
    return value


def n_train(n: int, k: int, max_points_per_centroid: int | None) -> int:
    """Rows e-means trains on: a random subset of ``max_points_per_centroid * k`` when ``n`` exceeds it."""
    if max_points_per_centroid and n > max_points_per_centroid * k:
        return int(max_points_per_centroid * k)
    return int(n)


def _log_once(key: str, level: int, msg: str, *args: Any) -> None:
    with _lock:
        if key in _logged:
            return
        _logged.add(key)
    logger.log(level, msg, *args)


def warn_user_once(key: str, message: str, category: type[Warning]) -> None:
    """Issue ``message`` once per process for ``key`` (shares the one-time log keys), attributed to
    the first caller outside emeans-core so that warning filters on the user's module apply. The
    key is marked only once the warning was issued: under ``-W error`` every call raises."""
    with _lock:
        if key in _logged:
            return
    package = os.path.dirname(os.path.abspath(__file__))
    level = 2
    frame: types.FrameType | None = sys._getframe(1)
    while frame is not None and os.path.abspath(frame.f_code.co_filename).startswith(package + os.sep):
        frame = frame.f_back
        level += 1
    warnings.warn(message, category, stacklevel=level)
    with _lock:
        _logged.add(key)


def warn_once(key: str, msg: str, *args: Any) -> None:
    """Log a warning once per process for ``key``."""
    _log_once("warn:" + key, logging.WARNING, msg, *args)


def _dist_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _version_tuple(version: str) -> tuple[int, ...]:
    """The release numbers, at least three: ``"0.2.11rc1"`` is ``(0, 2, 11)``, ``"0.3"`` is ``(0, 3, 0)``."""
    parts: list[int] = []
    for piece in version.split("+")[0].split("."):
        digits = re.match("[0-9]*", piece)[0]  # type: ignore[index]  # always matches
        if digits:
            parts.append(int(digits))
        if digits != piece:  # a pre-release or development suffix ends the release numbers
            break
    return tuple(parts + [0] * (3 - len(parts)))


def _is_prerelease(version: str) -> bool:
    """Whether ``version`` is a development, alpha, beta or candidate build (``"0.2.12.dev0"``)."""
    return re.search("a|b|c|dev", version.split("+")[0]) is not None


def _find_spec(name: str) -> bool:
    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


def faiss_module() -> Any:
    """Import faiss once (thread-safe)."""
    with _lock:
        if "faiss" not in _cache:
            try:
                _cache["faiss"] = importlib.import_module("faiss")
            except ImportError as error:  # pragma: no cover - faiss-cpu is a dependency
                msg = "faiss is required for the CPU e-means backend: pip install faiss-cpu"
                raise ImportError(msg) from error
        return _cache["faiss"]


def cpu_engine() -> Any:
    """Return ``NumpyEmeans`` from faiss-cpu's ``faiss.contrib.e_means`` (no torch import)."""
    with _lock:
        if "cpu_engine" not in _cache:
            faiss_module()
            module = importlib.import_module("faiss.contrib.e_means.e_means")
            _cache["cpu_engine"] = module.NumpyEmeans
        return _cache["cpu_engine"]


def emeans_rocm_usable() -> bool:
    """Whether ``emeans_rocm`` is installed in the supported version range (checked without importing it)."""
    if not _find_spec("emeans_rocm"):
        return False
    version = _dist_version("emeans-rocm")
    if version is None:  # a source checkout on the path: used as is
        return True
    low, high = EMEANS_ROCM_SUPPORTED
    ok = low <= _version_tuple(version) < high
    if not ok:
        warn_once(
            "rocm-range",
            "emeans-rocm %s is outside the supported range [%s, %s); using stock faiss e-means",
            version,
            ".".join(map(str, low)),
            ".".join(map(str, high)),
        )
    return ok


def _default_engine() -> tuple[bool, str | None]:
    """Whether the default GPU engine is emeans-rocm, and its version. Once ``gpu_engine`` has loaded the
    engine, this describes that one, whatever is installed since; before, the one it would load."""
    with _lock:
        if "default_engine" in _cache:
            rocm, version = _cache["default_engine"]
            return rocm, version
        rocm = emeans_rocm_usable()
        return rocm, _dist_version("emeans-rocm") if rocm else None


def runs_emeans_rocm(engine: str | None = None) -> bool:
    """Whether ``gpu_engine(engine)`` is emeans-rocm (no import)."""
    return engine is None and _default_engine()[0]


def gpu_engine_source(engine: str | None = None) -> str:
    """Label of the GPU e-means engine that runs, or would run (no import); ``engine="faiss"``: the stock one."""
    if runs_emeans_rocm(engine):
        return f"emeans-rocm {_default_engine()[1] or '(source checkout)'}"
    return f"faiss.contrib.e_means (faiss {_dist_version('faiss-cpu') or _dist_version('faiss-gpu') or '?'})"


def _torch() -> Any:
    """Import torch once, faiss first: with torch imported first, most faiss CPU fits of 500 to
    5,000 rows took 1.25 to 2.58 times as long, up to 3.27 in a separate check (each loads its own OpenMP
    runtime; README.md, "Import faiss before torch"). Nothing can be done when the
    application imported torch itself before."""
    with _lock:
        if "torch" not in _cache:
            if "torch" not in sys.modules:
                with contextlib.suppress(Exception):  # a broken faiss surfaces where faiss is used
                    faiss_module()
            _cache["torch"] = importlib.import_module("torch")
        return _cache["torch"]


def tf32_override() -> bool:
    """Whether ``TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`` forces TF32 in cuBLAS whatever torch's flags say
    (torch honours the value ``"1"`` only)."""
    return os.environ.get("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "").strip() == "1"


def fp32_matmul_reduced(torch: Any) -> bool:
    """Whether torch may run FP32 CUDA matmuls in reduced precision (TF32 and the like).

    torch >= 2.9 has ``torch.backends.cuda.matmul.fp32_precision`` (``"none"`` inherits the global
    ``torch.backends.fp32_precision``); once it is set, the legacy getters
    (``get_float32_matmul_precision``, ``allow_tf32``) raise. The new flags are read first, the legacy
    ones only when readable, and a setting that cannot be read counts as reduced: the caller then
    verifies on the CPU, which is slower but exact.
    """
    if tf32_override():
        return True
    backends = getattr(torch, "backends", None)
    matmul = getattr(getattr(backends, "cuda", None), "matmul", None)
    try:
        new = getattr(matmul, "fp32_precision", None)  # None before torch 2.9
        if new == "none":
            new = getattr(backends, "fp32_precision", None)
    except Exception:
        return True
    if new not in (None, "none", "ieee"):
        return True
    full = [new == "ieee"]  # one entry per readable setting: True when it says IEEE FP32
    # The legacy getters raise once the new flags are set; those were read above.
    with contextlib.suppress(Exception):
        full.append(torch.get_float32_matmul_precision() == "highest")
    with contextlib.suppress(Exception):
        full.append(not getattr(matmul, "allow_tf32", False))
    return not all(full[1:]) or not any(full)


def gpu_available() -> bool:
    """Whether torch is installed and sees a GPU (CUDA or ROCm). Imports torch only when installed."""
    with _lock:
        if "gpu_available" in _cache:
            return bool(_cache["gpu_available"])
        available = False
        if _find_spec("torch"):
            try:
                available = bool(_torch().cuda.is_available())
            except Exception as error:  # a broken torch install must not break CPU users
                warn_once("torch-broken", "torch is installed but failed to load (%s); using the CPU backend", error)
        _cache["gpu_available"] = available
        return available


def gpu_usable() -> bool:
    """Whether a GPU can be used: torch sees one (``gpu_available``) and could start it (GPU
    selection's ``detect_environment``). Every explicit GPU path checks this, so a GPU that torch
    reports but cannot initialise gives the same clear error everywhere. Never raises."""
    try:
        if not gpu_available():
            return False
        from emeans_core._select import detect_environment  # lazy: _select imports this module

        return detect_environment().gpu_available
    except Exception as error:  # a check must not break the caller: no usable GPU
        logger.debug("GPU check failed: %s", error)
        return False


def no_gpu_message(device: str = "gpu") -> str:
    """The error for a GPU ``device`` when ``gpu_usable()`` is false, with the reason GPU selection
    found (a torch build for the other vendor, a GPU that could not start...)."""
    try:
        from emeans_core._select import detect_environment, no_gpu_detail

        detail = no_gpu_detail(detect_environment())
    except Exception:
        detail = "no GPU visible to PyTorch"
    return f"device={device!r} was requested but no usable GPU: {detail}"


def no_gpu_reason() -> str:
    """Why ``device="auto"`` found no usable GPU for a check, for its report. Logs the selection's warning too
    when it has one, so that ``fit`` and the checks of a process warn once between them."""
    from emeans_core._select import detect_environment, warn_unusable_gpu

    with contextlib.suppress(Exception):  # a check must not break the caller
        warn_unusable_gpu(detect_environment())
    return fallback_detail(no_gpu_message())


def fallback_detail(problem: str) -> str:
    """The reason in a ``gpu_problem`` sentence, without the ``device`` it names."""
    return problem.split(" was requested but ", 1)[-1]


def gpu_problem(device: str) -> str | None:
    """For a GPU ``device`` (``"gpu"``, ``"cuda"``, ``"rocm"``): ``None`` when a GPU of that kind is
    usable, otherwise the error sentence. ``"cuda"`` on an AMD GPU warns once (deprecated)."""
    if not gpu_usable():
        return no_gpu_message(device)
    from emeans_core._select import detect_environment, vendor_problem

    problem = vendor_problem(device, detect_environment())
    return None if problem is None else f"device={device!r} was requested but {problem}"


def gpu_engine(engine: str | None = None) -> Any:
    """Return the module providing GPU ``Emeans``/``QuantizedEmeans``: emeans_rocm when usable, else
    stock faiss; ``engine="faiss"`` always gives stock faiss."""
    key = f"gpu_engine:{engine}"
    with _lock:
        if key not in _cache:
            chosen = _default_engine() if engine is None else (False, None)
            name = "emeans_rocm" if chosen[0] else "faiss.contrib.e_means"
            _cache[key] = importlib.import_module(name)
            if engine is None:
                _cache["default_engine"] = chosen
        return _cache[key]


def reset_backend_cache() -> None:
    """Forget loaded engines, one-time log keys, the detected environment and GPU availability, and
    remembered GPU probe outcomes (for tests, or after a driver change)."""
    with _lock:
        _cache.clear()
        _logged.clear()
    from emeans_core._select import clear_probe_cache  # lazy: _select imports this module

    clear_probe_cache()


@dataclass(frozen=True)
class FitOutput:
    """Result of one clustering run."""

    centroids: np.ndarray
    """FP32 centroids, shape ``(k, d)``."""
    labels: np.ndarray
    """int64 cluster ids, shape ``(n,)``: the nearest centroid from an FP32 assignment, or, with
    ``fit(labels="train")``, the cluster each row had in the last training pass."""
    backend: str
    """``"cpu"`` or ``"gpu"``: the backend that ran."""
    precision: str
    """Precision clustering ran in (always ``"fp32"`` on CPU)."""
    info: dict[str, Any] = field(default_factory=dict)
    """Run report: every key of ``INFO_KEYS`` (documented in API.md, "Run report")."""
    scores: np.ndarray | None = None
    """float32 score of each row against its centroid, from the same FP32 assignment as ``labels``:
    the inner product with ``spherical=True`` (the cosine similarity for unit rows), otherwise the
    squared Euclidean distance. Shape ``(n,)``. ``None`` with ``fit(labels="train")``."""


INFO_KEYS: tuple[str, ...] = (
    "train_ns",
    "transfer_ns",
    "assign_ns",
    "labels",
    "backend_detail",
    "device_name",
    "engine",
    "assignment_backend",
    "init",
    "nepochs",
    "batch_size",
    "alpha0",
    "n_splits",
    "imbalance",
    "unused_threshold",
    "n_train",
    "recipe",
    "faiss_version",
    "torch_version",
    "emeans_rocm_version",
    "rung",
    "selection_note",
    "hint",
    "memory_estimate_bytes",
    "fallback_code",
    "fallback_reason",
)
"""Keys of ``FitOutput.info``, present on every run (``None`` when a value does not apply)."""

LABELS: tuple[str, ...] = ("fp32", "train")
"""Values of ``fit``'s ``labels``."""

FALLBACK_CODES: tuple[str, ...] = ("no_gpu", "no_gpu_backend", "gpu_memory", "gpu_error")
"""Values of ``info["fallback_code"]`` when a run that could use a GPU ran on the CPU."""


class GpuMemoryError(RuntimeError):
    """Raised by ``fit``, ``dedup`` and ``connected_pairs`` with ``gpu_memory_strict=True``, before the data
    is uploaded, when the memory estimate of a GPU run (or of ``dedup``'s duplicate check, or the pair
    comparison of ``connected_pairs``) exceeds its budget and the CPU is not allowed."""

    estimate_bytes: int
    """The GPU memory the run needs: the largest of training (the engine's estimate), fitting the
    ``"bf16-centered"`` centre and labelling the rows (not with ``labels="train"``); in ``dedup``, also
    the neighbour-cluster lookup or the duplicate check, and in ``connected_pairs`` that lookup or the
    pair comparison. The message names the step."""
    limit_bytes: int
    """The budget: ``gpu_memory_fraction`` of the free GPU memory."""

    def __init__(self, message: str, estimate_bytes: int = 0, limit_bytes: int = 0) -> None:
        super().__init__(message)  # the defaults keep the error picklable (process pools)
        self.estimate_bytes = estimate_bytes
        self.limit_bytes = limit_bytes


class _GpuMemoryRefused(Exception):  # noqa: N818 - a signal, not an error the user sees
    """Raised inside ``_fit_gpu`` before the upload when the memory estimate exceeds the budget."""

    def __init__(self, reason: str, estimate: int) -> None:
        super().__init__(reason)
        self.reason = reason
        self.estimate = estimate


class _SeedingFailed(Exception):  # noqa: N818 - a signal, not an error the user sees
    """Raised inside ``_fit_gpu`` when k-means++ seeding failed: not a GPU problem, so no CPU fallback."""

    def __init__(self, error: Exception) -> None:
        super().__init__(str(error))
        self.error = error


def _gib(size: float) -> str:
    return f"{size / 2**30:.2f} GiB"


_BACKEND_DETAIL = {"native": "gpu-pytorch", "triton": "gpu-triton", "cute": "gpu-cute"}


def _note_estimate(error: BaseException, estimate: int | None) -> None:
    """Add the memory estimate of a GPU run to the error it raised, as a note: the traceback shows it, and the
    error's type and message stay as they were. ``GpuMemoryError`` already has it."""
    if estimate is not None and not isinstance(error, GpuMemoryError):
        with contextlib.suppress(Exception):  # an error that takes no note is raised without one
            error.add_note(f"emeans-core estimated that this GPU run needs {_gib(estimate)} ({estimate} bytes)")


def _number(value: Any, cast: Callable[[Any], Any]) -> Any:
    """``cast(value)``, or ``None`` when missing or not convertible: a renamed engine field must never
    discard a finished run."""
    if value is None:
        return None
    try:
        return cast(value)
    except (TypeError, ValueError):
        return None


def _engine_report(em: Any, nepochs: float) -> dict[str, Any]:
    """Report fields read from a trained e-means model."""
    raw = getattr(em, "recipe", None)
    recipe = dict(raw) if isinstance(raw, dict) else {}
    stats = getattr(em, "iteration_stats", None) or []
    last = stats[-1] if stats and isinstance(stats[-1], dict) else {}
    return {
        "recipe": recipe,
        "nepochs": recipe.get("nepochs", nepochs),  # as the engine reports it (types unchanged since 0.1)
        "batch_size": recipe.get("batch_size"),
        "alpha0": _number(recipe.get("alpha0"), float),
        "n_splits": _number(getattr(em, "n_splits", None), int),
        "imbalance": _number(last.get("imbalance_factor"), float),
    }


def kmeans_plusplus(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """k-means++ seeding as scikit-learn's greedy variant: at each step ``2 + log(k)`` candidates drawn
    with probability proportional to their squared distance to the nearest centre, the one that lowers
    the potential most kept. FP32 rows, deterministic for a seed.

    From ``n * k = KMEANS_PP_POOL_MIN_WORK``, candidates come by pools (``_kmeans_plusplus_pools``):
    the same law and fewer passes over ``x``, but other rows for a seed. Below it, the seeds are those
    of emeans-langchain 0.1.1."""
    if float(len(x)) * float(k) >= KMEANS_PP_POOL_MIN_WORK:
        return _kmeans_plusplus_pools(x, k, seed, _pool_size(len(x), _kmeans_plusplus_trials(k)))
    return _kmeans_plusplus_greedy(x, k, seed)


def _kmeans_plusplus_trials(k: int) -> int:
    return 2 + int(np.log(k))


def _pool_size(n: int, trials: int) -> int:
    """Candidates per pool: ``_KMEANS_PP_POOL``, fewer when their distances would pass ``_KMEANS_PP_POOL_BYTES``,
    never fewer than one step's ``trials``. Depends on ``n`` only, so a seed gives the same rows everywhere."""
    return max(trials, min(_KMEANS_PP_POOL, _KMEANS_PP_POOL_BYTES // (4 * max(1, n))))


def _kmeans_plusplus_greedy(x: np.ndarray, k: int, seed: int) -> np.ndarray:
    """One product of the step's candidates with every row per step (``k - 1`` passes over ``x``)."""
    rng = np.random.default_rng(seed)
    n = len(x)
    trials = _kmeans_plusplus_trials(k)
    sq = np.einsum("ij,ij->i", x, x, dtype=np.float64)
    centers = np.empty((k, x.shape[1]), dtype=np.float32)
    first = int(rng.integers(n))
    centers[0] = x[first]
    closest = np.maximum(sq + sq[first] - 2.0 * (x @ x[first]), 0.0)
    potential = float(closest.sum())
    for c in range(1, k):
        if potential <= 0.0:  # every row coincides with a centre already: any row will do
            candidates = rng.integers(n, size=trials)
        else:
            cumulative = np.cumsum(closest)
            candidates = np.minimum(np.searchsorted(cumulative, rng.random(trials) * cumulative[-1]), n - 1)
        dist = np.maximum(sq[None, :] + sq[candidates][:, None] - 2.0 * (x[candidates] @ x.T), 0.0)
        merged = np.minimum(closest[None, :], dist)
        potentials = merged.sum(axis=1)
        best = int(np.argmin(potentials))
        centers[c] = x[candidates[best]]
        closest, potential = merged[best], float(potentials[best])
    return centers


def _kmeans_plusplus_pools(x: np.ndarray, k: int, seed: int, pool: int) -> np.ndarray:
    """k-means++ by pools: ``pool`` rows drawn at once from the squared distances of that moment, their
    distances to every row in ONE product, then as many steps as they can serve. At a later step, a pool
    row y is kept as a candidate with probability ``closest_now(y) / closest_at_draw(y)``, which is at
    most 1 as distances only go down: kept rows follow the law of that step exactly (rejection
    sampling). A step that cannot gather its ``2 + log(k)`` candidates drops them and draws a new pool;
    the first step of a pool always can. Exactly tied candidates (two rows that lower the potential by
    the same amount) can be broken otherwise than by ``_kmeans_plusplus_greedy``.

    On embeddings almost every pool row is kept, so seeding takes about ``k / pool`` products instead
    of ``k - 1``."""
    rng = np.random.default_rng(seed)
    n = len(x)
    trials = _kmeans_plusplus_trials(k)
    sq = np.einsum("ij,ij->i", x, x, dtype=np.float64).astype(np.float32)
    ids = np.empty(k, dtype=np.int64)
    ids[0] = rng.integers(n)
    closest = np.maximum(sq + sq[ids[0]] - 2 * (x @ x[ids[0]]), 0)
    c = 1
    while c < k:
        if float(closest.sum(dtype=np.float64)) <= 0.0:  # every row coincides with a centre: any row will do
            ids[c:] = rng.integers(n, size=k - c)
            break
        want = min(pool, max(trials, (k - c) * trials))
        cumulative = np.cumsum(closest, dtype=np.float64)
        drawn = np.minimum(np.searchsorted(cumulative, rng.random(want) * cumulative[-1]), n - 1)
        at_draw = closest[drawn].copy()
        u = rng.random(want)
        dist = x[drawn] @ x.T
        dist *= -2
        dist += sq
        dist += sq[drawn][:, None]
        np.maximum(dist, 0, out=dist)
        i = 0
        first = True
        while c < k:
            take: list[int] = []
            if first:  # drawn from this step's law: no rejection, so every pool gives a centre and seeding ends
                take = list(range(min(trials, want)))  # even with weights of inf or NaN, where the test never holds
                i = len(take)
            while i < want and len(take) < trials:
                if u[i] * at_draw[i] < closest[drawn[i]]:
                    take.append(i)
                i += 1
            if len(take) < trials and not first:
                break  # the pool ran out: a new one
            first = False
            merged = np.minimum(dist[take], closest)
            best = int(merged.sum(axis=1, dtype=np.float64).argmin())
            closest = merged[best]
            ids[c] = drawn[take[best]]
            c += 1
    return np.ascontiguousarray(x[ids], dtype=np.float32)


def resolve_init(init: str, n: int, k: int) -> str:
    if init not in INITS:
        msg = f"init must be one of {INITS}, got {init!r}"
        raise ValueError(msg)
    if init == "auto":
        return "k-means++" if float(n) * float(k) <= KMEANS_PP_MAX_WORK else "sample"
    return init


def checked_rows(rows: Any, d: int | None, *, what: str, offset: int = 0, one_thread: bool = False) -> np.ndarray:
    """``rows`` as a contiguous float32 matrix, or ``ValueError`` unless they are 2-D, finite and of
    dimension ``d`` (when given); errors name rows counted from ``offset``. Converting and checking
    in one step keeps a sequence of rows from being converted twice. ``one_thread``: see
    ``nonfinite_rows``."""
    with np.errstate(over="ignore"):  # float64 beyond the float32 range becomes inf, reported below
        part = np.ascontiguousarray(rows, dtype=np.float32)
    if part.ndim != 2 or (d is not None and part.shape[1] != d):
        want = f" of dimension {d}" if d is not None else ""
        got = f"rows of shape {part.shape[1:]}" if part.ndim == 2 else f"shape {part.shape}"
        msg = f"{what} must be a 2-D matrix of rows{want}, got {got}"
        raise ValueError(msg)
    rows_bad = nonfinite_rows(part, one_thread=one_thread)
    if rows_bad.size:
        bad = (offset + rows_bad[:10]).tolist()
        msg = f"{what} contains NaN or infinite values at row(s) {bad}"
        raise ValueError(msg)
    return part


def nonfinite_rows(x: np.ndarray, *, one_thread: bool = False) -> np.ndarray:
    """Indexes of the rows of a float32 matrix holding NaN or infinite values.

    Each row's sum, as one matrix-vector product with a vector of ones (BLAS, several threads):
    a NaN or an infinity in a row makes its sum NaN or infinite. Only rows whose sum is not
    finite are then checked value by value, so a finite row whose sum overflows is not reported.
    About 4 to 5 times faster than ``np.isfinite`` on every value, without its full-size temporary.

    ``one_thread``: sum on the calling thread, before any CPU faiss call. The check is slower by
    itself, but numpy's BLAS threads stay busy for about 0.1 s after a product and compete with
    faiss's for the cores, in that call and the next ones: a lookup of 1,000 rows of 768 dimensions
    among 100 centroids took 35 ms after it instead of 0.7, and a CPU fit of 4,000 such rows into 100
    clusters 190 ms instead of 100. Rows of at most ``_COLUMN_SUM_MAX_DIM`` values are summed
    column by column, faster there than ``einsum``.

    Suspect rows are checked value by value in blocks of about 16 MB, so a matrix of mostly bad rows
    is not copied whole."""
    if x.size == 0:
        return np.zeros(0, dtype=np.int64)
    d = x.shape[1]
    with np.errstate(invalid="ignore", over="ignore"):
        if not one_thread:
            sums = x @ np.ones(d, dtype=x.dtype)
        elif d <= _COLUMN_SUM_MAX_DIM:
            sums = x[:, 0].copy()
            for column in range(1, d):
                sums += x[:, column]
        else:
            sums = np.einsum("ij->i", x)
    suspect = np.flatnonzero(~np.isfinite(sums))
    if suspect.size == 0:
        return suspect
    block = max(1, _SUSPECT_BLOCK_BYTES // (x.itemsize * d))
    parts = [
        rows[~np.isfinite(x[rows]).all(axis=1)]
        for rows in (suspect[begin : begin + block] for begin in range(0, suspect.size, block))
    ]
    return parts[0] if len(parts) == 1 else np.concatenate(parts)


def check_rows(x: Any, d: int | None, *, what: str, chunk: int = 65536, one_thread: bool = False) -> None:
    """Raise ``ValueError`` unless ``x`` is a 2-D set of finite rows (of dimension ``d`` when given).

    Streams through ``x`` in row chunks, so a matrix needs no full-size temporary. A NaN would
    otherwise rank first or crash the engine. ``one_thread``: see ``nonfinite_rows``."""
    for begin in range(0, len(x), chunk):
        checked_rows(x[begin : begin + chunk], d, what=what, offset=begin, one_thread=one_thread)


def check_device(device: str) -> None:
    if device not in DEVICES:
        msg = f"device must be one of {DEVICES}, got {device!r}"
        raise ValueError(msg)


def check_precision(precision: str) -> None:
    if precision not in PRECISIONS:
        msg = f"precision must be one of {PRECISIONS}, got {precision!r}"
        raise ValueError(msg)


def fit(
    x: np.ndarray,
    k: int,
    *,
    spherical: bool,
    seed: int = 1234,
    device: str = "auto",
    precision: str = "fp32",
    nepochs: float | None = None,
    deterministic: bool = False,
    gpu_threshold: float = DEFAULT_GPU_THRESHOLD,
    init: str = "auto",
    cpu_fallback: bool | None = None,
    unused_threshold: float | None = None,
    max_points_per_centroid: int | None = None,
    backend: Any = None,
    gpu_memory_fraction: float = 1.0,
    gpu_memory_strict: bool = False,
    labels: str = "fp32",
    on_cpu_fallback: Callable[[str, str], object] | None = None,
    _init_centroids: np.ndarray | None = None,
    _checked: bool = False,
    _warned_fallbacks: Collection[str | None] = (),
) -> FitOutput:
    """Train e-means on ``x`` (float32, already normalised when ``spherical``) and label every row.

    ``labels="fp32"`` (default) labels every row with an FP32 assignment to the final centroids,
    whatever ``precision`` training used. ``labels="train"`` skips that pass and returns the labels of
    the last training pass, with ``scores`` ``None``: faster, but taken while the centroids still moved
    and in the training precision, so some rows are not with their nearest final centroid. It needs a
    last pass over every row: ``nepochs`` below 1, or a ``max_points_per_centroid`` subset smaller than
    ``n``, raises ``ValueError``.
    ``init="auto"`` seeds with k-means++ for small problems (``n * k <= KMEANS_PP_MAX_WORK``) and
    otherwise with e-means' own seeded sample of ``k`` rows; see ``kmeans_plusplus`` for its pools from
    ``n * k = KMEANS_PP_POOL_MIN_WORK``. ``nepochs=None`` means 20 epochs for
    those small problems (e-means' batch laws pick very small batches there) and e-means' 5 otherwise.
    It can be fractional: the partial pass comes before the last one, which covers every training row
    (2.5: full, half, full); below 1, the only pass is partial.

    ``backend``: a ``Backend`` from ``select_backend``; ``None`` selects one here from ``device``,
    ``n``, ``k`` and ``gpu_threshold``. When it is given, ``gpu_threshold`` is ignored and ``device``
    only sets the default of ``cpu_fallback`` (``device="gpu"`` to make GPU errors raise).
    ``device``: ``"cpu"``, ``"auto"``, or a GPU: ``"gpu"`` (any GPU torch sees), ``"rocm"`` (an AMD
    GPU) or ``"cuda"`` (any GPU in 0.2; deprecated on an AMD GPU, NVIDIA only from 0.3).
    ``cpu_fallback``: whether a GPU problem may send the run to the CPU instead of raising: the GPU
    run raising, or (a GPU ``device``) no usable GPU of that kind. ``None`` means ``True`` only for
    ``device="auto"``. Under ``"auto"`` a run without a usable GPU runs on the CPU
    whatever ``cpu_fallback`` is. Every fallback is reported in ``info["fallback_code"]`` and
    ``info["fallback_reason"]``; one from a GPU run that failed or was over the memory budget is also logged
    as a warning before each CPU run, which can take much longer. ``on_cpu_fallback``: called with
    ``(code, reason)``, the values of those two keys, before every CPU run whose report has a
    ``fallback_code``, whatever the code (``"no_gpu"`` on a machine without a GPU, or the code of a given
    ``backend``, included), instead of those warnings. If it raises, ``fit`` raises that error and the CPU run
    does not start. ``unused_threshold``: e-means' revival
    threshold, ``None`` for the default (0.1, or 0 when ``d <= 2``), 0 turns revival off.
    ``max_points_per_centroid``: train on a random subset of ``max_points_per_centroid * k`` rows when ``n`` is
    larger (labels still cover every row; ``info["n_train"]`` says how many rows trained).
    ``gpu_memory_fraction``: when the GPU engine can estimate the memory training needs (emeans-rocm's
    ``memory_estimate``), a run whose estimate exceeds this fraction of the free GPU memory goes to the CPU
    if ``cpu_fallback`` allows it (``fallback_code="gpu_memory"``), and otherwise trains on the GPU anyway, or raises
    ``GpuMemoryError`` before the upload with ``gpu_memory_strict=True``; the estimate, which also
    covers fitting the ``"bf16-centered"`` centre and (not with ``labels="train"``) labelling, is in
    ``info["memory_estimate_bytes"]``. Without an estimate (``None`` there) nothing is checked,
    strict or not: stock faiss, and, before emeans-rocm 0.2.12, ``precision="bf16-centered"`` and
    ``max_points_per_centroid`` subsets. ``_init_centroids`` (private, for
    benchmarks): fixed ``(k, d)`` starting centroids, overriding ``init``. ``_checked`` (private):
    the caller (``dedup``) already rejected NaN and infinite values. ``_warned_fallbacks`` (private):
    the ``fallback_code`` values the caller has had a warning of; a GPU run redone on the CPU for one of them
    is logged at INFO level. ``x`` with NaN or infinite values raises ``ValueError``.
    """
    check_precision(precision)
    check_device(device)
    n, d = x.shape
    if not 1 <= k <= n:
        msg = f"k must be in [1, n]: got k={k} for n={n}"
        raise ValueError(msg)
    if not _checked:  # before any GPU probe, so bad rows always raise this ValueError first
        # On one thread before a CPU fit, as far as is known without probing the GPU.
        if backend is not None:
            cpu = backend.assignment_backend is None
        else:
            cpu = device == "cpu" or (device == "auto" and float(n) * float(k) < gpu_threshold)
        check_rows(x, d, what="x", one_thread=cpu)
    threshold = resolve_unused_threshold(unused_threshold, d)
    if not 0.0 < float(gpu_memory_fraction) <= 1.0:
        msg = f"gpu_memory_fraction must be in (0, 1], got {gpu_memory_fraction}"
        raise ValueError(msg)
    if max_points_per_centroid is not None and (
        isinstance(max_points_per_centroid, bool)
        or int(max_points_per_centroid) != max_points_per_centroid
        or max_points_per_centroid < 1
    ):
        msg = f"max_points_per_centroid must be a positive integer or None, got {max_points_per_centroid!r}"
        raise ValueError(msg)
    if nepochs is not None and not (math.isfinite(nepochs) and nepochs > 0):
        msg = f"nepochs must be a positive finite number or None, got {nepochs}"
        raise ValueError(msg)
    if labels not in LABELS:
        msg = f"labels must be one of {LABELS}, got {labels!r}"
        raise ValueError(msg)
    if labels == "train":
        # The engines leave label -1 on rows the last pass did not visit. They run the partial pass of a
        # fractional nepochs before the last one (2.5: full, half, full), so only nepochs < 1 has one.
        if nepochs is not None and nepochs < 1:
            msg = f"labels='train' needs nepochs >= 1 (a last pass over every row), got {nepochs}"
            raise ValueError(msg)
        if n_train(n, k, max_points_per_centroid) < n:
            msg = (
                f"labels='train' needs training on every row: max_points_per_centroid={max_points_per_centroid} "
                f"trains on {n_train(n, k, max_points_per_centroid)} of {n}"
            )
            raise ValueError(msg)
    if on_cpu_fallback is not None and not callable(on_cpu_fallback):  # now, not once a GPU run has failed
        msg = f"on_cpu_fallback must be callable or None, got {on_cpu_fallback!r}"
        raise TypeError(msg)
    allow_cpu = device == "auto" if cpu_fallback is None else bool(cpu_fallback)
    memory_estimate: int | None = None
    attempt: dict[str, Any] = {}  # filled by _fit_gpu once it has an estimate
    warn_cpu = on_cpu_fallback is None  # otherwise the function is told instead, before the CPU run
    if backend is None:
        from emeans_core._select import select_backend

        if device in GPU_DEVICES and allow_cpu:  # a usable GPU is wanted, the CPU accepted otherwise
            from emeans_core._select import cpu_for_vendor

            backend = cpu_for_vendor(device) or select_backend(
                device="auto", n=n, k=k, gpu_threshold=0.0, _warn_cpu=warn_cpu, _spherical=spherical
            )
        else:
            backend = select_backend(
                device=device, n=n, k=k, gpu_threshold=gpu_threshold, _warn_cpu=warn_cpu, _spherical=spherical
            )
    fallback: tuple[str, str] | None = None
    if backend.fallback_code is not None:
        fallback = (backend.fallback_code, backend.fallback_reason or "")
    chosen = "gpu" if backend.assignment_backend is not None else "cpu"
    if chosen == "cpu":
        _log_once("active:cpu", logging.INFO, "emeans-core backend: CPU e-means (faiss-cpu NumpyEmeans)")
    else:
        _log_once(
            f"active:gpu:{backend.name}",
            logging.INFO,
            "emeans-core backend: GPU e-means (%s, rung %s)",
            gpu_engine_source(backend.engine),
            backend.name,
        )
    small = float(n) * float(k) <= KMEANS_PP_MAX_WORK
    if nepochs is None:
        nepochs = SMALL_NEPOCHS if small else 5.0
    x = np.ascontiguousarray(x, dtype=np.float32)
    seeds: Callable[[], np.ndarray | None]  # called after the GPU memory check: k-means++ can be slow
    if _init_centroids is not None:
        given = np.ascontiguousarray(_init_centroids, dtype=np.float32)
        if given.shape != (k, d) or not np.isfinite(given).all():
            msg = f"_init_centroids must be a finite ({k}, {d}) array, got shape {given.shape}"
            raise ValueError(msg)
        init_label = "given"
        seeds = lambda: given  # noqa: E731
    else:
        init_label = resolve_init(init, n, k)
        # cached: a CPU fallback reuses the seeds of the GPU run that failed
        seeds = functools.cache(lambda: kmeans_plusplus(x, k, seed) if init_label == "k-means++" else None)
    options: dict[str, Any] = {
        "spherical": spherical,
        "seed": seed,
        "nepochs": nepochs,
        "unused_threshold": threshold,
        "max_points_per_centroid": max_points_per_centroid,
        "train_labels": labels == "train",
    }
    if chosen == "gpu":

        def level(code: str) -> int:
            return logging.INFO if code in _warned_fallbacks else logging.WARNING

        try:
            out = _fit_gpu(
                x,
                k,
                precision=precision,
                deterministic=deterministic,
                assignment_backend=backend.assignment_backend,
                engine=backend.engine,
                memory_budget=(float(gpu_memory_fraction), allow_cpu),
                memory_strict=bool(gpu_memory_strict),
                attempt=attempt,
                seeds=seeds,
                **options,
            )
        except _SeedingFailed as failed:
            raise failed.error from None
        except _GpuMemoryRefused as refused:
            # Logged every time, before the CPU run: it can take minutes where the GPU takes seconds.
            if warn_cpu:
                logger.log(level("gpu_memory"), "%s", refused.reason)
            fallback = ("gpu_memory", refused.reason)
            memory_estimate = refused.estimate
        except Exception as error:
            if not allow_cpu:
                _note_estimate(error, attempt.get("memory_estimate"))
                raise
            if warn_cpu:
                logger.log(level("gpu_error"), "GPU e-means failed (%s); falling back to the CPU backend", error)
            fallback = (
                "gpu_error",
                f"GPU e-means failed on rung {backend.name!r} ({type(error).__name__}: {error}); used the CPU",
            )
            memory_estimate = attempt.get("memory_estimate")
        else:
            out.info["init"] = init_label
            out.info["labels"] = labels
            out.info["rung"] = backend.name
            out.info["selection_note"] = backend.fallback_reason
            out.info["hint"] = getattr(backend, "hint", None)
            return out
    # Whenever info["fallback_code"] is set. Outside the except blocks, whose traceback can hold GPU tensors.
    if on_cpu_fallback is not None and fallback is not None:
        on_cpu_fallback(*fallback)
    if precision != "fp32":
        warn_once(
            f"cpu-precision:{precision}", "precision %r is not available on the CPU backend; using fp32", precision
        )
    out = _fit_cpu(x, k, init_centroids=seeds(), **options)
    out.info["init"] = init_label
    out.info["labels"] = labels
    out.info["memory_estimate_bytes"] = memory_estimate
    if fallback is not None:
        out.info["fallback_code"], out.info["fallback_reason"] = fallback
    return out


@contextlib.contextmanager
def cpu_threads_for(work: float) -> Iterator[None]:
    """Run faiss single-threaded for small problems. OpenMP thread counts are per calling thread,
    so this does not affect fits running concurrently in other threads."""
    if work > SINGLE_THREAD_MAX_WORK:
        yield
        return
    faiss = faiss_module()
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        yield
    finally:
        faiss.omp_set_num_threads(previous)


def _base_info(n: int, k: int, threshold: float, max_points_per_centroid: int | None) -> dict[str, Any]:
    info: dict[str, Any] = dict.fromkeys(INFO_KEYS)
    info["unused_threshold"] = threshold
    info["n_train"] = n_train(n, k, max_points_per_centroid)
    info["faiss_version"] = _dist_version("faiss-cpu") or _dist_version("faiss-gpu")
    return info


def _fit_cpu(
    x: np.ndarray,
    k: int,
    *,
    spherical: bool,
    seed: int,
    nepochs: float,
    init_centroids: np.ndarray | None,
    unused_threshold: float,
    max_points_per_centroid: int | None,
    train_labels: bool = False,
) -> FitOutput:
    engine = cpu_engine()
    n, d = x.shape
    x = np.ascontiguousarray(x, dtype=np.float32)
    start = time.perf_counter_ns()
    extra = {} if max_points_per_centroid is None else {"max_points_per_centroid": int(max_points_per_centroid)}
    em = engine(
        d,
        k,
        nepochs=nepochs,
        seed=int(seed),
        spherical=spherical,
        capture_assignments=train_labels,
        unused_threshold=unused_threshold,
        **extra,
    )
    with cpu_threads_for(float(n) * k * d):
        centroids, captured = em.train(x, init_centroids=init_centroids)
        train_ns = time.perf_counter_ns() - start
        centroids = np.ascontiguousarray(centroids, dtype=np.float32)
        scores: np.ndarray | None = None
        assign_ns = 0
        if train_labels:
            labels = _captured_labels(captured, n)
        else:
            start = time.perf_counter_ns()
            scores, labels = em.assign(x)
            assign_ns = time.perf_counter_ns() - start
            scores = np.asarray(scores, dtype=np.float32)
    info = _base_info(n, k, unused_threshold, max_points_per_centroid)
    info.update(_engine_report(em, nepochs))
    recipe = info["recipe"]
    info.update(
        {
            "train_ns": train_ns,
            "assign_ns": assign_ns,
            "backend_detail": "cpu",
            "device_name": "cpu",
            "engine": f"faiss-cpu {_dist_version('faiss-cpu') or '?'} NumpyEmeans",
            "assignment_backend": recipe.get("assignment_backend", recipe.get("backend")),
        }
    )
    return FitOutput(centroids, np.asarray(labels, dtype=np.int64), "cpu", "fp32", info, scores)


def _captured_labels(captured: Any, n: int) -> np.ndarray:
    """The engine's last-pass labels as int64. A row without one is an engine problem, never returned
    as -1 (as an index, that picks the last centroid)."""
    labels = None if captured is None else np.asarray(captured, dtype=np.int64)
    if labels is None or labels.shape != (n,) or (labels < 0).any():
        msg = "the e-means engine did not return a training label for every row"
        raise RuntimeError(msg)
    return labels


@contextlib.contextmanager
def _deterministic(torch: Any, enabled: bool) -> Iterator[None]:
    """Request PyTorch deterministic algorithms while training (process-wide setting).

    On CUDA builds cuBLAS also needs ``CUBLAS_WORKSPACE_CONFIG``; it is set for the duration when
    unset (as emeans-haystack does), and not on ROCm builds. A dedicated lock serialises
    deterministic fits without blocking the engine-loading lock that other fits use.
    """
    if not enabled:
        yield
        return
    with _deterministic_lock:
        previous = torch.are_deterministic_algorithms_enabled()
        previous_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
        set_cublas = getattr(torch.version, "hip", None) is None and "CUBLAS_WORKSPACE_CONFIG" not in os.environ
        if set_cublas:
            os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
        torch.use_deterministic_algorithms(True)
        try:
            yield
        finally:
            torch.use_deterministic_algorithms(previous, warn_only=previous_warn_only)
            if set_cublas:
                os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)


def _fit_gpu(
    x: np.ndarray,
    k: int,
    *,
    spherical: bool,
    seed: int,
    precision: str,
    nepochs: float,
    deterministic: bool,
    seeds: Callable[[], np.ndarray | None] | None = None,
    unused_threshold: float,
    max_points_per_centroid: int | None = None,
    assignment_backend: str | None = None,
    engine: str | None = None,
    memory_budget: tuple[float, bool] = (1.0, False),
    memory_strict: bool = False,
    attempt: dict[str, Any] | None = None,
    train_labels: bool = False,
) -> FitOutput:
    """GPU training, following emeans-haystack: FP32 through ``QuantizedEmeans(quantizer=None)``
    (a plain ``Emeans`` casts FP32 input to BF16 by default), BF16/FP16 through ``Emeans``, and
    ``"bf16-centered"`` through ``QuantizedEmeans`` with a BF16 ``CastQuantizer(center=True)`` fitted
    on the first ``CENTER_SAMPLE_ROWS`` rows (emeans-dify's recipe)."""
    torch = _torch()
    module = gpu_engine(engine)
    n, d = x.shape
    if precision == "bf16-centered" and spherical and not runs_emeans_rocm(engine):
        warn_once(
            "centered-spherical",
            "precision 'bf16-centered' with spherical=True needs emeans-rocm (stock faiss centres "
            "Euclidean data only); training in fp32",
        )
        precision = "fp32"
    centered = precision == "bf16-centered"
    # max and -min instead of abs: no temporary copy of x (4 GB at 1,000,000 x 1,024)
    if precision == "fp16" and x.size and max(float(x.max()), -float(x.min())) > float(np.finfo(np.float16).max):
        warn_once("fp16-range", "embeddings exceed the fp16 range; training in fp32")
        precision = "fp32"
    common: dict[str, Any] = {
        "nepochs": nepochs,
        "seed": int(seed),
        "spherical": spherical,
        "capture_assignments": train_labels,  # the engine's memory estimate counts them
        "unused_threshold": unused_threshold,
    }
    if max_points_per_centroid is not None:
        common["max_points_per_centroid"] = int(max_points_per_centroid)
    if assignment_backend is not None:
        common["assignment_backend"] = assignment_backend
    if precision == "fp32":
        em = module.QuantizedEmeans(d, k, quantizer=None, **common)
    elif centered:
        em = None  # built once the cast is fitted on the uploaded rows
    else:
        em = module.Emeans(d, k, **common)
    x_gpu = init_gpu = centroids = captured = None
    check = functools.partial(
        _memory_check,
        module,
        torch,
        _unfitted_centered(module, torch, d, k, common) if centered else em,
        n=n,
        k=k,
        precision=precision,
        budget=memory_budget,
        mpc=max_points_per_centroid,
        strict=memory_strict,
        steps=_steps_outside_training(
            module, torch, n, d, k, spherical, assignment_backend, centered, labelling=not train_labels
        ),
    )
    try:
        estimate = check()
        if attempt is not None:  # what the CPU fallback reports if training then fails
            attempt["memory_estimate"] = estimate
        try:
            init_centroids = None if seeds is None else seeds()
        except Exception as error:
            raise _SeedingFailed(error) from error
        if init_centroids is not None and (memory_strict or memory_budget[1]):
            check()  # seeding can take long enough for the free memory to change
        del check  # it holds the model, which must be freed before labelling
        start = time.perf_counter_ns()
        # fp16: converted on the host during the copy, so the GPU never holds a float32 copy as well
        x_gpu = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(
            "cuda", torch.float16 if precision == "fp16" else torch.float32
        )
        if init_centroids is not None:  # starting centroids stay FP32 whatever the data precision
            init_gpu = torch.from_numpy(np.ascontiguousarray(init_centroids, dtype=np.float32)).to("cuda")
        torch.cuda.synchronize()
        transfer_ns = time.perf_counter_ns() - start
        if centered:
            cast = _centered_cast(module, torch, d)
            cast.train(x_gpu[:CENTER_SAMPLE_ROWS])
            cast.to(x_gpu.device)
            em = module.QuantizedEmeans(d, k, quantizer=cast, **common)
        with _deterministic(torch, deterministic):
            start = time.perf_counter_ns()
            centroids, captured = em.train(x_gpu, init_centroids=init_gpu)
            torch.cuda.synchronize()
            train_ns = time.perf_counter_ns() - start
        centroids_np = np.ascontiguousarray(centroids.detach().float().cpu().numpy(), dtype=np.float32)
        report = _engine_report(em, nepochs)
        recipe = report["recipe"]
        scores: np.ndarray | None = None
        assign_ns = 0
        if train_labels:
            labels = _captured_labels(None if captured is None else captured.cpu().numpy(), n)
        x_gpu = init_gpu = em = centroids = captured = None  # labelling uploads rows again: free training's memory
        if not train_labels:
            start = time.perf_counter_ns()
            scores, labels = gpu_assign_scored(
                centroids_np,
                x,
                spherical=spherical,
                unused=unused_threshold,
                assignment_backend=assignment_backend,
                engine=engine,
            )
            assign_ns = time.perf_counter_ns() - start
        used = str(recipe.get("representation", precision)).removeprefix("torch.")
        used = {"float32": "fp32", "bfloat16": "bf16", "float16": "fp16"}.get(used, used)
        if centered:
            used = "bf16-centered"
        label = recipe.get("assignment_backend")
        info = _base_info(n, k, unused_threshold, max_points_per_centroid)
        info.update(report)
        info.update(
            {
                "train_ns": train_ns,
                "transfer_ns": transfer_ns,
                "assign_ns": assign_ns,
                "backend_detail": _BACKEND_DETAIL.get(str(label), f"gpu-{label}") if label else "gpu",
                "device_name": _device_name(torch),
                "engine": gpu_engine_source(engine),
                "assignment_backend": label,
                "torch_version": str(getattr(torch, "__version__", "")) or None,
                "emeans_rocm_version": _default_engine()[1] if runs_emeans_rocm(engine) else None,
                "memory_estimate_bytes": estimate,
            }
        )
        return FitOutput(centroids_np, labels, "gpu", used, info, scores)
    finally:
        del x_gpu, init_gpu, em, centroids, captured  # an error's traceback would keep them on the GPU
        with contextlib.suppress(Exception):
            torch.cuda.empty_cache()


def _centered_cast(module: Any, torch: Any, d: int) -> Any:
    """The engine's ``"bf16-centered"`` quantizer, not fitted yet."""
    return importlib.import_module(module.__name__ + ".quantizer").CastQuantizer(d, torch.bfloat16, center=True)


def _center_fit_bytes(n: int, d: int) -> int:
    """GPU memory needed while the ``"bf16-centered"`` cast is fitted: the FP32 rows and the fit's
    temporaries. They are freed before training, whose estimate does not count them."""
    per_dim = _CENTER_FIT_BYTES_PER_VALUE * min(n, CENTER_SAMPLE_ROWS) + _CENTER_FIT_BYTES_PER_DIM
    return 4 * n * d + per_dim * d + _CENTER_FIT_FIXED_BYTES


def _label_bytes(
    module: Any, torch: Any, n: int, d: int, k: int, spherical: bool, assignment_backend: str | None
) -> int:
    """GPU memory ``gpu_assign_scored`` needs for one chunk of rows, once training's is freed."""
    from emeans_core import _assign

    rows = min(n, _LABEL_CHUNK)
    total = 4 * rows * d + 2 * 4 * k * d  # FP32 rows; centroids and a working copy
    if fp32_matmul_reduced(torch):  # the temporaries of _assign.exact_top, one slice at a time
        candidates = min(k, 1 + _assign.EXTRA_CANDIDATES)
        gathered = candidates * d
        part = min(rows, max(1, _assign.EXACT_BYTES // (4 * max(gathered, k))))
        # Per row: the products (three copies for Euclidean keys), then, once they are freed, two
        # tensors of gathered centroids. Plus ids, keys and sorts per candidate.
        values = max(k if spherical else 3 * k, 2 * gathered)
        return total + part * (4 * values + 72 * candidates) + _LABEL_FIXED_BYTES_OTHER
    used = None
    with contextlib.suppress(Exception):  # unknown: counted like the native path, which needs the most
        used = module.supported(
            "cuda", torch.float32, spherical=spherical, backend=assignment_backend or "auto", d=d, k=k
        )
    if used not in _LABEL_FIXED_BYTES:
        # The native path's row norms or distance tiles (two blocks of 4096 centroids), per engine chunk.
        part = min(rows, max(8192, 2**26 // max(d, min(k, 4096))))
        return total + 4 * part * max(d, min(k, 8192)) + _LABEL_FIXED_BYTES_OTHER
    return total + _LABEL_FIXED_BYTES[used]


def _steps_outside_training(
    module: Any,
    torch: Any,
    n: int,
    d: int,
    k: int,
    spherical: bool,
    assignment_backend: str | None,
    centered: bool,
    labelling: bool = True,
) -> dict[str, int]:
    """GPU memory needed by the steps of a fit that the engine's training estimate does not count.
    ``labelling=False``: the labels captured in training are returned, and no labelling pass runs."""
    return {
        "fitting the centre": _center_fit_bytes(n, d) if centered else 0,
        "labelling": _label_bytes(module, torch, n, d, k, spherical, assignment_backend) if labelling else 0,
    }


def _unfitted_centered(module: Any, torch: Any, d: int, k: int, common: dict[str, Any]) -> Any:
    """A ``"bf16-centered"`` model for the memory estimate only: the check runs before the upload,
    the cast is fitted after it, and the estimate needs only the cast's type. ``None`` when the engine
    has no estimate or cannot build the model."""
    if getattr(module, "memory_estimate", None) is None:
        return None
    try:
        return module.QuantizedEmeans(d, k, quantizer=_centered_cast(module, torch, d), **common)
    except Exception as error:  # the check must not break a fit that would have run
        logger.debug("no model for the GPU memory estimate: %s", error)
        return None


def _estimate_covers_subsets() -> bool:
    """Whether the installed emeans-rocm's ``memory_estimate`` counts a ``max_points_per_centroid``
    subset (a source checkout without version metadata is taken as current; a pre-release of the first
    version that does may have been built before it did)."""
    version = _dist_version("emeans-rocm")
    if version is None:
        return True
    release = _version_tuple(version)
    return release > _SUBSET_ESTIMATE_SINCE or (release == _SUBSET_ESTIMATE_SINCE and not _is_prerelease(version))


def _free_gpu_bytes(torch: Any) -> int:
    """GPU memory this process can still allocate. Raises when the driver does not say."""
    free, total = (int(size) for size in torch.cuda.mem_get_info())
    # Memory torch's caching allocator holds for this process but does not use (left by an embedding
    # model, say) is not free for the driver, but a run can reuse it.
    with contextlib.suppress(Exception):
        free += max(0, int(torch.cuda.memory_reserved()) - int(torch.cuda.memory_allocated()))
    # A cap set by the host application (set_per_process_memory_fraction) is not in the driver's figure.
    try:
        cap = float(torch.cuda.get_per_process_memory_fraction()) * total
        free = min(free, max(0, int(cap) - int(torch.cuda.memory_allocated())))
    except Exception as error:  # before torch 2.6 there is only the setter
        logger.debug("a per-process GPU memory cap, if any, is not counted: %s", error)
    return free


class MemoryBudget(NamedTuple):
    """The GPU memory ``dedup`` allows its duplicate check, as ``fit`` allows a clustering run."""

    fraction: float
    allow_cpu: bool
    strict: bool


def check_memory_refusal(
    step: str, need: Callable[[Any], int], budget: MemoryBudget | None, op: str = "dedup"
) -> str | None:
    """Why a step of the duplicate check must run on the CPU: its memory bound (``need(torch)``, in
    bytes) exceeds the budget and the CPU is allowed. ``None``: run it on the GPU. Raises
    ``GpuMemoryError`` over budget when the CPU is not allowed and the budget is strict. A bound that
    cannot be computed never stops a check. ``op``: the public function, which warns once for itself."""
    if budget is None:
        return None
    try:
        torch = _torch()
        estimate, free = int(need(torch)), _free_gpu_bytes(torch)
    except Exception as error:
        logger.debug("GPU memory bound for %s unavailable: %s", step, error)
        return None
    limit = budget.fraction * free
    if estimate <= limit:
        return None
    detail = (
        f"GPU memory estimate for {step} ({_gib(estimate)}) exceeds {budget.fraction:g} of free GPU memory "
        f"({_gib(free)})"
    )
    if budget.allow_cpu:
        reason = f"{detail}; used the CPU"
        warn_once(f"gpu-check-memory:{op}", "%s", reason)  # details of later refusals: info["check_fallback_reason"]
        return reason
    if budget.strict:
        msg = f"{detail}; not run (gpu_memory_strict=True and the CPU fallback is off)"
        raise GpuMemoryError(msg, estimate, int(limit))
    logger.info("%s; running on the GPU anyway (the CPU fallback is off)", detail)
    return None


def check_error_code(error: BaseException) -> str:
    """``check_fallback_code`` of a GPU check that raised ``error``."""
    from emeans_core._select import _is_out_of_memory

    if host_memory_message(error) is not None:
        return "host_memory"
    return "gpu_memory" if _is_out_of_memory(error) or "out of memory" in str(error).lower() else "gpu_error"


def host_memory_message(error: BaseException) -> str | None:
    """The message of ``error`` when it is the host running out of memory (numpy's error, or torch's
    ``RuntimeError`` for it), otherwise ``None``. Callers raise a new ``MemoryError`` with it once they have
    left their except block and released the GPU memory: the traceback of ``error`` holds the arrays of the
    step that failed."""
    if isinstance(error, MemoryError) or "DefaultCPUAllocator" in str(error):
        return str(error) or "the host ran out of memory"
    return None


def release_gpu_memory() -> None:
    """Return the memory torch's allocator holds unused to the driver. Never raises."""
    with contextlib.suppress(Exception):
        _torch().cuda.empty_cache()


def lookup_bytes(
    torch: Any, n: int, d: int, k: int, m: int, chunk: int = _LOOKUP_CHUNK, precision: str = "fp32"
) -> int:
    """Bound on the GPU memory ``nearest_centroids(backend="gpu")`` allocates, for unit rows: the largest of
    the certified lookup's (when it applies) and the plain path's, which it falls back to."""
    from emeans_core import _certified

    plain = _plain_lookup_bytes(torch, n, d, k, m, chunk, precision)
    if not _certified.usable(torch, n, k, m, d):
        return plain
    return max(plain, _certified.gpu_bytes(n, d, k) + _LABEL_FIXED_BYTES_OTHER)


def _plain_lookup_bytes(torch: Any, n: int, d: int, k: int, m: int, chunk: int, precision: str) -> int:
    from emeans_core import _assign

    if precision == "fp16":
        rows = min(n, _fp16_chunk_rows(d, k))  # float16 rows and scores, then (value, id) of the nearest
        return 2 * k * d + rows * (2 * d + 2 * k + 24 * m) + _LABEL_FIXED_BYTES_OTHER
    rows = min(n, chunk)
    total = 4 * k * d + 2 * 4 * rows * d + _LABEL_FIXED_BYTES_OTHER  # a chunk is uploaded before the last is freed
    if not fp32_matmul_reduced(torch):
        return total + 4 * rows * k + 2 * 12 * rows * m  # products, then (value, id) of the nearest
    candidates = min(k, m + _assign.EXTRA_CANDIDATES)
    part = min(rows, max(1, _assign.EXACT_BYTES // (4 * max(candidates * d, k))))
    return total + part * (4 * max(k, 2 * candidates * d) + 72 * candidates)


def _memory_check(
    module: Any,
    torch: Any,
    em: Any,
    *,
    n: int,
    k: int,
    precision: str,
    budget: tuple[float, bool],
    mpc: int | None,
    strict: bool = False,
    steps: dict[str, int] | None = None,
) -> int | None:
    """Compare the engine's training-memory estimate with the free GPU memory.

    ``steps``: bytes needed by the steps before and after training, which the engine's estimate does
    not count. No two steps overlap, so the largest need counts.

    Returns the estimate, or ``None`` when the engine has no ``memory_estimate`` (stock faiss), when
    training runs on a subset that the installed emeans-rocm does not count, or when the estimate
    fails (a centred cast before emeans-rocm 0.2.12): a missing estimate never breaks a fit. When the
    estimate exceeds the budget, raises ``_GpuMemoryRefused`` if the CPU is allowed, otherwise
    ``GpuMemoryError`` if ``strict``.
    """
    estimate_fn = getattr(module, "memory_estimate", None)
    if estimate_fn is None or em is None or (n_train(n, k, mpc) < n and not _estimate_covers_subsets()):
        return None
    fraction, allow_cpu = budget
    try:
        estimate = int(estimate_fn(em, n, torch.float16 if precision == "fp16" else torch.float32, "cuda"))
        free = _free_gpu_bytes(torch)
    except Exception as error:
        logger.debug("GPU memory estimate unavailable: %s", error)
        return None
    step = "training"
    for name, size in (steps or {}).items():
        if size > estimate:
            step, estimate = name, size
    limit = fraction * free
    if estimate <= limit:
        logger.debug("GPU memory estimate for %s %s, free %s", step, _gib(estimate), _gib(free))
        return estimate
    detail = f"GPU memory estimate for {step} ({_gib(estimate)}) exceeds {fraction:g} of free GPU memory ({_gib(free)})"
    if allow_cpu:
        raise _GpuMemoryRefused(f"{detail}; used the CPU", estimate)
    if strict:
        msg = f"{detail}; not trained (gpu_memory_strict=True and the CPU fallback is off)"
        raise GpuMemoryError(msg, estimate, int(limit))
    logger.info("%s; training on the GPU anyway (the CPU fallback is off)", detail)
    return estimate


def _device_name(torch: Any) -> str:
    try:
        return str(torch.cuda.get_device_name())
    except Exception:
        return "cuda"


def gpu_assign(
    centroids: np.ndarray,
    x: np.ndarray,
    *,
    spherical: bool,
    chunk: int = _LABEL_CHUNK,
    unused: float | None = None,
    assignment_backend: str | None = None,
    engine: str | None = None,
) -> np.ndarray:
    """FP32 nearest-centroid labels on the GPU (reduced precision is never used for labels)."""
    return gpu_assign_scored(
        centroids,
        x,
        spherical=spherical,
        chunk=chunk,
        unused=unused,
        assignment_backend=assignment_backend,
        engine=engine,
    )[1]


def gpu_assign_scored(
    centroids: np.ndarray,
    x: np.ndarray,
    *,
    spherical: bool,
    chunk: int = _LABEL_CHUNK,
    unused: float | None = None,
    assignment_backend: str | None = None,
    engine: str | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """``(scores, labels)`` of an FP32 nearest-centroid assignment on the GPU: float32 inner products
    (spherical) or squared distances, and int64 labels."""
    torch = _torch()
    module = gpu_engine(engine)
    k, d = centroids.shape
    revival = unused_threshold(d) if unused is None else unused
    extra = {} if assignment_backend is None else {"assignment_backend": assignment_backend}
    em = module.QuantizedEmeans(d, k, spherical=spherical, quantizer=None, unused_threshold=revival, **extra)
    c_np = np.ascontiguousarray(centroids, dtype=np.float32)
    em.centroids = c = torch.from_numpy(c_np).to("cuda")
    from emeans_core import _assign

    reduced = fp32_matmul_reduced(torch)
    out = np.empty(len(x), dtype=np.int64)
    scores = np.empty(len(x), dtype=np.float32)
    for begin in range(0, len(x), chunk):
        part = np.ascontiguousarray(x[begin : begin + chunk], dtype=np.float32)
        rows = torch.from_numpy(part).to("cuda")
        if reduced:  # the engine's native path would follow the host's TF32 setting: rank exactly
            top, ids = _assign.exact_top(torch, rows, c, 1, spherical=spherical, centroids_np=c_np, rows_np=part)
            out[begin : begin + len(part)] = ids[:, 0]
            scores[begin : begin + len(part)] = top[:, 0]
        else:
            score, labels = em.assign(rows)
            out[begin : begin + len(part)] = labels.cpu().numpy().astype(np.int64)
            scores[begin : begin + len(part)] = score.float().cpu().numpy()
        del rows
    return scores, out


def nearest_centroids(
    x: np.ndarray,
    centroids: np.ndarray,
    m: int,
    *,
    backend: str = "cpu",
    chunk: int = _LOOKUP_CHUNK,
    metric: Literal["ip", "l2"] = "ip",
    precision: Literal["fp32", "fp16"] = "fp32",
    check: bool = False,
    share: bool = False,
) -> np.ndarray:
    """Return the ``m`` nearest centroids of every row, FP32: largest inner product (unit-norm rows)
    or, with ``metric="l2"``, smallest Euclidean distance. ``precision="fp16"`` (GPU, ``"ip"``
    only) scores in float16, for blocking where near-ties may swap. ``check``: reject rows that are
    not finite or not of the centroids' dimension, while converting them (public calls). ``share``: a large CPU
    lookup by inner product shares its rows over threads (``knn_inner_product``); the public ``nearest_centroids``
    does, ``dedup``'s lookups do not (no gain measured on whole calls)."""
    m = max(1, min(m, len(centroids)))
    if (precision == "fp16" or backend == "gpu") and metric == "ip":
        found = _nearest_certified(x, centroids, m, chunk=chunk, check=check)
        if found is not None:
            return found
    if precision == "fp16":
        return _nearest_centroids_fp16(x, centroids, m, check=check)
    if backend == "gpu" and metric == "ip":
        torch = _torch()
        c_np = np.ascontiguousarray(centroids, dtype=np.float32)
        c = torch.from_numpy(c_np).to("cuda")
        out = np.empty((len(x), m), dtype=np.int64)
        t = min(len(c_np), m + _TIE_EXTRA)
        c_norm = _max_norm64(c_np)
        for begin in range(0, len(x), chunk):
            if check:
                part = checked_rows(x[begin : begin + chunk], c_np.shape[1], what="x", offset=begin)
            else:
                part = np.ascontiguousarray(x[begin : begin + chunk], dtype=np.float32)
            out[begin : begin + len(part)] = _nearest_gpu_ranked(torch, part, c, c_np, c_norm, m, t)
        return out
    faiss = faiss_module()
    c_np = np.ascontiguousarray(centroids, dtype=np.float32)
    with np.errstate(over="ignore"):
        x_np = np.ascontiguousarray(x, dtype=np.float32)
    if check:  # on the converted matrix: a sequence of rows is converted once
        check_rows(x_np, c_np.shape[1], what="x", one_thread=True)
    if metric != "ip":
        _, idx = faiss.knn(x_np, c_np, m, metric=faiss.METRIC_L2)
        return np.asarray(idx, dtype=np.int64)
    t = min(len(c_np), m + _TIE_EXTRA)
    if share:
        scores, idx = knn_inner_product(faiss, x_np, c_np, t)
    else:
        scores, raw = faiss.knn(x_np, c_np, t, metric=faiss.METRIC_INNER_PRODUCT)
        idx = np.asarray(raw, dtype=np.int64)
    return rank_near_ties(x_np, c_np, idx, scores, m)


def knn_inner_product(faiss: Any, x: np.ndarray, centroids: np.ndarray, t: int) -> tuple[np.ndarray, np.ndarray]:
    """``faiss.knn`` by inner product: FP32 scores and int64 ids of each row's ``t`` best centroids.

    From ``SHARE_MIN_WORK`` multiply-adds and ``SHARE_MIN_ROWS`` rows (or ``SHARE_ANY_ROWS_WORK``), the calling
    thread and threads started for this call take chunks of ``SHARE_CHUNK`` rows in turn, each running faiss on one
    thread: a core that finishes takes the next chunk, where faiss splits its work evenly and waits for the slowest
    core (on an Intel Core Ultra 5 225, 6 performance and 4 efficiency cores, 100,000 x 768 rows and 316 centroids
    took 169 ms instead of 237). As many threads as the cores this process may use, at most the calling thread's
    faiss threads and ``OMP_THREAD_LIMIT``. The scores can differ in their last bits from one call over all rows, so
    callers rank near-ties again (``rank_near_ties``); training, which does not, keeps faiss's own threads."""
    n, d = x.shape
    workers = _share_workers(faiss)
    work = n * len(centroids) * d
    n_chunks = -(-n // SHARE_CHUNK)
    # Fewer chunks than threads would leave cores to faiss's own threads unused (one chunk: a single thread).
    small = work < SHARE_MIN_WORK or (n < SHARE_MIN_ROWS and work < SHARE_ANY_ROWS_WORK)
    if small or workers < 2 or n_chunks < workers:
        scores, ids = faiss.knn(x, centroids, t, metric=faiss.METRIC_INNER_PRODUCT)
        return scores, np.asarray(ids, dtype=np.int64)
    scores = np.empty((n, t), dtype=np.float32)
    ids = np.empty((n, t), dtype=np.int64)
    starts = iter(range(0, n, SHARE_CHUNK))
    lock = threading.Lock()
    stop = threading.Event()
    errors: list[BaseException] = []

    def chunks() -> None:
        while not stop.is_set():
            with lock:
                a = next(starts, None)
            if a is None:
                return
            s, i = faiss.knn(x[a : a + SHARE_CHUNK], centroids, t, metric=faiss.METRIC_INNER_PRODUCT)
            scores[a : a + len(s)] = s
            ids[a : a + len(i)] = i

    def helper() -> None:
        # This thread's own setting, put back after: under green threads (gevent, eventlet) a helper runs on the
        # caller's system thread, whose faiss threads must not stay at one.
        before = faiss.omp_get_max_threads()
        faiss.omp_set_num_threads(1)
        try:
            chunks()
        except BaseException as exc:  # handed to the caller
            errors.append(exc)
            stop.set()
        finally:
            faiss.omp_set_num_threads(before)

    previous = faiss.omp_get_max_threads()  # before any helper runs
    threads: list[threading.Thread] = []
    try:
        for _ in range(workers - 1):
            thread = threading.Thread(target=helper, name="emeans-lookup", daemon=True)
            try:
                thread.start()
            except RuntimeError:  # no new thread (interpreter shutting down, thread limit): fewer helpers
                break
            threads.append(thread)
        faiss.omp_set_num_threads(1)
        try:
            chunks()
        finally:
            faiss.omp_set_num_threads(previous)
    except BaseException:
        stop.set()  # the helpers end after their current chunk
        raise
    finally:
        for thread in threads:
            thread.join()
    if errors:
        raise errors[0]
    return scores, ids


def _share_workers(faiss: Any) -> int:
    """Threads for a shared lookup: the cores this process may use, at most the calling thread's faiss threads and
    ``OMP_THREAD_LIMIT`` (which faiss's ``omp_get_max_threads`` does not reflect)."""
    try:
        cores = len(os.sched_getaffinity(0))
    except AttributeError:  # not on Linux
        cores = os.cpu_count() or 1
    workers = min(cores, int(faiss.omp_get_max_threads()))
    limit = os.environ.get("OMP_THREAD_LIMIT", "").strip()
    if limit.isdigit() and int(limit) > 0:
        workers = min(workers, int(limit))
    return workers


SHARE_MIN_ROWS = 12_000
"""Fewest rows a CPU lookup shares over threads (``knn_inner_product``), below ``SHARE_ANY_ROWS_WORK``: starting the
threads and handing out chunks costs about a millisecond per call. On an Intel Core Ultra 5 225 (warm calls
alternating in one process), sharing took 7 to 18% longer at 6,000 to 8,000 rows with 100 and 316 centroids of 768
dimensions, and 10 to 12% less at 12,000 (25 to 38% less at 20,000)."""
SHARE_MIN_WORK = 9e8
"""Fewest ``n * k * d`` a CPU lookup shares: with 32 centroids of 384 dimensions sharing did not gain up to 20,000 rows
(2.5e8)."""
SHARE_ANY_ROWS_WORK = 1e10
"""``n * k * d`` from which a lookup of fewer than ``SHARE_MIN_ROWS`` rows shares: 2,000 centroids of 1,024
dimensions took 10% less at 6,000 rows (1.2e10) and 16% longer at 4,000 (8.2e9)."""
SHARE_CHUNK = 512
"""Rows per shared chunk: 512 was as fast as or faster than 2,048 and 8,192 rows, and than ``n / 40``."""


def _nearest_gpu_fp32(torch: Any, part: np.ndarray, c: Any, c_np: np.ndarray, m: int) -> tuple[np.ndarray, np.ndarray]:
    """The ``m`` nearest centroids of FP32 rows by FP32 inner products on the GPU, with their FP32 scores."""
    from emeans_core import _assign

    rows = torch.from_numpy(part).to("cuda")
    if fp32_matmul_reduced(torch):  # TF32 and the like: candidates from the product, ranked again in FP32
        scores, ids = _assign.exact_top(torch, rows, c, m, spherical=True, centroids_np=c_np, rows_np=part)
        return np.asarray(ids, dtype=np.int64), np.asarray(scores, dtype=np.float32)
    top = torch.topk(rows @ c.T, m, dim=1)
    return np.asarray(top.indices.cpu().numpy(), dtype=np.int64), top.values.cpu().numpy()


def _max_norm64(a: np.ndarray) -> float:
    return float(np.sqrt(np.einsum("ij,ij->i", a, a, dtype=np.float64).max())) if len(a) else 0.0


def _nearest_gpu_ranked(
    torch: Any, part: np.ndarray, c: Any, c_np: np.ndarray, c_norm: float, m: int, t: int
) -> np.ndarray:
    """``rank_near_ties`` of a GPU lookup, with the gaps checked on the GPU: only the rows to rank again (a few
    percent) come back with their candidates."""
    if fp32_matmul_reduced(torch) or t == 1:
        ids, scores = _nearest_gpu_fp32(torch, part, c, c_np, t)
        return rank_near_ties(part, c_np, ids, scores, m, c_norm)
    k, d = c_np.shape
    rows = torch.from_numpy(part).to("cuda")
    top = torch.topk(rows @ c.T, t, dim=1)
    s = top.values.double()
    norms = torch.linalg.vector_norm(rows, dim=1).double() * 1.01  # as in rank_near_ties
    margin = 2 * fp32_product_bound(d, norms, c_norm)
    j = min(m, t - 1)
    close = ((s[:, :j] - s[:, 1 : j + 1]) <= margin[:, None]).any(dim=1)
    every = (s[:, m - 1] - s[:, t - 1] <= margin) if t < k else torch.zeros_like(close)
    out: np.ndarray = np.asarray(top.indices[:, :m].cpu().numpy(), dtype=np.int64)
    flagged = torch.nonzero(close | every).flatten()
    if flagged.numel():
        at = flagged.cpu().numpy()
        _settle(
            out,
            part,
            c_np,
            top.indices[flagged].cpu().numpy().astype(np.int64),
            s[flagged].cpu().numpy(),
            m,
            at,
            every[flagged].cpu().numpy(),
            norms[flagged].cpu().numpy(),
            c_norm,
        )
    return out


def fp32_product_bound(d: int, row_norms: np.ndarray, centroid_norm: float) -> np.ndarray:
    """Bound on ``|FP32 inner product - exact inner product|`` of rows and a centroid, for any order of the FP32
    sum: ``d`` roundings of 2^-24 of a sum of terms whose magnitudes add up to at most ``|x| |c|``
    (Cauchy-Schwarz), plus ``d`` subnormal steps; doubled, as a margin for fused or reordered arithmetic."""
    return 2.02 * (d * 2.0**-24 * row_norms * centroid_norm + d * 2.0**-126)


def ranked_products(rows: np.ndarray, centroids: np.ndarray, ids: np.ndarray) -> np.ndarray:
    """Float64 inner products of FP32 ``rows`` with their candidate ``centroids[ids]``, ``(n, t)``."""
    n, t = ids.shape
    return pair_products(rows, centroids, np.repeat(np.arange(n), t), ids.reshape(-1)).reshape(n, t)


def pair_products(rows: np.ndarray, centroids: np.ndarray, row_of: np.ndarray, centroid_of: np.ndarray) -> np.ndarray:
    """Float64 inner products of FP32 ``rows[row_of]`` with ``centroids[centroid_of]``, pair by pair: every
    float64 product of the near-tie ranking comes from here. The same row and centroid give the same bits
    whatever the batch and position (one contiguous sum over ``d`` per product, in a fixed order: tested). Pairs
    go in chunks whose gathered float64 rows and centroids stay in cache (``_PAIR_BYTES``): memory does not grow
    with the number of pairs, and only the centroids of the pairs are converted."""
    d = rows.shape[1]
    out = np.empty(len(row_of), dtype=np.float64)
    step = max(16, _PAIR_BYTES // (16 * d))
    for a in range(0, len(row_of), step):
        r = rows[row_of[a : a + step]].astype(np.float64)
        out[a : a + step] = np.einsum("nd,nd->n", r, centroids[centroid_of[a : a + step]].astype(np.float64))
    return out


def _by_score_then_id(ids: np.ndarray, scores: np.ndarray, m: int) -> np.ndarray:
    order = np.lexsort((ids, -scores), axis=1)  # highest score first, equal scores by lowest centroid id
    return np.take_along_axis(ids, order, axis=1)[:, :m]


def rank_near_ties(
    x: np.ndarray, centroids: np.ndarray, ids: np.ndarray, scores: np.ndarray, m: int, c_norm: float | None = None
) -> np.ndarray:
    """The ``m`` nearest of FP32 ``centroids`` by inner product, ranked by float64 products of the FP32 inputs,
    equal products by lowest centroid id, from each row's ``t >= m`` FP32 candidates (``ids``, best first, with
    their FP32 ``scores``). Where every gap down to the ``(m+1)``-th candidate exceeds twice the FP32 error bound,
    the FP32 order is that order already. Rows with a closer gap are ranked again in float64; rows whose ``m``-th
    candidate is that close to the last one (a centroid not fetched could belong) take every centroid. So the
    result does not depend on the device, the path or the batch that found the candidates."""
    n, t = ids.shape
    k, d = centroids.shape
    out = np.ascontiguousarray(ids[:, :m])
    if n == 0 or t == 1:
        return out
    x = np.ascontiguousarray(x, dtype=np.float32)
    s = np.asarray(scores, dtype=np.float64)
    if c_norm is None:
        c_norm = _max_norm64(centroids)
    # FP32 squared norms are within d * 2^-24 of the exact ones (relative): 1.01 covers it up to d = 160,000.
    norms = np.sqrt(np.einsum("ij,ij->i", x, x).astype(np.float64)) * 1.01
    margin = 2 * fp32_product_bound(d, norms, c_norm)
    j = min(m, t - 1)
    close = ((s[:, :j] - s[:, 1 : j + 1]) <= margin[:, None]).any(axis=1)
    every = (s[:, m - 1] - s[:, t - 1] <= margin) if t < k else np.zeros(n, dtype=bool)
    at = np.flatnonzero(close | every)
    if at.size:
        _settle(out, x, centroids, ids[at], s[at], m, at, every[at], norms[at], c_norm)
    return out


def _settle(
    out: np.ndarray,
    x: np.ndarray,
    centroids: np.ndarray,
    ids: np.ndarray,
    scores: np.ndarray,
    m: int,
    at: np.ndarray,
    every: np.ndarray,
    norms: np.ndarray,
    c_norm: float,
) -> None:
    """Rank rows ``at`` of ``out`` exactly from their FP32 candidates ``ids`` and ``scores``: within each run of
    candidates closer than the margin (``_rank_runs``), or, where ``every``, among the centroids
    ``_rank_among_all`` picks. All-zero rows have every product 0: their first ``m`` ids."""
    zero = ~x[at].any(axis=1)
    if zero.any():
        out[at[zero]] = np.arange(m, dtype=np.int64)
    margin = 2 * fp32_product_bound(centroids.shape[1], norms, c_norm)
    redo = np.flatnonzero(~every & ~zero)
    if redo.size:
        out[at[redo]] = _rank_runs(x, at[redo], centroids, ids[redo], scores[redo], margin[redo], m)
    brute = np.flatnonzero(every & ~zero)
    if brute.size:
        out[at[brute]] = _rank_among_all(x[at[brute]], centroids, m, margin[brute])


def _rank_runs(
    x: np.ndarray,
    rows: np.ndarray,
    centroids: np.ndarray,
    ids: np.ndarray,
    scores: np.ndarray,
    margin: np.ndarray,
    m: int,
) -> np.ndarray:
    """The first ``m`` of the candidates of rows ``rows`` of ``x`` (best first by FP32 ``scores``), ranked by
    float64 products within each run of consecutive candidates whose FP32 gaps are at most ``margin``, equal ones
    by lowest id. Candidates of different runs are more than twice the FP32 error apart: their FP32 order is exact.
    Only the candidates of runs that start among the first ``m`` get float64 products."""
    n, t = ids.shape
    s = np.asarray(scores, dtype=np.float64)
    tied = (s[:, :-1] - s[:, 1:]) <= margin[:, None]  # candidate j and j+1 in one run
    pos = np.arange(t)
    start = np.maximum.accumulate(np.where(np.hstack([np.ones((n, 1), bool), ~tied]), pos, 0), axis=1)
    in_run = np.hstack([tied, np.zeros((n, 1), bool)]) | np.hstack([np.zeros((n, 1), bool), tied])
    need = in_run & (start < m)
    products = np.zeros((n, t), dtype=np.float64)
    r, j = np.nonzero(need)
    if r.size:
        products[r, j] = pair_products(x, centroids, rows[r], ids[r, j])
    order = np.lexsort((ids, -products, start), axis=1)
    return np.take_along_axis(ids, order, axis=1)[:, :m]


def _rank_among_all(rows: np.ndarray, centroids: np.ndarray, m: int, margin: np.ndarray) -> np.ndarray:
    """``rank_near_ties`` for rows whose candidates may miss one: faiss picks ``m + 8`` FP32 candidates (not
    numpy's BLAS, whose spinning threads slow the next faiss call), ranked by ``_rank_runs``. A row whose ``m``-th
    candidate is still within the margin of the last (ties wider than ``m + 8`` centroids, as with many copies of
    one centroid) is ranked by float64 products with every centroid, in blocks."""
    k = len(centroids)
    t = min(k, m + 8)
    faiss = faiss_module()
    scores, ids = faiss.knn(rows, centroids, t, metric=faiss.METRIC_INNER_PRODUCT)
    ids = np.asarray(ids, dtype=np.int64)
    s = scores.astype(np.float64)
    wide = (s[:, m - 1] - s[:, t - 1] <= margin) if t < k else np.zeros(len(rows), dtype=bool)
    out = np.empty((len(rows), m), dtype=np.int64)
    keep = np.flatnonzero(~wide)
    if keep.size:
        out[keep] = _rank_runs(rows, keep, centroids, ids[keep], s[keep], margin[keep], m)
    wide_rows = np.flatnonzero(wide)
    if wide_rows.size:
        out[wide_rows] = _rank_every(rows[wide_rows], centroids, m)
    return out


def _rank_every(rows: np.ndarray, centroids: np.ndarray, m: int) -> np.ndarray:
    """The ``m`` best of every centroid by float64 products, equal ones by lowest id, in blocks of centroids
    (``ranked_products`` bounds the memory): the best so far are merged with each block."""
    n, k = len(rows), len(centroids)
    block = max(m, min(k, _TIE_BYTES // (8 * max(1, n))))
    best_ids = np.empty((n, 0), dtype=np.int64)
    best = np.empty((n, 0), dtype=np.float64)
    for b in range(0, k, block):
        ids = np.broadcast_to(np.arange(b, min(k, b + block), dtype=np.int64), (n, min(k, b + block) - b))
        all_ids = np.hstack([best_ids, ids])
        all_p = np.hstack([best, ranked_products(rows, centroids, np.ascontiguousarray(ids))])
        order = np.lexsort((all_ids, -all_p), axis=1)[:, :m]
        best_ids = np.take_along_axis(all_ids, order, axis=1)
        best = np.take_along_axis(all_p, order, axis=1)
    return best_ids


def _nearest_certified(x: Any, centroids: np.ndarray, m: int, *, chunk: int, check: bool) -> np.ndarray | None:
    """The certified lookup (``_certified``) when it applies, else ``None``: the callers' paths then run.
    It also gives ``None`` when it fails (with one warning per process), before any result is returned."""
    from emeans_core import _certified

    torch = _torch()
    if torch is None or not _certified.usable(torch, len(x), len(centroids), m, np.shape(centroids)[1]):
        return None
    c_np = np.ascontiguousarray(centroids, dtype=np.float32)
    d = c_np.shape[1]
    if not _fp16_safe(0.0, _max_norm(c_np)):
        return None

    def rows_of(begin: int, end: int) -> np.ndarray:
        if check:
            part = checked_rows(x[begin:end], d, what="x", offset=begin)
        else:
            part = np.ascontiguousarray(x[begin:end], dtype=np.float32)
        if not _fp16_safe(_max_norm(part), _max_norm(c_np)):
            raise _OutOfFp16RangeError
        return part

    c = None

    def fallback(part: np.ndarray, count: int) -> np.ndarray:
        nonlocal c
        if c is None:
            c = torch.from_numpy(c_np).to("cuda")
        ids, scores = _nearest_gpu_fp32(torch, part, c, c_np, min(len(c_np), count + _TIE_EXTRA))
        return rank_near_ties(part, c_np, ids, scores, count)

    try:
        return _certified.nearest(torch, x, c_np, m, rows_of, fallback)
    except _OutOfFp16RangeError:
        return None
    except ValueError:  # a public call's row check: the caller's error
        raise
    except Exception as error:
        if host_memory_message(error) is not None:
            raise
        warn_once("certified-lookup", "certified GPU lookup failed (%s); using the plain products", error)
        return None
    finally:
        release_gpu_memory()


class _OutOfFp16RangeError(Exception):
    """Rows beyond the float16 range: the plain paths handle them."""


def _fp16_chunk_rows(d: int, k: int) -> int:
    """Rows per chunk of ``_nearest_centroids_fp16``: on the GPU, the float16 rows (2d bytes; torch
    converts on the host before the copy) and float16 scores (2k) take about 1 GB, and at least
    1024 rows."""
    return max(1024, int(1e9 // (2 * d + 2 * k)))


_FP16_MAX = float(np.finfo(np.float16).max)


def _max_norm(a: np.ndarray) -> float:
    """Largest row norm of ``a`` (inf when it overflows float32, 0 when empty)."""
    if not a.size:
        return 0.0
    with np.errstate(over="ignore", invalid="ignore"):
        return float(np.sqrt(np.einsum("ij,ij->i", a, a).max()))


def _fp16_safe(rows_max_norm: float, centroids_max_norm: float) -> bool:
    """Whether float16 scoring cannot overflow: every value, every inner product and every partial
    sum of one is bounded by the norms (Cauchy-Schwarz), so both norms and their product must stay
    within float16's largest finite value."""
    return all(v <= _FP16_MAX for v in (rows_max_norm, centroids_max_norm, rows_max_norm * centroids_max_norm))


def _nearest_centroids_fp16(x: np.ndarray, centroids: np.ndarray, m: int, *, check: bool = False) -> np.ndarray:
    """float16 inner products on the GPU (emeans-lightrag's blocking probe): repeated argmax for
    ``m <= 4``, faster than ``topk`` on ROCm, and ``topk`` above. A chunk holds about 1 GB on the GPU:
    its float16 rows and float16 scores. ``x`` may be any sequence of rows."""
    torch = _torch()
    c_np = np.ascontiguousarray(centroids, dtype=np.float32)
    c = torch.from_numpy(c_np).to("cuda", torch.float16)
    c_max_norm = _max_norm(c_np)
    c32 = None  # FP32 centroids, for chunks beyond the float16 range
    out = np.empty((len(x), m), dtype=np.int64)
    step = _fp16_chunk_rows(c.shape[1], len(centroids))  # from the centroids: x may be a list of rows
    for begin in range(0, len(x), step):
        if check:
            part = checked_rows(x[begin : begin + step], c.shape[1], what="x", offset=begin)
        else:
            part = np.ascontiguousarray(x[begin : begin + step], dtype=np.float32)
        rows = torch.from_numpy(part)
        if _fp16_safe(_max_norm(part), c_max_norm):
            scores = rows.to("cuda", torch.float16) @ c.T
        else:
            warn_once("fp16-range-nearest", "rows or centroids exceed the fp16 range; scoring those rows in fp32")
            if c32 is None:
                c32 = torch.from_numpy(c_np).to("cuda")
            scores = rows.to("cuda") @ c32.T
        if m <= 4:
            picked = torch.empty((scores.shape[0], m), dtype=torch.int64, device=scores.device)
            for j in range(m):
                best = scores.argmax(dim=1)
                picked[:, j] = best
                scores.scatter_(1, best[:, None], float("-inf"))
        else:
            picked = torch.topk(scores, m, dim=1).indices
        out[begin : begin + step] = picked.cpu().numpy()
        del scores, picked  # before the next chunk's are allocated
    return out
