"""GPU backend selection: environment detection, the GPU ladder (rungs) and cached probe fits.

Adapted from emeans-haystack 0.1.3. Nothing here imports torch at module import time; torch is
imported only when it is installed and a GPU is considered.
"""

from __future__ import annotations

import contextlib
import contextvars
import gc
import importlib
import os
import sys
import threading
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Protocol

from emeans_core import _backend

STOCK_ENGINE = "faiss"
"""Names the stock ``faiss.contrib.e_means`` engine in ``Backend.engine`` and on rungs."""

ROCM_TRITON_RUNG = "rocm-triton"
STOCK_RUNG = "native-stock"


@dataclass(frozen=True)
class EnvInfo:
    """What the environment offers, as ``select_backend`` and the rungs see it."""

    torch_importable: bool
    gpu_available: bool
    is_rocm: bool
    emeans_rocm: bool
    """emeans-rocm installed, in the supported range, so the default GPU engine."""
    device_name: str | None = None
    torch_version: str | None = None
    hip_version: str | None = None
    cuda_version: str | None = None
    arch: str | None = None
    mismatch_reason: str | None = None
    """Why a GPU that seems present cannot be used (wrong torch build, hidden device...), or ``None``."""


@dataclass(frozen=True)
class Backend:
    """The backend chosen for a run by ``select_backend``; pass it to ``fit(backend=...)``."""

    name: str
    """``"cpu"``, or the name of the GPU rung (e.g. ``"rocm-triton"``, ``"native"``)."""
    device_name: str
    """``"cpu"``, or the GPU name torch reports."""
    assignment_backend: str | None = None
    """The e-means ``assignment_backend`` the GPU rung asks for; ``None`` for the CPU."""
    engine: str | None = None
    """GPU engine: ``None`` for the default (emeans-rocm when usable), ``"faiss"`` for the stock one."""
    fallback_code: str | None = None
    """For a CPU choice made although a GPU was considered: ``"no_gpu"`` or ``"no_gpu_backend"``."""
    fallback_reason: str | None = None
    """Why the CPU was chosen. For a GPU choice, set only when the stock faiss engine ran because
    the emeans-rocm rungs failed, or a native rung ran because ``rocm-triton`` failed on ROCm."""
    hint: str | None = None
    """What to install for more: set when an AMD GPU runs a native rung because emeans-rocm is missing
    or outside the supported range, otherwise ``None``."""

    @property
    def kind(self) -> str:
        """``"cpu"`` or ``"gpu"``."""
        return "cpu" if self.assignment_backend is None else "gpu"

    def supported_precisions(self, *, spherical: bool = True, probe: bool = False) -> tuple[str, ...]:
        """The training precisions to choose from with this backend, in the order fp32, bf16, fp16, bf16-centered.

        CPU: ``("fp32",)``. A GPU rung with ``assignment_backend="native"`` (``native``,
        ``native-stock``): ``("fp32",)`` by choice, as the FP32 fallback; ``fit`` does not enforce it and
        trains there in another precision if asked. With emeans-rocm as the
        engine, its ``supported()`` answers from device facts and installed software, without running
        a kernel. With stock faiss, which has no such function, the answer is a static table (fp32
        and fp16, bf16 when torch reports BF16 support, ``"bf16-centered"`` with BF16
        support and ``spherical=False`` only): the weaker answer. ``probe=True`` also runs a small
        training probe per precision (cached per process, like the rung probes) and keeps those
        that pass: the reliable answer, at the cost of GPU work on the first call. Pick a precision
        from the result and pass it to
        ``fit(precision=...)``; ``info`` and ``FitOutput.precision`` report what ran.
        """
        if self.assignment_backend is None or self.assignment_backend == "native":
            return ("fp32",)
        candidates = _static_precisions(self, spherical)
        if not probe:
            return candidates
        kept = []
        for name in candidates:
            try:
                result = _probe_precision(self.name, self.assignment_backend, name, self.engine, spherical)
            except Exception as error:
                if not _is_out_of_memory(error):
                    raise
                continue
            if result.ok:
                kept.append(name)
        return tuple(kept)


CPU = Backend("cpu", "cpu")

_DTYPES = (("fp32", "float32"), ("bf16", "bfloat16"), ("fp16", "float16"), ("bf16-centered", "bfloat16"))


def _bf16_device() -> bool:
    try:
        return bool(_backend._torch().cuda.is_bf16_supported())
    except Exception:
        return False


def _static_precisions(backend: Backend, spherical: bool) -> tuple[str, ...]:
    """The precision answer without running anything (see ``Backend.supported_precisions``)."""
    module = _backend.gpu_engine(backend.engine)
    rocm = _backend.runs_emeans_rocm(backend.engine)
    supported = getattr(module, "supported", None) if rocm else None
    out = []
    for name, dtype in _DTYPES:
        if supported is not None:
            try:
                which = supported("cuda", dtype, spherical=spherical, backend=backend.assignment_backend)
            except Exception:
                which = None
            # CuTe has no FP32 bias term for spherical centred casts and refuses them.
            ok = which is not None and not (name == "bf16-centered" and spherical and which == "cute")
        elif name == "fp32" or name == "fp16":
            ok = True
        elif name == "bf16":
            ok = _bf16_device()
        else:  # stock faiss centres Euclidean data only
            ok = not spherical and _bf16_device()
        if ok:
            out.append(name)
    return tuple(out)


class GpuRung(Protocol):
    """One GPU backend option of the ladder ``select_backend`` tries in order.

    A rung may also carry ``engine`` (``None`` or ``"faiss"``, read with ``getattr``) and
    ``applies``, a callable taking the ``EnvInfo`` that returns ``False`` to skip the rung silently.
    """

    @property
    def name(self) -> str:
        """Short name, used in reports."""
        ...

    @property
    def assignment_backend(self) -> str:
        """The e-means ``assignment_backend`` this rung asks for (``"auto"``, ``"triton"``, ``"native"``...)."""
        ...

    def usable(self, env: EnvInfo) -> str | None:
        """``None`` when the rung can run in ``env``, otherwise the reason it cannot. Raising (here or
        in an optional ``applies``) counts as a reason with ``device="auto"`` (the next rung is
        tried) and propagates with a GPU device."""
        ...


# ---------------------------------------------------------------------------- environment


def _device_nodes() -> tuple[bool, bool]:
    """``(amd_node, nvidia_node)``: whether a GPU device node exists, checked without torch."""
    return os.path.exists("/dev/kfd"), os.path.exists("/dev/nvidia0") or os.path.exists("/dev/nvidiactl")


def mismatch_reason(
    *,
    amd_node: bool,
    nvidia_node: bool,
    torch_version: str | None,
    hip_version: str | None,
    cuda_version: str | None,
    gpu_available: bool,
) -> str | None:
    """Why a GPU is present but the installed torch build cannot use it, or ``None``."""
    if gpu_available:
        return None
    if nvidia_node and not amd_node and hip_version is not None:
        return f"NVIDIA GPU found but PyTorch {torch_version} is a ROCm build; install a CUDA build of PyTorch"
    # NVIDIA first: an AMD APU or iGPU exposes /dev/kfd next to an NVIDIA dGPU even when ROCm does not support it.
    if nvidia_node and cuda_version is None and hip_version is None:
        return f"NVIDIA GPU found but PyTorch {torch_version} is a CPU-only build; install a CUDA build of PyTorch"
    if amd_node and hip_version is None and not (nvidia_node and cuda_version is not None):
        return (
            f"AMD GPU found (/dev/kfd) but PyTorch {torch_version} is not a ROCm build; "
            "if ROCm supports this GPU, install the ROCm build of PyTorch"
        )
    return None


def _visible_devices_clause(name: str, value: str) -> str:
    return f"{name}={value!r} is set and may hide it; unset it, or use device='cpu' to run on the CPU"


def hidden_gpu_reason(
    *,
    amd_node: bool,
    nvidia_node: bool,
    torch_version: str | None,
    hip_version: str | None,
    cuda_version: str | None,
    gpu_available: bool,
    environ: Mapping[str, str],
) -> str | None:
    """Why a GPU is present and torch has the matching build but still sees no GPU, or ``None``."""
    if gpu_available:
        return None
    if amd_node and hip_version is not None:
        text = f"AMD GPU found (/dev/kfd) and PyTorch {torch_version} is a ROCm build, but PyTorch sees no GPU; "
        for name in ("ROCR_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "CUDA_VISIBLE_DEVICES"):
            if name in environ:
                return text + _visible_devices_clause(name, environ[name])
        return text + (
            "check that the amdgpu driver is loaded and that this user can open /dev/kfd and /dev/dri "
            "(render and video groups)"
        )
    if nvidia_node and cuda_version is not None:
        text = f"NVIDIA GPU found and PyTorch {torch_version} is a CUDA {cuda_version} build, but PyTorch sees no GPU; "
        if "CUDA_VISIBLE_DEVICES" in environ:
            return text + _visible_devices_clause("CUDA_VISIBLE_DEVICES", environ["CUDA_VISIBLE_DEVICES"])
        return text + (
            f"check that the NVIDIA driver is loaded and supports CUDA {cuda_version}, "
            "and that this user can open /dev/nvidia*"
        )
    return None


def detect_environment() -> EnvInfo:
    """What torch, the GPU and emeans-rocm offer in this process, as ``select_backend`` sees it.

    Inspected once per process (``reset_backend_cache`` forgets it). Imports torch when it is
    installed, and starts the GPU to read its name; never raises for a missing or broken GPU or
    torch (see ``EnvInfo.mismatch_reason``).
    """
    with _backend._lock:
        cached = _backend._cache.get("env")
    if cached is not None:
        return cached  # type: ignore[no-any-return]
    emeans_rocm = _backend.emeans_rocm_usable()
    available = _backend.gpu_available()
    env = EnvInfo(torch_importable=False, gpu_available=available, is_rocm=False, emeans_rocm=emeans_rocm)
    if _backend._find_spec("torch"):
        try:
            torch = _backend._torch()
        except Exception as error:  # installed but broken (e.g. missing shared libraries)
            reason = f"PyTorch is installed but could not be imported: {type(error).__name__}: {error}"
            env = EnvInfo(False, False, False, emeans_rocm, mismatch_reason=reason)
        else:
            env = _torch_environment(torch, available, emeans_rocm)
    with _backend._lock:
        _backend._cache["env"] = env
    return env


def no_gpu_detail(env: EnvInfo) -> str:
    """Why ``env`` has no usable GPU, for errors and fallback reasons."""
    if env.mismatch_reason is not None:
        return env.mismatch_reason
    if not env.torch_importable and not _backend._find_spec("torch"):
        return "PyTorch is not installed"
    return "no GPU visible to PyTorch"


def warn_unusable_gpu(env: EnvInfo) -> None:
    """Warn, once per process, that the CPU runs because of ``env.mismatch_reason``; without one (no GPU,
    or no torch) there is nothing to repair and nothing is logged."""
    if env.mismatch_reason is not None:
        _backend.warn_once("env:" + env.mismatch_reason, "%s; using the CPU backend", env.mismatch_reason)


def vendor_problem(device: str, env: EnvInfo) -> str | None:
    """For a GPU ``device`` and an ``env`` with a usable GPU: ``None`` when the GPU is of the kind
    asked for, otherwise why not. ``"cuda"`` on an AMD GPU is still accepted, with a one-time
    ``FutureWarning`` (from 0.3 it asks for an NVIDIA GPU)."""
    if device == "rocm" and not env.is_rocm:
        return f"the GPU ({env.device_name or 'unknown'}) is not an AMD GPU under ROCm; use device='gpu' for any GPU"
    if device == "cuda" and env.is_rocm:
        _backend.warn_user_once("deprecated:cuda-on-rocm", _backend.CUDA_ON_ROCM_WARNING, FutureWarning)
    return None


def cpu_for_vendor(device: str) -> Backend | None:
    """The CPU backend, with its fallback reason, when a GPU is usable but not of the kind ``device``
    asks for (``"rocm"`` on an NVIDIA GPU); otherwise ``None``."""
    env = detect_environment()
    problem = vendor_problem(device, env) if env.gpu_available else None
    if problem is None:
        return None
    return Backend("cpu", "cpu", fallback_code="no_gpu", fallback_reason=f"device={device!r}: {problem}; used the CPU")


def _torch_environment(torch: Any, available: bool, emeans_rocm: bool) -> EnvInfo:
    version = getattr(torch, "version", None)
    hip_version = getattr(version, "hip", None)
    cuda_version = getattr(version, "cuda", None)
    device_name = arch = init_error = None
    if available:
        try:
            current = torch.cuda.current_device()  # the GPU fits run on, as their reports name it
            device_name = str(torch.cuda.get_device_name(current))
            if hip_version is not None:
                arch = getattr(torch.cuda.get_device_properties(current), "gcnArchName", None)
            else:
                major, minor = torch.cuda.get_device_capability(current)
                arch = f"sm_{major}{minor}"
        except Exception as error:  # any start-up failure (DeferredCudaCallError...): not usable
            available = False
            init_error = f"PyTorch could not initialise the GPU: {type(error).__name__}: {error}"
    amd_node, nvidia_node = _device_nodes()
    facts: dict[str, Any] = {
        "amd_node": amd_node,
        "nvidia_node": nvidia_node,
        "torch_version": str(getattr(torch, "__version__", "?")),
        "hip_version": hip_version,
        "cuda_version": cuda_version,
        "gpu_available": available,
    }
    mismatch = init_error or mismatch_reason(**facts) or hidden_gpu_reason(**facts, environ=os.environ)
    return EnvInfo(
        torch_importable=True,
        gpu_available=available,
        is_rocm=hip_version is not None,
        emeans_rocm=emeans_rocm,
        device_name=device_name,
        torch_version=facts["torch_version"],
        hip_version=hip_version,
        cuda_version=cuda_version,
        arch=arch,
        mismatch_reason=mismatch,
    )


# ---------------------------------------------------------------------------- probes


@dataclass(frozen=True)
class ProbeResult:
    """Outcome of the small training run that checks a GPU rung works."""

    ok: bool
    assignment_backend: str | None
    reason: str | None


ProbeFn = Callable[[str, str, str, str | None], ProbeResult]
"""``(rung name, assignment backend, precision, engine) -> ProbeResult`` (``engine``: ``None`` for
the default engine, ``"faiss"`` for stock faiss)."""

PROBE_ROWS, PROBE_DIM, PROBE_K = 1024, 64, 16
_TRANSIENT_MARKERS = ("out of memory", "busy")
_ProbeKey = tuple[str, str | None, str, str, tuple[bool, ...]]
"""(rung name, engine, assignment backend, precision, spherical modes)."""
_probe_cache: dict[_ProbeKey, ProbeResult] = {}
_probe_lock = threading.Lock()  # guards the two dicts only; never held while a probe runs
_probe_key_locks: dict[_ProbeKey, threading.Lock] = {}


def _is_transient_failure(reason: str | None) -> bool:
    text = (reason or "").lower()
    return any(marker in text for marker in _TRANSIENT_MARKERS)


def _is_out_of_memory(error: BaseException) -> bool:
    """Whether ``error`` is torch's out-of-memory error, without importing torch: ``torch.OutOfMemoryError``
    (recent torch) or ``torch.cuda.OutOfMemoryError`` (older torch, where only that name exists)."""
    torch = sys.modules.get("torch")
    cuda = getattr(torch, "cuda", None)
    candidates = (getattr(torch, "OutOfMemoryError", None), getattr(cuda, "OutOfMemoryError", None))
    return any(isinstance(oom, type) and isinstance(error, oom) for oom in candidates)


BOTH_MODES = (True, False)
_probe_modes: contextvars.ContextVar[tuple[bool, ...]] = contextvars.ContextVar(
    "emeans_probe_modes", default=BOTH_MODES
)
"""Spherical modes a probe checks when its caller names none: ``select_backend(_spherical=...)`` narrows it to the
one mode of the run it selects for (``fit`` passes its own), so a first fit trains no probe in a mode it never
uses (about 0.2 s of its first GPU fit)."""


def _run_probe(
    assignment_backend: str, precision: str, engine: str | None = None, modes: tuple[bool, ...] = BOTH_MODES
) -> ProbeResult:
    """Train a tiny model in each spherical mode of ``modes`` (e-means takes mode-dependent code
    paths); both by default, one when a caller asks about a single mode."""
    torch = _backend._torch()
    x = em = centroids = None
    failed = True
    try:
        # Inside the try: a broken engine install is a probe failure, not a crash.
        module = _backend.gpu_engine(engine)
        label = ""
        for spherical in modes:
            generator = torch.Generator(device="cuda")
            generator.manual_seed(0)
            x = torch.randn(PROBE_ROWS, PROBE_DIM, device="cuda", generator=generator)
            if spherical:
                x = x / x.norm(dim=1, keepdim=True)
            kwargs: dict[str, Any] = {
                "nepochs": 1,
                "seed": 0,
                "spherical": spherical,
                "capture_assignments": False,
                "assignment_backend": assignment_backend,
                "unused_threshold": _backend.unused_threshold(PROBE_DIM),
            }
            if precision == "fp32":
                em = module.QuantizedEmeans(PROBE_DIM, PROBE_K, quantizer=None, **kwargs)
            elif precision == "bf16-centered":
                cast = importlib.import_module(module.__name__ + ".quantizer").CastQuantizer(
                    PROBE_DIM, torch.bfloat16, center=True
                )
                cast.train(x)
                cast.to(x.device)
                em = module.QuantizedEmeans(PROBE_DIM, PROBE_K, quantizer=cast, **kwargs)
            else:
                em = module.Emeans(PROBE_DIM, PROBE_K, **kwargs)
                if precision == "fp16":
                    x = x.half()
            centroids, _ = em.train(x)
            if tuple(centroids.shape) != (PROBE_K, PROBE_DIM) or not bool(torch.isfinite(centroids).all()):
                mode = "spherical" if spherical else "non-spherical"
                return ProbeResult(False, None, f"the {mode} probe produced non-finite or misshapen centroids")
            if not label:
                label = str((getattr(em, "recipe", None) or {}).get("assignment_backend", assignment_backend))
        failed = False
        return ProbeResult(True, label, None)
    except Exception as error:
        if _is_out_of_memory(error):
            raise
        return ProbeResult(False, None, f"{type(error).__name__}: {error}")
    finally:
        del x, em, centroids
        if failed:  # a failed engine's traceback frames can keep GPU tensors alive in cycles
            gc.collect()
        with contextlib.suppress(Exception):  # best effort, never hides the probe's result
            torch.cuda.empty_cache()


def probe(
    rung_name: str,
    assignment_backend: str,
    precision: str,
    engine: str | None = None,
    modes: tuple[bool, ...] | None = None,
) -> ProbeResult:
    """Run the probe once per process for each (rung, engine, assignment backend, precision,
    spherical modes); remember it. ``modes``: both by default, or the one mode of the run being selected for
    (``select_backend(_spherical=...)``).

    Probes of one key run one at a time; different keys don't wait for each other. A failure that
    mentions running out of memory or a busy device is not remembered, and torch's
    ``OutOfMemoryError`` propagates (never remembered). A remembered pass in both modes answers
    a question about one mode without probing again, and passes in each mode answer a question about both.
    """
    if modes is None:
        modes = _probe_modes.get()
    key = (rung_name, engine, assignment_backend, precision, modes)
    both = (rung_name, engine, assignment_backend, precision, BOTH_MODES)
    with _probe_lock:
        cached = _probe_cache.get(key)
        if cached is None and set(modes) <= set(BOTH_MODES):
            passed = _probe_cache.get(both)
            cached = passed if passed is not None and passed.ok else None
        if cached is None and modes == BOTH_MODES:
            each = [_probe_cache.get((rung_name, engine, assignment_backend, precision, (m,))) for m in BOTH_MODES]
            if all(r is not None and r.ok for r in each):
                cached = each[0]
        if cached is not None:
            return cached
        key_lock = _probe_key_locks.setdefault(key, threading.Lock())
    with key_lock:
        with _probe_lock:
            cached = _probe_cache.get(key)
        if cached is not None:
            return cached
        result = _run_probe(assignment_backend, precision, engine, modes)
        if result.ok or not _is_transient_failure(result.reason):
            with _probe_lock:
                _probe_cache[key] = result
    _backend.logger.debug("GPU probe of rung %s at %s: ok=%s (%s)", rung_name, precision, result.ok, result.reason)
    return result


def _probe_precision(
    rung_name: str, assignment_backend: str, precision: str, engine: str | None, spherical: bool
) -> ProbeResult:
    """Probe one precision in the one spherical mode the caller asked about (stock faiss refuses a
    centred cast on spherical data, which says nothing about ``spherical=False``)."""
    return probe(rung_name, assignment_backend, precision, engine, (spherical,))


def clear_probe_cache() -> None:
    """Forget every remembered probe outcome. The detected environment is kept: after a driver
    change, ``reset_backend_cache()`` forgets both."""
    with _probe_lock:
        _probe_cache.clear()


# ---------------------------------------------------------------------------- rungs


def _applies_always(_env: EnvInfo) -> bool:
    return True


@dataclass(frozen=True)
class _Rung:
    name: str
    assignment_backend: str
    gate: Callable[[EnvInfo], str | None]
    probe_fn: Callable[[str, str, str, str | None], ProbeResult]
    engine: str | None = None
    applies: Callable[[EnvInfo], bool] = _applies_always

    def usable(self, env: EnvInfo) -> str | None:
        reason = self.gate(env)
        if reason is not None:
            return reason
        result = self.probe_fn(self.name, self.assignment_backend, "fp32", self.engine)
        return None if result.ok else result.reason


def emeans_rocm_unsupported_reason() -> str | None:
    """Why an installed emeans-rocm is not used, or ``None`` when it is usable or not installed."""
    if not _backend._find_spec("emeans_rocm") or _backend.emeans_rocm_usable():
        return None
    low, high = _backend.EMEANS_ROCM_SUPPORTED
    return (
        f"emeans-rocm {_backend._dist_version('emeans-rocm')} is outside the supported range "
        f">={'.'.join(map(str, low))},<{'.'.join(map(str, high))}; using the stock faiss e-means engine"
    )


def _needs_emeans_rocm(env: EnvInfo) -> str | None:
    if env.is_rocm and env.emeans_rocm:
        return None
    return emeans_rocm_unsupported_reason() or "needs the emeans-rocm package on a ROCm build of PyTorch"


def _needs_nvidia(env: EnvInfo) -> str | None:
    return "needs an NVIDIA GPU" if env.is_rocm else None


def _always(_env: EnvInfo) -> str | None:
    return None


def _emeans_rocm_is_engine(env: EnvInfo) -> bool:
    return env.emeans_rocm


def default_rungs() -> tuple[GpuRung, ...]:
    """The GPU ladder in the order it is tried.

    ``rocm-triton`` (emeans-rocm, ``assignment_backend="auto"``), ``nvidia-auto``,
    ``nvidia-triton``, ``native`` (PyTorch kernels), all on the default engine, then
    ``native-stock``: stock faiss e-means on the GPU, tried only when emeans-rocm is the default
    engine, so a GPU on which every emeans-rocm rung fails still runs before the CPU. Each rung is
    accepted once a small probe fit succeeds on it (cached per process). Filter or reorder the tuple,
    or add your own ``GpuRung`` objects, and pass the result to ``select_backend(rungs=...)``.
    """
    return (
        _Rung(ROCM_TRITON_RUNG, "auto", _needs_emeans_rocm, probe),
        _Rung("nvidia-auto", "auto", _needs_nvidia, probe),
        _Rung("nvidia-triton", "triton", _needs_nvidia, probe),
        _Rung("native", "native", _always, probe),
        _Rung(STOCK_RUNG, "native", _always, probe, engine=STOCK_ENGINE, applies=_emeans_rocm_is_engine),
    )


# ---------------------------------------------------------------------------- selection


def select_backend(
    *,
    device: str = "auto",
    n: int,
    k: int,
    gpu_threshold: float = _backend.DEFAULT_GPU_THRESHOLD,
    rungs: Sequence[GpuRung] | None = None,
    warn: bool = True,
    _warn_cpu: bool = True,
    _spherical: bool | None = None,
) -> Backend:
    """Pick the backend for a run of ``n`` rows into ``k`` clusters.

    ``device="cpu"`` gives the CPU. ``"auto"`` considers a GPU only when ``n * k >= gpu_threshold``;
    a GPU device always does: ``"gpu"`` (any GPU torch sees), ``"rocm"`` (an AMD GPU only) or
    ``"cuda"`` (any GPU in 0.2; deprecated on an AMD GPU, NVIDIA only from 0.3). A GPU is chosen
    through the first usable rung of ``rungs`` (default:
    ``default_rungs()``), each checked by a small probe fit cached per process. With ``"auto"``, no
    usable GPU gives the CPU with ``fallback_code`` and ``fallback_reason`` (``"no_gpu"``: no GPU
    visible to torch; ``"no_gpu_backend"``: a GPU is visible but no rung is usable), and a GPU
    out-of-memory error during a probe, or any error raised by a rung's ``applies`` or ``usable``, counts as that
    rung failing (out of memory is not cached). With a GPU device, both raise ``RuntimeError``, as does
    a GPU of another kind than ``"rocm"`` asks for (errors
    from ``usable``, out-of-memory included, propagate). ``warn=False`` silences the selection
    warnings, for a caller that already logged them in the same run. ``_warn_cpu=False`` (private) silences
    only those of a CPU choice, which ``fit`` gives to its ``on_cpu_fallback``. ``_spherical`` (private): the
    run's spherical mode, the only one the default rungs' probes then train in (``fit`` passes it).
    """
    _backend.check_device(device)
    if device == "cpu" or (device == "auto" and float(n) * float(k) < gpu_threshold):
        return CPU
    env = detect_environment()
    gpu = device in _backend.GPU_DEVICES
    if gpu and env.gpu_available:
        problem = vendor_problem(device, env)
        if problem is not None:
            msg = f"device={device!r} was requested but {problem}"
            raise RuntimeError(msg)
    if not env.gpu_available:
        detail = no_gpu_detail(env)
        if gpu:
            msg = f"device={device!r} was requested but no usable GPU: {detail}"  # as no_gpu_message
            raise RuntimeError(msg)
        if warn and _warn_cpu:
            warn_unusable_gpu(env)
        return Backend("cpu", "cpu", fallback_code="no_gpu", fallback_reason=f"{detail}; used the CPU")
    token = _probe_modes.set((_spherical,)) if _spherical is not None else None
    try:
        return _first_usable_rung(device, env, gpu, rungs, warn, _warn_cpu)
    finally:
        if token is not None:
            _probe_modes.reset(token)


def _first_usable_rung(
    device: str, env: EnvInfo, gpu: bool, rungs: Sequence[GpuRung] | None, warn: bool, _warn_cpu: bool
) -> Backend:
    reasons: list[str] = []
    failed: dict[str, str] = {}
    oom: list[str] = []
    for rung in rungs if rungs is not None else default_rungs():
        applies = getattr(rung, "applies", None)
        try:
            if applies is not None and not applies(env):
                continue
            reason = rung.usable(env)
        except Exception as error:
            if device != "auto":
                raise
            if _is_out_of_memory(error):
                reason = f"probe ran out of GPU memory ({type(error).__name__}: {error})"
                oom.append(rung.name)
            else:  # a custom rung's gate failing: that rung is unusable, the next one is tried
                reason = f"raised {type(error).__name__}: {error}"
        if reason is None:
            return _gpu_choice(rung, env, reasons, failed, oom, warn)
        reasons.append(f"{rung.name}: {reason}")
        failed[rung.name] = reason
    detail = "; ".join(reasons) or "no GPU rung given"
    if gpu:
        msg = f"device={device!r} was requested but no GPU backend is usable: {detail}"
        raise RuntimeError(msg)
    text = f"no GPU backend usable: {detail}"
    if warn and _warn_cpu:
        _backend.warn_once("select:" + text, "%s; using the CPU backend", text)
    return Backend("cpu", "cpu", fallback_code="no_gpu_backend", fallback_reason=f"{text}; used the CPU")


def _install_hint(rung: GpuRung, env: EnvInfo, failed: dict[str, str]) -> str | None:
    """``Backend.hint``: emeans-rocm would give this AMD GPU more than the native rung that runs."""
    if rung.assignment_backend != "native" or not env.is_rocm or env.emeans_rocm:
        return None
    if ROCM_TRITON_RUNG not in failed or getattr(rung, "engine", None) == STOCK_ENGINE:
        return None  # the caller's rungs leave the Triton rung out: installing it would change nothing
    low, high = (".".join(map(str, version)) for version in _backend.EMEANS_ROCM_SUPPORTED)
    why = "is not installed"
    if _backend.emeans_rocm_usable():  # env is cached: the package arrived after it was read
        return (
            "emeans-rocm was installed after this process looked for it; restart the process to use its Triton kernels"
        )
    if _backend._find_spec("emeans_rocm"):
        version = _backend._dist_version("emeans-rocm")
        why = f"{version} is outside the supported range >={low},<{high}"
    return (
        f"emeans-rocm {why}, so this AMD GPU runs stock faiss e-means with PyTorch's native kernels; "
        "pip install 'emeans-core[rocm]' adds emeans-rocm's Triton kernels"
    )


def _gpu_choice(
    rung: GpuRung, env: EnvInfo, reasons: list[str], failed: dict[str, str], oom: list[str], warn: bool
) -> Backend:
    engine = getattr(rung, "engine", None)
    note = None
    if engine == STOCK_ENGINE and reasons:
        note = (
            f"no emeans-rocm GPU backend usable: {'; '.join(reasons)}; "
            f"using the stock faiss e-means engine on the GPU ({rung.name})"
        )
    elif rung.assignment_backend == "native" and env.is_rocm and env.emeans_rocm and ROCM_TRITON_RUNG in failed:
        note = (
            f"emeans-rocm is installed but its Triton rung failed the GPU probe ({failed[ROCM_TRITON_RUNG]}); "
            f"using native FP32 ({rung.name})"
        )
    if warn:
        if oom:
            _backend.warn_once(
                f"probe-oom:{','.join(oom)}:{rung.name}",
                "GPU probe ran out of memory on %s; using %s",
                ", ".join(oom),
                rung.name,
            )
        if note is not None:
            _backend.warn_once("select:" + note, "%s", note)
    return Backend(
        rung.name,
        env.device_name or "cuda",
        assignment_backend=rung.assignment_backend,
        engine=engine,
        fallback_reason=note,
        hint=_install_hint(rung, env, failed),
    )
