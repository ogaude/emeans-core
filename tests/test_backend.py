from __future__ import annotations

import logging
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from emeans_core import _backend, _select
from tests.conftest import blobs


def test_import_does_not_load_faiss_torch_or_emeans() -> None:
    code = (
        "import sys, emeans_core;"
        "bad=[m for m in sys.modules if m.split('.')[0] in ('faiss','torch','emeans_rocm','triton','sklearn')];"
        "print(','.join(bad))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == ""


def test_cpu_backend_loads_lazily_without_torch() -> None:
    code = (
        "import sys, numpy as np; from emeans_core import _backend;"
        "x=np.random.default_rng(0).standard_normal((50,8)).astype('float32');"
        "_backend.fit(x, 3, spherical=False, seed=1, device='cpu');"
        "print('torch' in sys.modules, 'faiss' in sys.modules)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False True"


def test_invalid_arguments() -> None:
    x = blobs(2, 3)
    with pytest.raises(ValueError, match="device"):
        _backend.fit(x, 2, spherical=True, seed=0, device="tpu")
    with pytest.raises(ValueError, match="precision"):
        _backend.fit(x, 2, spherical=True, seed=0, precision="int4")
    with pytest.raises(ValueError, match="init"):
        _backend.fit(x, 2, spherical=True, seed=0, init="magic")
    with pytest.raises(ValueError, match=r"k must be in \[1, n\]"):
        _backend.fit(x, 7, spherical=True, seed=0)


def test_cpu_low_precision_falls_back_to_fp32_with_one_warning(caplog: pytest.LogCaptureFixture) -> None:
    x = blobs(3, 10)
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        a = _backend.fit(x, 3, spherical=True, seed=0, device="cpu", precision="bf16")
        _backend.fit(x, 3, spherical=True, seed=0, device="cpu", precision="bf16")
    assert a.precision == "fp32" and a.backend == "cpu"
    assert caplog.text.count("not available on the CPU backend") == 1


def test_active_backend_logged_once(caplog: pytest.LogCaptureFixture) -> None:
    x = blobs(3, 10)
    with caplog.at_level(logging.INFO, logger="emeans_core"):
        for _ in range(3):
            _backend.fit(x, 3, spherical=True, seed=0, device="cpu")
    assert caplog.text.count("backend: CPU e-means") == 1


def test_cpu_is_bit_identical_for_a_seed() -> None:
    x = blobs(10, 50, spread=0.3, seed=4)
    for init in ("k-means++", "sample"):
        a = _backend.fit(x, 10, spherical=True, seed=7, device="cpu", init=init)
        b = _backend.fit(x, 10, spherical=True, seed=7, device="cpu", init=init)
        assert np.array_equal(a.centroids, b.centroids) and np.array_equal(a.labels, b.labels)


def test_thread_safe_concurrent_fits() -> None:
    _backend.reset_backend_cache()
    x = blobs(6, 40, spread=0.3, seed=2)
    with ThreadPoolExecutor(8) as pool:
        results = list(pool.map(lambda _: _backend.fit(x, 6, spherical=True, seed=3, device="cpu"), range(16)))
    assert all(np.array_equal(r.centroids, results[0].centroids) for r in results)


def test_cuda_without_gpu_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_backend, "gpu_available", lambda: False)
    with pytest.raises(RuntimeError, match="no usable GPU"):
        _backend.fit(blobs(2, 3), 2, spherical=True, seed=0, device="gpu")


def _kind(n: int, k: int, threshold: float) -> str:
    return _select.select_backend(device="auto", n=n, k=k, gpu_threshold=threshold, warn=False).kind


@pytest.mark.usefixtures("fake_gpu")
def test_auto_uses_cpu_below_threshold() -> None:
    assert _kind(100, 5, 1e10) == "cpu"
    assert _kind(10**6, 10**4, 1e10) == "gpu"


@pytest.mark.usefixtures("fake_gpu")
def test_default_threshold_keeps_retrieval_sizes_on_cpu() -> None:
    threshold = _backend.DEFAULT_GPU_THRESHOLD
    # A rerank of 100 candidates into 10 clusters stays on the CPU, where it is faster.
    assert _kind(100, 10, threshold) == "cpu"
    # 10k documents blocked into sqrt(n) = 100 clusters reach the GPU.
    assert _kind(10_000, 100, threshold) == "gpu"


@pytest.mark.usefixtures("fake_gpu")
def test_auto_falls_back_to_cpu_when_gpu_fit_fails(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:

    def broken(*args, **kwargs):
        raise RuntimeError("HIP error: invalid device function")

    monkeypatch.setattr(_backend, "_fit_gpu", broken)
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        out = _backend.fit(blobs(2, 3), 2, spherical=True, seed=0, device="auto", gpu_threshold=0)
    assert out.backend == "cpu"
    assert "falling back to the CPU backend" in caplog.text
    with pytest.raises(RuntimeError, match="HIP error"):
        _backend.fit(blobs(2, 3), 2, spherical=True, seed=0, device="gpu")


def test_emeans_rocm_version_range(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_backend, "_find_spec", lambda name: True)
    for version, ok in [
        ("0.2.11", True),
        ("0.2.5", True),
        ("0.2.4", False),
        ("0.3.0", False),
        ("0.3", False),
        ("0.3rc1", False),
        ("0.3.dev0", False),
        ("0.3.0.dev0", False),
        ("0.2.13rc1", True),
    ]:
        monkeypatch.setattr(_backend, "_dist_version", lambda name, v=version: v)
        assert _backend.emeans_rocm_usable() is ok


def test_kmeans_plusplus_spreads_centres() -> None:
    x = blobs(5, 20, spread=0.02, seed=1)
    centres = _backend.kmeans_plusplus(x, 5, seed=0)
    owners = {int(np.argmax(x @ c)) // 20 for c in centres}
    assert owners == {0, 1, 2, 3, 4}


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16"])
def test_gpu_matches_cpu_within_tolerance(precision: str) -> None:
    """GPU results are not guaranteed bit-identical to CPU: compare partitions (ARI) instead."""
    if not _backend.gpu_available():
        pytest.skip("no GPU visible to torch")
    x = blobs(16, 200, dim=64, spread=0.2, seed=0)
    cpu = _backend.fit(x, 16, spherical=True, seed=1, device="cpu")
    gpu = _backend.fit(x, 16, spherical=True, seed=1, device="gpu", precision=precision)
    assert gpu.backend == "gpu"
    assert adjusted_rand_score(cpu.labels, gpu.labels) >= 0.9


@pytest.mark.gpu
def test_gpu_deterministic_mode_repeats() -> None:
    if not _backend.gpu_available():
        pytest.skip("no GPU visible to torch")
    x = blobs(32, 500, dim=128, spread=0.3, seed=1)
    runs = [_backend.fit(x, 32, spherical=True, seed=5, device="gpu", deterministic=True) for _ in range(2)]
    assert np.array_equal(runs[0].labels, runs[1].labels)


def test_small_cpu_fits_restore_thread_count() -> None:
    faiss = _backend.faiss_module()
    before = faiss.omp_get_max_threads()
    _backend.fit(blobs(3, 10), 3, spherical=True, seed=0, device="cpu")
    assert faiss.omp_get_max_threads() == before


def test_deterministic_context_restores_state_and_sets_cublas(monkeypatch: pytest.MonkeyPatch) -> None:
    import os
    import types

    calls: list[tuple[bool, bool]] = []
    state = {"on": False, "warn": True}

    def use(flag: bool, warn_only: bool = False) -> None:
        calls.append((flag, warn_only))
        state["on"], state["warn"] = flag, warn_only

    fake = types.SimpleNamespace(
        version=types.SimpleNamespace(hip=None),
        are_deterministic_algorithms_enabled=lambda: state["on"],
        is_deterministic_algorithms_warn_only_enabled=lambda: state["warn"],
        use_deterministic_algorithms=use,
    )
    monkeypatch.delenv("CUBLAS_WORKSPACE_CONFIG", raising=False)
    with _backend._deterministic(fake, True):
        assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
        assert state["on"] is True
        assert _backend._lock.acquire(blocking=False)  # the engine lock stays free for other fits
        _backend._lock.release()
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    assert calls[-1] == (False, True)


class _Raises:
    """A torch-like object whose legacy getters raise, as torch >= 2.9 does once the new flags are set."""

    def __init__(self, **values: object) -> None:
        self.__dict__.update(values)

    def __getattr__(self, name: str) -> object:
        if name == "fp32_precision":  # torch < 2.9: the flag does not exist
            raise AttributeError(name)
        msg = f"mix of the legacy and new APIs ({name})"
        raise RuntimeError(msg)


def _fake_torch(
    *, matmul_new: str | None, global_new: str | None, legacy: str | None, allow_tf32: bool | None
) -> object:
    """``None`` for a legacy value means its getter raises; ``None`` for a new flag means torch < 2.9."""
    matmul_values: dict[str, object] = {} if matmul_new is None else {"fp32_precision": matmul_new}
    if allow_tf32 is not None:
        matmul_values["allow_tf32"] = allow_tf32
    matmul = _Raises(**matmul_values)
    backends_values: dict[str, object] = {"cuda": type("cuda", (), {"matmul": matmul})()}
    if global_new is not None:
        backends_values["fp32_precision"] = global_new

    def getter() -> str:
        if legacy is None:
            msg = "PyTorch is checking the matmul precision without a specific backend name"
            raise RuntimeError(msg)
        return legacy

    backends = type("backends", (), backends_values)()
    return type("torch", (), {"backends": backends, "get_float32_matmul_precision": staticmethod(getter)})()


@pytest.mark.parametrize(
    ("matmul_new", "global_new", "legacy", "allow_tf32", "reduced"),
    [
        # torch < 2.9: legacy getters only
        (None, None, "highest", False, False),
        (None, None, "high", True, True),
        (None, None, "highest", True, True),
        # torch >= 2.9, nothing set
        ("none", "none", "highest", False, False),
        # the new flags, which make the legacy getters raise (states read from torch 2.14)
        ("tf32", "tf32", None, None, True),  # torch.backends.fp32_precision = "tf32"
        ("tf32", "none", None, None, True),  # torch.backends.cuda.matmul.fp32_precision = "tf32"
        ("none", "tf32", None, None, True),  # matmul inherits the global setting
        ("ieee", "tf32", None, False, False),  # global tf32, matmul forced back to IEEE
        ("ieee", "none", "high", None, True),  # legacy "high", then matmul IEEE: conflicting, so verify
        ("ieee", "none", "highest", False, False),
        # nothing readable says IEEE
        ("none", "none", None, None, True),
    ],
)
def test_fp32_matmul_reduced(
    matmul_new: str | None, global_new: str | None, legacy: str | None, allow_tf32: bool | None, reduced: bool
) -> None:
    torch = _fake_torch(matmul_new=matmul_new, global_new=global_new, legacy=legacy, allow_tf32=allow_tf32)
    assert _backend.fp32_matmul_reduced(torch) is reduced


def test_emeans_core_imports_faiss_before_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch imported before faiss slows faiss CPU fits: emeans-core's own import loads faiss first."""
    imported: list[str] = []

    def record(name: str) -> object:
        imported.append(name)
        return object()

    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.setattr(_backend.importlib, "import_module", record)
    _backend.reset_backend_cache()
    _backend._torch()
    assert imported == ["faiss", "torch"]
    _backend.reset_backend_cache()
    imported.clear()
    monkeypatch.setitem(sys.modules, "torch", object())  # the application loaded torch already
    _backend._torch()
    assert imported == ["torch"]  # nothing to gain from faiss now
    _backend.reset_backend_cache()


_ORDER_SCRIPT = """
import hashlib, sys, warnings
import numpy as np
from emeans_core import _backend
warnings.simplefilter("ignore")
x = np.random.default_rng(0).standard_normal((100_000, 384)).astype(np.float32)
x /= np.linalg.norm(x, axis=1, keepdims=True)
if sys.argv[1] == "gpu-first":
    _backend.fit(x[:20_000], 141, spherical=True, seed=1, device="gpu")  # emeans-core loads torch
fit = _backend.fit(x, 316, spherical=True, seed=1234, device="cpu")
print(hashlib.sha256(fit.centroids.tobytes()).hexdigest())
"""


@pytest.mark.gpu
def test_cpu_fits_after_emeans_core_loads_torch_match_a_torch_free_process() -> None:
    """With torch loaded before faiss, faiss's threads summed in another order and multithreaded CPU
    fits gave other centroids (seen at this size with 0.2.0's earlier import order)."""
    runs = [
        subprocess.run([sys.executable, "-c", _ORDER_SCRIPT, mode], capture_output=True, text=True, check=True)
        for mode in ("none", "gpu-first")
    ]
    assert runs[0].stdout.strip() == runs[1].stdout.strip()
