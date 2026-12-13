"""k-means++ seeding on the GPU: when it is used, what it falls back to, and that it seeds as the CPU does."""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import types
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from emeans_core import _backend, dedup, fit
from tests.conftest import blobs


class _Torch:
    """What ``on_gpu`` reads from torch once the rest is patched: the current device."""

    def __init__(self, device: int = 0) -> None:
        self.cuda = types.SimpleNamespace(current_device=lambda: device)


def _ready(monkeypatch: pytest.MonkeyPatch, *, free: int = 1 << 40, reduced: bool = False) -> None:
    monkeypatch.setattr(_backend, "fp32_matmul_reduced", lambda torch: reduced)
    monkeypatch.setattr(_backend, "_free_gpu_bytes", lambda torch: free)
    monkeypatch.setattr(_backend, "_seeded", threading.local())


def _need(x: np.ndarray, k: int) -> int:
    """Free memory the first GPU seeding of a process asks for."""
    reserved = _backend._SEEDING_WORKSPACE_BYTES + _backend._SEEDING_MARGIN_BYTES
    return _backend._seeding_bytes(len(x), x.shape[1], k) + reserved


def _offered(monkeypatch: pytest.MonkeyPatch, x: np.ndarray, k: int, **options: Any) -> bool:
    """Whether ``fit`` lets its GPU run seed on the GPU."""
    offers: list[bool] = []

    def fit_gpu(*args: Any, seed_on_gpu: Any, **kwargs: Any) -> None:
        offers.append(seed_on_gpu is not None)
        raise RuntimeError("stop here")

    monkeypatch.setattr(_backend, "_fit_gpu", fit_gpu)
    with pytest.raises(RuntimeError, match="stop here"):
        fit(x, k, spherical=True, device="gpu", **options)
    return offers == [True]


@pytest.mark.usefixtures("fake_gpu")
def test_fit_offers_gpu_seeding_from_the_threshold_up(monkeypatch: pytest.MonkeyPatch) -> None:
    x = blobs(10, 10)
    work = 100 * 10 * x.shape[1]
    monkeypatch.setattr(_backend, "KMEANS_PP_GPU_MIN_WORK", work)
    assert not _offered(monkeypatch, x, 10)  # 100 rows
    monkeypatch.setattr(_backend, "KMEANS_PP_GPU_MIN_ROWS", 101)
    assert not _offered(monkeypatch, x, 10)
    monkeypatch.setattr(_backend, "KMEANS_PP_GPU_MIN_ROWS", 100)
    assert _offered(monkeypatch, x, 10)
    assert not _offered(monkeypatch, x[:, :-1], 10)
    assert not _offered(monkeypatch, x, 9)
    assert not _offered(monkeypatch, x, 10, deterministic=True)
    assert not _offered(monkeypatch, x, 10, init="sample")
    assert not _offered(monkeypatch, x, 10, _init_centroids=x[:10])


@pytest.mark.parametrize(
    ("case", "message"),
    [
        ("no room", "it needs"),
        ("no room to train", "it needs"),
        ("fails", "HIP out of memory"),
        ("tf32", "reduced"),
        ("no estimate", "no estimate"),
    ],
)
def test_the_cpu_seeds_when_the_gpu_cannot(
    case: str, message: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    x = blobs(10, 10)
    need = _need(x, 10)
    _ready(monkeypatch, free=need - 1 if case == "no room" else 2 * need, reduced=case == "tf32")

    def on_gpu(*args: Any) -> np.ndarray:
        assert case == "fails"
        raise RuntimeError("HIP out of memory")

    monkeypatch.setattr(_backend, "kmeans_plusplus_gpu", on_gpu)
    seeds = _backend._KmeansPlusPlusSeeds(x, 10, 3)
    with caplog.at_level(logging.DEBUG, logger="emeans_core"):
        training = {"no room to train": 2 * need, "no estimate": None}.get(case, 0)
        seeds.on_gpu(_Torch(), 1.0, training)
    assert seeds.device is None
    assert np.array_equal(seeds(), _backend.kmeans_plusplus(x, 10, 3))
    assert seeds.device == "cpu"
    assert message in caplog.text
    assert max(r.levelno for r in caplog.records) <= logging.INFO


def test_gpu_seeds_are_kept_for_a_cpu_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    x = blobs(10, 10)
    _ready(monkeypatch, free=_need(x, 10))  # just enough
    monkeypatch.setattr(_backend, "kmeans_plusplus_gpu", lambda torch, x, k, seed: x[:k])
    monkeypatch.setattr(_backend, "kmeans_plusplus", lambda *args: pytest.fail("seeded twice"))
    seeds = _backend._KmeansPlusPlusSeeds(x, 10, 3)
    seeds.on_gpu(_Torch(), 1.0, 0)
    assert seeds.device == "gpu"
    assert np.array_equal(seeds(), x[:10])


@pytest.mark.parametrize("training", [0, 1 << 30], ids=["seeding", "training"])
def test_the_workspace_is_reserved_once(training: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """The first seeding takes it from the free memory for good: the next one asks for that much less."""
    x = blobs(10, 10)
    free = _need(x, 10) if not training else training + _need(x, 10) - _backend._seeding_bytes(len(x), x.shape[1], 10)
    _ready(monkeypatch, free=free)
    monkeypatch.setattr(_backend, "kmeans_plusplus_gpu", lambda torch, x, k, seed: x[:k])

    def device(free: int, gpu: int = 0) -> str | None:
        monkeypatch.setattr(_backend, "_free_gpu_bytes", lambda torch: free)
        seeds = _backend._KmeansPlusPlusSeeds(x, 10, 3)
        seeds.on_gpu(_Torch(gpu), 1.0, training)
        return seeds.device

    assert device(free - 1) is None  # refused: nothing was loaded, and the next one asks for as much
    assert device(free - 1) is None
    assert device(free) == "gpu"
    assert device(free - _backend._SEEDING_WORKSPACE_BYTES) == "gpu"
    assert device(free - _backend._SEEDING_WORKSPACE_BYTES - 1) is None
    # Another GPU, and another thread, have a workspace of their own.
    assert device(free - 1, gpu=1) is None
    assert device(free, gpu=1) == "gpu"
    with ThreadPoolExecutor(1) as pool:
        assert pool.submit(device, free - 1).result() is None
        assert pool.submit(device, free).result() == "gpu"
        assert pool.submit(device, free - _backend._SEEDING_WORKSPACE_BYTES).result() == "gpu"


def test_the_cpu_report_says_where_the_seeding_ran() -> None:
    x = blobs(10, 10)
    assert fit(x, 10, spherical=True, device="cpu").info["seeding_device"] == "cpu"
    assert fit(x, 10, spherical=True, device="cpu", init="sample").info["seeding_device"] is None


@pytest.mark.gpu
@pytest.mark.parametrize(("per_cluster", "clusters", "k"), [(50, 20, 1), (50, 20, 2), (50, 20, 20), (20, 50, 100)])
def test_gpu_seeding_picks_the_cpu_rows(per_cluster: int, clusters: int, k: int) -> None:
    import torch

    x = blobs(clusters, per_cluster, dim=64)
    for seed in range(3):
        got = _backend.kmeans_plusplus_gpu(torch, x, k, seed)
        assert got.dtype == np.float32 and got.flags.c_contiguous
        assert np.array_equal(got, _backend.kmeans_plusplus(x, k, seed))


@pytest.mark.gpu
@pytest.mark.parametrize("dtype", ["bfloat16", "float16"])
def test_gpu_seeding_ignores_the_callers_autocast(dtype: str) -> None:
    import torch

    x = np.random.default_rng(0).normal(size=(5000, 64)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    for seed in range(3):
        plain = _backend.kmeans_plusplus_gpu(torch, x, 50, seed)
        with torch.autocast("cuda", dtype=getattr(torch, dtype)):
            assert np.array_equal(_backend.kmeans_plusplus_gpu(torch, x, 50, seed), plain)


@pytest.mark.gpu
def test_gpu_seeding_reads_nothing_back_per_centre() -> None:
    """A wait for the GPU at each centre doubles the time of the seeding."""
    import torch

    x = blobs(20, 50, dim=64)
    _backend.kmeans_plusplus_gpu(torch, x, 2, 0)
    reads: list[int] = []
    for k in (2, 50):
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as profile:
            _backend.kmeans_plusplus_gpu(torch, x, k, 0)
        reads.append(sum(e.count for e in profile.key_averages() if e.key == "aten::_local_scalar_dense"))
    assert reads[0] == reads[1]


@pytest.mark.gpu
def test_gpu_seeding_with_fewer_distinct_rows_than_clusters() -> None:
    """Exact distances: once every distinct row is a centre, the remaining picks are the CPU's too."""
    import torch

    x = np.ascontiguousarray(np.tile(np.eye(8, 16, dtype=np.float32), (50, 1)))
    for seed in range(5):
        got = _backend.kmeans_plusplus_gpu(torch, x, 30, seed)
        assert len(np.unique(got, axis=0)) == 8
        assert np.array_equal(got, _backend.kmeans_plusplus(x, 30, seed))


@pytest.mark.gpu
def test_gpu_seeding_repeats_and_fits_its_memory_estimate() -> None:
    import torch

    x = np.random.default_rng(0).normal(size=(20_000, 64)).astype(np.float32)
    first = _backend.kmeans_plusplus_gpu(torch, x, 60, 1)  # the BLAS workspace torch keeps is not counted below
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    assert np.array_equal(first, _backend.kmeans_plusplus_gpu(torch, x, 60, 1))
    peak = torch.cuda.max_memory_allocated() - before
    assert peak <= _backend._seeding_bytes(20_000, 64, 60)
    assert torch.cuda.memory_allocated() == before


@pytest.mark.gpu
def test_what_the_first_gpu_seeding_keeps_is_counted() -> None:
    """In a fresh process: the BLAS library and kernels are loaded once, and stay."""
    code = """
import faiss, numpy as np, torch
from emeans_core import _backend
x = np.random.default_rng(0).normal(size=(10_000, 64)).astype(np.float32)
torch.zeros(1).cuda()
torch.cuda.empty_cache()
before = _backend._free_gpu_bytes(torch)
_backend.kmeans_plusplus_gpu(torch, x, 50, 0)
print(before - _backend._free_gpu_bytes(torch))
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert int(done.stdout) <= _backend._SEEDING_WORKSPACE_BYTES + _backend._SEEDING_MARGIN_BYTES


@pytest.mark.gpu
def test_identical_fits_seed_in_the_same_place_when_memory_is_short() -> None:
    """A fresh process with just enough free memory for the first seeding of each of two threads (the rest is
    hidden, not filled): the seeding never sends a fit to the CPU."""
    code = """
import threading
import faiss, numpy as np
from emeans_core import _backend, fit
x = np.random.default_rng(0).normal(size=(20_000, 128)).astype(np.float32)
_backend.KMEANS_PP_GPU_MIN_WORK = 1e6
free, on_gpu, hidden = _backend._free_gpu_bytes, _backend._KmeansPlusPlusSeeds.on_gpu, []
def short(self, torch, fraction, training):
    if not hidden:
        need = max(_backend._seeding_bytes(20_000, 128, 100), training or 0)
        need += _backend._SEEDING_WORKSPACE_BYTES + _backend._SEEDING_MARGIN_BYTES
        hidden.append(free(torch) - need - (1 << 20))
        _backend._free_gpu_bytes = lambda torch: free(torch) - hidden[0]
    on_gpu(self, torch, fraction, training)
_backend._KmeansPlusPlusSeeds.on_gpu = short
def fits():
    for _ in range(3):
        info = fit(x, 100, spherical=False, device="auto", init="k-means++").info
        print(info["seeding_device"], info["fallback_code"])
fits()
hidden.clear()
_backend._free_gpu_bytes = free
other = threading.Thread(target=fits)
other.start()
other.join()
"""
    done = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert done.stdout.splitlines() == ["gpu None"] * 6


@pytest.mark.gpu
def test_a_gpu_fit_seeds_on_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    x = blobs(100, 100, dim=64)
    assert fit(x, 100, spherical=True, device="gpu").info["seeding_device"] == "cpu"  # n * k * d = 6.4e7
    monkeypatch.setattr(_backend, "KMEANS_PP_GPU_MIN_WORK", 6.4e7)
    assert fit(x[:4999], 300, spherical=True, device="gpu").info["seeding_device"] == "cpu"  # too few rows
    out = fit(x, 100, spherical=True, device="gpu")
    assert (out.backend, out.info["init"], out.info["seeding_device"]) == ("gpu", "k-means++", "gpu")
    assert fit(x, 99, spherical=True, device="gpu").info["seeding_device"] == "cpu"
    assert fit(x, 100, spherical=True, device="cpu").info["seeding_device"] == "cpu"
    assert dedup(x, num_clusters=100, device="gpu").backend == "gpu"

    def broken(*args: Any) -> None:
        raise RuntimeError("HIP out of memory")

    monkeypatch.setattr(_backend, "kmeans_plusplus_gpu", broken)
    out = fit(x, 100, spherical=True, device="gpu")  # the CPU may not train, but it seeds
    assert (out.backend, out.info["seeding_device"], out.info["fallback_code"]) == ("gpu", "cpu", None)
