"""GPU memory of the duplicate check: budget, fallback codes and release (no GPU: torch is simulated)."""

from __future__ import annotations

import types
from typing import Any

import numpy as np
import pytest

from emeans_core import GpuMemoryError, ReferenceVectors, _backend, _blocks, _dedup_core, dedup
from tests.conftest import blobs

GIB = 1 << 30
GROUPINGS = ["leader", "components"]


class _Gpu:
    """What the simulated GPU saw: checks started, and calls to ``empty_cache``."""

    def __init__(self) -> None:
        self.started = 0
        self.emptied = 0
        self.free = 100 * GIB
        self.error: Exception | None = None

    def empty_cache(self) -> None:
        self.emptied += 1

    def start(self) -> None:
        self.started += 1
        if self.error is not None:
            raise self.error


@pytest.fixture
def gpu(monkeypatch: pytest.MonkeyPatch, fake_gpu: None) -> _Gpu:
    """A GPU whose duplicate checks run the CPU code, so a check that "ran on the GPU" gives its answer."""
    state = _Gpu()
    cuda = types.SimpleNamespace(
        mem_get_info=lambda: (state.free, 200 * GIB),
        memory_reserved=lambda: 0,
        memory_allocated=lambda: 0,
        empty_cache=state.empty_cache,
    )
    monkeypatch.setattr(_backend, "_torch", lambda: types.SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(_backend, "fp32_matmul_reduced", lambda torch: False)

    class Sims(_dedup_core._GpuSims):
        def __init__(self, x: np.ndarray) -> None:
            state.start()
            self.verify = False

    candidate_pass = _dedup_core._candidate_pass
    monkeypatch.setattr(_dedup_core, "_GpuSims", Sims)
    monkeypatch.setattr(_dedup_core, "_candidate_pass", lambda *args: candidate_pass(*args[:-1], None))

    class Blocks(_blocks.BlockSimilarities):
        def __init__(self, x: np.ndarray, threshold: float, *, device: str = "cpu") -> None:
            if device == "gpu":
                state.start()
            super().__init__(x, threshold)

    monkeypatch.setattr(_blocks, "BlockSimilarities", Blocks)
    return state


def _same(report: Any, x: np.ndarray, **kwargs: Any) -> None:
    expected = dedup(x, threshold=0.9, device="cpu", **kwargs)
    assert report.kept == expected.kept
    assert report.drops == expected.drops


@pytest.mark.parametrize("grouping", GROUPINGS)
def test_a_gpu_check_releases_its_memory(gpu: _Gpu, grouping: str) -> None:
    x = blobs(4, 30)
    report = dedup(x, threshold=0.9, exact=True, device="gpu", grouping=grouping)
    assert (gpu.started, gpu.emptied) == (1, 1)
    assert report.info["check_device"] == "gpu"
    assert "check_fallback_code" not in report.info
    assert "check_fallback_reason" not in report.info
    _same(report, x, exact=True, grouping=grouping)
    assert gpu.emptied == 1  # a CPU check leaves the GPU alone


def test_memory_is_released_once_for_all_types(gpu: _Gpu) -> None:
    x = blobs(4, 30)
    dedup(x, threshold=0.9, exact=True, device="gpu", types=["a", "b", "c"] * 40)
    assert (gpu.started, gpu.emptied) == (3, 1)


@pytest.mark.parametrize("grouping", GROUPINGS)
@pytest.mark.parametrize(
    ("error", "code"),
    [(RuntimeError("HIP out of memory"), "gpu_memory"), (RuntimeError("GPU lost"), "gpu_error")],
)
def test_a_failed_check_has_a_code(gpu: _Gpu, grouping: str, error: Exception, code: str) -> None:
    gpu.error = error
    x = blobs(4, 30)
    # A strict budget is about the estimate: a check that fails once started still goes to the CPU.
    report = dedup(x, threshold=0.9, exact=True, device="gpu", grouping=grouping, gpu_memory_strict=True)
    assert report.info["check_device"] == "cpu"
    assert report.info["check_fallback_code"] == code
    assert str(error) in report.info["check_fallback_reason"]
    assert gpu.emptied >= 1
    _same(report, x, exact=True, grouping=grouping)


def test_torch_out_of_memory_error_is_a_memory_code(monkeypatch: pytest.MonkeyPatch) -> None:
    class OutOfMemoryError(RuntimeError):
        pass

    monkeypatch.setitem(__import__("sys").modules, "torch", types.SimpleNamespace(OutOfMemoryError=OutOfMemoryError))
    assert _backend.check_error_code(OutOfMemoryError("allocation failed")) == "gpu_memory"
    assert _backend.check_error_code(RuntimeError("allocation failed")) == "gpu_error"


@pytest.mark.parametrize("grouping", GROUPINGS)
@pytest.mark.parametrize("options", [{"device": "auto", "gpu_threshold": 0}, {"device": "gpu", "cpu_fallback": True}])
def test_over_budget_goes_to_the_cpu_when_allowed(gpu: _Gpu, grouping: str, options: dict[str, Any]) -> None:
    gpu.free = 1 << 20
    x = blobs(4, 30)
    report = dedup(x, threshold=0.9, exact=True, grouping=grouping, gpu_memory_strict=True, **options)
    assert gpu.started == 0
    assert report.info["check_device"] == "cpu"
    assert report.info["check_fallback_code"] == "gpu_memory"
    assert "the duplicate check" in report.info["check_fallback_reason"]
    _same(report, x, exact=True, grouping=grouping)


@pytest.mark.parametrize("grouping", GROUPINGS)
def test_over_budget_raises_only_when_strict(gpu: _Gpu, grouping: str) -> None:
    x = blobs(4, 30)
    gpu.free = 1 << 20
    with pytest.raises(GpuMemoryError, match="the duplicate check") as raised:
        dedup(x, threshold=0.9, exact=True, device="gpu", grouping=grouping, gpu_memory_strict=True)
    assert gpu.started == 0
    assert raised.value.estimate_bytes > raised.value.limit_bytes == 1 << 20
    report = dedup(x, threshold=0.9, exact=True, device="gpu", grouping=grouping)
    assert gpu.started == 1
    assert report.info["check_device"] == "gpu"


def test_the_fraction_scales_the_budget(gpu: _Gpu) -> None:
    x = blobs(4, 30)
    gpu.free = GIB
    options: dict[str, Any] = {"threshold": 0.9, "exact": True, "device": "gpu", "gpu_memory_strict": True}
    dedup(x, **options)
    with pytest.raises(GpuMemoryError) as raised:
        dedup(x, gpu_memory_fraction=0.01, **options)
    assert raised.value.limit_bytes == int(0.01 * GIB)


def test_an_unknown_free_memory_never_stops_a_check(gpu: _Gpu, monkeypatch: pytest.MonkeyPatch) -> None:
    def unknown(torch: Any) -> int:
        raise RuntimeError("no figure")

    monkeypatch.setattr(_backend, "_free_gpu_bytes", unknown)
    report = dedup(blobs(4, 30), threshold=0.9, exact=True, device="gpu", gpu_memory_strict=True)
    assert report.info["check_device"] == "gpu"


def test_a_lookup_over_budget_sends_the_check_to_the_cpu(gpu: _Gpu, monkeypatch: pytest.MonkeyPatch) -> None:
    import dataclasses

    x = blobs(8, 40)
    real_fit = _backend.fit

    def on_gpu(*args: Any, **kwargs: Any) -> Any:  # a CPU clustering reported as a GPU one
        return dataclasses.replace(real_fit(*args, **{**kwargs, "device": "cpu"}), backend="gpu")

    monkeypatch.setattr(_backend, "fit", on_gpu)
    gpu.free = 1 << 20
    report = dedup(x, threshold=0.9, num_clusters=8, device="auto")
    assert gpu.started == 0
    assert report.info["check_device"] == "cpu"
    assert report.info["check_fallback_code"] == "gpu_memory"
    assert "the neighbour-cluster lookup" in report.info["check_fallback_reason"]
    with pytest.raises(GpuMemoryError, match="neighbour-cluster lookup"):
        dedup(x, threshold=0.9, num_clusters=8, device="gpu", gpu_memory_strict=True)


def test_the_pair_bound_covers_every_packed_group() -> None:
    d, limit = 8, 4096
    rng = np.random.default_rng(0)
    torch = types.SimpleNamespace(cuda=types.SimpleNamespace(mem_get_info=lambda: (GIB, GIB)))
    x = np.zeros((2000, d), dtype=np.float32)
    for count in (1, 3, 60):
        sizes = rng.integers(1, 60, (count, 2))
        v = [(np.arange(a),) for a, _ in sizes]
        h = [(np.arange(b),) for _, b in sizes]
        bound = _blocks._pairs_bytes(torch, x, v, h, limit) - x.nbytes - _blocks._GPU_FIXED_BYTES
        for vi, hi in _blocks._pack(v, h, d, limit):
            assert bound >= 4 * (vi.size + hi.size) * d + _blocks._CELL_BYTES * len(vi) * vi.shape[1] * hi.shape[1]


@pytest.mark.gpu
@pytest.mark.parametrize("grouping", GROUPINGS)
@pytest.mark.parametrize("pile", [False, True])
def test_real_check_stays_within_its_bound_and_is_released(
    monkeypatch: pytest.MonkeyPatch, grouping: str, pile: bool
) -> None:
    import torch

    # 20,000 rows: full blocks and tiles (4096 x 8192), where a pile needs the most per cell.
    x = blobs(1, 20_000, dim=384, spread=1e-4) if pile else blobs(20_000, 1, dim=384)
    reference = ReferenceVectors(blobs(8_000, 1, dim=384, seed=1), [str(i) for i in range(8_000)])
    bounds: list[int] = []
    refusal = _backend.check_memory_refusal

    def recorded(step: str, need: Any, budget: Any, *op: str) -> str | None:
        bounds.append(need(torch))
        return refusal(step, need, budget)

    monkeypatch.setattr(_backend, "check_memory_refusal", recorded)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    warm = torch.ones(4096, 384, device="cuda")
    warm = warm @ warm.T  # torch keeps a workspace for matrix products (80 MiB on ROCm): not the check's to free
    del warm
    torch.cuda.empty_cache()
    reserved = torch.cuda.memory_reserved()
    torch.cuda.reset_peak_memory_stats()
    report = dedup(x, threshold=0.95, exact=True, device="gpu", grouping=grouping, reference=reference)
    assert report.info["check_device"] == "gpu"
    assert torch.cuda.max_memory_allocated() - before <= max(bounds)
    assert torch.cuda.memory_reserved() <= reserved


@pytest.mark.gpu
@pytest.mark.parametrize("reduced", [False, True])
@pytest.mark.parametrize(("n", "d", "k"), [(40_000, 384, 200), (40_000, 64, 20_000), (3_000, 2048, 1_000)])
def test_real_lookup_stays_within_its_bound(
    monkeypatch: pytest.MonkeyPatch, reduced: bool, n: int, d: int, k: int
) -> None:
    import torch

    monkeypatch.setattr(_backend, "fp32_matmul_reduced", lambda torch: reduced)
    x = blobs(n, 1, dim=d)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    _backend.nearest_centroids(x, x[:k], 3, backend="gpu")
    peak = torch.cuda.max_memory_allocated() - before
    assert 0 < peak <= _backend.lookup_bytes(torch, n, d, k, 3)
