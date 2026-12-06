"""The run report (``FitOutput.info``), fallback control and the fit options added in 0.2.0."""

from __future__ import annotations

import logging
import threading
from typing import Any

import numpy as np
import pytest

from emeans_core import _backend, _dedup_core, _select, dedup, fit
from tests.conftest import blobs, near_duplicates


def _broken_gpu(*args: object, **kwargs: object) -> None:
    raise RuntimeError("HIP error: invalid device function")


def test_cpu_report_has_every_key() -> None:
    x = blobs(4, 50, dim=16)
    out = fit(x, 4, spherical=True, device="cpu")
    assert set(out.info) == set(_backend.INFO_KEYS)
    info = out.info
    assert info["backend_detail"] == "cpu"
    assert info["device_name"] == "cpu"
    assert info["assignment_backend"] == "faiss"
    assert info["n_train"] == 200
    assert info["unused_threshold"] == 0.1
    assert info["fallback_code"] is None
    assert info["fallback_reason"] is None
    assert info["transfer_ns"] is None
    assert info["torch_version"] is None
    assert info["emeans_rocm_version"] is None
    assert info["train_ns"] > 0
    assert info["assign_ns"] > 0
    assert info["faiss_version"]
    assert isinstance(info["recipe"], dict)
    assert info["recipe"]["unused_threshold"] == 0.1
    assert isinstance(info["alpha0"], float)
    assert isinstance(info["n_splits"], int)
    assert isinstance(info["imbalance"], float)
    assert info["init"] == "k-means++"


@pytest.mark.gpu
def test_gpu_report_has_every_key() -> None:
    x = blobs(8, 100, dim=32, spread=0.2)
    out = fit(x, 8, spherical=True, device="gpu")
    assert set(out.info) == set(_backend.INFO_KEYS)
    info = out.info
    assert out.backend == "gpu"
    assert info["backend_detail"].startswith("gpu-")
    assert info["device_name"] not in (None, "cpu")
    assert info["torch_version"]
    assert info["transfer_ns"] is not None
    assert info["assign_ns"] > 0
    assert info["fallback_code"] is None


@pytest.mark.usefixtures("fake_gpu")
def test_auto_fallback_is_reported(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(_backend, "_fit_gpu", _broken_gpu)
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        out = fit(blobs(2, 3), 2, spherical=True, device="auto", gpu_threshold=0)
    assert out.backend == "cpu"
    assert out.info["fallback_code"] == "gpu_error"
    assert "RuntimeError: HIP error: invalid device function" in out.info["fallback_reason"]
    assert "falling back to the CPU backend" in caplog.text


@pytest.mark.usefixtures("fake_gpu")
def test_gpu_error_fallback_keeps_the_estimate_and_names_the_rung(monkeypatch: pytest.MonkeyPatch) -> None:
    def estimate_then_fail(*args: object, **kwargs: Any) -> None:
        kwargs["attempt"]["memory_estimate"] = 1234
        raise RuntimeError("HIP error: invalid device function")

    monkeypatch.setattr(_backend, "_fit_gpu", estimate_then_fail)
    out = fit(blobs(2, 3), 2, spherical=True, device="auto", gpu_threshold=0)
    assert out.info["fallback_code"] == "gpu_error"
    assert out.info["memory_estimate_bytes"] == 1234  # the GPU was tried: its estimate is kept
    assert "failed on rung" in out.info["fallback_reason"]


@pytest.mark.usefixtures("fake_gpu")
def test_cpu_fallback_false_raises_in_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_backend, "_fit_gpu", _broken_gpu)
    with pytest.raises(RuntimeError, match="HIP error"):
        fit(blobs(2, 3), 2, spherical=True, device="auto", gpu_threshold=0, cpu_fallback=False)


@pytest.mark.usefixtures("fake_gpu")
def test_cpu_fallback_true_allows_cuda_to_fall_back(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_backend, "_fit_gpu", _broken_gpu)
    out = fit(blobs(2, 3), 2, spherical=True, device="gpu", cpu_fallback=True)
    assert out.info["fallback_code"] == "gpu_error"
    with pytest.raises(RuntimeError, match="HIP error"):  # the default for a GPU device stays: raise
        fit(blobs(2, 3), 2, spherical=True, device="gpu")


def test_missing_gpu_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_backend, "gpu_available", lambda: False)
    x = blobs(2, 3)
    above = fit(x, 2, spherical=True, device="auto", gpu_threshold=0)
    assert above.info["fallback_code"] == "no_gpu"
    assert above.info["fallback_reason"].endswith("used the CPU")
    below = fit(x, 2, spherical=True, device="auto", gpu_threshold=1e9)  # never meant for a GPU
    assert below.info["fallback_code"] is None
    cuda = fit(x, 2, spherical=True, device="gpu", cpu_fallback=True)
    assert cuda.info["fallback_code"] == "no_gpu"
    with pytest.raises(RuntimeError, match="no usable GPU"):
        fit(x, 2, spherical=True, device="gpu")


def test_unused_threshold() -> None:
    x = blobs(4, 50, dim=16)
    off = fit(x, 4, spherical=True, device="cpu", unused_threshold=0)
    assert off.info["unused_threshold"] == 0.0
    assert off.info["recipe"]["unused_threshold"] == 0.0
    custom = fit(x, 4, spherical=True, device="cpu", unused_threshold=0.25)
    assert custom.info["recipe"]["unused_threshold"] == 0.25
    low_d = fit(blobs(2, 20, dim=2), 2, spherical=True, device="cpu")
    assert low_d.info["unused_threshold"] == 0.0  # the default rule: no revival for d <= 2
    for bad in (-0.1, 1.0, 1.5):
        with pytest.raises(ValueError, match="unused_threshold must be in"):
            fit(x, 4, spherical=True, device="cpu", unused_threshold=bad)


def test_max_points_per_centroid_trains_on_a_subset() -> None:
    x = blobs(5, 200, dim=16)
    out = fit(x, 5, spherical=True, device="cpu", max_points_per_centroid=40)
    assert out.info["n_train"] == 200
    assert out.labels.shape == (1000,)  # every row is still labelled
    full = fit(x, 5, spherical=True, device="cpu", max_points_per_centroid=1000)
    assert full.info["n_train"] == 1000
    for bad in (0, -1, 2.5, True):
        with pytest.raises(ValueError, match="max_points_per_centroid"):
            fit(x, 5, spherical=True, device="cpu", max_points_per_centroid=bad)  # type: ignore[arg-type]


def test_init_centroids_hook() -> None:
    x = blobs(6, 40, dim=16)
    seeds = _backend.kmeans_plusplus(x, 6, 3)
    given = fit(x, 6, spherical=True, device="cpu", seed=3, _init_centroids=seeds)
    assert given.info["init"] == "given"
    kpp = fit(x, 6, spherical=True, device="cpu", seed=3, init="k-means++")
    assert np.array_equal(given.centroids, kpp.centroids)  # same starting point, same run
    assert np.array_equal(given.labels, kpp.labels)
    with pytest.raises(ValueError, match="_init_centroids"):
        fit(x, 6, spherical=True, device="cpu", _init_centroids=seeds[:5])
    bad = seeds.copy()
    bad[0, 0] = np.nan
    with pytest.raises(ValueError, match="_init_centroids"):
        fit(x, 6, spherical=True, device="cpu", _init_centroids=bad)


@pytest.mark.usefixtures("fake_gpu")
def test_dedup_passes_the_options_and_reports_fallbacks(monkeypatch: pytest.MonkeyPatch) -> None:
    x, _ = near_duplicates(600, 0.3, dim=16, noise=0.1, seed=0)
    report = dedup(x, num_clusters=10, device="cpu", unused_threshold=0.2)
    assert report.info["unused_threshold"] == 0.2
    assert report.info["fallback_code"] is None
    with pytest.raises(ValueError, match="unused_threshold must be in"):
        dedup(x, num_clusters=10, device="cpu", unused_threshold=1.0)
    monkeypatch.setattr(_backend, "_fit_gpu", _broken_gpu)
    fallen = dedup(x, num_clusters=10, device="auto", gpu_threshold=0)
    assert fallen.info["fallback_code"] == "gpu_error"
    with pytest.raises(RuntimeError, match="HIP error"):
        dedup(x, num_clusters=10, device="auto", gpu_threshold=0, cpu_fallback=False)


@pytest.mark.usefixtures("fake_gpu")
def test_dedup_resplit_fallback_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first fit stays on the CPU (below the threshold); a re-split crosses it and falls back."""
    x, _ = near_duplicates(600, 0.3, dim=16, noise=0.1, seed=0)
    monkeypatch.setattr(_backend, "_fit_gpu", _broken_gpu)
    calls: list[int] = []
    select = _select.select_backend

    def first_on_cpu(**kwargs: Any) -> _select.Backend:
        calls.append(kwargs["n"])
        return _select.CPU if len(calls) == 1 else select(**{**kwargs, "gpu_threshold": 0})

    monkeypatch.setattr(_select, "select_backend", first_on_cpu)
    report = dedup(x, num_clusters=2, max_cluster_size=200, device="auto")
    assert report.info["resplits"] >= 1
    assert report.info["fallback_code"] == "gpu_error"


def test_dedup_check_fallback_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def no_gpu_sims(self: object, x: np.ndarray) -> None:
        raise RuntimeError("HIP out of memory")

    monkeypatch.setattr(_dedup_core._GpuSims, "__init__", no_gpu_sims)
    x, _ = near_duplicates(300, 0.3, dim=16, noise=0.1, seed=1)
    notes: dict[str, object] = {}
    order = np.arange(len(x))
    probes = np.zeros((len(x), 1), dtype=np.int64)
    gpu = _dedup_core.leader_dedup(x, order, probes, 0.9, device="gpu", notes=notes)
    cpu = _dedup_core.leader_dedup(x, order, probes, 0.9, device="cpu")
    assert notes["check_fallback_reason"] == "GPU duplicate check failed (RuntimeError: HIP out of memory)"
    assert np.array_equal(gpu[0], cpu[0])


@pytest.mark.gpu
def test_deterministic_fits_in_threads_restore_the_torch_setting() -> None:
    import torch

    before = torch.are_deterministic_algorithms_enabled()
    x = blobs(8, 200, dim=32, spread=0.2)
    errors: list[BaseException] = []

    def run() -> None:
        try:
            fit(x, 8, spherical=True, device="gpu", deterministic=True)
        except BaseException as error:  # pragma: no cover - reported below
            errors.append(error)

    threads = [threading.Thread(target=run) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert not errors
    assert torch.are_deterministic_algorithms_enabled() == before


class _EstimatingEngine:
    """A GPU engine module that only answers memory_estimate (the fit stops before training)."""

    def __init__(self, estimate: int) -> None:
        self.estimate = estimate
        self.calls = 0

    def memory_estimate(self, em: object, n: int, dtype: object, device: str) -> int:
        self.calls += 1
        return self.estimate


def _memory_check(
    estimate: int, free: int, fraction: float, allow_cpu: bool, mpc: int | None = None, cached: int = 0
) -> int | None:
    torch = type("torch", (), {"float16": "f16", "float32": "f32"})()
    torch.cuda = type(
        "cuda",
        (),
        {
            "mem_get_info": staticmethod(lambda: (free, 2 * free)),
            "memory_reserved": staticmethod(lambda: 100 + cached),
            "memory_allocated": staticmethod(lambda: 100),
        },
    )()
    engine = _EstimatingEngine(estimate)
    return _backend._memory_check(
        engine, torch, object(), n=1000, k=10, precision="fp32", budget=(fraction, allow_cpu), mpc=mpc
    )


def test_memory_check_within_budget_reports_the_estimate() -> None:
    assert _memory_check(estimate=400, free=1000, fraction=1.0, allow_cpu=True) == 400
    assert _memory_check(estimate=400, free=1000, fraction=0.5, allow_cpu=True) == 400


def test_memory_check_over_budget_refuses_only_when_the_cpu_is_allowed(caplog: pytest.LogCaptureFixture) -> None:
    with pytest.raises(_backend._GpuMemoryRefused) as refused:
        _memory_check(estimate=600, free=1000, fraction=0.5, allow_cpu=True)
    assert refused.value.estimate == 600
    assert "exceeds 0.5 of free GPU memory" in refused.value.reason
    with caplog.at_level(logging.INFO, logger="emeans_core"):
        assert _memory_check(estimate=600, free=1000, fraction=0.5, allow_cpu=False) == 600
    assert "training on the GPU anyway" in caplog.text


def test_memory_check_counts_memory_torch_holds_unused() -> None:
    # Memory torch's allocator reserved but no longer uses (an embedding model ran before) is
    # reusable by training although the driver does not report it free.
    assert _memory_check(estimate=600, free=500, fraction=1.0, allow_cpu=True, cached=200) == 600
    with pytest.raises(_backend._GpuMemoryRefused):
        _memory_check(estimate=600, free=500, fraction=1.0, allow_cpu=True, cached=0)


def test_memory_check_is_skipped_without_an_estimate_or_on_a_subset() -> None:
    assert _memory_check(estimate=10**12, free=1000, fraction=1.0, allow_cpu=True, mpc=50) is None  # subset
    torch = type("torch", (), {"float32": "f32"})()
    assert (
        _backend._memory_check(object(), torch, object(), n=10, k=2, precision="fp32", budget=(1.0, True), mpc=None)
        is None
    )

    class Failing:
        def memory_estimate(self, *args: object) -> int:
            raise RuntimeError("not supported")

    assert (
        _backend._memory_check(Failing(), torch, object(), n=10, k=2, precision="fp32", budget=(1.0, True), mpc=None)
        is None
    )


@pytest.mark.usefixtures("fake_gpu")
def test_memory_refusal_runs_on_the_cpu_and_is_reported(monkeypatch: pytest.MonkeyPatch) -> None:
    def refuse(*args: object, **kwargs: object) -> None:
        assert kwargs["memory_budget"] == (0.5, True)
        raise _backend._GpuMemoryRefused("GPU memory estimate for training (9.00 GiB) exceeds ...; used the CPU", 9)

    monkeypatch.setattr(_backend, "_fit_gpu", refuse)
    out = fit(blobs(2, 3), 2, spherical=True, gpu_threshold=0, gpu_memory_fraction=0.5)
    assert out.backend == "cpu"
    assert out.info["fallback_code"] == "gpu_memory"
    assert out.info["memory_estimate_bytes"] == 9
    for bad in (0.0, 1.5, -1):
        with pytest.raises(ValueError, match="gpu_memory_fraction"):
            fit(blobs(2, 3), 2, spherical=True, gpu_memory_fraction=bad)
    with pytest.raises(ValueError, match="gpu_memory_fraction"):
        dedup(blobs(2, 3), gpu_memory_fraction=0)


@pytest.mark.gpu
def test_real_memory_estimate_is_reported() -> None:
    out = fit(blobs(8, 100, dim=32, spread=0.2), 8, spherical=True, device="gpu")
    if _backend.emeans_rocm_usable():
        assert isinstance(out.info["memory_estimate_bytes"], int) and out.info["memory_estimate_bytes"] > 0
    else:  # stock faiss has no memory_estimate
        assert out.info["memory_estimate_bytes"] is None
    tiny = fit(
        blobs(8, 100, dim=32, spread=0.2), 8, spherical=True, device="auto", gpu_threshold=0, gpu_memory_fraction=1e-9
    )
    if _backend.emeans_rocm_usable():
        assert tiny.backend == "cpu" and tiny.info["fallback_code"] == "gpu_memory"


def _check_scores(out: object, x: np.ndarray, spherical: bool, atol: float) -> None:
    c = out.centroids[out.labels]  # type: ignore[attr-defined]
    want = (x * c).sum(axis=1) if spherical else ((x - c) ** 2).sum(axis=1)
    scores = out.scores  # type: ignore[attr-defined]
    assert scores is not None and scores.dtype == np.float32 and scores.shape == (len(x),)
    np.testing.assert_allclose(scores, want, atol=atol)


@pytest.mark.parametrize("spherical", [True, False])
def test_fit_keeps_the_assignment_scores(spherical: bool) -> None:
    x = blobs(4, 50, dim=16, spread=0.3)
    out = fit(x, 4, spherical=spherical, device="cpu", max_points_per_centroid=20 if spherical else None)
    _check_scores(out, x, spherical, atol=1e-5)


@pytest.mark.gpu
@pytest.mark.parametrize("spherical", [True, False])
@pytest.mark.parametrize("precision", ["fp32", "bf16"])
def test_real_gpu_fit_keeps_fp32_assignment_scores(spherical: bool, precision: str) -> None:
    x = blobs(8, 400, dim=32, spread=0.2)
    out = fit(x, 8, spherical=spherical, device="gpu", precision=precision)
    _check_scores(out, x, spherical, atol=1e-4)  # FP32 even when training ran in bf16
