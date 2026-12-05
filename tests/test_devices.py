"""Device names: "gpu" (any GPU), "rocm" (AMD only), "cuda" (any GPU in 0.2, deprecated on AMD)."""

from __future__ import annotations

import warnings
from collections.abc import Iterator

import numpy as np
import pytest

from emeans_core import BlockSimilarities, _backend, _select, dedup, fit, nearest_centroids, select_backend
from tests.conftest import FAKE_ENV, blobs

ROCM_ENV = _select.EnvInfo(
    torch_importable=True, gpu_available=True, is_rocm=True, emeans_rocm=True, device_name="Fake AMD"
)


class _Rung:
    name = "fake"
    assignment_backend = "auto"

    def usable(self, env: _select.EnvInfo) -> str | None:
        return None


RUNGS = (_Rung(),)


@pytest.fixture(autouse=True)
def _fresh() -> Iterator[None]:
    _backend.reset_backend_cache()
    yield
    _backend.reset_backend_cache()


def _env(monkeypatch: pytest.MonkeyPatch, env: _select.EnvInfo) -> None:
    monkeypatch.setattr(_select, "detect_environment", lambda: env)
    monkeypatch.setattr(_backend, "gpu_available", lambda: env.gpu_available)


@pytest.mark.parametrize("env", [FAKE_ENV, ROCM_ENV], ids=["nvidia", "amd"])
def test_gpu_means_any_gpu(monkeypatch: pytest.MonkeyPatch, env: _select.EnvInfo) -> None:
    _env(monkeypatch, env)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert select_backend(device="gpu", n=10, k=2, rungs=RUNGS).kind == "gpu"


def test_rocm_runs_on_an_amd_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, ROCM_ENV)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert select_backend(device="rocm", n=10, k=2, rungs=RUNGS).kind == "gpu"


def test_rocm_refuses_an_nvidia_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, FAKE_ENV)
    with pytest.raises(RuntimeError, match=r"device='rocm' was requested but the GPU \(Fake GPU\) is not an AMD GPU"):
        select_backend(device="rocm", n=10, k=2, rungs=RUNGS)


def test_cuda_on_amd_still_works_and_warns_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, ROCM_ENV)
    with pytest.warns(FutureWarning, match="device='gpu'.*0.3, device='cuda' means an NVIDIA GPU"):
        assert select_backend(device="cuda", n=10, k=2, rungs=RUNGS).kind == "gpu"
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        select_backend(device="cuda", n=10, k=2, rungs=RUNGS)


def test_cuda_on_nvidia_does_not_warn(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, FAKE_ENV)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert select_backend(device="cuda", n=10, k=2, rungs=RUNGS).kind == "gpu"


@pytest.mark.parametrize("device", ["gpu", "cuda", "rocm"], ids=["any", "cuda", "rocm"])  # an id "gpu" marks it gpu
def test_every_gpu_name_raises_without_a_gpu(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    _env(monkeypatch, _select.EnvInfo(torch_importable=False, gpu_available=False, is_rocm=False, emeans_rocm=False))
    with pytest.raises(RuntimeError, match=f"device='{device}' was requested but no GPU is visible"):
        select_backend(device=device, n=10, k=2, rungs=RUNGS)


def test_fit_rocm_on_nvidia_falls_back_when_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, FAKE_ENV)
    out = fit(blobs(3, 20), 3, spherical=True, device="rocm", cpu_fallback=True)
    assert out.backend == "cpu"
    assert out.info["fallback_code"] == "no_gpu"
    assert "device='rocm'" in out.info["fallback_reason"] and "not an AMD GPU" in out.info["fallback_reason"]
    with pytest.raises(RuntimeError, match="not an AMD GPU"):
        fit(blobs(3, 20), 3, spherical=True, device="rocm")


def test_dedup_check_follows_the_device_name(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, FAKE_ENV)
    x = blobs(3, 20)
    report = dedup(x, exact=True, device="rocm", cpu_fallback=True)
    assert report.info["check_device"] == "cpu"
    assert report.info["check_fallback_reason"].startswith("the GPU (Fake GPU) is not an AMD GPU")
    with pytest.raises(RuntimeError, match="device='rocm' was requested"):
        dedup(x, exact=True, device="rocm")


def test_other_entry_points_check_the_vendor(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, FAKE_ENV)
    x = blobs(3, 20)
    with pytest.raises(RuntimeError, match="device='rocm' was requested but the GPU"):
        nearest_centroids(x, x[:3], device="rocm")
    with pytest.raises(RuntimeError, match="device='rocm' was requested but the GPU"):
        BlockSimilarities(x, 0.9, device="rocm")


def test_unknown_device_names_list_the_choices() -> None:
    x = np.eye(4, dtype=np.float32)
    for call in (
        lambda: dedup(x, device="xpu"),  # type: ignore[arg-type]
        lambda: nearest_centroids(x, x, device="xpu"),  # type: ignore[arg-type]
        lambda: BlockSimilarities(x, 0.9, device="xpu"),
    ):
        with pytest.raises(ValueError, match=r"'gpu'.*'rocm'"):
            call()


@pytest.mark.parametrize("device", ["rocm", "gpu"], ids=["rocm", "any"])  # an id "gpu" marks it gpu
def test_small_inputs_check_the_device_but_run_on_the_cpu(monkeypatch: pytest.MonkeyPatch, device: str) -> None:
    env = FAKE_ENV if device == "rocm" else _select.EnvInfo(False, False, False, False)
    _env(monkeypatch, env)
    x = blobs(3, 20)  # 60 rows: compared exactly without clustering
    with pytest.raises(RuntimeError, match=f"device='{device}' was requested"):
        dedup(x, device=device)
    with pytest.raises(RuntimeError, match=f"device='{device}' was requested"):
        dedup(x, num_clusters=1, device=device)  # one cluster, no re-split
    report = dedup(x, device=device, cpu_fallback=True)
    assert report.info["check_device"] == "cpu"


def test_small_inputs_run_on_the_cpu_with_a_usable_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, ROCM_ENV)
    report = dedup(blobs(3, 20), device="rocm")
    assert report.info["check_device"] == "cpu" and report.backend == "none"


def test_the_deprecation_points_at_the_caller(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, ROCM_ENV)
    with pytest.warns(FutureWarning) as record:
        dedup(blobs(3, 20), device="cuda")
    assert record[0].filename == __file__


def test_the_deprecation_raises_every_time_under_error(monkeypatch: pytest.MonkeyPatch) -> None:
    _env(monkeypatch, ROCM_ENV)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        for _ in range(2):
            with pytest.raises(FutureWarning):
                select_backend(device="cuda", n=10, k=2, rungs=RUNGS)
