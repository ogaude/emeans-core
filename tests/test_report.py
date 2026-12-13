"""The run report (``FitOutput.info``), fallback control and the fit options added in 0.2.0."""

from __future__ import annotations

import dataclasses
import functools
import logging
import os
import pickle
import subprocess
import sys
import threading
import types
import weakref
from typing import Any

import numpy as np
import pytest

from emeans_core import GpuMemoryError, _backend, _blocks, _dedup_core, _select, connected_pairs, dedup, fit
from tests.conftest import FAKE_ENV, blobs, near_duplicates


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


@pytest.mark.usefixtures("fake_gpu")
@pytest.mark.parametrize("code", ["gpu_error", "gpu_memory"])
def test_every_fallback_warns_before_the_cpu_run(
    code: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    def fail(*args: object, **kwargs: object) -> None:
        if code == "gpu_memory":
            raise _backend._GpuMemoryRefused("GPU memory estimate exceeds ...; used the CPU", 9)
        _broken_gpu()

    told_before: list[int] = []
    cpu = _backend._fit_cpu

    def cpu_run(*args: Any, **kwargs: Any) -> _backend.FitOutput:
        told_before.append(sum(r.levelno == logging.WARNING for r in caplog.records))
        return cpu(*args, **kwargs)

    monkeypatch.setattr(_backend, "_fit_gpu", fail)
    monkeypatch.setattr(_backend, "_fit_cpu", cpu_run)
    with caplog.at_level(logging.INFO, logger="emeans_core"):
        for _ in range(3):
            out = fit(blobs(2, 3), 2, spherical=True, device="auto", gpu_threshold=0)
            assert out.info["fallback_code"] == code
    assert told_before == [1, 2, 3]


def _failing_fit_gpu(code: str, events: list[Any]) -> Any:
    """A GPU run that draws its seeds, has an estimate, and then fails or is refused."""

    def fail(*args: Any, attempt: dict[str, Any], seeds: Any, **kwargs: Any) -> None:
        events.append("gpu")
        if code == "gpu_memory":
            raise _backend._GpuMemoryRefused("GPU memory estimate exceeds ...; used the CPU", 1234)
        attempt["memory_estimate"] = 1234
        seeds()
        _broken_gpu()

    return fail


@pytest.mark.usefixtures("fake_gpu")
@pytest.mark.parametrize("init", ["sample", "k-means++"])
@pytest.mark.parametrize("code", ["gpu_error", "gpu_memory"])
def test_on_cpu_fallback_is_called_before_each_cpu_run(
    code: str, init: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    events: list[Any] = []
    cpu, seeding = _backend._fit_cpu, _backend.kmeans_plusplus
    monkeypatch.setattr(_backend, "_fit_gpu", _failing_fit_gpu(code, events))
    monkeypatch.setattr(_backend, "_fit_cpu", lambda *a, **kw: (events.append("cpu"), cpu(*a, **kw))[1])
    monkeypatch.setattr(_backend, "kmeans_plusplus", lambda *a: (events.append("seeds"), seeding(*a))[1])
    told: list[tuple[str, str]] = []

    def on_cpu_fallback(*args: str) -> None:
        events.append("told")
        assert sys.exc_info() == (None, None, None)  # the GPU error, which can hold tensors, is gone
        told.append(args)  # type: ignore[arg-type]

    options: dict[str, Any] = {"spherical": True, "device": "auto", "gpu_threshold": 0, "init": init}
    with caplog.at_level(logging.INFO, logger="emeans_core"):
        for _ in range(2):  # each time, not once per process
            events.clear()
            info = fit(blobs(2, 3), 2, on_cpu_fallback=on_cpu_fallback, **options).info
            assert [e for e in events if e != "seeds"] == ["gpu", "told", "cpu"]
            assert events.count("seeds") == (init == "k-means++")  # drawn once, and reused by the CPU run
            assert told.pop() == (info["fallback_code"], info["fallback_reason"])
            assert not told
            assert (info["fallback_code"], info["memory_estimate_bytes"]) == (code, 1234)
    assert not [r for r in caplog.records if "CPU" in r.getMessage()]  # instead of the log line
    plain = fit(blobs(2, 3), 2, **options).info
    assert {k: plain[k] for k in ("fallback_code", "fallback_reason")} == {
        k: info[k] for k in ("fallback_code", "fallback_reason")
    }


@pytest.mark.usefixtures("fake_gpu")
@pytest.mark.parametrize("code", ["gpu_error", "gpu_memory"])
def test_on_cpu_fallback_can_refuse_the_cpu_run(code: str, monkeypatch: pytest.MonkeyPatch) -> None:
    events: list[Any] = []
    monkeypatch.setattr(_backend, "_fit_gpu", _failing_fit_gpu(code, events))
    monkeypatch.setattr(_backend, "_fit_cpu", lambda *args, **kwargs: events.append("cpu"))

    def refuse(code: str, reason: str) -> None:
        raise LookupError(code)

    with pytest.raises(LookupError, match=code) as raised:
        fit(blobs(2, 3), 2, spherical=True, gpu_threshold=0, on_cpu_fallback=refuse)
    assert events == ["gpu"]
    assert raised.value.__context__ is None


def test_on_cpu_fallback_is_only_called_for_a_gpu_run_redone_on_the_cpu(
    fake_gpu: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    told: list[Any] = []
    options: dict[str, Any] = {
        "spherical": True,
        "gpu_threshold": 0,
        "on_cpu_fallback": lambda *args: told.append(args),
    }
    x = blobs(2, 3)
    monkeypatch.setattr(_backend, "_fit_gpu", _broken_gpu)
    with pytest.raises(RuntimeError, match="HIP error"):
        fit(x, 2, cpu_fallback=False, **options)
    monkeypatch.setattr(_backend, "_fit_gpu", _failing_fit_gpu("gpu_error", []))

    def bad_seeds(*args: Any) -> None:
        raise _backend._SeedingFailed(ValueError("bad seed"))

    monkeypatch.setattr(_backend, "kmeans_plusplus", bad_seeds)
    with pytest.raises(ValueError, match="bad seed"):
        fit(x, 2, init="k-means++", **options)
    fit(x, 2, device="cpu", init="sample", **options)
    monkeypatch.setattr(_backend, "gpu_available", lambda: False)
    monkeypatch.setattr(_select, "detect_environment", lambda: dataclasses.replace(FAKE_ENV, gpu_available=False))
    assert fit(x, 2, init="sample", **options).info["fallback_code"] == "no_gpu"
    assert told == []


@pytest.mark.gpu
def test_on_cpu_fallback_on_a_real_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """A real refusal when the engine has an estimate, then a real out-of-memory error during the GPU run."""
    torch = _backend._torch()
    x = blobs(8, 100, dim=32, spread=0.2)
    told: list[tuple[str, int]] = []

    def on_cpu_fallback(code: str, reason: str) -> None:
        told.append((code, torch.cuda.memory_allocated()))

    options: dict[str, Any] = {"spherical": True, "gpu_threshold": 0, "on_cpu_fallback": on_cpu_fallback}
    fit(x, 8, spherical=True, device="gpu")  # what a first run keeps on the GPU is there before
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    refused = fit(x, 8, gpu_memory_fraction=1e-6, **options)
    if refused.info["memory_estimate_bytes"] is not None:
        assert (refused.backend, refused.info["fallback_code"]) == ("cpu", "gpu_memory")
        assert told == [("gpu_memory", before)]
    told.clear()
    real = torch.from_numpy

    def too_big(array: np.ndarray) -> Any:
        torch.empty(1 << 50, dtype=torch.uint8, device="cuda")  # 1 PiB
        return real(array)

    monkeypatch.setattr(torch, "from_numpy", too_big)
    failed = fit(x, 8, **options)
    assert (failed.backend, failed.info["fallback_code"]) == ("cpu", "gpu_error")
    assert "OutOfMemoryError" in failed.info["fallback_reason"]
    assert told == [("gpu_error", before)]  # nothing of the failed run is left on the GPU


@pytest.mark.usefixtures("fake_gpu")
@pytest.mark.parametrize("device", ["auto", "gpu"])
def test_on_cpu_fallback_is_called_for_a_gpu_that_fails_its_probe(
    device: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A full GPU fails the probe of the selection, before any GPU run: a slow CPU run must not slip through."""
    failed = _select.ProbeResult(False, None, "out of GPU memory")
    monkeypatch.setattr(_select, "_run_probe", lambda *args: failed)
    told: list[tuple[str, ...]] = []
    x = blobs(2, 3)
    options: dict[str, Any] = {"spherical": True, "device": device, "gpu_threshold": 0, "cpu_fallback": True}
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        for _ in range(2):
            info = fit(x, 2, on_cpu_fallback=lambda *args: told.append(args), **options).info
            assert info["fallback_code"] == "no_gpu_backend"
            assert told.pop() == (info["fallback_code"], info["fallback_reason"])
            assert not told
        assert caplog.records == []  # instead of the selection's warning
        fit(x, 2, **options)
    assert ["no GPU backend usable" in r.getMessage() for r in caplog.records] == [True]  # as before without it

    def refuse(code: str, reason: str) -> None:
        raise LookupError(code)

    monkeypatch.setattr(_backend, "_fit_cpu", lambda *args, **kwargs: pytest.fail("the CPU run started"))
    with pytest.raises(LookupError, match="no_gpu_backend"):
        fit(x, 2, on_cpu_fallback=refuse, **options)


@pytest.mark.parametrize("device", ["auto", "gpu"])
@pytest.mark.parametrize("cause", ["start-up", "hidden", "broken torch"])
def test_on_cpu_fallback_is_called_for_a_gpu_that_pytorch_cannot_use(
    cause: str, device: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The code is that of a machine without a GPU (``no_gpu``), but there is one: the selection warns."""

    def current_device() -> int:
        raise RuntimeError("driver lost")

    version = types.SimpleNamespace(hip="7.2", cuda=None)
    torch = types.SimpleNamespace(
        __version__="2.14.0", version=version, cuda=types.SimpleNamespace(current_device=current_device)
    )
    monkeypatch.setattr(_select, "_device_nodes", lambda: (True, False))
    monkeypatch.setenv("HIP_VISIBLE_DEVICES", "")
    if cause == "broken torch":
        env = _select.EnvInfo(False, False, False, False, mismatch_reason="PyTorch is installed but ...")
    else:
        env = _select._torch_environment(torch, cause == "start-up", False)
    assert env.gpu_available is False and env.mismatch_reason is not None
    monkeypatch.setattr(_backend, "gpu_available", lambda: cause == "start-up")
    monkeypatch.setattr(_select, "detect_environment", lambda: env)
    told: list[tuple[str, ...]] = []
    x = blobs(2, 3)
    options: dict[str, Any] = {"spherical": True, "device": device, "gpu_threshold": 0, "cpu_fallback": True}
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        for _ in range(2):
            info = fit(x, 2, on_cpu_fallback=lambda *args: told.append(args), **options).info
            assert info["fallback_code"] == "no_gpu"
            assert told.pop() == (info["fallback_code"], info["fallback_reason"])
            assert env.mismatch_reason in info["fallback_reason"]
            assert not told
        fit(x, 2, device="auto", spherical=True, on_cpu_fallback=lambda *args: told.append(args))
        assert told == []  # below the threshold: never meant for a GPU
        assert caplog.records == []
        fit(x, 2, **options)
    assert [r.getMessage() for r in caplog.records] == [f"{env.mismatch_reason}; using the CPU backend"]


@pytest.mark.usefixtures("fake_gpu")
def test_on_cpu_fallback_is_not_called_for_the_code_of_a_given_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_select, "_run_probe", lambda *args: _select.ProbeResult(False, None, "out of GPU memory"))
    given = _select.select_backend(n=6, k=2, gpu_threshold=0)
    told: list[Any] = []
    out = fit(blobs(2, 3), 2, spherical=True, backend=given, on_cpu_fallback=lambda *args: told.append(args))
    assert out.info["fallback_code"] == "no_gpu_backend"
    assert told == []


@pytest.mark.usefixtures("fake_gpu")
def test_on_cpu_fallback_is_not_called_for_a_gpu_of_another_kind() -> None:
    told: list[Any] = []
    options: dict[str, Any] = {"spherical": True, "cpu_fallback": True, "on_cpu_fallback": lambda *a: told.append(a)}
    assert fit(blobs(2, 3), 2, device="rocm", **options).info["fallback_code"] == "no_gpu"  # the fake GPU is NVIDIA
    assert told == []


def test_on_cpu_fallback_must_be_callable() -> None:
    with pytest.raises(TypeError, match="on_cpu_fallback must be callable or None, got 'warn'"):
        fit(blobs(2, 3), 2, spherical=True, device="cpu", on_cpu_fallback="warn")  # type: ignore[arg-type]


@pytest.mark.usefixtures("fake_gpu")
def test_dedup_warns_once_per_call_of_a_fallback(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Each re-split falls back too; those after the first are logged at INFO level."""
    x, _ = near_duplicates(600, 0.3, dim=16, noise=0.1, seed=0)
    monkeypatch.setattr(_backend, "_fit_gpu", _broken_gpu)
    for _ in range(2):
        caplog.clear()
        with caplog.at_level(logging.INFO, logger="emeans_core"):
            report = dedup(x, num_clusters=2, max_cluster_size=50, device="auto", gpu_threshold=0, cpu_fallback=True)
        assert report.info["resplits"] >= 2
        levels = [r.levelname for r in caplog.records if "falling back to the CPU backend" in r.getMessage()]
        assert levels[0] == "WARNING"
        assert len(levels) >= 3 and set(levels[1:]) == {"INFO"}


@pytest.mark.usefixtures("fake_gpu")
@pytest.mark.parametrize("code", ["no_gpu", "no_gpu_backend"])
def test_dedup_warns_of_a_failed_resplit_after_a_fit_without_gpu(
    code: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """The first fit found no usable GPU, which says nothing of a GPU run that fails later in the call."""
    x, _ = near_duplicates(600, 0.3, dim=16, noise=0.1, seed=0)
    monkeypatch.setattr(_backend, "_fit_gpu", _broken_gpu)
    real = _backend.fit
    fits: list[int] = []

    def first_without_gpu(*args: Any, **kwargs: Any) -> _backend.FitOutput:
        fits.append(1)
        if len(fits) > 1:
            return real(*args, **kwargs)
        out = real(*args, **{**kwargs, "device": "cpu"})
        out.info["fallback_code"], out.info["fallback_reason"] = code, "no usable GPU"
        return out

    monkeypatch.setattr(_backend, "fit", first_without_gpu)
    with caplog.at_level(logging.INFO, logger="emeans_core"):
        report = dedup(x, num_clusters=2, max_cluster_size=50, device="auto", gpu_threshold=0, cpu_fallback=True)
    assert report.info["resplits"] >= 2
    levels = [r.levelname for r in caplog.records if "falling back to the CPU backend" in r.getMessage()]
    assert len(levels) >= 2 and levels[0] == "WARNING" and set(levels[1:]) == {"INFO"}


@pytest.mark.usefixtures("fake_gpu")
@pytest.mark.parametrize("memory_first", [True, False])
def test_dedup_warns_once_per_call_of_each_kind_of_failure(
    memory_first: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """A refusal for memory does not hide a later crash of the GPU, nor the other way round."""
    x, _ = near_duplicates(600, 0.3, dim=16, noise=0.1, seed=0)
    runs: list[int] = []

    def fails(*args: object, **kwargs: object) -> None:
        runs.append(1)
        if (len(runs) == 1) == memory_first:
            raise _backend._GpuMemoryRefused("GPU memory estimate exceeds ...; used the CPU", 9)
        _broken_gpu()

    monkeypatch.setattr(_backend, "_fit_gpu", fails)
    with caplog.at_level(logging.INFO, logger="emeans_core"):
        dedup(x, num_clusters=2, max_cluster_size=50, device="auto", gpu_threshold=0, cpu_fallback=True)
    kinds = {"memory": "GPU memory estimate exceeds", "crash": "GPU e-means failed"}
    levels = {k: [r.levelname for r in caplog.records if text in r.getMessage()] for k, text in kinds.items()}
    first, later = ("memory", "crash") if memory_first else ("crash", "memory")
    assert levels[first] == ["WARNING"]
    assert len(levels[later]) >= 2 and levels[later][0] == "WARNING" and set(levels[later][1:]) == {"INFO"}


@pytest.mark.usefixtures("fake_gpu")
def test_dedup_reports_the_fallback_of_a_resplit_without_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """Identical rows cannot be split: the run that tried is reported all the same."""
    x = np.repeat(blobs(1, 1), 600, axis=0)
    monkeypatch.setattr(_backend, "_fit_gpu", _broken_gpu)
    report = dedup(x, num_clusters=1, max_cluster_size=100, device="gpu", gpu_threshold=0, cpu_fallback=True)
    assert report.kept == [0]
    assert report.info["resplits"] == 0
    assert report.backend == "cpu"
    assert report.info["check_device"] == "cpu"
    assert report.info["fallback_code"] == "gpu_error"
    assert "HIP error" in report.info["fallback_reason"]


@pytest.mark.usefixtures("fake_gpu")
def test_dedup_reports_a_later_resplit_without_progress(monkeypatch: pytest.MonkeyPatch) -> None:
    """The first fit ran without a fallback; the only re-split falls back and makes no progress."""
    x = np.concatenate([np.repeat(row[None], 300, axis=0) for row in np.eye(2, 16, dtype=np.float32)])
    monkeypatch.setattr(_backend, "_fit_gpu", _broken_gpu)
    real = _backend.fit
    fits: list[int] = []

    def first_on_cpu(*args: Any, **kwargs: Any) -> _backend.FitOutput:
        fits.append(1)
        return real(*args, **({**kwargs, "device": "cpu"} if len(fits) == 1 else kwargs))

    monkeypatch.setattr(_backend, "fit", first_on_cpu)
    report = dedup(x, num_clusters=2, max_cluster_size=100, device="auto", gpu_threshold=0)
    assert len(report.kept) == 2
    assert report.info["resplits"] == 0
    assert report.info["fallback_code"] == "gpu_error"


@pytest.mark.gpu
def test_dedup_checks_a_pile_on_the_gpu_that_clustered_it() -> None:
    x = np.repeat(blobs(1, 1), 600, axis=0)
    report = dedup(x, num_clusters=1, max_cluster_size=100, device="gpu")
    assert (report.backend, report.info["check_device"]) == ("gpu", "gpu")
    assert report.info["fallback_code"] is None
    assert report.kept == dedup(x, num_clusters=1, max_cluster_size=100, device="cpu").kept == [0]


@pytest.mark.usefixtures("fake_gpu")
@pytest.mark.parametrize("step", ["leader", "components", "lookup"])
def test_each_kind_of_check_failure_warns_once(
    step: str, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    """Running out of GPU memory does not hide a later driver error of the same step."""
    x = blobs(4, 30)
    errors = iter(["HIP out of memory", "driver lost", "HIP out of memory", "driver lost"])

    def fails(*args: object, **kwargs: object) -> None:
        raise RuntimeError(next(errors))

    run: Any = functools.partial(dedup, x, exact=True, grouping=step, device="gpu")
    if step == "leader":
        monkeypatch.setattr(_dedup_core._GpuSims, "__init__", fails)
    elif step == "components":
        monkeypatch.setattr(_blocks, "BlockSimilarities", _failing_on_gpu(_blocks.BlockSimilarities, fails))
    else:
        labels = np.repeat(np.arange(4), 30)
        blocking = (labels, np.stack([x[labels == c].mean(axis=0) for c in range(4)]))
        run = functools.partial(connected_pairs, x, 0.9, blocking=blocking, device="gpu")
        monkeypatch.setattr(_backend, "nearest_centroids", _failing_on_gpu(_backend.nearest_centroids, fails))
    monkeypatch.setattr(_backend, "gpu_problem", lambda device: None)
    monkeypatch.setattr(_backend, "check_memory_refusal", lambda *args, **kwargs: None)
    monkeypatch.setattr(_backend, "release_gpu_memory", lambda: None)
    codes = []
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        for _ in range(4):
            codes.append(run().info["check_fallback_code"])
    assert codes == ["gpu_memory", "gpu_error"] * 2
    told = [r.getMessage() for r in caplog.records if "using the CPU" in r.getMessage()]
    assert len(told) == 2 and "out of memory" in told[0] and "driver lost" in told[1]


def _failing_on_gpu(real: Any, fails: Any) -> Any:
    def call(*args: Any, **kwargs: Any) -> Any:
        return fails() if "gpu" in (kwargs.get("device"), kwargs.get("backend")) else real(*args, **kwargs)

    return call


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
    estimate: int,
    free: int,
    fraction: float,
    allow_cpu: bool,
    mpc: int | None = None,
    cached: int = 0,
    strict: bool = False,
    steps: dict[str, int] | None = None,
    cap: float | None = 1.0,  # None: a torch without the getter
) -> int | None:
    torch = type("torch", (), {"float16": "f16", "float32": "f32"})()
    torch.cuda = type(
        "cuda",
        (),
        {
            "mem_get_info": staticmethod(lambda: (free, 2 * free)),
            "memory_reserved": staticmethod(lambda: 100 + cached),
            "memory_allocated": staticmethod(lambda: 100),
            **({} if cap is None else {"get_per_process_memory_fraction": staticmethod(lambda: cap)}),
        },
    )()
    engine = _EstimatingEngine(estimate)
    return _backend._memory_check(
        engine,
        torch,
        object(),
        n=1000,
        k=10,
        precision="fp32",
        budget=(fraction, allow_cpu),
        mpc=mpc,
        strict=strict,
        steps=steps,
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


def test_strict_memory_check_raises_only_over_budget_without_the_cpu() -> None:
    with pytest.raises(GpuMemoryError, match="gpu_memory_strict") as raised:
        _memory_check(estimate=600, free=1000, fraction=0.5, allow_cpu=False, strict=True)
    assert isinstance(raised.value, RuntimeError)
    assert (raised.value.estimate_bytes, raised.value.limit_bytes) == (600, 500)
    copy = pickle.loads(pickle.dumps(raised.value))  # crosses a process pool intact
    assert (str(copy), copy.estimate_bytes, copy.limit_bytes) == (str(raised.value), 600, 500)
    assert _memory_check(estimate=500, free=1000, fraction=0.5, allow_cpu=False, strict=True) == 500
    with pytest.raises(_backend._GpuMemoryRefused):  # the CPU is allowed: it runs there, strict or not
        _memory_check(estimate=600, free=1000, fraction=0.5, allow_cpu=True, strict=True)


@pytest.mark.parametrize(
    ("version", "covered"),
    [
        ("0.2.11", False),
        ("0.2.11rc1", False),
        ("0.2.12.dev0", False),
        ("0.2.12rc1", False),
        ("0.2.12", True),
        ("0.2.12.post1", True),
        ("0.2.13rc1", True),
        (None, True),
    ],
)
def test_memory_check_covers_subsets_from_emeans_rocm_0_2_12(
    monkeypatch: pytest.MonkeyPatch, version: str | None, covered: bool
) -> None:
    monkeypatch.setattr(_backend, "_dist_version", lambda name: version)
    got = _memory_check(estimate=400, free=1000, fraction=1.0, allow_cpu=True, mpc=50)
    assert got == (400 if covered else None)
    assert _memory_check(estimate=400, free=1000, fraction=1.0, allow_cpu=True, mpc=100) == 400  # every row trains


MIB = 1 << 20


class _Uploaded(Exception):
    """Raised by the fake torch when the data would be uploaded."""


def _fit_gpu_until_upload(monkeypatch: pytest.MonkeyPatch, estimate: Any, **kwargs: Any) -> tuple[Any, dict[str, Any]]:
    """Run ``_fit_gpu`` in bf16-centered on fakes up to the upload; returns the model the estimate saw
    and what was recorded for the run report."""
    seen: list[Any] = []

    class Cast:
        def __init__(self, d: int, dtype: object, *, center: bool) -> None:
            self.d, self.dtype, self.center, self.fitted = d, dtype, center, False

        def train(self, sample: object) -> None:
            self.fitted = True

    class Model:
        def __init__(self, d: int, k: int, *, quantizer: Any, **options: Any) -> None:
            self.quantizer, self.options = quantizer, options

    def memory_estimate(em: Any, n: int, dtype: object, device: str) -> int:
        seen.append(em)
        assert (n, dtype, device) == (40, "f32", "cuda")
        if isinstance(estimate, Exception):
            raise estimate
        return int(estimate)

    def upload(array: object) -> None:
        raise _Uploaded

    engine = types.ModuleType("fake_engine")
    engine.QuantizedEmeans, engine.memory_estimate = Model, memory_estimate  # type: ignore[attr-defined]
    quantizer = types.ModuleType("fake_engine.quantizer")
    quantizer.CastQuantizer = Cast  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "fake_engine", engine)
    monkeypatch.setitem(sys.modules, "fake_engine.quantizer", quantizer)
    cuda = types.SimpleNamespace(
        mem_get_info=lambda: (1000 * MIB, 2000 * MIB),
        memory_reserved=lambda: 0,
        memory_allocated=lambda: 0,
        empty_cache=lambda: None,
    )
    torch = types.SimpleNamespace(float16="f16", float32="f32", bfloat16="bf16", cuda=cuda, from_numpy=upload)
    monkeypatch.setattr(_backend, "_torch", lambda: torch)
    monkeypatch.setattr(_backend, "gpu_engine", lambda engine_name=None: engine)
    attempt: dict[str, Any] = {}
    with pytest.raises(kwargs.pop("raises", _Uploaded)):
        _backend._fit_gpu(
            blobs(4, 10),
            4,
            spherical=False,
            seed=0,
            precision="bf16-centered",
            nepochs=5.0,
            deterministic=False,
            unused_threshold=0.1,
            attempt=attempt,
            **kwargs,
        )
    return (seen[0] if seen else None), attempt


def test_centered_runs_are_checked_before_the_upload(monkeypatch: pytest.MonkeyPatch) -> None:
    em, attempt = _fit_gpu_until_upload(monkeypatch, 400 * MIB)
    assert attempt["memory_estimate"] == 400 * MIB
    assert em.quantizer.center and em.quantizer.dtype == "bf16"
    assert not em.quantizer.fitted  # the rows it is fitted on are not on the GPU yet
    assert em.options["unused_threshold"] == 0.1  # the settings training will use
    _fit_gpu_until_upload(monkeypatch, 4000 * MIB, memory_budget=(1.0, True), raises=_backend._GpuMemoryRefused)
    _fit_gpu_until_upload(monkeypatch, 4000 * MIB, memory_strict=True, raises=GpuMemoryError)
    _, over = _fit_gpu_until_upload(monkeypatch, 4000 * MIB)  # not strict: trains anyway
    assert over["memory_estimate"] == 4000 * MIB


def test_centered_estimate_counts_the_centre_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    # Fitting the centre can need more than training, which is all the engine's estimate counts.
    n, d = blobs(4, 10).shape
    monkeypatch.setattr(_backend, "_CENTER_FIT_FIXED_BYTES", 300 * MIB)  # more than labelling needs here
    need = _backend._center_fit_bytes(n, d)
    assert _fit_gpu_until_upload(monkeypatch, 1)[1]["memory_estimate"] == need
    monkeypatch.setattr(_backend, "_CENTER_FIT_FIXED_BYTES", 1001 * MIB)
    _fit_gpu_until_upload(monkeypatch, 1, memory_strict=True, raises=GpuMemoryError)
    # Only the sample is averaged, whatever the number of rows; the rows themselves are all uploaded.
    rows = _backend.CENTER_SAMPLE_ROWS
    assert _backend._center_fit_bytes(5 * rows, 8) - _backend._center_fit_bytes(rows, 8) == 4 * rows * 4 * 8


def test_memory_check_names_the_step_that_needs_the_most() -> None:
    steps = {"fitting the centre": 700, "labelling": 900}
    assert _memory_check(estimate=400, free=1000, fraction=1.0, allow_cpu=False, steps=steps) == 900
    with pytest.raises(GpuMemoryError, match="estimate for labelling") as raised:
        _memory_check(estimate=400, free=800, fraction=1.0, allow_cpu=False, strict=True, steps=steps)
    assert raised.value.estimate_bytes == 900
    with pytest.raises(GpuMemoryError, match="estimate for training"):
        _memory_check(estimate=950, free=800, fraction=1.0, allow_cpu=False, strict=True, steps=steps)


def test_memory_check_respects_the_process_cap() -> None:
    # The driver reports 1000 free of 2000; the process may use 30% of 2000, of which 100 is in use.
    assert _memory_check(estimate=500, free=1000, fraction=1.0, allow_cpu=False, strict=True, cap=0.3) == 500
    with pytest.raises(GpuMemoryError) as raised:
        _memory_check(estimate=501, free=1000, fraction=1.0, allow_cpu=False, strict=True, cap=0.3)
    assert raised.value.limit_bytes == 500


@pytest.mark.parametrize(
    ("version", "expected"),
    [
        ("0.2.11rc1", (0, 2, 11)),
        ("0.2.12", (0, 2, 12)),
        ("0.2.12.dev3", (0, 2, 12)),
        ("0.2.13+local.1", (0, 2, 13)),
        ("0.3", (0, 3, 0)),
        ("0.3rc1", (0, 3, 0)),
        ("0.3.dev0", (0, 3, 0)),
    ],
)
def test_version_tuple(version: str, expected: tuple[int, ...]) -> None:
    assert _backend._version_tuple(version) == expected


def test_a_refused_run_is_not_seeded(monkeypatch: pytest.MonkeyPatch) -> None:
    def seeds() -> None:
        raise AssertionError("seeded before the memory check")

    _fit_gpu_until_upload(monkeypatch, 4000 * MIB, memory_strict=True, seeds=seeds, raises=GpuMemoryError)


def test_memory_is_checked_again_after_seeding(monkeypatch: pytest.MonkeyPatch) -> None:
    def seeds() -> np.ndarray:  # meanwhile, another process takes the GPU's memory
        monkeypatch.setattr(_backend._torch().cuda, "mem_get_info", lambda: (10 * MIB, 2000 * MIB))
        return np.zeros((4, 2), dtype=np.float32)

    _fit_gpu_until_upload(monkeypatch, 400 * MIB, memory_strict=True, seeds=seeds, raises=GpuMemoryError)
    _fit_gpu_until_upload(
        monkeypatch, 400 * MIB, memory_budget=(1.0, True), seeds=seeds, raises=_backend._GpuMemoryRefused
    )


def test_a_seeding_error_is_told_apart_from_a_gpu_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def seeds() -> None:
        raise MemoryError("no room for the seeds")

    _fit_gpu_until_upload(monkeypatch, 400 * MIB, seeds=seeds, raises=_backend._SeedingFailed)


@pytest.mark.usefixtures("fake_gpu")
def test_a_seeding_error_reaches_the_caller_without_a_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    def gpu_fit(*args: object, **kwargs: object) -> None:
        raise _backend._SeedingFailed(MemoryError("no room for the seeds"))

    def cpu_fit(*args: object, **kwargs: object) -> None:
        raise AssertionError("fell back to the CPU")

    monkeypatch.setattr(_backend, "_fit_gpu", gpu_fit)
    monkeypatch.setattr(_backend, "_fit_cpu", cpu_fit)
    with pytest.raises(MemoryError, match="no room for the seeds"):
        fit(blobs(4, 10), 4, spherical=False, device="auto", init="k-means++", gpu_threshold=0.0)


def test_memory_check_works_without_the_cap_getter(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.DEBUG, logger="emeans_core"):
        assert _memory_check(estimate=500, free=1000, fraction=1.0, allow_cpu=False, strict=True, cap=None) == 500
    assert "memory cap, if any, is not counted" in caplog.text


def test_dedup_probes_fall_back_to_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    x = blobs(8, 40)
    expected = dedup(x, threshold=0.9, num_clusters=8, device="cpu")
    nearest, real_fit = _backend.nearest_centroids, _backend.fit

    def on_gpu(*args: Any, **kwargs: Any) -> Any:  # a CPU clustering reported as a GPU one
        return dataclasses.replace(real_fit(*args, **kwargs), backend="gpu")

    def failing(*args: Any, backend: str = "cpu", **kwargs: Any) -> Any:
        if backend == "gpu":
            raise RuntimeError("HIP out of memory")
        return nearest(*args, **kwargs)

    emptied: list[bool] = []
    cuda = types.SimpleNamespace(empty_cache=lambda: emptied.append(True))
    monkeypatch.setattr(_backend, "_torch", lambda: types.SimpleNamespace(cuda=cuda))
    monkeypatch.setattr(_backend, "fit", on_gpu)
    monkeypatch.setattr(_backend, "nearest_centroids", failing)
    report = dedup(x, threshold=0.9, num_clusters=8, device="cpu")
    assert report.kept == expected.kept
    assert emptied  # what the failed lookup reserved goes back to the driver
    assert report.backend == "gpu"
    assert report.info["check_device"] == "cpu"
    assert "neighbour-cluster lookup failed (RuntimeError: HIP out of memory)" in report.info["check_fallback_reason"]


@pytest.mark.gpu
@pytest.mark.parametrize("shape", [(60_000, 512), (3_000, 2048)])
@pytest.mark.parametrize("reduced", [False, True])
@pytest.mark.parametrize("rung", [None, "native"])
@pytest.mark.parametrize(
    ("precision", "mpc"), [("fp32", None), ("fp32", 64), ("fp16", None), ("bf16-centered", None), ("bf16-centered", 64)]
)
def test_real_estimate_covers_the_whole_fit(
    monkeypatch: pytest.MonkeyPatch,
    precision: str,
    mpc: int | None,
    rung: str | None,
    reduced: bool,
    shape: tuple[int, int],
) -> None:
    if not _backend.emeans_rocm_usable() or not _backend._estimate_covers_subsets():
        pytest.skip("needs emeans-rocm 0.2.12 or later")
    if rung == "native" and precision != "fp32":
        pytest.skip("the native rung trains in fp32")
    import torch

    from emeans_core import default_rungs, select_backend

    backend = None
    if rung is not None:
        backend = select_backend(device="gpu", n=10, k=2, rungs=[r for r in default_rungs() if r.name == rung])
    if reduced:  # as if the host had turned TF32 on: labels are ranked again exactly
        monkeypatch.setattr(_backend, "fp32_matmul_reduced", lambda torch: True)
    x = np.random.default_rng(0).standard_normal(shape, dtype=np.float32)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fit(
        x,
        round(shape[0] ** 0.5),
        spherical=False,
        device="gpu",
        precision=precision,
        max_points_per_centroid=mpc,
        backend=backend,
    )
    assert out.precision == precision
    assert out.info["memory_estimate_bytes"] >= torch.cuda.max_memory_allocated() - before


_FRESH_FIT = """
import sys
import numpy as np
import torch
from emeans_core import _backend, default_rungs, fit, select_backend
n, d, precision, rung, reduced = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3], sys.argv[4], sys.argv[5] == "1"
if reduced:
    _backend.fp32_matmul_reduced = lambda torch: True
rungs = None if rung == "auto" else [r for r in default_rungs() if r.name == rung]
backend = select_backend(device="gpu", n=10, k=2, rungs=rungs)
x = np.random.default_rng(0).standard_normal((n, d), dtype=np.float32)
out = fit(x, round(n**0.5), spherical=False, device="gpu", precision=precision, backend=backend)
print(out.precision, out.info["memory_estimate_bytes"], torch.cuda.max_memory_allocated())
"""


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("n", "d", "precision", "rung", "reduced"),
    [
        (60_000, 512, "fp16", "auto", "0"),
        (60_000, 512, "fp32", "native", "0"),
        (60_000, 512, "fp32", "auto", "1"),
        (3_000, 2048, "bf16-centered", "auto", "0"),
    ],
)
def test_real_estimate_covers_the_workspaces_torch_keeps(
    n: int, d: int, precision: str, rung: str, reduced: str
) -> None:
    """In a fresh process, so the peak includes the BLAS workspaces that later fits find allocated."""
    if not _backend.emeans_rocm_usable() or not _backend._estimate_covers_subsets():
        pytest.skip("needs emeans-rocm 0.2.12 or later")
    command = [sys.executable, "-c", _FRESH_FIT, str(n), str(d), precision, rung, reduced]
    used, estimate, peak = subprocess.run(command, capture_output=True, text=True, check=True).stdout.split()[-3:]
    assert used == precision
    # The estimate bounds an eager fit. With graph replay switched on (opt-in on ROCm), emeans-rocm
    # advises 50% above it, as do the docs of gpu_memory_fraction.
    replay = os.environ.get("EMEANS_ROCM_GRAPH_REPLAY") == "1"
    assert int(estimate) * (1.5 if replay else 1) >= int(peak)


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16", "bf16-centered"])
def test_real_model_is_freed_before_labelling(monkeypatch: pytest.MonkeyPatch, precision: str) -> None:
    models: list[Any] = []
    alive: list[bool] = []
    report, assign = _backend._engine_report, _backend.gpu_assign_scored

    def trained(em: Any, nepochs: float) -> Any:
        models.append(weakref.ref(em))
        return report(em, nepochs)

    def labelling(*args: Any, **kwargs: Any) -> Any:
        alive.append(models[-1]() is not None)
        return assign(*args, **kwargs)

    monkeypatch.setattr(_backend, "_engine_report", trained)
    monkeypatch.setattr(_backend, "gpu_assign_scored", labelling)
    fit(blobs(8, 100, dim=32), 8, spherical=False, device="gpu", precision=precision)
    assert alive == [False]


def test_centered_runs_train_unchecked_when_the_engine_refuses_the_cast(monkeypatch: pytest.MonkeyPatch) -> None:
    refusal = ValueError("memory_estimate covers models without a quantizer")  # emeans-rocm before 0.2.12
    _, attempt = _fit_gpu_until_upload(monkeypatch, refusal, memory_strict=True)
    assert attempt["memory_estimate"] is None


@pytest.mark.usefixtures("fake_gpu")
def test_strict_refusal_reaches_the_caller_of_fit_and_dedup(monkeypatch: pytest.MonkeyPatch) -> None:
    strict: list[object] = []

    def refuse(*args: object, **kwargs: object) -> None:
        strict.append(kwargs["memory_strict"])
        raise GpuMemoryError("over budget", 9, 5)

    monkeypatch.setattr(_backend, "_fit_gpu", refuse)
    with pytest.raises(GpuMemoryError) as raised:
        fit(blobs(2, 3), 2, spherical=True, device="gpu", gpu_memory_strict=True)
    assert (raised.value.estimate_bytes, raised.value.limit_bytes) == (9, 5)
    with pytest.raises(GpuMemoryError):
        dedup(blobs(2, 30), num_clusters=2, device="gpu", gpu_memory_strict=True)
    with pytest.raises(GpuMemoryError):
        fit(blobs(2, 3), 2, spherical=True, device="gpu")
    assert strict == [True, True, False]  # off by default


def test_memory_check_is_skipped_without_an_estimate() -> None:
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
        with pytest.raises(GpuMemoryError):
            fit(
                blobs(8, 100, dim=32, spread=0.2),
                8,
                spherical=True,
                device="gpu",
                gpu_memory_fraction=1e-9,
                gpu_memory_strict=True,
            )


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
