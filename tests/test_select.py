"""Backend selection: environment explanations, the GPU ladder, cached probes, fit(backend=...)."""

from __future__ import annotations

import dataclasses
import logging
import sys
import threading
import types
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pytest

from emeans_core import Backend, _backend, _select, default_rungs, fit, select_backend
from tests.conftest import FAKE_ENV, blobs

ROCM_ENV = _select.EnvInfo(
    torch_importable=True, gpu_available=True, is_rocm=True, emeans_rocm=True, device_name="Fake AMD"
)


class _Oom(Exception):
    pass


@dataclass
class _FakeRung:
    name: str
    assignment_backend: str = "auto"
    reason: str | None = None
    engine: str | None = None
    raises: BaseException | None = None
    skip: bool = False
    calls: list[str] = field(default_factory=list)

    def applies(self, env: _select.EnvInfo) -> bool:
        return not self.skip

    def usable(self, env: _select.EnvInfo) -> str | None:
        self.calls.append(self.name)
        if self.raises is not None:
            raise self.raises
        return self.reason


@pytest.fixture
def gpu_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_select, "detect_environment", lambda: FAKE_ENV)


# ---------------------------------------------------------------- environment explanations

_FACTS: dict[str, Any] = {"torch_version": "2.14.0", "gpu_available": False}


def test_mismatch_reasons() -> None:
    rocm_on_nvidia = {**_FACTS, "amd_node": False, "nvidia_node": True, "hip_version": "7.1", "cuda_version": None}
    assert "is a ROCm build" in (_select.mismatch_reason(**rocm_on_nvidia) or "")
    cpu_on_nvidia = {**_FACTS, "amd_node": False, "nvidia_node": True, "hip_version": None, "cuda_version": None}
    assert "CPU-only build" in (_select.mismatch_reason(**cpu_on_nvidia) or "")
    cuda_on_amd = {**_FACTS, "amd_node": True, "nvidia_node": False, "hip_version": None, "cuda_version": "12.8"}
    assert "not a ROCm build" in (_select.mismatch_reason(**cuda_on_amd) or "")
    fine = {**cuda_on_amd, "hip_version": "7.1", "cuda_version": None}
    assert _select.mismatch_reason(**fine) is None
    assert _select.mismatch_reason(**{**rocm_on_nvidia, "gpu_available": True}) is None


def test_hidden_gpu_reasons() -> None:
    amd = {**_FACTS, "amd_node": True, "nvidia_node": False, "hip_version": "7.1", "cuda_version": None}
    hidden = _select.hidden_gpu_reason(**amd, environ={"HIP_VISIBLE_DEVICES": ""})
    assert "HIP_VISIBLE_DEVICES='' is set and may hide it" in (hidden or "")
    assert "render and video groups" in (_select.hidden_gpu_reason(**amd, environ={}) or "")
    nvidia = {**_FACTS, "amd_node": False, "nvidia_node": True, "hip_version": None, "cuda_version": "12.8"}
    assert "CUDA_VISIBLE_DEVICES='-1'" in (
        _select.hidden_gpu_reason(**nvidia, environ={"CUDA_VISIBLE_DEVICES": "-1"}) or ""
    )
    assert _select.hidden_gpu_reason(**{**amd, "gpu_available": True}, environ={}) is None


def test_mismatch_is_reported_and_explains_cuda_errors(monkeypatch: pytest.MonkeyPatch) -> None:
    reason = "AMD GPU found (/dev/kfd) but PyTorch 2.14.0 is not a ROCm build"
    env = _select.EnvInfo(True, False, False, False, mismatch_reason=reason)
    monkeypatch.setattr(_select, "detect_environment", lambda: env)
    choice = select_backend(n=10, k=2, gpu_threshold=0)
    assert choice.kind == "cpu"
    assert choice.fallback_code == "no_gpu"
    assert choice.fallback_reason == reason + "; used the CPU"
    with pytest.raises(RuntimeError, match="not a ROCm build"):
        select_backend(device="gpu", n=10, k=2)


# ---------------------------------------------------------------- the ladder


def test_cpu_and_small_runs_skip_detection(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode() -> None:
        raise AssertionError("detection must not run")

    monkeypatch.setattr(_select, "detect_environment", explode)
    assert select_backend(device="cpu", n=10**6, k=10**3) == _select.CPU
    assert select_backend(device="auto", n=100, k=10, gpu_threshold=1e6) == _select.CPU


@pytest.mark.usefixtures("gpu_env")
def test_first_usable_rung_wins_and_carries_its_settings() -> None:
    rungs = [
        _FakeRung("skipped", skip=True),
        _FakeRung("broken", reason="kernel missing"),
        _FakeRung("good", assignment_backend="triton"),
        _FakeRung("never"),
    ]
    choice = select_backend(n=10, k=2, gpu_threshold=0, rungs=rungs)
    assert choice == Backend("good", "Fake GPU", assignment_backend="triton")
    assert choice.kind == "gpu"
    assert rungs[0].calls == [] and rungs[3].calls == []


@pytest.mark.usefixtures("gpu_env")
def test_no_usable_rung(caplog: pytest.LogCaptureFixture) -> None:
    rungs = [_FakeRung("a", reason="no"), _FakeRung("b", reason="nope")]
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        choice = select_backend(n=10, k=2, gpu_threshold=0, rungs=rungs)
    assert choice.fallback_code == "no_gpu_backend"
    assert choice.fallback_reason == "no GPU backend usable: a: no; b: nope; used the CPU"
    assert "no GPU backend usable" in caplog.text
    with pytest.raises(RuntimeError, match="no GPU backend is usable: a: no; b: nope"):
        select_backend(device="gpu", n=10, k=2, rungs=rungs)


@pytest.mark.usefixtures("gpu_env")
def test_probe_out_of_memory_counts_as_a_failed_rung_under_auto(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_select, "_is_out_of_memory", lambda error: isinstance(error, _Oom))
    rungs = [_FakeRung("big", raises=_Oom("HIP out of memory")), _FakeRung("small")]
    assert select_backend(n=10, k=2, gpu_threshold=0, rungs=rungs).name == "small"
    with pytest.raises(_Oom):
        select_backend(device="gpu", n=10, k=2, rungs=rungs)


@pytest.mark.usefixtures("gpu_env")
def test_a_raising_rung_is_skipped_under_auto_only() -> None:
    other = [_FakeRung("custom", raises=ImportError("no module named gate")), _FakeRung("small")]
    assert select_backend(n=10, k=2, gpu_threshold=0, rungs=other).name == "small"
    alone = [_FakeRung("custom", raises=ImportError("no module named gate"))]
    choice = select_backend(n=10, k=2, gpu_threshold=0, rungs=alone, warn=False)
    assert choice.fallback_code == "no_gpu_backend"
    assert "custom: raised ImportError: no module named gate" in (choice.fallback_reason or "")
    broken_gate = [_FakeRung("gate", raises=None), _FakeRung("small")]
    broken_gate[0].applies = lambda env: 1 / 0  # type: ignore[method-assign,assignment,return-value]
    assert select_backend(n=10, k=2, gpu_threshold=0, rungs=broken_gate).name == "small"
    with pytest.raises(ImportError, match="no module named gate"):
        select_backend(device="gpu", n=10, k=2, rungs=other)


def test_default_ladder_on_amd_with_emeans_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_select, "detect_environment", lambda: ROCM_ENV)
    seen: list[tuple[str, str, str | None]] = []

    def fake_probe(name: str, assignment: str, precision: str, engine: str | None = None) -> _select.ProbeResult:
        seen.append((name, assignment, engine))
        return _select.ProbeResult(name != "rocm-triton", assignment, None if name != "rocm-triton" else "no Triton")

    rungs = [
        _select._Rung(r.name, r.assignment_backend, r.gate, fake_probe, r.engine, r.applies) for r in default_rungs()
    ]  # type: ignore[attr-defined]
    choice = select_backend(n=10, k=2, gpu_threshold=0, rungs=rungs)
    assert choice.name == "native"  # NVIDIA rungs are gated out on ROCm, Triton failed its probe
    assert (
        choice.fallback_reason is not None and "Triton rung failed the GPU probe (no Triton)" in choice.fallback_reason
    )
    assert [s[0] for s in seen] == ["rocm-triton", "native"]


def test_stock_engine_is_the_last_gpu_resort(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_select, "detect_environment", lambda: ROCM_ENV)

    def fake_probe(name: str, assignment: str, precision: str, engine: str | None = None) -> _select.ProbeResult:
        ok = engine == "faiss"
        return _select.ProbeResult(ok, assignment, None if ok else f"{name} broke")

    rungs = [
        _select._Rung(r.name, r.assignment_backend, r.gate, fake_probe, r.engine, r.applies) for r in default_rungs()
    ]  # type: ignore[attr-defined]
    choice = select_backend(n=10, k=2, gpu_threshold=0, rungs=rungs)
    assert (choice.name, choice.engine) == ("native-stock", "faiss")
    assert "using the stock faiss e-means engine on the GPU" in (choice.fallback_reason or "")


def test_stock_rung_only_applies_when_emeans_rocm_is_the_engine() -> None:
    stock = next(r for r in default_rungs() if r.name == "native-stock")
    assert stock.applies(ROCM_ENV)  # type: ignore[attr-defined]
    assert not stock.applies(FAKE_ENV)  # type: ignore[attr-defined]


# ---------------------------------------------------------------- the probe cache


@pytest.fixture
def counted_probe(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, str]]:
    calls: list[tuple[str, str]] = []
    outcomes: dict[str, _select.ProbeResult] = {
        "ok": _select.ProbeResult(True, "auto", None),
        "broken": _select.ProbeResult(False, None, "RuntimeError: invalid device function"),
        "busy": _select.ProbeResult(False, None, "RuntimeError: HIP out of memory"),
    }

    def run(assignment: str, precision: str, engine: str | None, modes: tuple[bool, ...]) -> _select.ProbeResult:
        calls.append((assignment, precision))
        return outcomes[assignment]

    monkeypatch.setattr(_select, "_run_probe", run)
    _select.clear_probe_cache()
    yield calls
    _select.clear_probe_cache()


def test_probe_results_are_cached_except_transient_failures(counted_probe: list[tuple[str, str]]) -> None:
    for _ in range(3):
        assert _select.probe("r1", "ok", "fp32").ok
        assert not _select.probe("r2", "broken", "fp32").ok
        assert not _select.probe("r3", "busy", "fp32").ok
    assert counted_probe.count(("ok", "fp32")) == 1
    assert counted_probe.count(("broken", "fp32")) == 1
    assert counted_probe.count(("busy", "fp32")) == 3  # out of memory: probed again next time
    _select.probe("r1", "ok", "bf16")  # another precision is another key
    assert counted_probe.count(("ok", "bf16")) == 1
    _select.probe("r1", "ok", "bf16", "faiss")  # so is another engine under the same rung name
    assert counted_probe.count(("ok", "bf16")) == 2
    _select.probe("r2", "broken", "bf16")
    _select.probe("r2", "broken", "bf16", None, (False,))  # and another set of spherical modes
    assert counted_probe.count(("broken", "bf16")) == 2


def test_a_pass_in_both_modes_answers_one_mode(counted_probe: list[tuple[str, str]]) -> None:
    assert _select.probe("r1", "ok", "fp32").ok  # both modes, as GPU selection probes
    assert _select.probe("r1", "ok", "fp32", None, (False,)).ok
    assert counted_probe.count(("ok", "fp32")) == 1
    assert not _select.probe("r2", "broken", "fp32").ok  # a failure in both says nothing about one
    _select.probe("r2", "broken", "fp32", None, (True,))
    assert counted_probe.count(("broken", "fp32")) == 2


def test_passes_in_each_mode_answer_both(counted_probe: list[tuple[str, str]]) -> None:
    assert _select.probe("r1", "ok", "fp32", None, (True,)).ok
    assert _select.probe("r1", "ok", "fp32", None, (False,)).ok
    assert _select.probe("r1", "ok", "fp32").ok  # both modes: answered by the two passes
    assert counted_probe.count(("ok", "fp32")) == 2


def _modes_probed(monkeypatch: pytest.MonkeyPatch, fail_in: bool | None = None) -> list[tuple[str, tuple[bool, ...]]]:
    seen: list[tuple[str, tuple[bool, ...]]] = []

    def run(assignment: str, precision: str, engine: str | None, modes: tuple[bool, ...]) -> _select.ProbeResult:
        seen.append((assignment, modes))
        if fail_in is not None and fail_in in modes:
            return _select.ProbeResult(False, None, "RuntimeError: invalid device function")
        return _select.ProbeResult(True, assignment, None)

    monkeypatch.setattr(_backend, "gpu_available", lambda: True)
    monkeypatch.setattr(_select, "detect_environment", lambda: FAKE_ENV)
    monkeypatch.setattr(_select, "_run_probe", run)
    _select.clear_probe_cache()
    return seen


@pytest.mark.parametrize("spherical", [True, False])
def test_selection_for_one_mode_probes_only_that_mode(monkeypatch: pytest.MonkeyPatch, spherical: bool) -> None:
    seen = _modes_probed(monkeypatch)
    try:
        backend = _select.select_backend(device="gpu", n=10_000, k=100, _spherical=spherical)
        assert backend.name == "nvidia-auto"
        assert seen == [("auto", (spherical,))]
        _select.select_backend(device="gpu", n=10_000, k=100)  # no mode: both, the other one probed now
        assert seen == [("auto", (spherical,)), ("auto", _select.BOTH_MODES)]
        assert _select._probe_modes.get() == _select.BOTH_MODES  # put back after selection
    finally:
        _select.clear_probe_cache()


def test_a_rung_broken_in_the_other_mode_still_serves_this_one(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _modes_probed(monkeypatch, fail_in=False)  # every rung fails non-spherical fits only
    try:
        assert _select.select_backend(device="gpu", n=10_000, k=100, _spherical=True).name == "nvidia-auto"
        cpu = _select.select_backend(device="auto", n=10_000, k=100, gpu_threshold=0.0, _spherical=False, warn=False)
        assert cpu.fallback_code == "no_gpu_backend"
        assert seen[0] == ("auto", (True,)) and all(modes == (False,) for _, modes in seen[1:])
    finally:
        _select.clear_probe_cache()


def test_fit_selects_with_its_own_mode(monkeypatch: pytest.MonkeyPatch) -> None:
    got: list[bool | None] = []
    real = _select.select_backend

    def spy(**kw):  # type: ignore[no-untyped-def]
        got.append(kw.get("_spherical"))
        return real(**kw)

    monkeypatch.setattr(_select, "select_backend", spy)
    x = np.random.default_rng(0).standard_normal((200, 8)).astype(np.float32)
    _backend.fit(x, 4, spherical=False, device="cpu")
    _backend.fit(x / np.linalg.norm(x, axis=1, keepdims=True), 4, spherical=True, device="cpu")
    assert got == [False, True]


def test_resetting_the_backend_cache_forgets_probes(counted_probe: list[tuple[str, str]]) -> None:
    _select.probe("r1", "ok", "fp32")
    _backend.reset_backend_cache()
    _select.probe("r1", "ok", "fp32")
    assert counted_probe.count(("ok", "fp32")) == 2


def test_concurrent_probes_of_one_key_run_once(monkeypatch: pytest.MonkeyPatch) -> None:
    started = threading.Event()
    release = threading.Event()
    calls: list[int] = []

    def slow(assignment: str, precision: str, engine: str | None, modes: tuple[bool, ...]) -> _select.ProbeResult:
        calls.append(1)
        started.set()
        release.wait(5)
        return _select.ProbeResult(True, assignment, None)

    monkeypatch.setattr(_select, "_run_probe", slow)
    _select.clear_probe_cache()
    threads = [threading.Thread(target=_select.probe, args=("r", "auto", "fp32")) for _ in range(6)]
    for t in threads:
        t.start()
    started.wait(5)
    release.set()
    for t in threads:
        t.join()
    assert len(calls) == 1
    _select.clear_probe_cache()


# ---------------------------------------------------------------- fit(backend=...)


@pytest.mark.usefixtures("fake_gpu")
def test_fit_runs_the_chosen_rung(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_gpu_fit(x: np.ndarray, k: int, **kwargs: Any) -> _backend.FitOutput:
        seen.update(kwargs)
        out = _backend._fit_cpu(
            x,
            k,
            init_centroids=kwargs["seeds"](),
            **{
                key: kwargs[key]
                for key in (
                    "spherical",
                    "seed",
                    "nepochs",
                    "unused_threshold",
                    "max_points_per_centroid",
                )
            },
        )
        return _backend.FitOutput(out.centroids, out.labels, "gpu", "fp32", out.info)

    monkeypatch.setattr(_backend, "_fit_gpu", fake_gpu_fit)
    chosen = Backend("native-stock", "Fake GPU", assignment_backend="native", engine="faiss", fallback_reason="note")
    out = fit(blobs(3, 20), 3, spherical=True, backend=chosen)
    assert (seen["assignment_backend"], seen["engine"]) == ("native", "faiss")
    assert out.info["rung"] == "native-stock"
    assert out.info["selection_note"] == "note"
    cpu = fit(blobs(3, 20), 3, spherical=True, backend=_select.CPU)
    assert cpu.backend == "cpu" and cpu.info["rung"] is None
    noted = Backend("cpu", "cpu", fallback_code="no_gpu_backend", fallback_reason="no GPU backend usable: x")
    assert fit(blobs(3, 20), 3, spherical=True, backend=noted).info["fallback_code"] == "no_gpu_backend"


@pytest.mark.usefixtures("fake_gpu")
def test_fit_selects_through_the_default_ladder(monkeypatch: pytest.MonkeyPatch) -> None:
    captured: list[Backend] = []
    select = _select.select_backend

    def spy(**kwargs: Any) -> Backend:
        captured.append(select(**kwargs))
        return _select.CPU

    monkeypatch.setattr(_select, "select_backend", spy)
    fit(blobs(3, 20), 3, spherical=True, gpu_threshold=0)
    assert captured[0].name == "nvidia-auto"  # the fake environment is NVIDIA-like, probes pass


# ---------------------------------------------------------------- real GPU


@pytest.mark.gpu
def test_real_ladder_picks_a_rung_and_reports_it() -> None:
    _select.clear_probe_cache()
    choice = select_backend(device="gpu", n=10, k=2)
    assert choice.kind == "gpu"
    out = fit(blobs(8, 100, dim=32, spread=0.2), 8, spherical=True, backend=choice)
    assert out.backend == "gpu"
    assert out.info["rung"] == choice.name
    env = _select.detect_environment()
    if env.is_rocm and env.emeans_rocm:
        assert choice.name == "rocm-triton"


@pytest.mark.gpu
@pytest.mark.parametrize("rung_name", ["native", "native-stock"])
def test_real_native_rungs_train(rung_name: str) -> None:
    env = _select.detect_environment()
    rungs = [r for r in default_rungs() if r.name == rung_name]
    applies = getattr(rungs[0], "applies", None)
    if applies is not None and not applies(env):
        pytest.skip(f"{rung_name} does not apply here")
    choice = select_backend(device="gpu", n=10, k=2, rungs=rungs)
    out = fit(blobs(8, 100, dim=32, spread=0.2), 8, spherical=True, backend=choice)
    assert out.info["rung"] == rung_name
    assert out.info["assignment_backend"] == "native"
    if rung_name == "native-stock":
        assert out.info["engine"].startswith("faiss.contrib.e_means")
        assert out.info["emeans_rocm_version"] is None


class _DeferredCallError(Exception):
    """Like torch.cuda.DeferredCudaCallError: a plain Exception subclass, not a RuntimeError."""


def test_any_gpu_start_up_failure_means_no_usable_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    class _Cuda:
        @staticmethod
        def current_device() -> int:
            raise _DeferredCallError("queued seed call failed")

    class _Torch:
        __version__ = "2.14.0"
        version = type("v", (), {"hip": None, "cuda": "13.0"})()
        cuda = _Cuda()

    env = _select._torch_environment(_Torch(), True, False)
    assert env.gpu_available is False
    assert env.mismatch_reason == "PyTorch could not initialise the GPU: _DeferredCallError: queued seed call failed"
    monkeypatch.setattr(_backend, "gpu_available", lambda: True)
    monkeypatch.setattr(_select, "detect_environment", lambda: env)
    assert _backend.gpu_usable() is False
    assert _backend.no_gpu_message().endswith("_DeferredCallError: queued seed call failed")

    def explode() -> _select.EnvInfo:
        raise _DeferredCallError("boom")

    monkeypatch.setattr(_select, "detect_environment", explode)
    assert _backend.gpu_usable() is False  # never raises


def test_out_of_memory_is_recognised_under_both_torch_names(monkeypatch: pytest.MonkeyPatch) -> None:
    class NewOom(RuntimeError):
        pass

    class OldOom(RuntimeError):
        pass

    new_torch = type("torch", (), {"OutOfMemoryError": NewOom, "cuda": type("cuda", (), {})()})()
    old_torch = type("torch", (), {"cuda": type("cuda", (), {"OutOfMemoryError": OldOom})()})()
    monkeypatch.setitem(sys.modules, "torch", new_torch)
    assert _select._is_out_of_memory(NewOom("out of memory"))
    assert not _select._is_out_of_memory(RuntimeError("out of memory"))
    monkeypatch.setitem(sys.modules, "torch", old_torch)  # older torch: only torch.cuda.OutOfMemoryError
    assert _select._is_out_of_memory(OldOom("out of memory"))
    assert not _select._is_out_of_memory(NewOom("out of memory"))


@pytest.mark.parametrize("installed", [False, True])
def test_hint_for_an_amd_gpu_without_emeans_rocm(monkeypatch: pytest.MonkeyPatch, installed: bool) -> None:
    env = dataclasses.replace(ROCM_ENV, emeans_rocm=False)
    monkeypatch.setattr(_backend, "_find_spec", lambda name: installed)
    monkeypatch.setattr(_backend, "_dist_version", lambda name: "0.1.0")
    native = next(r for r in _select.default_rungs() if r.name == "native")
    choice = _select._gpu_choice(native, env, [], {"rocm-triton": "missing"}, [], False)
    assert choice.hint is not None
    assert "emeans-core[rocm]" in choice.hint
    assert ("0.1.0 is outside the supported range" if installed else "is not installed") in choice.hint
    assert "FP32" not in choice.hint  # stock faiss also trains in BF16 and FP16
    assert choice.fallback_reason is None  # nothing failed


def test_hint_after_installing_emeans_rocm_in_a_running_process(monkeypatch: pytest.MonkeyPatch) -> None:
    env = dataclasses.replace(ROCM_ENV, emeans_rocm=False)  # cached before the install
    monkeypatch.setattr(_backend, "_find_spec", lambda name: True)
    monkeypatch.setattr(_backend, "_dist_version", lambda name: "0.2.13")
    native = next(r for r in _select.default_rungs() if r.name == "native")
    hint = _select._gpu_choice(native, env, [], {"rocm-triton": "missing"}, [], False).hint
    assert hint is not None
    assert "restart the process" in hint
    assert "outside" not in hint


def test_no_hint_when_emeans_rocm_would_not_help() -> None:
    rungs = {r.name: r for r in _select.default_rungs()}
    nvidia = _select.EnvInfo(torch_importable=True, gpu_available=True, is_rocm=False, emeans_rocm=False)
    for rung, env in [("native", nvidia), ("native", ROCM_ENV), ("rocm-triton", ROCM_ENV)]:
        assert _select._gpu_choice(rungs[rung], env, [], {"rocm-triton": "x"}, [], False).hint is None
    without = dataclasses.replace(ROCM_ENV, emeans_rocm=False)  # rungs chosen by the caller:
    assert _select._gpu_choice(rungs["native"], without, [], {}, [], False).hint is None  # no Triton rung
    stock = rungs["native-stock"]
    assert _select._gpu_choice(stock, without, [], {"rocm-triton": "x"}, [], False).hint is None


def test_reports_name_the_engine_that_was_loaded(monkeypatch: pytest.MonkeyPatch) -> None:
    installed: dict[str, str] = {}
    monkeypatch.setattr(_backend, "_cache", {})
    monkeypatch.setattr(_backend, "_find_spec", lambda name: name in installed)
    monkeypatch.setattr(_backend, "_dist_version", lambda name: installed.get(name.replace("-", "_"), "1.0"))
    monkeypatch.setattr(_backend.importlib, "import_module", lambda name: name)
    assert _backend.gpu_engine() == "faiss.contrib.e_means"
    installed["emeans_rocm"] = "0.2.12"  # installed after the engine was loaded
    assert _backend.emeans_rocm_usable()
    assert _backend.gpu_engine() == "faiss.contrib.e_means"
    assert not _backend.runs_emeans_rocm()
    assert _backend.gpu_engine_source().startswith("faiss.contrib.e_means")
    _backend._cache.clear()
    assert _backend.gpu_engine_source() == "emeans-rocm 0.2.12"  # not loaded yet: the one that would be
    assert _backend.gpu_engine("faiss") == "faiss.contrib.e_means"
    assert _backend.gpu_engine() == "emeans_rocm"
    installed["emeans_rocm"] = "0.2.13"  # upgraded: the loaded module is still the old one
    assert _backend.gpu_engine_source() == "emeans-rocm 0.2.12"
    assert not _backend.runs_emeans_rocm("faiss")


def test_the_stock_engine_does_not_check_emeans_rocm(monkeypatch: pytest.MonkeyPatch) -> None:
    def explode() -> bool:
        raise AssertionError("emeans-rocm was checked (and may warn) for the stock engine")

    monkeypatch.setattr(_backend, "_cache", {})
    monkeypatch.setattr(_backend, "emeans_rocm_usable", explode)
    monkeypatch.setattr(_backend.importlib, "import_module", lambda name: name)
    assert _backend.gpu_engine("faiss") == "faiss.contrib.e_means"


def test_the_hint_is_in_the_run_report(monkeypatch: pytest.MonkeyPatch) -> None:
    def on_gpu(x: np.ndarray, k: int, **kwargs: Any) -> Any:
        options = {
            n: kwargs[n] for n in ("spherical", "seed", "nepochs", "unused_threshold", "max_points_per_centroid")
        }
        return _backend._fit_cpu(x, k, init_centroids=None, **options)

    monkeypatch.setattr(_backend, "_fit_gpu", on_gpu)
    chosen = Backend("native", "Fake AMD", assignment_backend="native", hint="install it")
    x = np.random.default_rng(0).standard_normal((100, 8), dtype=np.float32)
    assert fit(x, 4, spherical=False, backend=chosen).info["hint"] == "install it"
    assert fit(x, 4, spherical=False, device="cpu").info["hint"] is None
    fields = ("name", "kind", "device_name", "assignment_backend", "engine", "fallback_code", "fallback_reason")
    older = types.SimpleNamespace(**{name: getattr(chosen, name) for name in fields})
    assert fit(x, 4, spherical=False, backend=older).info["hint"] is None  # an object without the field


def test_detect_environment_is_public_and_cached() -> None:
    import emeans_core

    env = emeans_core.detect_environment()
    assert isinstance(env, emeans_core.EnvInfo)
    assert emeans_core.detect_environment() is env
