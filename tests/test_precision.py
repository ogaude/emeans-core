"""Backend.supported_precisions, precision="bf16-centered", and float16 nearest centroids."""

from __future__ import annotations

import logging
from typing import Any

import numpy as np
import pytest
from sklearn.metrics import adjusted_rand_score

from emeans_core import Backend, _backend, _select, default_rungs, fit, nearest_centroids, select_backend
from tests.conftest import blobs

TRITON = Backend("rocm-triton", "Fake AMD", assignment_backend="auto")


class _RocmModule:
    """An emeans-rocm-like engine module whose supported() answers from a table."""

    def __init__(self, answers: dict[str, str | None]) -> None:
        self.answers = answers
        self.asked: list[tuple[str, bool, str]] = []

    def supported(self, device: str, dtype: str, *, spherical: bool, backend: str) -> str | None:
        self.asked.append((dtype, spherical, backend))
        return self.answers.get(dtype)


def _engine(monkeypatch: pytest.MonkeyPatch, module: Any, *, rocm: bool) -> None:
    monkeypatch.setattr(_backend, "gpu_engine", lambda engine=None: module)
    monkeypatch.setattr(_backend, "runs_emeans_rocm", lambda engine=None: engine is None and rocm)


def test_cpu_and_native_backends_are_fp32_only() -> None:
    assert _select.CPU.supported_precisions() == ("fp32",)
    native = Backend("native", "gpu", assignment_backend="native")
    assert native.supported_precisions(probe=True) == ("fp32",)


def test_emeans_rocm_answers_from_supported(monkeypatch: pytest.MonkeyPatch) -> None:
    module = _RocmModule({"float32": "triton", "bfloat16": "triton", "float16": None})
    _engine(monkeypatch, module, rocm=True)
    assert TRITON.supported_precisions() == ("fp32", "bf16", "bf16-centered")
    assert {a[2] for a in module.asked} == {"auto"}  # the rung's assignment backend is what is asked


def test_cute_refuses_spherical_centred_casts(monkeypatch: pytest.MonkeyPatch) -> None:
    _engine(monkeypatch, _RocmModule({"float32": "cute", "bfloat16": "cute", "float16": "cute"}), rocm=True)
    assert TRITON.supported_precisions(spherical=True) == ("fp32", "bf16", "fp16")
    assert TRITON.supported_precisions(spherical=False) == ("fp32", "bf16", "fp16", "bf16-centered")


@pytest.mark.parametrize("bf16", [True, False])
def test_stock_faiss_uses_the_static_table(monkeypatch: pytest.MonkeyPatch, bf16: bool) -> None:
    _engine(monkeypatch, object(), rocm=False)
    monkeypatch.setattr(_select, "_bf16_device", lambda: bf16)
    nvidia = Backend("nvidia-auto", "gpu", assignment_backend="auto")
    if bf16:
        assert nvidia.supported_precisions(spherical=True) == ("fp32", "bf16", "fp16")
        assert nvidia.supported_precisions(spherical=False) == ("fp32", "bf16", "fp16", "bf16-centered")
    else:
        assert nvidia.supported_precisions(spherical=False) == ("fp32", "fp16")


def test_probe_keeps_only_the_precisions_that_train(monkeypatch: pytest.MonkeyPatch) -> None:
    _engine(monkeypatch, _RocmModule(dict.fromkeys(("float32", "bfloat16", "float16"), "triton")), rocm=True)
    tried: list[str] = []

    def fake(name: str, assignment: str, precision: str, engine: str | None, spherical: bool) -> _select.ProbeResult:
        tried.append(precision)
        return _select.ProbeResult(precision != "fp16", assignment, None)

    monkeypatch.setattr(_select, "_probe_precision", fake)
    assert TRITON.supported_precisions(probe=True) == ("fp32", "bf16", "bf16-centered")
    assert tried == ["fp32", "bf16", "fp16", "bf16-centered"]


def test_probe_trains_only_the_spherical_mode_asked_about(monkeypatch: pytest.MonkeyPatch) -> None:
    """Stock faiss refuses a centred cast on spherical data; that must not hide it for spherical=False."""
    _engine(monkeypatch, object(), rocm=False)
    monkeypatch.setattr(_select, "_bf16_device", lambda: True)
    seen: list[tuple[str, tuple[bool, ...]]] = []

    def run(assignment: str, precision: str, engine: str | None, modes: tuple[bool, ...]) -> _select.ProbeResult:
        seen.append((precision, modes))
        refused = precision == "bf16-centered" and True in modes
        return _select.ProbeResult(not refused, assignment, "centred cast refused" if refused else None)

    monkeypatch.setattr(_select, "_run_probe", run)
    _select.clear_probe_cache()
    nvidia = Backend("nvidia-auto", "gpu", assignment_backend="auto")
    assert nvidia.supported_precisions(spherical=False, probe=True) == ("fp32", "bf16", "fp16", "bf16-centered")
    assert {modes for _, modes in seen} == {(False,)}
    assert nvidia.supported_precisions(spherical=True, probe=True) == ("fp32", "bf16", "fp16")
    _select.clear_probe_cache()


def test_bf16_centered_on_the_cpu_runs_fp32_with_a_warning(caplog: pytest.LogCaptureFixture) -> None:
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        out = fit(blobs(3, 20), 3, spherical=True, device="cpu", precision="bf16-centered")
    assert out.precision == "fp32"
    assert "'bf16-centered' is not available on the CPU backend" in caplog.text


def test_fp16_nearest_needs_the_gpu_and_inner_product() -> None:
    x = blobs(3, 10)
    with pytest.raises(ValueError, match="needs a GPU device"):
        nearest_centroids(x, x[:3], 2, precision="fp16")
    with pytest.raises(ValueError, match="needs a GPU device"):
        nearest_centroids(x, x[:3], 2, device="gpu", metric="l2", precision="fp16")
    with pytest.raises(ValueError, match="precision must be"):
        nearest_centroids(x, x[:3], 2, precision="bf16")  # type: ignore[arg-type]


# ---------------------------------------------------------------- real GPU


@pytest.mark.gpu
def test_real_precision_answers() -> None:
    choice = select_backend(device="gpu", n=10, k=2)
    static = choice.supported_precisions()
    assert static[0] == "fp32"
    probed = choice.supported_precisions(probe=True)
    assert set(probed) <= set(static)
    if choice.name == "rocm-triton":
        assert static == ("fp32", "bf16", "fp16", "bf16-centered")
    native = select_backend(device="gpu", n=10, k=2, rungs=[r for r in default_rungs() if r.name == "native"])
    assert native.supported_precisions() == ("fp32",)


def _tight_cone(n: int, d: int, k: int, seed: int) -> np.ndarray:
    """Unit vectors in a narrow cone around one direction, in k sub-groups (where a plain BF16 cast
    loses resolution and centring helps, emeans-dify's reason for it)."""
    rng = np.random.default_rng(seed)
    axis = rng.standard_normal(d)
    axis /= np.linalg.norm(axis)
    centres = axis + 0.05 * rng.standard_normal((k, d))
    x = np.repeat(centres, n // k, axis=0) + 0.01 * rng.standard_normal((n // k * k, d))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


@pytest.mark.gpu
def test_real_bf16_centered_trains_and_tracks_fp32() -> None:
    choice = select_backend(device="gpu", n=10, k=2)
    if "bf16-centered" not in choice.supported_precisions():
        pytest.skip("bf16-centered not supported on this GPU backend")
    x = _tight_cone(8000, 64, 16, seed=0)
    fp32 = fit(x, 16, spherical=True, device="gpu", seed=3)
    centered = fit(x, 16, spherical=True, device="gpu", seed=3, precision="bf16-centered")
    assert centered.precision == "bf16-centered"
    version = _backend._dist_version("emeans-rocm")
    if _backend.emeans_rocm_usable() and (version is None or _backend._version_tuple(version) >= (0, 2, 12)):
        assert centered.info["memory_estimate_bytes"] > fp32.info["memory_estimate_bytes"]
    else:  # stock faiss has no estimate; older emeans-rocm refuses quantizers
        assert centered.info["memory_estimate_bytes"] is None
    assert adjusted_rand_score(fp32.labels, centered.labels) >= 0.9


@pytest.mark.gpu
def test_real_stock_engine_refuses_spherical_centred_casts(caplog: pytest.LogCaptureFixture) -> None:
    stock = [r for r in default_rungs() if r.name == "native-stock"]
    env = _select.detect_environment()
    if not stock[0].applies(env):  # type: ignore[attr-defined]
        pytest.skip("native-stock does not apply here")
    choice = select_backend(device="gpu", n=10, k=2, rungs=stock)
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        out = fit(blobs(8, 100, dim=32, spread=0.2), 8, spherical=True, backend=choice, precision="bf16-centered")
    assert out.precision == "fp32"
    assert "needs emeans-rocm" in caplog.text


@pytest.mark.gpu
@pytest.mark.parametrize("m", [1, 3, 6])
def test_real_fp16_nearest_matches_fp32_away_from_ties(m: int) -> None:
    rng = np.random.default_rng(m)
    x = rng.standard_normal((20000, 64)).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    c = rng.standard_normal((300, 64)).astype(np.float32)
    c /= np.linalg.norm(c, axis=1, keepdims=True)
    exact = nearest_centroids(x, c, m)
    half = nearest_centroids(x, c, m, device="gpu", precision="fp16")
    assert half.shape == exact.shape
    sims = np.sort(x @ c.T, axis=1)[:, ::-1]
    clear = sims[:, 0] - sims[:, 1] > 1e-2  # nearest centroid not a near-tie at float16 resolution
    assert np.array_equal(half[clear, 0], exact[clear, 0])
    assert (half[:, 0] == exact[:, 0]).mean() > 0.99
    rows = list(x[:500])  # a list of rows works like the same rows as a matrix, as on the other paths
    as_matrix = nearest_centroids(x[:500], c, m, device="gpu", precision="fp16")
    from_list = nearest_centroids(rows, c, m, device="gpu", precision="fp16")
    # Same centroids per row where the m-th and next are clearly apart: float16 ties come out in
    # any order, even between two identical calls.
    apart = sims[:500, m - 1] - sims[:500, m] > 1e-2
    assert apart.mean() > 0.2  # enough rows to compare
    assert np.array_equal(np.sort(from_list[apart], axis=1), np.sort(as_matrix[apart], axis=1))


def test_fp16_scoring_bound() -> None:
    top = float(np.finfo(np.float16).max)
    assert _backend._fp16_safe(1.0, 1.0)
    assert _backend._fp16_safe(200.0, 300.0)  # products up to 60,000
    assert not _backend._fp16_safe(300.0, 300.0)  # an inner product may reach 90,000
    assert not _backend._fp16_safe(top * 2, 1e-6)  # the rows themselves do not fit in float16
    assert not _backend._fp16_safe(float("inf"), 1.0)
    assert not _backend._fp16_safe(float("nan"), 1.0)
    big = np.full((3, 4), 1e20, dtype=np.float32)  # squared norms overflow float32: inf, not an error
    assert _backend._max_norm(big) == float("inf")
    assert _backend._max_norm(np.empty((0, 4), dtype=np.float32)) == 0.0


@pytest.mark.gpu
def test_real_fp16_nearest_scores_large_norms_in_fp32(caplog: pytest.LogCaptureFixture) -> None:
    rng = np.random.default_rng(0)
    x = rng.standard_normal((1000, 64)).astype(np.float32) * 100  # norms about 800: float16 overflows
    c = rng.standard_normal((16, 64)).astype(np.float32) * 100
    _backend.reset_backend_cache()
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        half = nearest_centroids(x, c, 2, device="gpu", precision="fp16")
    assert "exceed the fp16 range" in caplog.text
    sims = np.sort(x @ c.T, axis=1)[:, ::-1]
    apart = sims[:, 0] - sims[:, 1] > 1.0  # nearest centroid clearly apart at FP32 (TF32) resolution
    assert apart.mean() > 0.9
    assert np.array_equal(half[apart, 0], nearest_centroids(x, c, 2)[apart, 0])


@pytest.mark.gpu
@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_real_fp16_fit_beyond_the_range_trains_in_fp32(sign: float, caplog: pytest.LogCaptureFixture) -> None:
    """The range check reads ``max`` and ``-min`` (no copy of the rows): a value beyond float16's largest finite
    value on either side trains in FP32."""
    x = np.random.default_rng(0).standard_normal((2000, 16)).astype(np.float32)
    x[7, 3] = sign * 7e4  # float16 tops out at 65504
    _backend.reset_backend_cache()
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        out = _backend.fit(x, 8, spherical=False, device="gpu", precision="fp16", seed=0)
    assert "exceed the fp16 range" in caplog.text
    assert out.precision == "fp32"
    inside = np.clip(x, -6e4, 6e4)
    assert _backend.fit(inside, 8, spherical=False, device="gpu", precision="fp16", seed=0).precision == "fp16"
