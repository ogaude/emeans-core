from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import pytest

from emeans_core import _backend, _select


def blobs(n_clusters: int, per: int, dim: int = 16, spread: float = 0.05, seed: int = 0) -> np.ndarray:
    """Well-separated unit-norm clusters, rows grouped by cluster."""
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    x = np.repeat(centers, per, axis=0) + spread * rng.standard_normal((n_clusters * per, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def near_duplicates(n_unique: int, dup_rate: float, dim: int, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors with injected near-duplicates; returns (x, source) where source[i] = original row or -1."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n_unique, dim)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    n_dup = int(n_unique * dup_rate)
    src = rng.integers(0, n_unique, n_dup)
    dups = base[src] + noise * rng.standard_normal((n_dup, dim)).astype(np.float32) / np.sqrt(dim)
    dups /= np.linalg.norm(dups, axis=1, keepdims=True)
    x = np.vstack([base, dups])
    source = np.concatenate([np.full(n_unique, -1), src])
    perm = rng.permutation(len(x))
    inverse = np.argsort(perm)
    source = np.where(source[perm] >= 0, inverse[np.maximum(source[perm], 0)], -1)
    return x[perm].astype(np.float32), source


@pytest.fixture(autouse=True)
def _fresh_backend() -> None:
    _backend.reset_backend_cache()


FAKE_ENV = _select.EnvInfo(
    torch_importable=True, gpu_available=True, is_rocm=False, emeans_rocm=False, device_name="Fake GPU"
)


@pytest.fixture
def fake_gpu(monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
    """A visible NVIDIA-like GPU whose probes pass; ``_backend._fit_gpu`` must be patched by the test."""
    monkeypatch.setattr(_backend, "gpu_available", lambda: True)
    monkeypatch.setattr(_select, "detect_environment", lambda: FAKE_ENV)
    monkeypatch.setattr(_select, "_run_probe", lambda *args: _select.ProbeResult(True, "auto", None))
    _select.clear_probe_cache()
    yield
    _select.clear_probe_cache()


def pytest_collection_modifyitems(config: pytest.Config, items: list[pytest.Item]) -> None:
    """Tests marked ``gpu`` skip themselves when no GPU is visible to torch (or torch is missing)."""
    if not any("gpu" in item.keywords for item in items) or _backend.gpu_available():
        return
    skip = pytest.mark.skip(reason="no GPU visible to torch")
    for item in items:
        if "gpu" in item.keywords:
            item.add_marker(skip)
