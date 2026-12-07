"""``fit(labels="train")``: the labels captured in the last training pass."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest

from emeans_core import _backend, fit
from tests.conftest import blobs


def _scattered(n: int = 6000, d: int = 32) -> np.ndarray:
    """Rows without clear clusters: labels taken while centroids move differ from the final ones."""
    return np.random.default_rng(0).standard_normal((n, d), dtype=np.float32)


def _forbid(*args: Any, **kwargs: Any) -> None:
    raise AssertionError("the labelling pass ran")


def test_default_is_the_fp32_assignment() -> None:
    x = blobs(4, 50, dim=16)
    out = fit(x, 4, spherical=True, device="cpu")
    explicit = fit(x, 4, spherical=True, device="cpu", labels="fp32")
    assert out.info["labels"] == explicit.info["labels"] == "fp32"
    assert out.scores is not None
    assert np.array_equal(out.labels, explicit.labels)
    assert np.array_equal(out.centroids, explicit.centroids)


@pytest.mark.parametrize("nepochs", [1, 2.5, None])
@pytest.mark.parametrize("spherical", [False, True])
def test_cpu_train_labels(monkeypatch: pytest.MonkeyPatch, spherical: bool, nepochs: float | None) -> None:
    x = _scattered()
    if spherical:
        x /= np.linalg.norm(x, axis=1, keepdims=True)
    options: dict[str, Any] = {"spherical": spherical, "device": "cpu", "nepochs": nepochs, "init": "sample"}
    exact = fit(x, 100, **options)
    monkeypatch.setattr(_backend.cpu_engine(), "assign", _forbid)
    out = fit(x, 100, labels="train", **options)
    assert np.array_equal(out.centroids, exact.centroids)  # capturing labels does not change training
    assert out.labels.dtype == np.int64
    assert out.labels.shape == (len(x),)
    assert out.labels.min() >= 0
    assert out.labels.max() < 100
    same = (out.labels == exact.labels).mean()
    assert same > 0.5
    if nepochs is not None:  # the default's 20 epochs settle the centroids: no difference left
        assert same < 1.0
    assert out.scores is None
    assert out.info["labels"] == "train"
    assert out.info["assign_ns"] == 0
    assert set(out.info) == set(_backend.INFO_KEYS)


def test_rejected_combinations() -> None:
    x = blobs(4, 50, dim=16)
    with pytest.raises(ValueError, match="labels must be one of"):
        fit(x, 4, spherical=True, labels="bf16")
    with pytest.raises(ValueError, match="nepochs >= 1"):
        fit(x, 4, spherical=True, labels="train", nepochs=0.5)
    with pytest.raises(ValueError, match="trains on 40 of 200"):
        fit(x, 4, spherical=True, labels="train", max_points_per_centroid=10)
    out = fit(x, 4, spherical=True, device="cpu", labels="train", max_points_per_centroid=50)  # every row trains
    assert out.labels.min() >= 0


@pytest.mark.parametrize("captured", [None, np.array([0, -1, 1]), np.array([0, 1])])
def test_a_missing_label_is_an_error(captured: np.ndarray | None) -> None:
    with pytest.raises(RuntimeError, match="training label for every row"):
        _backend._captured_labels(captured, 3)


def test_memory_steps_leave_labelling_out(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_backend, "_label_bytes", lambda *args: 123)
    args = (None, None, 1000, 8, 10, False, None, False)
    assert _backend._steps_outside_training(*args)["labelling"] == 123
    assert _backend._steps_outside_training(*args, labelling=False)["labelling"] == 0


def test_cpu_fallback_keeps_train_labels(monkeypatch: pytest.MonkeyPatch) -> None:
    from emeans_core import Backend

    passed: dict[str, Any] = {}

    def broken(*args: Any, **kwargs: Any) -> None:
        passed.update(kwargs)  # checked below: fit catches an AssertionError raised here
        raise RuntimeError("HIP error")

    monkeypatch.setattr(_backend, "_fit_gpu", broken)
    gpu = Backend(name="native", device_name="test GPU", assignment_backend="native")
    out = fit(blobs(4, 50, dim=16), 4, spherical=True, backend=gpu, labels="train")
    assert passed["train_labels"] is True
    assert out.backend == "cpu"
    assert out.info["fallback_code"] == "gpu_error"
    assert out.info["labels"] == "train"
    assert out.scores is None


@pytest.mark.parametrize("nepochs", [0, -1, float("inf"), float("nan")])
@pytest.mark.parametrize("labels", ["fp32", "train"])
def test_invalid_nepochs(labels: str, nepochs: float) -> None:
    with pytest.raises(ValueError, match="nepochs must be a positive finite number"):
        fit(blobs(4, 50, dim=16), 4, spherical=True, nepochs=nepochs, labels=labels)


def test_the_last_pass_is_full_from_one_epoch_on() -> None:
    """What ``labels="train"`` relies on: the engines document fractional epochs, not their order."""
    x = _scattered(1000)
    for nepochs, rows in [(0.5, [500]), (1, [1000]), (1.5, [500, 1000]), (2.5, [1000, 500, 1000])]:
        out = fit(x, 10, spherical=False, device="cpu", nepochs=nepochs)
        assert list(out.info["recipe"]["epoch_rows"]) == rows


@pytest.mark.gpu
@pytest.mark.parametrize("nepochs", [2.5, 5])
@pytest.mark.parametrize("precision", ["fp32", "bf16", "fp16", "bf16-centered"])
def test_gpu_train_labels(monkeypatch: pytest.MonkeyPatch, precision: str, nepochs: float) -> None:
    import torch

    x = _scattered(60_000, 256)
    options: dict[str, Any] = {"spherical": False, "device": "gpu", "precision": precision, "nepochs": nepochs}
    fit(x[:5000], 20, **options)  # the BLAS workspaces torch keeps are not this fit's
    monkeypatch.setattr(_backend, "gpu_assign_scored", _forbid)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    out = fit(x, 245, labels="train", **options)
    peak = torch.cuda.max_memory_allocated() - before
    assert (out.backend, out.precision) == ("gpu", precision)
    assert list(out.info["recipe"]["epoch_rows"])[-1] == len(x)
    assert out.labels.dtype == np.int64
    assert out.labels.shape == (len(x),)
    assert out.labels.min() >= 0
    assert out.labels.max() < 245
    # Against this run's own centroids: the native rungs do not train the same way twice.
    nearest = _backend.nearest_centroids(x, out.centroids, 1, metric="l2")[:, 0]
    assert (out.labels == nearest).mean() > 0.5
    assert out.scores is None
    assert out.info["labels"] == "train"
    assert out.info["assign_ns"] == 0
    if out.info["memory_estimate_bytes"] is not None:
        assert out.info["memory_estimate_bytes"] >= peak


@pytest.mark.gpu
def test_an_engine_label_error_frees_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    def incomplete(captured: Any, n: int) -> None:
        raise RuntimeError("the e-means engine did not return a training label for every row")

    x = _scattered(60_000, 256)
    options: dict[str, Any] = {"spherical": False, "device": "gpu", "labels": "train"}
    fit(x[:5000], 20, **options)
    torch.cuda.empty_cache()
    before = torch.cuda.memory_allocated()
    monkeypatch.setattr(_backend, "_captured_labels", incomplete)
    with pytest.raises(RuntimeError, match="training label") as caught:
        fit(x, 245, **options)
    assert caught.value.__traceback__ is not None  # held, with the frames of the failed fit
    assert torch.cuda.memory_allocated() - before < 8 * len(x)  # less than the labels alone
