"""make_assigner, and FP32-exact ranking when torch runs FP32 products in reduced precision."""

from __future__ import annotations

import pickle

import numpy as np
import pytest

from emeans_core import _assign, _backend, _select, default_rungs, make_assigner, nearest_centroids, select_backend
from tests.conftest import blobs


def _unit(n: int, d: int, seed: int) -> np.ndarray:
    x = np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _reference(x: np.ndarray, c: np.ndarray, spherical: bool) -> np.ndarray:
    if spherical:
        return np.argmax(x.astype(np.float64) @ c.astype(np.float64).T, axis=1)
    d = ((x[:, None, :].astype(np.float64) - c[None].astype(np.float64)) ** 2).sum(axis=2)
    return np.argmin(d, axis=1)


@pytest.mark.parametrize("spherical", [True, False])
def test_cpu_assigner_matches_the_reference(spherical: bool) -> None:
    x, c = _unit(500, 16, 0), _unit(12, 16, 1)
    assigner = make_assigner(c, spherical=spherical)
    scores, labels = assigner.assign(x)
    assert labels.dtype == np.int64 and scores.dtype == np.float32 and labels.shape == (500,)
    assert (labels == _reference(x, c, spherical)).mean() > 0.999
    assert make_assigner(c, spherical=spherical, backend=_select.CPU).assign(x)[1].tolist() == labels.tolist()


@pytest.mark.parametrize("spherical", [True, False])
def test_cpu_assigner_can_be_pickled(spherical: bool) -> None:
    """A CPU assigner can be saved or sent to another process: the copy gives the same results."""
    x, c = _unit(500, 16, 0), _unit(12, 16, 1)
    assigner = make_assigner(c, spherical=spherical)
    copy = pickle.loads(pickle.dumps(assigner))
    for got, expected in zip(copy.assign(x), assigner.assign(x), strict=True):
        np.testing.assert_array_equal(got, expected)


def test_assigner_rejects_bad_centroids() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        make_assigner(np.zeros((0, 4), np.float32), spherical=True)
    with pytest.raises(ValueError, match="NaN"):
        make_assigner(np.full((2, 4), np.nan, np.float32), spherical=True)


@pytest.mark.parametrize("spherical", [True, False])
@pytest.mark.parametrize("m", [1, 3])
def test_exact_top_survives_a_noisy_coarse_product(monkeypatch: pytest.MonkeyPatch, spherical: bool, m: int) -> None:
    """A coarse product off by up to 1e-2 (worse than TF32) still yields the exact FP32 ranking."""
    torch = pytest.importorskip("torch")
    x, c = _unit(3000, 32, 2), _unit(40, 32, 3)
    gen = torch.Generator().manual_seed(0)

    def noisy(rows: object, cents: object) -> object:
        ip = rows @ cents.T  # type: ignore[operator]
        return ip + 1e-2 * (2 * torch.rand(ip.shape, generator=gen) - 1)

    monkeypatch.setattr(_assign, "_coarse", noisy)
    scores, ids = _assign.exact_top(
        torch, torch.from_numpy(x), torch.from_numpy(c), m, spherical=spherical, centroids_np=c, rows_np=x
    )
    ref_s, ref_i = _assign._exact_cpu(x, c, m, spherical)
    assert ids.shape == (3000, m)
    assert (ids[:, 0] == ref_i[:, 0]).mean() > 0.999  # FP32 ties may differ in the last bit only
    np.testing.assert_allclose(scores, ref_s, atol=1e-5)


def test_exact_top_falls_back_to_the_cpu_for_unsafe_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    """A coarse product that hides the true nearest centroid from the candidates is caught."""
    torch = pytest.importorskip("torch")
    x, c = _unit(200, 16, 4), _unit(30, 16, 5)
    truth = _reference(x, c, True)

    def hiding(rows: object, cents: object) -> object:
        ip = (rows @ cents.T).clone()  # type: ignore[operator]
        ip[torch.arange(len(truth)), torch.from_numpy(truth)] -= 0.015  # within MARGIN, below many others
        return ip

    monkeypatch.setattr(_assign, "_coarse", hiding)
    monkeypatch.setattr(_assign, "EXTRA_CANDIDATES", 0)
    _, ids = _assign.exact_top(
        torch, torch.from_numpy(x), torch.from_numpy(c), 1, spherical=True, centroids_np=c, rows_np=x
    )
    assert (ids[:, 0] == truth).all()


def test_exact_top_euclidean_ranks_few_rows_on_the_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """The safety test compares keys on one scale: with an exact coarse product, Euclidean ranking
    sends only near-ties to the CPU (it used to send almost every row)."""
    torch = pytest.importorskip("torch")
    x, c = 3.0 * _unit(2000, 32, 6), _unit(40, 32, 7)
    sent: list[int] = []
    exact_cpu = _assign._exact_cpu

    def counting(rows: np.ndarray, cents: np.ndarray, m: int, spherical: bool) -> tuple[np.ndarray, np.ndarray]:
        sent.append(len(rows))
        return exact_cpu(rows, cents, m, spherical)

    monkeypatch.setattr(_assign, "_exact_cpu", counting)
    _, ids = _assign.exact_top(
        torch, torch.from_numpy(x), torch.from_numpy(c), 1, spherical=False, centroids_np=c, rows_np=x
    )
    assert (ids[:, 0] == _reference(x, c, False)).mean() > 0.999
    assert sum(sent) < 0.1 * len(x)


@pytest.mark.parametrize("spherical", [True, False])
def test_exact_top_ranks_in_bounded_slices(monkeypatch: pytest.MonkeyPatch, spherical: bool) -> None:
    """Slicing the rows to bound the temporaries changes nothing in the result."""
    torch = pytest.importorskip("torch")
    x, c = _unit(1000, 16, 8), _unit(20, 16, 9)
    args = (torch, torch.from_numpy(x), torch.from_numpy(c), 3)
    whole = _assign.exact_top(*args, spherical=spherical, centroids_np=c, rows_np=x)
    monkeypatch.setattr(_assign, "EXACT_BYTES", 4 * 11 * 16 * 77)  # slices of 77 rows
    sliced = _assign.exact_top(*args, spherical=spherical, centroids_np=c, rows_np=x)
    np.testing.assert_array_equal(sliced[1], whole[1])
    np.testing.assert_array_equal(sliced[0], whole[0])


def test_exact_top_slices_count_the_centroids(monkeypatch: pytest.MonkeyPatch) -> None:
    """Many centroids in a small dimension: the (rows, k) coarse product bounds the slice."""
    torch = pytest.importorskip("torch")
    x, c = _unit(600, 4, 10), _unit(300, 4, 11)
    seen: list[int] = []
    slice_fn = _assign._exact_top_slice

    def counting(torch_: object, rows: object, *args: object, **kwargs: object) -> object:
        seen.append(len(rows))  # type: ignore[arg-type]
        return slice_fn(torch_, rows, *args, **kwargs)  # type: ignore[arg-type]

    monkeypatch.setattr(_assign, "_exact_top_slice", counting)
    monkeypatch.setattr(_assign, "EXACT_BYTES", 4 * 300 * 100)  # 100 rows of k=300 scores
    _, ids = _assign.exact_top(
        torch, torch.from_numpy(x), torch.from_numpy(c), 1, spherical=True, centroids_np=c, rows_np=x
    )
    assert max(seen) == 100 and sum(seen) == 600
    assert (ids[:, 0] == _reference(x, c, True)).mean() > 0.999


def test_fp16_chunks_count_the_dimension() -> None:
    assert _backend._fp16_chunk_rows(1024, 100) * (2 * 1024 + 2 * 100) <= 1e9
    assert _backend._fp16_chunk_rows(8, 10) * (2 * 8 + 2 * 10) <= 1e9
    assert _backend._fp16_chunk_rows(1 << 20, 1 << 20) == 1024  # never fewer than 1024 rows


# ---------------------------------------------------------------- real GPU


@pytest.mark.gpu
@pytest.mark.parametrize("spherical", [True, False])
def test_real_gpu_assigner_matches_the_cpu(spherical: bool) -> None:
    x, c = _unit(20000, 64, 6), _unit(100, 64, 7)
    gpu = make_assigner(c, spherical=spherical, backend=select_backend(device="gpu", n=10, k=2))
    s_gpu, l_gpu = gpu.assign(x)
    s_cpu, l_cpu = make_assigner(c, spherical=spherical).assign(x)
    assert (l_gpu == l_cpu).mean() > 0.999
    np.testing.assert_allclose(s_gpu, s_cpu, atol=1e-4)
    native = select_backend(device="gpu", n=10, k=2, rungs=[r for r in default_rungs() if r.name == "native"])
    assert (make_assigner(c, spherical=spherical, backend=native).assign(x)[1] == l_cpu).mean() > 0.999


@pytest.fixture
def tf32_on() -> object:
    torch = pytest.importorskip("torch")
    matmul = torch.backends.cuda.matmul
    before = getattr(matmul, "fp32_precision", None)
    if before is None:
        old = matmul.allow_tf32
        matmul.allow_tf32 = True
        yield torch
        matmul.allow_tf32 = old
    else:
        matmul.fp32_precision = "tf32"
        yield torch
        matmul.fp32_precision = before


@pytest.mark.gpu
def test_real_labels_stay_fp32_under_tf32(tf32_on: object) -> None:
    """With TF32 on, GPU labels and nearest centroids still match an FP32 CPU ranking (R17)."""
    assert _backend.fp32_matmul_reduced(tf32_on)
    x, c = _unit(30000, 128, 8), _unit(256, 128, 9)
    ref = _assign._exact_cpu(x, c, 3, True)[1]
    labels = make_assigner(c, spherical=True, backend=select_backend(device="gpu", n=10, k=2)).assign(x)[1]
    assert (labels == ref[:, 0]).mean() > 0.9999
    near = nearest_centroids(x, c, 3, device="gpu")
    assert (near == ref).all(axis=1).mean() > 0.9999
    fitted = _backend.gpu_assign(c, x, spherical=True)
    assert (fitted == ref[:, 0]).mean() > 0.9999
    scores, scored = _backend.gpu_assign_scored(c, x, spherical=True)
    assert np.array_equal(scored, fitted)
    np.testing.assert_allclose(scores, (x * c[scored]).sum(axis=1), atol=1e-5)  # FP32, not TF32
    out = blobs(4, 50, dim=16)
    assert len(
        make_assigner(out[:4], spherical=True, backend=select_backend(device="gpu", n=10, k=2)).assign(out)[1]
    ) == len(out)
