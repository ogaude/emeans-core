"""The certified GPU lookup: exact inner-product ranking, its error bound, and its fallbacks."""

from __future__ import annotations

import types
from typing import Any

import numpy as np
import pytest

from emeans_core import _backend, _certified, nearest_centroids


def _truth(x: np.ndarray, c: np.ndarray, m: int) -> np.ndarray:
    """float64 products of the m nearest, largest first: the exact ranking's values (ties need no order)."""
    scores = x.astype(np.float64) @ c.astype(np.float64).T
    return -np.sort(-scores, axis=1)[:, :m]


def _scores(x: np.ndarray, c: np.ndarray, ids: np.ndarray) -> np.ndarray:
    return np.einsum("rd,rmd->rm", x.astype(np.float64), c.astype(np.float64)[ids])


def _same(got: np.ndarray, truth: np.ndarray) -> None:
    """The exact ranking: the same float64 products, up to float64's own summation order."""
    np.testing.assert_allclose(got, truth, rtol=0, atol=1e-12 * max(1.0, float(np.abs(truth).max(initial=0))))


def _unit(a: np.ndarray) -> np.ndarray:
    return (a / np.linalg.norm(a, axis=1, keepdims=True)).astype(np.float32)


def test_the_bound_follows_the_norms() -> None:
    b = _certified.error_bound(768, np.array([1.0, 2.0, 0.0]), 1.0)
    assert 2e-3 < b[0] < 2.2e-3  # twice the 1.03e-3 of the analysis
    assert 1.9 * b[0] < b[1] < 2 * b[0]  # the subnormal term grows with the sum of the norms
    assert 0 < b[2] < 1e-5  # zero rows: the subnormal term only


def test_only_rocm_with_enough_work_takes_it() -> None:
    hip = types.SimpleNamespace(version=types.SimpleNamespace(hip="7.0"))
    cuda = types.SimpleNamespace(version=types.SimpleNamespace(hip=None))
    big = int(_certified.MIN_WORK)
    assert _certified.usable(hip, big, 50_000, 3, 1) or not _has_triton()
    assert not _certified.usable(cuda, big, 50_000, 3, 1)
    assert not _certified.usable(types.SimpleNamespace(), big, 50_000, 3, 1)
    assert _certified.usable(hip, 100_000, 50_000, 3, 1) or not _has_triton()  # 5e9
    assert not _certified.usable(hip, 100_000, 50_000, 1, 1)  # one neighbour: 5e11 needed
    assert _certified.usable(hip, 100_000, 10_000, 1, 768) or not _has_triton()  # 7.7e11
    assert not _certified.usable(hip, 20_000, 141, 3, 384)  # 1.1e9: the plain path was faster
    assert not _certified.usable(hip, 1000, 50_000, 3, 1)  # too little work
    assert _certified.usable(hip, big, 50_000, _certified.MAX_M, 1) or not _has_triton()
    assert not _certified.usable(hip, big, 50_000, _certified.MAX_M + 1, 1)  # too few spare slots
    assert not _certified.usable(hip, big, _certified.SLOTS, 3, 1)  # every centroid is a candidate


def _has_triton() -> bool:
    try:
        import triton  # noqa: F401
    except Exception:
        return False
    return True


@pytest.fixture
def rocm() -> Any:
    torch = _backend._torch()
    if not torch.cuda.is_available() or getattr(torch.version, "hip", None) is None or not _has_triton():
        pytest.skip("needs a ROCm GPU and Triton")
    return torch


@pytest.fixture
def always(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_certified, "MIN_WORK", 0)
    monkeypatch.setattr(_certified, "MIN_WORK_ONE", 0)


def _run(x: np.ndarray, c: np.ndarray, m: int, monkeypatch: pytest.MonkeyPatch) -> tuple[np.ndarray, float]:
    """The certified lookup, and the share of rows that went to the FP32 brute force."""
    real = _backend._nearest_gpu_fp32
    taken = [0]

    def counted(torch: Any, part: np.ndarray, *args: Any) -> np.ndarray:
        taken[0] += len(part)
        return real(torch, part, *args)

    monkeypatch.setattr(_backend, "_nearest_gpu_fp32", counted)
    got = _backend._nearest_certified(x, c, m, chunk=_backend._LOOKUP_CHUNK, check=False)
    assert got is not None
    return got, taken[0] / len(x)


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("n", "d", "k", "m"), [(3000, 768, 5000, 3), (2000, 1000, 1003, 4), (5000, 16, 9, 1), (999, 70, 300, 4)]
)
def test_certified_rows_have_the_exact_ranking(
    rocm: Any, always: None, n: int, d: int, k: int, m: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    rng = np.random.default_rng(d)
    x, c = _unit(rng.standard_normal((n, d))), _unit(rng.standard_normal((k, d)))
    got, brute = _run(x, c, m, monkeypatch)
    _same(_scores(x, c, got), _truth(x, c, m))
    assert brute < 0.05  # 1.8% at m = 4, d = 1000


@pytest.mark.gpu
def test_near_ties_and_copies_at_the_cut(rocm: Any, always: None, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(1)
    d, m = 256, 3
    base = _unit(rng.standard_normal((200, d)))
    # Each centroid comes with an exact copy and others within 1e-6 to 1e-3 of it, so that ties and
    # near-ties sit at every place of the ranking, the m-th included; with 12 within 1e-4 (more than the
    # kernel's 8 slots, closer than float16 can tell), rows cannot be certified and take the fallback.
    near = [base + s * rng.standard_normal(base.shape).astype(np.float32) for s in [1e-6, 1e-3] + [1e-4] * 12]
    c = _unit(np.concatenate([base, base, *near]))
    x = _unit(base[rng.integers(0, len(base), 4000)] + 0.05 * rng.standard_normal((4000, d)).astype(np.float32))
    got, brute = _run(x, c, m, monkeypatch)
    _same(_scores(x, c, got), _truth(x, c, m))
    assert brute > 0.5


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1e-3, 1.0, 5.0])  # 5: products up to about 12,000
def test_rows_of_any_norm(rocm: Any, always: None, scale: float, monkeypatch: pytest.MonkeyPatch) -> None:
    rng = np.random.default_rng(2)
    x = (rng.standard_normal((3000, 128)) * rng.uniform(0.1, 10, (3000, 1)) * scale).astype(np.float32)
    c = (rng.standard_normal((2000, 128)) * rng.uniform(0.5, 2, (2000, 1))).astype(np.float32)
    got, _ = _run(x, c, 4, monkeypatch)
    _same(_scores(x, c, got), _truth(x, c, 4))


@pytest.mark.gpu
@pytest.mark.parametrize("scale", [1e-6, 1.0, 1e3])
def test_the_kernel_stays_within_half_the_bound(rocm: Any, scale: float) -> None:
    from emeans_core._topk_kernel import top_slots

    torch = rocm
    rng = np.random.default_rng(3)
    d = 768
    x = (rng.standard_normal((4000, d)) * scale).astype(np.float32)  # 1e-6: float16 subnormals
    x[:10, ::2] = 0
    c = _unit(rng.standard_normal((3000, d)))
    ids, values = top_slots(torch.from_numpy(x).cuda().half(), torch.from_numpy(c).cuda().half())
    ids, values = ids.long().cpu().numpy(), values.double().cpu().numpy()
    err = np.abs(values - _scores(x, c, ids))
    bound = _certified.error_bound(d, np.linalg.norm(x.astype(np.float64), axis=1), 1.0)
    assert (err <= bound[:, None] / 2.02).all()  # within the analysis, before its margin
    assert (np.diff(values, axis=1) <= 0).all()  # largest first


@pytest.mark.gpu
@pytest.mark.parametrize("precision", ["fp32", "fp16"])
def test_public_lookup_takes_it(rocm: Any, always: None, precision: str) -> None:
    rng = np.random.default_rng(4)
    x, c = _unit(rng.standard_normal((2000, 64))), _unit(rng.standard_normal((500, 64)))
    got = nearest_centroids(x, c, 3, device="gpu", precision=precision)
    np.testing.assert_allclose(_scores(x, c, got), _truth(x, c, 3), atol=64 * 2.0**-23)
    with pytest.raises(ValueError, match="NaN or infinite"):
        nearest_centroids(np.where(np.arange(64) == 3, np.nan, x[:1]), c, 3, device="gpu", precision=precision)


@pytest.mark.gpu
def test_a_failed_kernel_leaves_the_plain_path(rocm: Any, always: None, monkeypatch: pytest.MonkeyPatch) -> None:
    from emeans_core import _topk_kernel

    rng = np.random.default_rng(5)
    x, c = _unit(rng.standard_normal((500, 32))), _unit(rng.standard_normal((100, 32)))
    plain = _backend._nearest_centroids_fp16(x, c, 3)

    def broken(*args: Any) -> Any:
        raise RuntimeError("kernel failed")

    monkeypatch.setattr(_topk_kernel, "top_slots", broken)
    monkeypatch.setattr(_backend, "_warned", set(), raising=False)
    np.testing.assert_array_equal(_backend.nearest_centroids(x, c, 3, backend="gpu", precision="fp16"), plain)


@pytest.mark.gpu
def test_rows_beyond_float16_keep_the_plain_path(rocm: Any, always: None) -> None:
    rng = np.random.default_rng(6)
    x, c = _unit(rng.standard_normal((500, 32))) * np.float32(1e5), _unit(rng.standard_normal((100, 32)))
    assert _backend._nearest_certified(x, c, 3, chunk=_backend._LOOKUP_CHUNK, check=False) is None


@pytest.mark.gpu
def test_gpu_memory_stays_within_the_bound(rocm: Any, always: None, monkeypatch: pytest.MonkeyPatch) -> None:
    torch = rocm
    rng = np.random.default_rng(7)
    n, d, k, m = 40_000, 256, 6000, 3
    x, c = _unit(rng.standard_normal((n, d))), _unit(rng.standard_normal((k, d)))
    # A bound so wide that no row is certified: every row is rescored, then brute forced.
    monkeypatch.setattr(_certified, "error_bound", lambda d, norms, c_norm: torch.full_like(norms, 10.0))
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    got = _backend._nearest_certified(x, c, m, chunk=_backend._LOOKUP_CHUNK, check=False)
    peak = torch.cuda.max_memory_allocated() - before
    assert got is not None
    assert 0 < peak <= _certified.gpu_bytes(n, d, k)
    np.testing.assert_allclose(_scores(x, c, got), _truth(x, c, m), atol=d * 2.0**-23)
