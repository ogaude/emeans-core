"""The matrix-product multi-probe path (`_by_row`) against the row-by-row leader rule (`_by_row_loop`)."""

from __future__ import annotations

import logging
import tracemalloc
from collections.abc import Callable
from typing import Any

import numpy as np
import pytest

from emeans_core import _backend, _dedup
from emeans_core import _dedup_core as core
from tests.conftest import near_duplicates


def _run(
    impl: Callable[..., None],
    x: np.ndarray,
    order: np.ndarray,
    probes: np.ndarray,
    threshold: float,
    ref_x: np.ndarray | None = None,
    ref_labels: np.ndarray | None = None,
    **kwargs: Any,
) -> tuple[np.ndarray, np.ndarray]:
    n, d = x.shape
    absorber = np.full(n, core.KEPT, dtype=np.int64)
    score = np.zeros(n, dtype=np.float32)
    kept: dict[int, core._Kept] = {}
    core._seed_reference(kept, d, ref_x, ref_labels)
    impl(x, order, probes, np.float32(threshold - core.TOL), kept, absorber, score, **kwargs)
    return absorber, score


def _vector(code: int, x: np.ndarray, ref_x: np.ndarray | None) -> np.ndarray:
    if code >= 0:
        return x[code]
    assert ref_x is not None
    return ref_x[core.decode_ref(code)]


def _assert_same(
    x: np.ndarray,
    ref_x: np.ndarray | None,
    got: tuple[np.ndarray, np.ndarray],
    want: tuple[np.ndarray, np.ndarray],
    *,
    ties: bool,
) -> None:
    (a, sa), (b, sb) = got, want
    assert np.array_equal(a == core.KEPT, b == core.KEPT), "different rows dropped"
    np.testing.assert_allclose(sa, sb, atol=1e-6)
    if not ties:
        assert np.array_equal(a, b)
        return
    # With exact copies, two kept rows can be equally similar; either is a correct leader as long
    # as it is the same vector (float rounding may pick a different copy).
    for i in np.flatnonzero((a != b) & (a != core.KEPT)):
        assert np.array_equal(_vector(int(a[i]), x, ref_x), _vector(int(b[i]), x, ref_x))


def _clustered_probes(x: np.ndarray, k: int, p: int, seed: int) -> np.ndarray:
    """Own cluster = nearest random centre, then the next nearest ones (like the transformer's probes)."""
    rng = np.random.default_rng(seed)
    centres = rng.standard_normal((k, x.shape[1])).astype(np.float32)
    return np.argsort(-(x @ centres.T), axis=1, kind="stable")[:, :p].astype(np.int64)


@pytest.mark.parametrize("p", [2, 3])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_matches_row_loop_on_near_duplicates(p: int, seed: int) -> None:
    x, _ = near_duplicates(1500, 0.3, dim=24, noise=0.25, seed=seed)
    probes = _clustered_probes(x, 25, p, seed)
    order = np.random.default_rng(seed).permutation(len(x))  # keep="longest"-like order
    want = _run(core._by_row_loop, x, order, probes, 0.92)
    got = _run(core._by_row, x, order, probes, 0.92)
    assert (want[0] != core.KEPT).sum() > 50
    _assert_same(x, None, got, want, ties=False)


@pytest.mark.parametrize("top", [1, 2, 8])
def test_truncated_candidate_lists_are_rechecked(top: int) -> None:
    """Small ``top`` with tight duplicate groups forces the recheck of truncated lists."""
    rng = np.random.default_rng(5)
    centres = rng.standard_normal((60, 16)).astype(np.float32)
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    x = np.repeat(centres, 20, axis=0) + 0.08 * rng.standard_normal((1200, 16)).astype(np.float32) / 4
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    probes = _clustered_probes(x, 12, 2, 5)
    order = rng.permutation(len(x))
    for threshold in (0.9, 0.97, 0.99):
        want = _run(core._by_row_loop, x, order, probes, threshold)
        got = _run(core._by_row, x, order, probes, threshold, top=top, block=97, tile=50)
        _assert_same(x, None, got, want, ties=False)


def test_exact_copies_and_references() -> None:
    """Piles of identical vectors (ties), reference rows (some identical to inputs), repeated probe ids."""
    rng = np.random.default_rng(7)
    base = rng.standard_normal((40, 12)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    x = base[rng.integers(0, 40, 900)]
    ref_x = np.vstack([base[:10], base[:5]])  # duplicated reference rows tie with each other
    k = 6
    probes = rng.integers(0, k, (len(x), 3)).astype(np.int64)
    probes[::7, 2] = probes[::7, 0]  # padded probes repeat the own cluster
    ref_labels = rng.integers(0, k, len(ref_x)).astype(np.int64)
    order = rng.permutation(len(x))
    want = _run(core._by_row_loop, x, order, probes, 0.95, ref_x, ref_labels)
    for top in (1, 3, 8):
        got = _run(core._by_row, x, order, probes, 0.95, ref_x, ref_labels, top=top, block=64, tile=100)
        _assert_same(x, ref_x, got, want, ties=True)


def test_rows_outside_order_are_ignored() -> None:
    """Rows matched elsewhere (store hits) are left out of ``order``: never visited, never leaders."""
    x, _ = near_duplicates(600, 0.4, dim=16, noise=0.2, seed=3)
    probes = _clustered_probes(x, 10, 2, 3)
    order = np.arange(len(x))[np.random.default_rng(3).random(len(x)) > 0.3]
    want = _run(core._by_row_loop, x, order, probes, 0.9)
    got = _run(core._by_row, x, order, probes, 0.9)
    _assert_same(x, None, got, want, ties=False)
    outside = np.setdiff1d(np.arange(len(x)), order)
    assert (got[0][outside] == core.KEPT).all()
    assert not np.isin(got[0], outside).any()


def test_empty_and_singleton() -> None:
    x = np.eye(4, dtype=np.float32)
    probes = np.zeros((4, 2), dtype=np.int64)
    for order in (np.arange(0), np.arange(1)):
        got = _run(core._by_row, x, order, probes, 0.9)
        assert (got[0] == core.KEPT).all()


def test_probes_skip_own_cluster_and_pad() -> None:
    from emeans_core import _dedup

    rng = np.random.default_rng(0)
    centroids = rng.standard_normal((5, 8)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    unit = rng.standard_normal((300, 8)).astype(np.float32)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    labels = rng.integers(0, 5, len(unit)).astype(np.int64)  # not always the nearest centroid
    for neighbors in (1, 2, 4):
        settings = _dedup._Settings(
            threshold=0.92,
            keep="first",
            num_clusters=None,
            max_cluster_size=4096,
            neighbor_clusters=neighbors,
            reference=None,
            normalize=True,
            device="cpu",
            precision="fp32",
            nepochs=None,
            init="auto",
            seed=1234,
            deterministic=False,
            gpu_threshold=1e6,
            block_size=1024,
        )
        probes, _ = _dedup._probes(settings, unit, labels, centroids, "cpu", {})
        near = np.argsort(-(unit @ centroids.T), axis=1, kind="stable")[:, : neighbors + 1]
        for row in range(len(unit)):
            others = [int(c) for c in near[row] if c != labels[row]][:neighbors]
            others += [int(labels[row])] * (neighbors - len(others))
            assert probes[row].tolist() == [int(labels[row]), *others]


# ---------------------------------------------------------------- GPU candidate products


def _gpu_cases() -> list[tuple[str, np.ndarray, np.ndarray, np.ndarray, float, np.ndarray | None, np.ndarray | None]]:
    cases = []
    x, _ = near_duplicates(1500, 0.3, dim=24, noise=0.25, seed=0)
    order = np.random.default_rng(0).permutation(len(x))
    cases.append(("near", x, order, _clustered_probes(x, 25, 2, 0), 0.92, None, None))
    rng = np.random.default_rng(7)
    base = rng.standard_normal((40, 12)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    xc = base[rng.integers(0, 40, 900)]
    ref_x = np.vstack([base[:10], base[:5]])
    probes = rng.integers(0, 6, (len(xc), 3)).astype(np.int64)
    probes[::7, 2] = probes[::7, 0]
    ref_labels = rng.integers(0, 6, len(ref_x)).astype(np.int64)
    cases.append(("copies", xc, rng.permutation(len(xc)), probes, 0.95, ref_x, ref_labels))
    return cases


@pytest.mark.gpu
@pytest.mark.parametrize("upload_once", [True, False])
def test_gpu_candidates_match_row_loop(
    upload_once: bool, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    if not upload_once:  # the vectors "do not fit": rows are uploaded per cluster
        original = core._GpuSims.__init__

        def per_cluster(self: core._GpuSims, x: np.ndarray) -> None:
            original(self, x)
            self.xg = None

        monkeypatch.setattr(core._GpuSims, "__init__", per_cluster)
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        for name, x, order, probes, threshold, ref_x, ref_labels in _gpu_cases():
            want = _run(core._by_row_loop, x, order, probes, threshold, ref_x, ref_labels)
            for top, tile in ((8, 8192), (2, 100)):
                got = _run(
                    core._by_row, x, order, probes, threshold, ref_x, ref_labels, top=top, tile=tile, device="gpu"
                )
                _assert_same(x, ref_x, got, want, ties=name == "copies")
    assert "GPU duplicate check failed" not in caplog.text


def test_gpu_failure_falls_back_to_cpu(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    def broken(self: core._GpuSims, x: np.ndarray) -> None:
        raise RuntimeError("HIP out of memory")

    monkeypatch.setattr(core._GpuSims, "__init__", broken)
    x, _ = near_duplicates(500, 0.3, dim=16, noise=0.2, seed=1)
    probes = _clustered_probes(x, 8, 2, 1)
    order = np.arange(len(x))
    with caplog.at_level(logging.WARNING, logger="emeans_core"):
        got = _run(core._by_row, x, order, probes, 0.9, device="gpu")
    assert "GPU duplicate check failed (HIP out of memory); using the CPU" in caplog.text
    _assert_same(x, None, got, _run(core._by_row_loop, x, order, probes, 0.9), ties=False)


# ---------------------------------------------------------------- single probe (neighbor_clusters=0, exact mode)


def _by_cluster_ref(x, order, probes, cut, kept, absorber, score, block=64, tile=100):  # type: ignore[no-untyped-def]
    core._by_cluster(x, order, probes[:, 0], cut, kept, absorber, score, block, tile)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("k", [1, 12])
def test_single_probe_matches_block_path_and_row_loop(device: str, k: int) -> None:
    """k=1 is exact mode (one cluster); k=12 is neighbor_clusters=0."""
    x, _ = near_duplicates(1200, 0.3, dim=20, noise=0.25, seed=11)
    probes = _clustered_probes(x, k, 1, 11)
    order = np.random.default_rng(11).permutation(len(x))
    ref_x = x[:40] + 0.01
    ref_x /= np.linalg.norm(ref_x, axis=1, keepdims=True)
    ref_labels = _clustered_probes(ref_x, k, 1, 11)[:, 0]
    loop = _run(core._by_row_loop, x, order, probes, 0.92, ref_x, ref_labels)
    blocks = _run(_by_cluster_ref, x, order, probes, 0.92, ref_x, ref_labels)
    # The former block path drops the same rows, but it took the first block's leader above the
    # threshold instead of the most similar kept row, so a few leaders and scores differ.
    assert np.array_equal(blocks[0] == core.KEPT, loop[0] == core.KEPT)
    for top, tile in ((8, 8192), (1, 70)):
        got = _run(core._by_row, x, order, probes, 0.92, ref_x, ref_labels, top=top, tile=tile, block=50, device=device)
        _assert_same(x, ref_x, got, loop, ties=False)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_single_probe_identical_pile(device: str) -> None:
    """Thousands of identical rows in one cluster: every copy is absorbed by the first one."""
    v = np.ones((1, 8), dtype=np.float32) / np.sqrt(8)
    x = np.vstack([np.repeat(v, 3000, axis=0), np.eye(8, dtype=np.float32)])
    probes = np.zeros((len(x), 1), dtype=np.int64)
    absorber, _ = core.leader_dedup(x, np.arange(len(x)), probes, 0.95, device=device)
    assert (absorber[1:3000] == 0).all()
    assert (absorber[3000:] == core.KEPT).all()
    assert absorber[0] == core.KEPT


# ---------------------------------------------------------------- dense clusters (review findings)


def _tie_vectors(rng: np.random.Generator, n: int, d: int) -> np.ndarray:
    """Unit vectors with four entries of +-0.5: every dot product is exact, so ties are frequent."""
    x = np.zeros((n, d), np.float32)
    for i in range(n):
        idx = rng.choice(d, 4, replace=False)
        x[i, idx] = rng.choice([-0.5, 0.5], 4) if rng.random() < 0.3 else 0.5
    return x


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_fuzz_exact_ties_against_row_loop(device: str) -> None:
    """Random probes, keep orders, references, ``top``, blocks and tiles (tiny blocks trigger the
    dense-cluster route often); exact dot products make every tie-break visible."""
    for seed in range(300 if device == "cpu" else 80):
        rng = np.random.default_rng(seed)
        n, d, k, p = int(rng.integers(1, 60)), int(rng.integers(5, 8)), int(rng.integers(1, 5)), int(rng.integers(1, 4))
        x = _tie_vectors(rng, n, d)
        probes = rng.integers(0, k, (n, p)).astype(np.int64)
        order = rng.permutation(n)[: int(rng.integers(0, n + 1))]
        ref_x = ref_labels = None
        if rng.random() < 0.5:
            nr = int(rng.integers(1, 10))
            ref_x, ref_labels = _tie_vectors(rng, nr, d), rng.integers(0, k + 1, nr).astype(np.int64)
        threshold = float(rng.choice([0.25, 0.5, 0.75, 1.0]))
        want = _run(core._by_row_loop, x, order, probes, threshold, ref_x, ref_labels)
        kw = {"top": int(rng.integers(1, 4)), "block": int(rng.integers(1, 20)), "tile": int(rng.integers(1, 20))}
        got = _run(core._by_row, x, order, probes, threshold, ref_x, ref_labels, device=device, **kw)
        assert np.array_equal(got[0], want[0]), f"seed {seed}"
        np.testing.assert_allclose(got[1], want[1], atol=1e-6)


def _blob(n: int, seed: int = 0) -> np.ndarray:
    """A dense blob: median similarity about 0.97, so with threshold 0.9 nearly all pairs qualify."""
    rng = np.random.default_rng(seed)
    centre = rng.standard_normal(64)
    x = centre + 0.15 * rng.standard_normal((n, 64))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_dense_blob_takes_the_kept_rows_route(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
    x = _blob(9000)  # more rows than one GPU block (4096), so the dense route can trigger there too
    rng = np.random.default_rng(1)
    probes = np.zeros((len(x), 2), dtype=np.int64)
    probes[:, 1] = rng.integers(0, 3, len(x))  # a few rows also probe two small clusters
    probes[::50, 0] = 1 + rng.integers(0, 2, len(probes[::50]))
    ref_x, ref_labels = x[:5] * 0.999 + 0.001, np.zeros(5, dtype=np.int64)
    ref_x = (ref_x / np.linalg.norm(ref_x, axis=1, keepdims=True)).astype(np.float32)
    order = rng.permutation(len(x))
    calls = []
    original = core._KeptSearch.best
    monkeypatch.setattr(core._KeptSearch, "best", lambda *a: calls.append(1) or original(*a))
    want = _run(core._by_row_loop, x, order, probes, 0.9, ref_x, ref_labels)
    got = _run(core._by_row, x, order, probes, 0.9, ref_x, ref_labels, block=256, device=device)
    assert calls, "the dense cluster was not routed to the kept-rows search"
    _assert_same(x, ref_x, got, want, ties=False)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
def test_identical_pile_is_linear_and_memory_bounded(device: str) -> None:
    n, d = 16_000, 64
    x = np.tile(np.eye(d, dtype=np.float32)[:1], (n, 1))
    for p in (1, 2):
        tracemalloc.start()
        absorber, _ = core.leader_dedup(x, np.arange(n), np.zeros((n, p), dtype=np.int64), 0.9, device=device)
        _, peak = tracemalloc.get_traced_memory()
        tracemalloc.stop()
        assert absorber[0] == core.KEPT
        assert (absorber[1:] == 0).all()
        assert peak < 120 * 2**20  # was about 560 MB before the dense route; an n x n matrix is 1 GB


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:bgemm_internal_cublaslt error:UserWarning")  # ROCm: no reduced-precision path
def test_gpu_reduced_precision_products_are_verified_on_cpu() -> None:
    import torch

    previous = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision("high")
    try:
        x, _ = near_duplicates(1500, 0.3, dim=24, noise=0.25, seed=0)
        probes = _clustered_probes(x, 25, 2, 0)
        order = np.arange(len(x))
        assert core._GpuSims(x).verify
        got = _run(core._by_row, x, order, probes, 0.92, device="gpu")
        for i in np.flatnonzero(got[0] != core.KEPT):  # every drop is backed by an FP32 CPU similarity
            assert float(x[i] @ x[got[0][i]]) >= 0.92 - core.TOL
        _assert_same(x, None, got, _run(core._by_row_loop, x, order, probes, 0.92), ties=False)
    finally:
        torch.set_float32_matmul_precision(previous)


@pytest.mark.gpu
@pytest.mark.filterwarnings("ignore:bgemm_internal_cublaslt error:UserWarning")
@pytest.mark.parametrize("scope", ["global", "matmul"])
def test_gpu_new_tf32_flags_keep_the_gpu_path(scope: str, caplog: pytest.LogCaptureFixture) -> None:
    """torch >= 2.9's ``fp32_precision = "tf32"`` makes the legacy precision getters raise; the check
    must read the new flags, verify on the CPU, and not fall back to the CPU for the whole run."""
    import torch

    matmul = torch.backends.cuda.matmul
    if not hasattr(matmul, "fp32_precision"):
        pytest.skip("torch < 2.9 has no fp32_precision flags")
    previous = (torch.backends.fp32_precision, matmul.fp32_precision)
    try:
        if scope == "global":  # matmul "none" inherits it ("ieee", left by a legacy setter, would override it)
            torch.backends.fp32_precision, matmul.fp32_precision = "tf32", "none"
        else:
            matmul.fp32_precision = "tf32"
        x, _ = near_duplicates(1500, 0.3, dim=24, noise=0.25, seed=0)
        probes = _clustered_probes(x, 25, 2, 0)
        order = np.arange(len(x))
        assert core._GpuSims(x).verify
        with caplog.at_level(logging.WARNING, logger="emeans_core"):
            got = _run(core._by_row, x, order, probes, 0.92, device="gpu")
        assert "GPU duplicate check failed" not in caplog.text
        _assert_same(x, None, got, _run(core._by_row_loop, x, order, probes, 0.92), ties=False)
    finally:
        torch.backends.fp32_precision, matmul.fp32_precision = previous


@pytest.mark.gpu
@pytest.mark.parametrize(
    ("bias", "mask"),
    [
        pytest.param(0x1000, 0x1FFF, id="tf32-nearest"),
        pytest.param(0, 0x1FFF, id="tf32-truncate"),
        pytest.param(0x8000, 0xFFFF, id="bf16-nearest"),
    ],
)
def test_gpu_reduced_precision_products_lose_no_drop(bias: int, mask: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Emulated reduced-precision inputs (TF32: 10 mantissa bits, bf16: 7) on pairs straddling the
    threshold: the GPU keeps pairs down to ``cut - margin`` and the CPU applies the exact cut, so
    results equal the FP32 loop."""
    import torch

    def tf32(t: torch.Tensor) -> torch.Tensor:
        return ((t.contiguous().view(torch.int32) + bias) & ~mask).view(torch.float32)

    tile = core._GpuSims.tile
    init = core._GpuSims.__init__

    def reduced_tile(self: core._GpuSims, qx: Any, q_pos: Any, mat: Any, *rest: Any) -> Any:
        return tile(self, tf32(qx), q_pos, tf32(mat), *rest)

    def verifying_init(self: core._GpuSims, x: np.ndarray) -> None:
        init(self, x)
        self.verify, self.margin = True, 2e-2

    monkeypatch.setattr(core._GpuSims, "tile", reduced_tile)
    monkeypatch.setattr(core._GpuSims, "__init__", verifying_init)
    rng = np.random.default_rng(0)
    d, threshold = 256, 0.9
    base = rng.standard_normal((200, d))
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    rows = [base]
    for s in rng.uniform(threshold - 2e-3, threshold + 2e-3, 800):
        a = base[rng.integers(200)]
        r = rng.standard_normal(d)
        r -= (r @ a) * a
        rows.append((s * a + np.sqrt(1 - s * s) * r / np.linalg.norm(r))[None])
    x = np.concatenate(rows)
    x = (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)
    order, probes = np.arange(len(x)), np.zeros((len(x), 1), dtype=np.int64)
    want = _run(core._by_row_loop, x, order, probes, threshold)
    got = _run(core._by_row, x, order, probes, threshold, device="gpu")
    assert (want[0] != core.KEPT).sum() > 300
    assert np.array_equal(got[0], want[0])


def test_reference_rows_follow_the_rows_lookup_after_an_earlier_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    """A fallback reported before the rows' lookup must not hide that lookup's own: the reference rows then go to
    the CPU with it."""
    rng = np.random.default_rng(0)
    centroids = rng.standard_normal((12, 8)).astype(np.float32)
    centroids /= np.linalg.norm(centroids, axis=1, keepdims=True)
    unit = rng.standard_normal((300, 8)).astype(np.float32)
    unit /= np.linalg.norm(unit, axis=1, keepdims=True)
    labels = rng.integers(0, 12, len(unit)).astype(np.int64)
    settings = _dedup._Settings(
        threshold=0.92, keep="first", num_clusters=None, max_cluster_size=4096, neighbor_clusters=2, reference=None,
        normalize=True, device="auto", precision="fp32", nepochs=None, init="auto", seed=1234, deterministic=False,
        gpu_threshold=1e6, block_size=1024,
    )  # fmt: skip
    real = _backend.nearest_centroids

    def lookup(x, c, m, *, backend="cpu", **kw):  # type: ignore[no-untyped-def]
        if backend == "gpu":
            raise RuntimeError("invalid device function")
        return real(x, c, m, **kw)

    monkeypatch.setattr(_backend, "nearest_centroids", lookup)
    monkeypatch.setattr(_backend, "check_memory_refusal", lambda *a, **k: None)
    monkeypatch.setattr(_backend, "release_gpu_memory", lambda: None)
    for before in ({}, {"check_fallback_code": "gpu_memory", "check_fallback_reason": "an earlier step"}):
        info = dict(before)
        probes, rows_on_gpu = _dedup._probes(settings, unit, labels, centroids, "gpu", info)
        assert not rows_on_gpu
        assert info["check_device"] == "cpu" and "neighbour-cluster lookup failed" in info["check_fallback_reason"]
        assert np.array_equal(probes, _dedup._probes(settings, unit, labels, centroids, "cpu", {})[0])
    info = {"check_fallback_code": "gpu_memory", "check_fallback_reason": "an earlier step"}
    monkeypatch.setattr(_backend, "nearest_centroids", lambda x, c, m, **kw: real(x, c, m))  # the GPU lookup works
    assert _dedup._probes(settings, unit, labels, centroids, "gpu", info)[1]
    assert info["check_fallback_reason"] == "an earlier step"
