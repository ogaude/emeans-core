"""connected_pairs: groups, similarities and pairs against a loop over every pair."""

from __future__ import annotations

import contextlib
import gc
import tracemalloc
from typing import Any

import numpy as np
import pytest

from emeans_core import (
    GpuMemoryError,
    PairGroups,
    ReferenceVectors,
    _backend,
    _blocks,
    _certified,
    _dedup_core,
    _pairs,
    connected_pairs,
    dedup,
    fit,
)
from tests.conftest import blobs, near_duplicates


def _signs(n: int, rng: np.random.Generator, d: int = 16) -> np.ndarray:
    """Unit rows of +-1/sqrt(d) entries (d a power of 4): similarities exact in FP32."""
    return ((rng.integers(0, 2, size=(n, d)) - 0.5) * (2 / np.sqrt(d))).astype(np.float32)


def _clusters(x: np.ndarray, labels: np.ndarray, centroids: np.ndarray, m: int) -> list[set[int]]:
    """The clusters each row is compared in: its own and its m nearest others."""
    unit = centroids / np.linalg.norm(centroids, axis=1, keepdims=True)
    out = []
    for row, own in zip(x, labels.tolist(), strict=True):
        near = [c for c in np.argsort(-(unit @ row)).tolist() if c != own]
        out.append({own, *near[:m]})
    return out


def _brute(
    x: np.ndarray, threshold: float, clusters: list[set[int]], labels: np.ndarray, types: list[Any] | None, limit: Any
) -> dict[str, Any]:
    n = len(x)
    group = list(range(n))
    found: list[tuple[int, int, float]] = []
    compared = 0
    for i in range(n):
        for j in range(i + 1, n):
            if types is not None and types[i] != types[j]:
                continue
            if not (x[i].any() and x[j].any()):
                continue
            if labels[i] not in clusters[j] and labels[j] not in clusters[i]:
                continue
            compared += 1
            s = float(x[i] @ x[j])
            if s >= threshold:
                found.append((i, j, s))
                a, b = sorted((group[i], group[j]))
                group = [a if g == b else g for g in group]
    highest, lowest, partner = [float("nan")] * n, [float("nan")] * n, [-1] * n
    for r in range(n):
        mine = [(-s, j if i == r else i) for i, j, s in found if r in (i, j)]
        if mine:
            top, partner[r] = min(mine)
            highest[r], lowest[r] = -top, -max(mine)[0]
    listed = [p for p in found if limit is None or group.count(group[p[0]]) <= limit]
    return {
        "group": group,
        "highest": highest,
        "lowest": lowest,
        "partner": partner,
        "pair_count": len(found),
        "comparisons": compared,
        "pairs": listed,
    }


def _check(got: PairGroups, want: dict[str, Any]) -> None:
    for name in ("group", "partner", "highest", "lowest"):
        np.testing.assert_array_equal(getattr(got, name), np.asarray(want[name]), err_msg=name)
    assert (got.pair_count, got.comparisons) == (want["pair_count"], want["comparisons"])
    assert list(zip(*(a.tolist() for a in got.pairs), strict=True)) == want["pairs"]


def _case(seed: int, monkeypatch: pytest.MonkeyPatch) -> tuple[np.ndarray, float, dict[str, Any], dict[str, Any]]:
    rng = np.random.default_rng(seed)
    n = int(rng.integers(2, 160))
    x = _signs(n, rng)
    x[rng.random(n) < 0.1] = 0
    monkeypatch.setattr(_pairs, "_MAX_ELEMENTS", int(rng.integers(40, 4000)))  # many batches and chunks
    monkeypatch.setattr(_pairs, "_HELD_PAIRS", int(rng.integers(1, 50)))  # dropped as it runs
    threshold = float(rng.choice([0.25, 0.5, 0.75]))
    limit = [None, 0, 2, 3, 8][seed % 5]
    kwargs: dict[str, Any] = {"zero_rows": "keep", "list_pairs_up_to": limit}
    types = rng.integers(0, 3, n).tolist() if seed % 2 else None
    if seed % 3:
        k, m = int(rng.integers(1, 9)), int(rng.integers(0, 4))
        labels, centroids = rng.integers(0, k, n), rng.standard_normal((k, 16)).astype(np.float32)
        # Zero rows are near every centroid, but are compared with nothing.
        clusters = _clusters(x, labels, centroids, m)
        kwargs.update(blocking=(labels, centroids), neighbor_clusters=m)
    else:
        labels, clusters = np.zeros(n, dtype=np.int64), [{0}] * n
    return x, threshold, {**kwargs, "types": types}, _brute(x, threshold, clusters, labels, types, limit)


def _path(path: str, seed: int, monkeypatch: pytest.MonkeyPatch) -> None:
    """Send every chunk with a candidate pair to the sparse path or to the dense one, the latter in chunks
    small enough to split the rows of a block."""
    if path == "sparse":
        monkeypatch.setattr(_pairs, "_DENSE_SHARE", 0)
    elif path == "dense":
        monkeypatch.setattr(_pairs, "_DENSE_SHARE", 1 << 40)
        monkeypatch.setattr(_pairs, "_DENSE_CELLS", int(np.random.default_rng(seed).integers(1, 400)))


PATHS = ["auto", "sparse", "dense"]


@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("seed", range(60))
def test_matches_a_loop_over_every_pair(seed: int, path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    x, threshold, kwargs, want = _case(seed, monkeypatch)
    _path(path, seed, monkeypatch)
    _check(connected_pairs(x * 3, threshold, device="cpu", **kwargs), want)


@pytest.mark.gpu
@pytest.mark.parametrize("path", PATHS)
@pytest.mark.parametrize("seed", range(20))
def test_the_gpu_matches_a_loop_over_every_pair(seed: int, path: str, monkeypatch: pytest.MonkeyPatch) -> None:
    x, threshold, kwargs, want = _case(seed, monkeypatch)
    _path(path, seed, monkeypatch)
    got = connected_pairs(x, threshold, device="gpu", **kwargs)
    assert got.info["check_device"] == "gpu"
    assert "check_fallback_reason" not in got.info
    _check(got, want)


def test_groups_are_those_of_dedup_components() -> None:
    x, _ = near_duplicates(1500, 0.3, 32, 0.2, seed=3)
    out = fit(x, 30, spherical=True, device="cpu")
    got = connected_pairs(x, 0.92, blocking=(out.labels, out.centroids), device="cpu")
    report = dedup(x, threshold=0.92, blocking=(out.labels, out.centroids), grouping="components", device="cpu")
    assert got.pair_count > 100
    assert np.flatnonzero(got.group == np.arange(len(x))).tolist() == report.kept
    for drop in report.drops:
        assert got.group[drop.index] == drop.kept_index
        assert got.highest[drop.index] == pytest.approx(drop.score, abs=1e-6)


def test_the_threshold_has_no_tolerance() -> None:
    x = np.zeros((2, 16), dtype=np.float32) + 0.25
    x[1, :2] = -0.25  # similarity exactly 0.75
    assert connected_pairs(x, 0.75).pair_count == 1
    assert connected_pairs(x, 0.75 + 5e-7).pair_count == 0
    assert len(dedup(x, threshold=0.75 + 5e-7).drops) == 1


def test_a_pile_lists_no_pairs_beyond_the_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    n = 3000
    x = np.concatenate([np.tile(_signs(1, np.random.default_rng(0)), (n, 1)), np.eye(16, dtype=np.float32)[[3, 3]]])
    monkeypatch.setattr(_pairs, "_MAX_ELEMENTS", 1 << 18)
    monkeypatch.setattr(_pairs, "_HELD_PAIRS", 1 << 16)
    held = []
    prune = _pairs._PairStats._prune

    def watched(self: _pairs._PairStats) -> None:
        held.append(self.held)
        prune(self)

    monkeypatch.setattr(_pairs._PairStats, "_prune", watched)
    got = connected_pairs(x, 0.9, list_pairs_up_to=5, device="cpu")
    assert got.pair_count == n * (n - 1) // 2 + 1
    assert [a.tolist() for a in got.pairs] == [[n], [n + 1], [1.0]]
    assert max(held) <= (1 << 16) + (1 << 18)  # of the 4.5 million pairs


def test_a_dense_pile_takes_memory_of_its_rows_not_its_pairs() -> None:
    m = 3000  # 4.5 million similar pairs: 780 MB when they were taken from the blocks one by one
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2 * m, 64)).astype(np.float32)
    x[:m] = x[0] + 0.01 * rng.normal(size=(m, 64)).astype(np.float32)
    tracemalloc.start()
    try:
        got = connected_pairs(x, 0.95, list_pairs_up_to=10, device="cpu")
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    assert got.pair_count == m * (m - 1) // 2
    assert (got.group[:m] == 0).all()
    assert peak < 200e6  # 117 MB: one block of similarities (64 MB) and the masks of one chunk


def test_zero_rows() -> None:
    x = np.zeros((3, 4), dtype=np.float32)
    x[0] = 1
    with pytest.raises(ValueError, match=r"all-zero .*'b', 'c'"):
        connected_pairs(x, 0.5, ids=list("abc"))
    got = connected_pairs(x, -1.0, zero_rows="keep")  # any similarity would do, but they have none
    assert (got.group.tolist(), got.pair_count, got.comparisons) == ([0, 1, 2], 0, 0)
    everything = connected_pairs(np.zeros((2, 4)), 0.5, zero_rows="keep", blocking=([0, 1], np.eye(4)[:2]))
    assert everything.partner.tolist() == [-1, -1]


def test_no_rows() -> None:
    got = connected_pairs(np.zeros((0, 8)), 0.9, list_pairs_up_to=None)
    assert (len(got.group), got.pair_count, got.comparisons, [len(a) for a in got.pairs]) == (0, 0, 0, [0, 0, 0])
    assert got.info == {"check_device": "cpu", "neighbor_clusters": 0}


def test_info() -> None:
    x = blobs(3, 10, dim=8)
    assert connected_pairs(x, 0.9, device="cpu").info == {"check_device": "cpu", "exact": True, "neighbor_clusters": 0}
    info = connected_pairs(
        x, 0.9, device="cpu", blocking=(np.repeat([0, 1, 2], 10), x[::10]), types=["a", "b"] * 15
    ).info
    assert info == {"check_device": "cpu", "blocking": "given", "neighbor_clusters": 2, "types": 2}


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"threshold": 1.5}, "threshold must be in"),
        ({"neighbor_clusters": -1}, "neighbor_clusters must be >= 0"),
        ({"neighbor_precision": "bf16"}, "neighbor_precision must be"),
        ({"list_pairs_up_to": -1}, "list_pairs_up_to must be >= 0 or None"),
        ({"zero_rows": "drop"}, "zero_rows must be one of"),
        ({"gpu_memory_fraction": 0}, "gpu_memory_fraction must be in"),
        ({"device": "tpu"}, "device must be one of"),
        ({"ids": ["a"]}, "ids has 1 entries for 20 rows"),
        ({"types": ["a"]}, "types has 1 entries for 20 rows"),
        ({"blocking": ([0], [[1.0]])}, "blocking centroids must be"),
        ({"x": np.ones(8)}, "vectors must be a 2-D matrix"),
        ({"x": np.full((1, 8), np.nan), "ids": ["bad"]}, "NaN or infinite values at .*'bad'"),
    ],
)
def test_bad_arguments(kwargs: dict[str, Any], message: str) -> None:
    given = {"x": blobs(2, 10, dim=8), "threshold": 0.9, **kwargs}
    with pytest.raises(ValueError, match=message):
        connected_pairs(**given)


def test_a_failed_gpu_scan_starts_again_on_the_cpu(monkeypatch: pytest.MonkeyPatch, fake_gpu: None) -> None:
    x = blobs(4, 30)
    want = connected_pairs(x, 0.9, device="cpu", list_pairs_up_to=None)
    monkeypatch.setattr(_backend, "check_memory_refusal", lambda *args: None)
    monkeypatch.setattr(_backend, "release_gpu_memory", lambda: None)
    monkeypatch.setattr(_pairs, "_MAX_ELEMENTS", 400)

    class Breaks(_blocks.BlockSimilarities):
        def __init__(self, x: np.ndarray, threshold: float, *, device: str = "cpu") -> None:
            super().__init__(x, threshold)
            self.left = 3 if device == "gpu" else 1 << 30

        def similarities(self, rows: np.ndarray, cols: np.ndarray) -> Any:
            self.left -= 1
            if self.left < 0:  # after some pairs were counted
                raise RuntimeError("HIP out of memory")
            return super().similarities(rows, cols)

    monkeypatch.setattr(_blocks, "BlockSimilarities", Breaks)
    got = connected_pairs(x, 0.9, device="gpu", list_pairs_up_to=None)
    assert got.info["check_device"] == "cpu"
    assert got.info["check_fallback_code"] == "gpu_memory"
    assert (got.pair_count, got.group.tolist()) == (want.pair_count, want.group.tolist())
    for a, b in zip(got.pairs[:2], want.pairs[:2], strict=True):
        assert np.array_equal(a, b)


def test_no_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_backend, "gpu_available", lambda: False)
    x = blobs(2, 10)
    with pytest.raises(RuntimeError, match="was requested but"):
        connected_pairs(x, 0.9, device="gpu")
    info = connected_pairs(x, 0.9, device="gpu", cpu_fallback=True).info
    assert (info["check_device"], info["check_fallback_code"]) == ("cpu", "no_gpu")


@pytest.mark.gpu
def test_gpu_memory_budget_and_fp16_lookup() -> None:
    x, _ = near_duplicates(4000, 0.3, 64, 0.2, seed=1)
    out = fit(x, 60, spherical=True, device="cpu")
    blocking = (out.labels, out.centroids)
    want = connected_pairs(x, 0.92, blocking=blocking, device="cpu")
    got = connected_pairs(x, 0.92, blocking=blocking, device="gpu", neighbor_precision="fp16")
    assert got.info["check_device"] == "gpu"
    assert got.pair_count == pytest.approx(want.pair_count, rel=0.01)  # near-ties between clusters may swap
    with pytest.raises(GpuMemoryError):
        connected_pairs(x, 0.92, device="gpu", gpu_memory_fraction=1e-6, gpu_memory_strict=True)
    over = connected_pairs(x, 0.92, device="gpu", gpu_memory_fraction=1e-6, cpu_fallback=True)
    assert (over.info["check_device"], over.info["check_fallback_code"]) == ("cpu", "gpu_memory")


def test_types_are_compared_as_whole_strings() -> None:
    x = np.ones((4, 4), dtype=np.float32)
    types = ["a", "a\0", "b", "a"]
    got = connected_pairs(x, 0.9, types=types)
    assert (got.group.tolist(), got.info["types"]) == ([0, 1, 2, 0], 3)
    for grouping in ("leader", "components"):
        assert dedup(x, threshold=0.9, types=types, grouping=grouping).kept == [0, 1, 2]
        ref = ReferenceVectors(x[:2], ["r", "s"], types=["a\0", "other"])
        report = dedup(x, threshold=0.9, types=types, grouping=grouping, reference=ref)
        assert [(d.index, d.reference_id) for d in report.drops] == [(1, "r"), (3, None)]


def test_opposite_rows_reach_a_threshold_of_minus_one() -> None:
    rng = np.random.default_rng(0)
    for _ in range(100):
        a = rng.standard_normal(16).astype(np.float32)
        got = connected_pairs(np.stack([a, -a]), -1.0, list_pairs_up_to=None, device="cpu")
        assert (got.pair_count, got.comparisons) == (1, 1)
        assert got.lowest.min() >= -1


def test_host_memory_does_not_follow_the_neighbor_clusters() -> None:
    n, k = 2000, 1001
    x = np.ones((n, 16), dtype=np.float32)
    centroids = np.random.default_rng(0).standard_normal((k, 16)).astype(np.float32)
    peaks = []
    for m in (2, k - 1):  # the clusters of each row alone take 16 MB
        tracemalloc.start()
        got = connected_pairs(x, 0.9, blocking=(np.arange(n) % 2, centroids), neighbor_clusters=m, device="cpu")
        peaks.append(tracemalloc.get_traced_memory()[1])
        tracemalloc.stop()
    assert got.pair_count == n * (n - 1) // 2
    assert peaks[1] < peaks[0] + 250e6  # 2.1 GB more for the check of 2^18 pairs at once


def test_running_out_of_host_memory_raises(monkeypatch: pytest.MonkeyPatch, fake_gpu: None) -> None:
    started = []

    class Sims(_blocks.BlockSimilarities):
        def __init__(self, x: np.ndarray, threshold: float, *, device: str = "cpu") -> None:
            started.append(device)
            super().__init__(x, threshold)

    def full(*args: Any) -> None:
        raise MemoryError("Unable to allocate 9 GiB")

    monkeypatch.setattr(_backend, "check_memory_refusal", lambda *args: None)
    monkeypatch.setattr(_backend, "release_gpu_memory", lambda: None)
    monkeypatch.setattr(_blocks, "BlockSimilarities", Sims)
    monkeypatch.setattr(_pairs._PairStats, "_merge", full)
    with pytest.raises(MemoryError, match="9 GiB"):
        connected_pairs(blobs(2, 20), 0.9, device="gpu")
    assert started == ["gpu"]  # not again on the CPU


def test_each_function_warns_for_itself(monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture) -> None:
    monkeypatch.setattr(_backend, "gpu_available", lambda: False)
    x = blobs(2, 10)
    for _ in range(2):
        dedup(x, exact=True, device="gpu", cpu_fallback=True)
        connected_pairs(x, 0.9, device="gpu", cpu_fallback=True)
    said = [r.getMessage() for r in caplog.records if "runs on the CPU" in r.getMessage()]
    assert len(said) == 2
    assert "the duplicate check" in said[0]
    assert "the pair comparison" in said[1]


@pytest.mark.gpu
@pytest.mark.parametrize("m", [2, 6])
def test_the_fp16_lookup_stays_within_its_bound(m: int, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_certified, "MIN_CELLS", 1 << 62)  # the plain float16 path (the certified one: test_certified)
    torch = _backend._torch()
    n, d, k = 250_000, 64, 4000  # three chunks
    rng = np.random.default_rng(0)
    x, c = (
        a / np.linalg.norm(a, axis=1, keepdims=True) for a in (rng.standard_normal((s, d), np.float32) for s in (n, k))
    )
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    _backend.nearest_centroids(x, c, m, backend="gpu", precision="fp16")
    peak = torch.cuda.max_memory_allocated() - before
    bound = _backend.lookup_bytes(torch, n, d, k, m, precision="fp16")
    assert 0 < peak <= bound
    assert bound < 1.5 * peak
    with pytest.raises(GpuMemoryError, match="neighbour-cluster lookup"):
        connected_pairs(
            x,
            0.9,
            blocking=(np.arange(n) % k, c),
            neighbor_clusters=m - 1,
            neighbor_precision="fp16",
            device="gpu",
            gpu_memory_fraction=peak / 2 / torch.cuda.mem_get_info()[0],
            gpu_memory_strict=True,
        )


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize(
    ("d", "values"),
    [(8, "normal"), (384, "normal"), (768, "normal"), (3072, "signs"), (3072, "bits"), (8192, "bits")],
)
def test_exact_duplicates_reach_a_threshold_of_one(d: int, values: str, device: str) -> None:
    rng = np.random.default_rng(d)
    half = rng.standard_normal((700, d), dtype=np.float32)
    if values != "normal":  # entries of equal size: the roundings of a product add up
        half = np.where(half > 0, np.float32(1), np.float32(-1 if values == "signs" else 0))
    x = np.concatenate([half, half])
    k = 6
    blocking = (rng.integers(0, k, len(x)), rng.standard_normal((k, d), dtype=np.float32))
    for kwargs in ({}, {"blocking": blocking, "neighbor_clusters": k - 1}):  # every pair, and each of them twice
        got = connected_pairs(x, 1.0, device=device, list_pairs_up_to=None, **kwargs)
        assert got.pair_count == 700
        assert got.group.tolist() == [*range(700), *range(700)]
        assert got.partner.tolist() == [*range(700, 1400), *range(700)]
        assert (got.highest == 1).all()


def test_no_pair_is_below_the_threshold() -> None:
    rng = np.random.default_rng(0)
    a = rng.standard_normal((4000, 16))
    a /= np.linalg.norm(a, axis=1, keepdims=True)
    b = rng.standard_normal((4000, 16))
    b -= (a * b).sum(1, keepdims=True) * a
    b /= np.linalg.norm(b, axis=1, keepdims=True)
    y = 0.9 * a + np.sqrt(1 - 0.81) * b  # similarity 0.9 up to rounding, on both sides
    x = np.concatenate([a, y]).astype(np.float32)
    types = [*range(4000), *range(4000)]
    got = connected_pairs(x, 0.9, types=types, list_pairs_up_to=None, device="cpu")
    assert 400 < got.pair_count < 3600
    assert min(got.pairs[2].tolist()) >= 0.9


HOST_ERRORS = [
    MemoryError("Unable to allocate 9 GiB"),
    RuntimeError("[enforce fail at alloc_cpu.cpp:121] err == 0. DefaultCPUAllocator: can't allocate memory: 9 GiB"),
]


@pytest.mark.parametrize("error", HOST_ERRORS, ids=["numpy", "torch"])
@pytest.mark.parametrize("step", ["lookup", "leader", "components"])
def test_host_memory_is_not_a_gpu_failure(
    monkeypatch: pytest.MonkeyPatch, fake_gpu: None, step: str, error: Exception
) -> None:
    def full(*args: Any, **kwargs: Any) -> None:
        raise error

    monkeypatch.setattr(_backend, "check_memory_refusal", lambda *args: None)
    monkeypatch.setattr(_backend, "release_gpu_memory", lambda: None)
    x = blobs(3, 20)
    if step == "lookup":  # the CPU lookup needs less
        blocking = (np.repeat([0, 1, 2], 20), x[::20])
        want = connected_pairs(x, 0.9, device="cpu", blocking=blocking)
        real = _backend.nearest_centroids

        def lookup(*args: Any, **kwargs: Any) -> Any:
            return full() if kwargs.get("backend") == "gpu" else real(*args, **kwargs)

        monkeypatch.setattr(_backend, "nearest_centroids", lookup)
        got = connected_pairs(x, 0.9, device="gpu", blocking=blocking)
        assert got.group.tolist() == want.group.tolist()
        assert got.info["check_device"] == "cpu"
        assert "9 GiB" in got.info["check_fallback_reason"]
        assert got.info["check_fallback_code"] == "host_memory"
        monkeypatch.setattr(_backend, "nearest_centroids", full)
        with pytest.raises(type(error), match="9 GiB"):
            connected_pairs(x, 0.9, device="gpu", blocking=blocking)
        return
    monkeypatch.setattr(_dedup_core, "_GpuSims", full)
    monkeypatch.setattr(_blocks, "BlockSimilarities", full)
    with pytest.raises(MemoryError, match="9 GiB"):
        dedup(x, exact=True, device="gpu", grouping=step)


@pytest.mark.gpu
@pytest.mark.parametrize("step", ["pairs", "leader", "components"])
def test_a_caught_host_memory_error_leaves_nothing_allocated(monkeypatch: pytest.MonkeyPatch, step: str) -> None:
    torch = _backend._torch()
    x = np.random.default_rng(0).standard_normal((40_000, 256), dtype=np.float32)  # 41 MB

    def run() -> None:
        if step == "pairs":
            connected_pairs(x, 0.0, device="gpu")
        else:
            dedup(x, threshold=0.01, exact=True, grouping=step, device="gpu")

    def full(*args: Any, **kwargs: Any) -> None:
        raise MemoryError("Unable to allocate 9 GiB")

    connected_pairs(x[:2000], 0.9, device="gpu")  # the workspace torch keeps for products
    monkeypatch.setattr(_pairs._PairStats, "_merge", full)
    monkeypatch.setattr(_blocks._Groups, "add", full)
    monkeypatch.setattr(_dedup_core._GpuSims, "tile", full)
    gc.collect()
    torch.cuda.empty_cache()
    before = torch.cuda.memory_reserved()
    gc.disable()  # freed without the cyclic collector
    tracemalloc.start()
    try:
        with contextlib.suppress(MemoryError):
            run()
            pytest.fail("no MemoryError")
        left = tracemalloc.get_traced_memory()[0]
    finally:
        tracemalloc.stop()
        gc.enable()
    assert left < 5e6
    assert torch.cuda.memory_reserved() <= before
