"""CPU cosine lookups shared over a pool of threads (``_backend.knn_inner_product``): the same results as one
faiss call."""

from __future__ import annotations

import threading
import time

import numpy as np
import pytest

from emeans_core import _backend, connected_pairs, dedup, find_probes, l2_normalize, nearest_centroids
from emeans_core._backend import faiss_module


def _near_tied(n: int, d: int, k: int, eps: float, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    half = rng.standard_normal((k // 2, d))
    c = l2_normalize(np.vstack([half, half + eps * rng.standard_normal(half.shape)]).astype(np.float32))
    x = l2_normalize((c[rng.integers(0, k // 2, n)] + 0.05 * rng.standard_normal((n, d))).astype(np.float32))
    return x, c


@pytest.fixture
def share_small(monkeypatch: pytest.MonkeyPatch) -> None:
    """Share from 2 rows, in chunks of 37 rows (not a divisor of the row counts), over at most 4 threads: the inputs
    have enough chunks for them on any machine."""
    real = _backend._share_workers
    monkeypatch.setattr(_backend, "_share_workers", lambda faiss: min(4, real(faiss)))
    monkeypatch.setattr(_backend, "SHARE_MIN_ROWS", 2)
    monkeypatch.setattr(_backend, "SHARE_MIN_WORK", 0)
    monkeypatch.setattr(_backend, "SHARE_CHUNK", 37)


def _unshared(monkeypatch: pytest.MonkeyPatch, fn):  # type: ignore[no-untyped-def]
    with monkeypatch.context() as mp:
        mp.setattr(_backend, "SHARE_MIN_ROWS", 1 << 62)
        return fn()


@pytest.mark.parametrize("m", [1, 3, 4])
def test_shared_lookups_rank_as_one_call(share_small: None, monkeypatch: pytest.MonkeyPatch, m: int) -> None:
    for n, d, k, eps in ((1000, 64, 40, 1e-7), (555, 384, 100, 1e-6), (3, 16, 10, 0.0)):
        x, c = _near_tied(n, d, k, eps)
        shared = _backend.nearest_centroids(x, c, m, share=True)
        assert np.array_equal(
            shared, _unshared(monkeypatch, lambda x=x, c=c: _backend.nearest_centroids(x, c, m, share=True))
        )


def test_shared_candidates_match_faiss(share_small: None) -> None:
    x, c = _near_tied(1000, 64, 40, 1e-3)
    faiss = faiss_module()
    scores, ids = _backend.knn_inner_product(faiss, x, c, 5)
    want_s, want_i = faiss.knn(x, c, 5, metric=faiss.METRIC_INNER_PRODUCT)
    assert ids.dtype == np.int64 and scores.dtype == np.float32
    assert np.allclose(scores, want_s, atol=1e-5)
    assert (ids[:, 0] == want_i[:, 0]).mean() > 0.99  # FP32 near-ties may swap: rank_near_ties settles them


def test_dedup_and_its_lookups_do_not_share(share_small: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """No gain was measured on whole dedup calls: dedup, find_probes and connected_pairs keep one faiss call."""
    x, c = _near_tied(1200, 32, 20, 1e-6, seed=2)
    labels = _backend.nearest_centroids(x, c, 1)[:, 0]
    calls = _count_knn(monkeypatch)
    dedup(x, device="cpu", blocking=(labels, c), threshold=0.999)
    find_probes(x, labels, c, 2)
    connected_pairs(x, 0.999, blocking=(labels, c), device="cpu")
    assert calls and not any(name.startswith("emeans-lookup") for name, _ in calls)
    assert 1200 in [rows for _, rows in calls]


def test_the_public_nearest_centroids_shares(share_small: None, monkeypatch: pytest.MonkeyPatch) -> None:
    if _backend._share_workers(faiss_module()) < 2:
        pytest.skip("one core")
    x, c = _near_tied(1200, 32, 20, 1e-6, seed=2)
    want = _unshared(monkeypatch, lambda: nearest_centroids(x, c, 3))
    calls = _count_knn(monkeypatch)
    assert np.array_equal(nearest_centroids(x, c, 3), want)
    assert any(name.startswith("emeans-lookup") for name, _ in calls)


def _count_knn(
    monkeypatch: pytest.MonkeyPatch, delay: float = 0.0, fail_in: str | None = None
) -> list[tuple[str, int]]:
    """Record (thread name, rows) of each faiss.knn call; optionally sleep in helpers or fail in one thread."""
    faiss = faiss_module()
    real = faiss.knn
    calls: list[tuple[str, int]] = []

    def knn(xq, xb, t, metric=faiss.METRIC_L2, **kw):  # type: ignore[no-untyped-def]
        name = threading.current_thread().name
        calls.append((name, len(xq)))
        if fail_in is not None and name.startswith(fail_in):
            raise MemoryError("chunk")
        if delay and name.startswith("emeans-lookup"):
            time.sleep(delay)
        return real(xq, xb, t, metric=metric, **kw)

    monkeypatch.setattr(faiss, "knn", knn)
    return calls


def test_small_lookups_and_l2_stay_on_faiss(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _count_knn(monkeypatch)
    x, c = _near_tied(5000, 64, 40, 1e-3)
    _backend.nearest_centroids(x, c, 3, share=True)  # under SHARE_MIN_ROWS
    monkeypatch.setattr(_backend, "SHARE_MIN_ROWS", 2)
    monkeypatch.setattr(_backend, "SHARE_MIN_WORK", 0)
    _backend.nearest_centroids(x, c, 3, metric="l2", share=True)  # L2: no exact ranking, not shared
    assert 5000 in [rows for _, rows in calls] and not any(n.startswith("emeans-lookup") for n, _ in calls)
    assert all(rows in (5000,) or rows < 100 for _, rows in calls)  # small ones: exact ranking of tied rows
    calls.clear()
    _backend.nearest_centroids(x, c, 3, share=True)
    assert len(calls) > 1 or _backend._share_workers(faiss_module()) < 2


def test_one_faiss_thread_in_the_caller_turns_sharing_off(share_small: None, monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _count_knn(monkeypatch)
    faiss = faiss_module()
    previous = faiss.omp_get_max_threads()
    faiss.omp_set_num_threads(1)
    try:
        x, c = _near_tied(500, 16, 20, 1e-3)
        _backend.nearest_centroids(x, c, 2, share=True)
    finally:
        faiss.omp_set_num_threads(previous)
    assert [rows for _, rows in calls] == [500]


@pytest.mark.parametrize(("limit", "most"), [("1", 1), ("2", 2), ("", None), ("x", None)])
def test_omp_thread_limit_caps_the_threads(monkeypatch: pytest.MonkeyPatch, limit: str, most: int | None) -> None:
    monkeypatch.setenv("OMP_THREAD_LIMIT", limit)
    workers = _backend._share_workers(faiss_module())
    assert workers >= 1
    if most is not None:
        assert workers <= most


def test_shared_lookups_keep_the_callers_faiss_threads(share_small: None) -> None:
    faiss = faiss_module()
    before = faiss.omp_get_max_threads()
    x, c = _near_tied(500, 16, 20, 1e-3)
    _backend.nearest_centroids(x, c, 2, share=True)
    assert faiss.omp_get_max_threads() == before


@pytest.mark.parametrize("where", ["emeans-lookup", "MainThread"])
def test_a_failing_chunk_raises_and_stops_the_others(
    share_small: None, monkeypatch: pytest.MonkeyPatch, where: str
) -> None:
    if _backend._share_workers(faiss_module()) < 2:
        pytest.skip("one core")
    monkeypatch.setattr(_backend, "SHARE_CHUNK", 5)  # 80 chunks
    x, c = _near_tied(400, 16, 20, 1e-3)
    calls = _count_knn(monkeypatch, delay=0.02, fail_in=where)
    with pytest.raises(MemoryError, match="chunk"):
        _backend.knn_inner_product(faiss_module(), x, c, 3)
    assert len(calls) < 60  # the others stopped after their current chunk


def test_no_new_thread_runs_every_chunk_in_the_caller(share_small: None, monkeypatch: pytest.MonkeyPatch) -> None:
    """As at interpreter shutdown: threads cannot start, the caller does the lookup alone."""
    x, c = _near_tied(600, 32, 30, 1e-6)
    want = _unshared(monkeypatch, lambda: _backend.nearest_centroids(x, c, 3, share=True))

    def refuse(self):  # type: ignore[no-untyped-def]
        raise RuntimeError("can't create new thread at interpreter shutdown")

    monkeypatch.setattr(threading.Thread, "start", refuse)
    calls = _count_knn(monkeypatch)
    assert np.array_equal(_backend.nearest_centroids(x, c, 3, share=True), want)
    assert {name for name, _ in calls} == {"MainThread"} and len(calls) > 1


def test_concurrent_callers_get_their_own_threads(share_small: None, monkeypatch: pytest.MonkeyPatch) -> None:
    x, c = _near_tied(800, 32, 30, 1e-6)
    want = _unshared(monkeypatch, lambda: _backend.nearest_centroids(x, c, 3, share=True))
    out: list[np.ndarray] = []
    threads = [
        threading.Thread(target=lambda: out.append(_backend.nearest_centroids(x, c, 3, share=True))) for _ in range(6)
    ]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(out) == 6 and all(np.array_equal(o, want) for o in out)


def test_fewer_chunks_than_threads_stay_on_faiss(monkeypatch: pytest.MonkeyPatch) -> None:
    """A few hundred rows against many centroids: one chunk would run on one thread, where faiss uses all."""
    monkeypatch.setattr(_backend, "SHARE_MIN_WORK", 0)
    monkeypatch.setattr(_backend, "SHARE_ANY_ROWS_WORK", 0)
    workers = _backend._share_workers(faiss_module())
    x, c = _near_tied(_backend.SHARE_CHUNK * max(1, workers - 1), 16, 20, 1e-3)  # one chunk short
    calls = _count_knn(monkeypatch)
    _backend.knn_inner_product(faiss_module(), x, c, 3)
    assert [rows for _, rows in calls] == [len(x)]


def test_helpers_on_the_callers_thread_leave_its_faiss_threads(
    share_small: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    """As under gevent or eventlet: a helper runs on the caller's system thread, inside start()."""
    if _backend._share_workers(faiss_module()) < 2:
        pytest.skip("one core")

    def start_inline(self):  # type: ignore[no-untyped-def]
        self._target()  # the helper, run now on this thread

    monkeypatch.setattr(threading.Thread, "start", start_inline)
    monkeypatch.setattr(threading.Thread, "join", lambda self, timeout=None: None)
    faiss = faiss_module()
    before = faiss.omp_get_max_threads()
    x, c = _near_tied(600, 32, 30, 1e-6)
    want = _unshared(monkeypatch, lambda: _backend.nearest_centroids(x, c, 3))
    assert np.array_equal(_backend.nearest_centroids(x, c, 3, share=True), want)
    assert faiss.omp_get_max_threads() == before
