"""The CPU engine's faster per-cluster sums: the same bits as ``np.add.at``, on faiss's own code."""

from __future__ import annotations

import numpy as np
import pytest

from emeans_core import _backend, _sums, dedup, fit, l2_normalize


def _stock():
    from faiss.contrib.e_means.e_means import NumpyEmeans

    return NumpyEmeans


def _same_sums(sums, labels, rows, add=_sums.add_at):
    expected, got = sums.copy(), sums.copy()
    with np.errstate(over="ignore", invalid="ignore"):
        np.add.at(expected, labels, rows)
        add(got, labels, rows)
    assert got.tobytes() == expected.tobytes()


def test_grouped_sums_have_the_bits_of_add_at():
    rng = np.random.default_rng(0)
    for case in range(600):
        n, k, d = int(rng.integers(1, 700)), int(rng.integers(1, 40)), int(rng.integers(2, 90))
        scale = 10.0 ** rng.uniform(-30, 30, (n, 1) if case % 2 else (1, 1))
        rows = (rng.standard_normal((n, d)) * scale).astype(np.float32)
        if case % 5 == 0:
            rows[rng.random((n, d)) < 0.5] = -0.0
        # The engine's sums: all columns but the last of a wider matrix, already started or not.
        wide = np.zeros((k, d + 1), np.float32)
        if case % 3 == 0:
            wide[:] = rng.standard_normal((k, d + 1))
        if case % 7 == 0:
            wide[:] = -0.0
        _same_sums(wide[:, :-1], rng.integers(k, size=n), rows, _sums._add_grouped)


@pytest.mark.parametrize("n", [255, 256, 257, 512, 513, 2000])
def test_a_cluster_larger_than_a_block_of_rows(n):
    rng = np.random.default_rng(n)
    rows = (rng.standard_normal((n, 80)) * 10.0 ** rng.uniform(-6, 6, (n, 1))).astype(np.float32)
    _same_sums(np.ones((3, 80), np.float32), np.ones(n, np.int64), rows, _sums._add_grouped)


def test_extreme_values():
    rng = np.random.default_rng(1)
    rows = rng.choice(np.array([3e38, -3e38, 1e-45, -1e-45, 0.0, -0.0, 1.0], np.float32), (500, 100))
    _same_sums(np.zeros((4, 100), np.float32), rng.integers(4, size=500), rows, _sums._add_grouped)


def test_other_calls_go_to_numpy(monkeypatch):
    def refuse(*args):
        raise AssertionError("grouped")

    monkeypatch.setattr(_sums, "_add_grouped", refuse)
    rng = np.random.default_rng(2)
    rows = rng.standard_normal((500, 100)).astype(np.float32)
    labels = rng.integers(4, size=500)
    with pytest.raises(AssertionError, match="grouped"):  # the case the others differ from
        _sums.add_at(np.zeros((4, 100), np.float32), labels, rows)
    _same_sums(np.zeros((4, 100)), labels, rows)  # float64 sums of float32 rows
    _same_sums(np.zeros((4, 100), np.float32), labels - 1, rows)  # -1 is the last row
    _same_sums(np.zeros((4, 1), np.float32), labels, rows[:, :1])  # numpy sums one column pairwise
    _same_sums(np.zeros((4, 32), np.float32), labels, rows[:, :32])  # too few dimensions
    _same_sums(np.zeros((4, 100), np.float32), labels[:0], rows[:0])
    _same_sums(np.zeros((4, 100), np.float32), labels, np.float32(1))
    _same_sums(np.zeros(4), labels, np.ones(500))


def test_rule():
    assert _sums._pays(8192, 768, 100)
    assert _sums._pays(8192, 768, 16_000)
    assert _sums._pays(8192, 64, 1000)
    assert not _sums._pays(8192, 63, 1)
    assert not _sums._pays(8192, 64, 1200)
    assert not _sums._pays(4, 768, 4)
    assert not _sums._pays(0, 768, 4)


def _use_stock(monkeypatch):
    monkeypatch.setitem(_backend._cache, "cpu_engine", _stock())


def test_fits_are_those_of_the_stock_engine(monkeypatch):
    rng = np.random.default_rng(3)
    x = rng.standard_normal((3000, 96)).astype(np.float32)
    unit = l2_normalize(x)
    calls = []
    grouped = _sums._add_grouped
    monkeypatch.setattr(_sums, "_add_grouped", lambda *a: (calls.append(1), grouped(*a))[1])

    def results():
        return [
            fit(unit, 20, spherical=True, device="cpu"),
            fit(x, 20, spherical=False, device="cpu", init="sample"),
            fit(unit, 20, spherical=True, device="cpu", labels="train", nepochs=2),
            fit(unit, 20, spherical=True, device="cpu", max_points_per_centroid=50),
        ]

    fast = results()
    assert calls
    calls.clear()
    _use_stock(monkeypatch)
    slow = results()
    assert not calls
    for a, b in zip(fast, slow, strict=True):
        assert a.centroids.tobytes() == b.centroids.tobytes()
        assert a.labels.tobytes() == b.labels.tobytes()
        assert (a.scores is None) == (b.scores is None)
        assert a.scores is None or a.scores.tobytes() == b.scores.tobytes()


def test_a_batch_in_several_chunks():
    """faiss assigns a batch by chunks and adds each to the sums of the ones before."""
    x = np.random.default_rng(4).standard_normal((4000, 64)).astype(np.float32)
    out = []
    for engine in (_backend.cpu_engine(), _stock()):
        out.append(engine(64, 8, nepochs=3, batch_size=2000, assignment_chunk_size=700).train(x))
    assert out[0][0].tobytes() == out[1][0].tobytes()
    assert out[0][1].tobytes() == out[1][1].tobytes()


def test_dedup_is_that_of_the_stock_engine(monkeypatch):
    rng = np.random.default_rng(5)
    x = rng.standard_normal((5000, 64)).astype(np.float32)
    x[4000:4300] = x[:300] + 0.05 * rng.standard_normal((300, 64)).astype(np.float32)
    fast = dedup(x, threshold=0.9, device="cpu", num_clusters=50)
    _use_stock(monkeypatch)
    slow = dedup(x, threshold=0.9, device="cpu", num_clusters=50)
    assert len(fast.drops) >= 200
    assert list(fast.kept) == list(slow.kept)
    assert list(fast.drops) == list(slow.drops)
    assert np.array_equal(fast.cluster_ids, slow.cluster_ids)


def test_this_faiss_gets_the_faster_sums():
    """Fails when faiss changes ``_accumulate_core``: CPU fits are then right, but slower."""
    engine = _backend.cpu_engine()
    assert engine is not _stock()
    assert issubclass(engine, _stock())
    assert engine.__name__ == "NumpyEmeans"
    assert "_accumulate_core" in vars(engine)


def test_small_batches_run_the_stock_method(monkeypatch):
    def refuse(*args):
        raise AssertionError("add_at")

    monkeypatch.setattr(_sums._Add, "at", staticmethod(refuse))
    rng = np.random.default_rng(6)
    few = l2_normalize(rng.standard_normal((2000, 32)).astype(np.float32))
    fit(few, 10, spherical=True, device="cpu")
    with pytest.raises(AssertionError, match="add_at"):
        fit(l2_normalize(rng.standard_normal((2000, 128)).astype(np.float32)), 10, spherical=True, device="cpu")


def test_a_batch_that_does_not_pay_has_no_chunk_that_does():
    for d in (64, 100, 511, 512, 768):
        for k in (1, 7, 100, 5000):
            pays = [_sums._pays(n, d, k) for n in range(1, 9000)]
            assert pays == sorted(pays)


def test_the_faiss_class_is_left_alone():
    _backend.cpu_engine()
    method = vars(_stock())["_accumulate_core"]
    assert method.__globals__["np"] is np
    assert np.add.at is not _sums.add_at


def _no_method():
    return type("Engine", (), {})


def _other_sums():
    class Engine:
        def _accumulate_core(self, x, index=None, labels_out=None):
            return np.zeros(3)

    return Engine


def _closure():
    other = 1

    class Engine:
        def _accumulate_core(self, sums, labels, rows):
            np.add.at(sums, labels, rows)
            return other

    return Engine


def _other_arguments():
    class Engine:
        def _accumulate_core(self, rows, labels, sums):
            np.add.at(sums, labels, rows)

    return Engine


def _not_a_function():
    return type("Engine", (), {"_accumulate_core": staticmethod(np.zeros)})


@pytest.mark.parametrize("make", [_no_method, _other_sums, _closure, _other_arguments, _not_a_function])
def test_an_engine_that_changed_is_used_as_it_is(make):
    engine = make()
    assert _sums.with_fast_sums(engine) is engine
