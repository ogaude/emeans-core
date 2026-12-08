"""dedup(exact=, cluster_size=, blocking=, grouping="components") and BlockSimilarities."""

from __future__ import annotations

import numpy as np
import pytest

from emeans_core import BlockSimilarities, dedup
from emeans_core._blocks import _cluster_blocks, _Groups, components
from emeans_core._dedup_core import KEPT, TOL, encode_ref, leader_dedup
from emeans_core._vectors import product_error
from tests.conftest import blobs


def _signs(n: int, rng: np.random.Generator, d: int = 4) -> np.ndarray:
    """Rows of +-1/sqrt(d) entries (d a power of 4): unit norm, similarities exact in FP32."""
    return ((rng.integers(0, 2, size=(n, d)) - 0.5) * (2 / np.sqrt(d))).astype(np.float32)


def _brute_components(
    x: np.ndarray, order: np.ndarray, probes: np.ndarray, threshold: float, ref_x: np.ndarray, ref_labels: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Every (visitor, filed) pair compared one by one; groups by a plain union-find."""
    n, r = len(x), len(ref_x)
    parent = list(range(n + r))

    def find(a: int) -> int:
        while parent[a] != a:
            a = parent[a]
        return a

    vec = np.concatenate([ref_x, x]) if r else x
    filed = [(t, int(ref_labels[t])) for t in range(r)] + [(r + int(i), int(probes[i, 0])) for i in order]
    best = np.full(n + r, -np.inf)
    for i in order.tolist():
        a = r + i
        for b, lab in filed:
            if b == a or lab not in set(probes[i].tolist()):
                continue
            s = float(np.dot(vec[a], vec[b]))
            if s >= threshold - TOL:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[max(ra, rb)] = min(ra, rb)
                best[a], best[b] = max(best[a], s), max(best[b], s)
    rank = {t: t for t in range(r)} | {r + int(i): r + p for p, i in enumerate(order.tolist())}
    lead: dict[int, int] = {}
    for t, _ in filed:
        root = find(t)
        if root not in lead or rank[t] < rank[lead[root]]:
            lead[root] = t
    absorber = np.full(n, KEPT, dtype=np.int64)
    score = np.zeros(n, dtype=np.float32)
    for i in order.tolist():
        leader = lead[find(r + i)]
        if leader != r + i:
            absorber[i] = encode_ref(leader) if leader < r else leader - r
            score[i] = best[r + i]
    return absorber, score


@pytest.mark.parametrize("seed", range(8))
def test_components_match_a_pair_loop(seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, clusters = int(rng.integers(20, 400)), int(rng.integers(1, 5))
    x = _signs(n, rng, d=16)
    probes = rng.integers(0, clusters, size=(n, int(rng.integers(1, 3)))).astype(np.int64)
    order = rng.permutation(n) if seed % 2 else np.arange(n)
    order = order[rng.random(n) > 0.1]  # some rows already matched elsewhere
    ref_x = _signs(int(rng.integers(0, 10)), rng, d=16)
    ref_labels = rng.integers(0, clusters, size=len(ref_x)).astype(np.int64)
    threshold = float(rng.choice([0.5, 0.75, 1.0]))
    got = components(
        x, order, probes, threshold, ref_x=ref_x, ref_labels=ref_labels, max_elements=int(rng.integers(64, 4096))
    )
    want = _brute_components(x, order, probes, threshold, ref_x, ref_labels)
    assert np.array_equal(got[0], want[0])
    np.testing.assert_array_equal(got[1], want[1])


@pytest.mark.parametrize(("refs", "members", "others"), [(0, 300, 0), (7, 300, 40), (100, 30, 90), (3, 20, 50)])
def test_cluster_blocks_hold_every_pair_within_the_limits(refs: int, members: int, others: int) -> None:
    d, limit = 4, 1024  # at most 32 rows a side once the filed rows are split
    r, m, o = np.split(np.arange(refs + members + others), [refs, refs + members])
    blocks_v, blocks_h = _cluster_blocks(r, m, o, d, limit)
    seen = np.zeros((refs + members + others,) * 2, dtype=int)
    for v, h in zip(blocks_v, blocks_h, strict=True):
        vi, hi = np.concatenate(v), np.concatenate(h)
        assert vi.size * hi.size <= limit
        assert (vi.size + hi.size) * d <= limit
        seen[np.ix_(vi, hi)] += 1
    assert seen.max() == 1
    assert seen[np.ix_(o, np.concatenate([r, m]))].all()
    assert seen[np.ix_(m, r)].all()
    assert seen[np.ix_(m, m)][np.triu_indices(members)].all()  # (i, j) with i <= j always comes


def test_components_are_transitive_where_the_leader_rule_is_not() -> None:
    # a - b - c chained at 0.8 each, a . c = 0.28 < 0.75: the leader rule keeps c, components drop it.
    a = np.array([1.0, 0.0, 0.0], np.float32)
    b = np.array([0.8, 0.6, 0.0], np.float32)
    c = np.array([0.28, 0.96, 0.0], np.float32)
    x = np.stack([a, b, c])
    leader = dedup(x, threshold=0.75)
    grouped = dedup(x, threshold=0.75, grouping="components")
    assert leader.kept == [0, 2]
    assert grouped.kept == [0]
    assert [(d.index, d.kept_index) for d in grouped.drops] == [(1, 0), (2, 0)]
    assert grouped.drops[1].score == pytest.approx(0.8, abs=1e-6)  # c's best edge (to b), not c . a = 0.28
    assert grouped.info["grouping"] == "components"


def test_exact_mode_ignores_the_size_limit() -> None:
    x = blobs(6, 80, dim=24, spread=0.05)
    small_limit = dedup(x, threshold=0.9, exact=True, max_cluster_size=50)
    no_limit = dedup(x, threshold=0.9, max_cluster_size=10**9)  # the 0.1 exact path
    assert small_limit.kept == no_limit.kept
    assert [(d.index, d.kept_index, d.score) for d in small_limit.drops] == [
        (d.index, d.kept_index, d.score) for d in no_limit.drops
    ]
    assert small_limit.info["exact"] and small_limit.num_clusters == 1 and small_limit.info["check_device"] == "cpu"


def test_cluster_size_sets_the_cluster_count() -> None:
    x = blobs(5, 200, dim=16, spread=0.1)
    report = dedup(x, threshold=0.95, cluster_size=100, device="cpu")
    assert report.num_clusters == 10


def test_given_blocking_is_used_as_is() -> None:
    rng = np.random.default_rng(3)
    x = _signs(500, rng, d=16)
    labels = (x[:, 0] > 0).astype(np.int64)
    centroids = np.stack([x[labels == c].mean(axis=0) for c in (0, 1)])
    report = dedup(x, threshold=0.75, blocking=(labels, centroids), neighbor_clusters=0)
    assert report.cluster_ids == labels.tolist() and report.info["blocking"] == "given"
    # One cluster given = exact.
    one = dedup(x, threshold=0.75, blocking=(np.zeros(500, np.int64), x.mean(axis=0, keepdims=True)))
    exact = dedup(x, threshold=0.75, exact=True)
    assert one.kept == exact.kept
    for d in report.drops:  # every drop is backed by a pair in the same given cluster
        assert labels[d.index] == labels[d.kept_index]
        assert float(x[d.index] @ x[d.kept_index]) >= 0.75 - 1e-6


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"grouping": "pairs"}, "grouping"),
        ({"cluster_size": 0}, "cluster_size"),
        ({"cluster_size": 10, "num_clusters": 3}, "not both"),
        ({"exact": True, "num_clusters": 3}, "alternatives"),
        ({"exact": True, "blocking": (np.zeros(10, np.int64), np.ones((1, 4)))}, "alternatives"),
        ({"blocking": (np.zeros(9, np.int64), np.ones((1, 4)))}, "integer cluster ids"),
        ({"blocking": (np.full(10, 2), np.ones((2, 4)))}, r"in \[0, 2\)"),
        ({"blocking": (np.zeros(10, np.int64), np.ones((1, 3)))}, r"\(k, 4\)"),
        ({"blocking": np.zeros(10)}, "pair"),
    ],
)
def test_mode_arguments_are_checked(kwargs: dict, match: str) -> None:
    with pytest.raises(ValueError, match=match):
        dedup(np.ones((10, 4), np.float32), **kwargs)


def test_block_similarities_on_the_cpu() -> None:
    x = _signs(30, np.random.default_rng(1), d=16)
    sims = BlockSimilarities(x, 0.5)
    rows = np.array([[0, 1, -1], [5, 6, 7]])
    cols = np.array([[0, 2], [5, -1]])
    out = sims.similarities(rows, cols)
    assert out.shape == (2, 3, 2)
    assert out[0, 1, 1] == pytest.approx(float(x[1] @ x[2]))
    i, j, s = sims.pairs(rows, cols)
    assert all(a != b for a, b in zip(i, j, strict=True))  # self-pairs dropped
    assert -1 not in i and -1 not in j and (s >= 0.5).all()
    with pytest.raises(ValueError, match="index blocks"):
        sims.pairs(np.zeros(3, np.int64), cols)
    with pytest.raises(ValueError, match="padding"):
        sims.pairs(np.array([[30]]), np.array([[0]]))


# ---------------------------------------------------------------- real GPU


def _random_blocks(n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    rows = rng.integers(-1, n, size=(6, 40))
    cols = rng.integers(-1, n, size=(6, 70))
    return rows, cols


@pytest.mark.gpu
@pytest.mark.parametrize("verify", [False, True])
def test_real_block_similarities_match_the_cpu(verify: bool) -> None:
    rng = np.random.default_rng(2)
    x = _signs(500, rng, d=64)
    rows, cols = _random_blocks(len(x), rng)
    cpu = BlockSimilarities(x, 0.25).pairs(rows, cols)
    gpu = BlockSimilarities(x, 0.25, device="gpu", verify=verify).pairs(rows, cols)
    key = lambda t: sorted(zip(t[0].tolist(), t[1].tolist(), t[2].tolist(), strict=True))  # noqa: E731
    assert key(cpu) == key(gpu)


@pytest.mark.gpu
def test_real_block_similarities_correct_a_noisy_product(monkeypatch: pytest.MonkeyPatch) -> None:
    """Products off by up to 1e-2 (worse than TF32) still give the FP32 pairs when verifying."""
    rng = np.random.default_rng(4)
    x = _signs(400, rng, d=64)
    rows, cols = _random_blocks(len(x), rng)
    sims = BlockSimilarities(x, 0.25, device="gpu", verify=True)
    exact_product = sims._product

    def noisy(a: object, b: object) -> object:
        out = exact_product(a, b)
        return out + 1e-2 * (2 * sims.torch.rand_like(out) - 1)

    monkeypatch.setattr(sims, "_product", noisy)
    got = sims.pairs(rows, cols)
    want = BlockSimilarities(x, 0.25).pairs(rows, cols)
    key = lambda t: sorted(zip(t[0].tolist(), t[1].tolist(), t[2].tolist(), strict=True))  # noqa: E731
    assert key(got) == key(want)


@pytest.mark.gpu
@pytest.mark.parametrize("grouping", ["leader", "components"])
def test_real_gpu_checks_match_the_cpu(grouping: str) -> None:
    rng = np.random.default_rng(5)
    x = _signs(3000, rng, d=16)
    cpu = dedup(x, threshold=0.75, exact=True, grouping=grouping, device="cpu")
    gpu = dedup(x, threshold=0.75, exact=True, grouping=grouping, device="gpu")
    assert gpu.info["check_device"] == "gpu" and cpu.info["check_device"] == "cpu"
    assert gpu.kept == cpu.kept
    assert [(d.index, d.kept_index, d.score) for d in gpu.drops] == [
        (d.index, d.kept_index, d.score) for d in cpu.drops
    ]
    labels = (x[:, 0] > 0).astype(np.int64)
    centroids = np.stack([x[labels == c].mean(axis=0) for c in (0, 1)])
    given_gpu = dedup(x, threshold=0.75, blocking=(labels, centroids), grouping=grouping, device="gpu")
    given_cpu = dedup(x, threshold=0.75, blocking=(labels, centroids), grouping=grouping, device="cpu")
    assert given_gpu.kept == given_cpu.kept


# ---------------------------------------------------------------- types

from emeans_core import ReferenceVectors  # noqa: E402


def _per_type(x: np.ndarray, types: list[str], **kwargs: object) -> list[tuple[int, int | str, float]]:
    """dedup run separately on each type's rows, mapped back to global indexes."""
    out = []
    for t in sorted(set(types)):
        idx = np.flatnonzero(np.asarray(types) == t)
        report = dedup(x[idx], **kwargs)  # type: ignore[arg-type]
        for d in report.drops:
            kept = int(idx[d.kept_index]) if d.kept_index is not None else str(d.reference_id)
            out.append((int(idx[d.index]), kept, d.score))
    return sorted(out)


def _drops(report: object) -> list[tuple[int, int | str, float]]:
    return sorted(
        (d.index, d.kept_index if d.kept_index is not None else str(d.reference_id), d.score)
        for d in report.drops  # type: ignore[attr-defined]
    )


@pytest.mark.parametrize("grouping", ["leader", "components"])
@pytest.mark.parametrize("seed", range(3))
def test_types_equal_one_run_per_type(grouping: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    x = _signs(600, rng, d=16)
    types = [str(t) for t in rng.choice(["person", "place", "org"], size=600)]
    got = dedup(x, threshold=0.75, exact=True, grouping=grouping, types=types)
    assert _drops(got) == _per_type(x, types, threshold=0.75, exact=True, grouping=grouping)
    assert got.info["types"] == 3
    for d in got.drops:
        assert types[d.index] == types[d.kept_index]


@pytest.mark.parametrize("grouping", ["leader", "components"])
def test_types_apply_to_reference_vectors(grouping: str) -> None:
    rng = np.random.default_rng(9)
    x = _signs(200, rng, d=16)
    ref = _signs(40, rng, d=16)
    types = [("a", "b")[i % 2] for i in range(200)]
    ref_types = [("a", "b")[i % 3 == 0] for i in range(40)]
    ref_ids = [f"r{i}" for i in range(40)]
    got = dedup(
        x,
        threshold=0.75,
        exact=True,
        grouping=grouping,
        types=types,
        reference=ReferenceVectors(ref, ref_ids, types=ref_types),
    )
    want = []
    for t in ("a", "b"):
        idx = np.flatnonzero(np.asarray(types) == t)
        ridx = np.flatnonzero(np.asarray(ref_types) == t)
        sub = dedup(
            x[idx],
            threshold=0.75,
            exact=True,
            grouping=grouping,
            reference=ReferenceVectors(ref[ridx], [ref_ids[i] for i in ridx]),
        )
        for d in sub.drops:
            kept = int(idx[d.kept_index]) if d.kept_index is not None else str(d.reference_id)
            want.append((int(idx[d.index]), kept, d.score))
    assert _drops(got) == sorted(want)
    assert any(isinstance(k, str) for _, k, _ in want)  # some rows matched a reference
    for d in got.drops:
        if d.reference_id is not None:
            assert ref_types[ref_ids.index(d.reference_id)] == types[d.index]
    as_arrays = dedup(
        x,
        threshold=0.75,
        exact=True,
        grouping=grouping,
        types=np.asarray(types),
        reference=ReferenceVectors(ref, ref_ids, types=np.asarray(ref_types)),
    )
    assert _drops(as_arrays) == _drops(got)  # numpy arrays of types work like lists


def test_types_are_checked() -> None:
    x = np.ones((4, 3), np.float32)
    with pytest.raises(ValueError, match="types has"):
        dedup(x, types=["a"])
    with pytest.raises(ValueError, match="need types too"):
        dedup(x, types=list("abab"), reference=ReferenceVectors(x[:2], ["p", "q"]))
    with pytest.raises(ValueError, match="1 types but 2 ids"):
        dedup(x, types=list("abab"), reference=ReferenceVectors(x[:2], ["p", "q"], types=["a"]))


@pytest.mark.gpu
@pytest.mark.parametrize("grouping", ["leader", "components"])
def test_real_types_on_the_gpu(grouping: str) -> None:
    rng = np.random.default_rng(11)
    x = _signs(2000, rng, d=16)
    types = [str(t) for t in rng.integers(0, 4, size=2000)]
    cpu = dedup(x, threshold=0.75, exact=True, grouping=grouping, types=types, device="cpu")
    gpu = dedup(x, threshold=0.75, exact=True, grouping=grouping, types=types, device="gpu")
    assert _drops(gpu) == _drops(cpu)


def test_the_duplicate_check_follows_gpu_selection(monkeypatch: pytest.MonkeyPatch) -> None:
    """torch reports a GPU that could not start: selection says no GPU, so the check stays on the CPU."""
    from emeans_core import _backend, _select

    monkeypatch.setattr(_backend, "gpu_available", lambda: True)
    reason = "PyTorch could not initialise the GPU: RuntimeError: driver mismatch"
    broken = _select.EnvInfo(
        torch_importable=True, gpu_available=False, is_rocm=False, emeans_rocm=False, mismatch_reason=reason
    )
    monkeypatch.setattr(_select, "detect_environment", lambda: broken)
    x = blobs(4, 30)
    assert dedup(x, threshold=0.9, exact=True, gpu_threshold=0).info["check_device"] == "cpu"
    with pytest.raises(RuntimeError, match="no usable GPU: PyTorch could not initialise the GPU"):
        dedup(x, threshold=0.9, exact=True, device="gpu")
    fallback = dedup(x, threshold=0.9, exact=True, device="gpu", cpu_fallback=True).info
    assert fallback["check_fallback_reason"] == f"no usable GPU: {reason}"


def test_empty_input_reports_the_always_present_keys() -> None:
    info = dedup(np.zeros((0, 8), np.float32), grouping="components").info
    assert info == {"check_device": "cpu", "grouping": "components", "neighbor_clusters": 0}


@pytest.mark.parametrize("grouping", ["leader", "components"])
def test_a_failed_gpu_check_reports_the_cpu(monkeypatch: pytest.MonkeyPatch, grouping: str) -> None:
    """The GPU check fails (here: no torch to run it) and the CPU redoes it: check_device says so."""
    from emeans_core import _backend, _select

    monkeypatch.setattr(_backend, "gpu_available", lambda: True)
    ok = _select.EnvInfo(torch_importable=True, gpu_available=True, is_rocm=False, emeans_rocm=False)
    monkeypatch.setattr(_select, "detect_environment", lambda: ok)

    def broken() -> object:
        raise RuntimeError("GPU lost")

    monkeypatch.setattr(_backend, "_torch", broken)
    x = blobs(4, 30)
    report = dedup(x, threshold=0.9, exact=True, device="gpu", grouping=grouping)
    assert report.info["check_device"] == "cpu"
    assert "GPU lost" in report.info["check_fallback_reason"]
    assert report.kept == dedup(x, threshold=0.9, exact=True, device="cpu", grouping=grouping).kept


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("grouping", ["leader", "components"])
@pytest.mark.parametrize("copies", [2, 12])  # 12: more candidates than a list holds, so kept rows are searched
@pytest.mark.parametrize(("d", "values"), [(256, "bits"), (768, "signs"), (3072, "normal"), (3072, "bits")])
def test_exact_duplicates_drop_at_a_threshold_of_one(
    d: int, values: str, copies: int, grouping: str, device: str
) -> None:
    base = np.random.default_rng(d).standard_normal((1200 // copies, d), dtype=np.float32)
    if values != "normal":  # entries of equal size: the roundings of a product add up
        base = np.where(base > 0, np.float32(1), np.float32(-1 if values == "signs" else 0))
    report = dedup(np.tile(base, (copies, 1)), threshold=1.0, exact=True, grouping=grouping, device=device)
    assert report.kept == list(range(len(base)))


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=pytest.mark.gpu)])
@pytest.mark.parametrize("grouping", ["leader", "components"])
def test_pairs_at_the_threshold_are_decided_in_float64(grouping: str, device: str) -> None:
    rng = np.random.default_rng(0)
    n, d = 1500, 768
    a = np.sign(rng.standard_normal((n, d)))
    b = a.copy()
    b[:, : d // 8] *= -1  # similarity 0.75, up to the rounding of the entries
    b[:, -1] *= 1 + rng.uniform(-2e-2, 2e-2, n)  # moved by about 1e-5 either way
    x = np.concatenate([a, b]).astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    exact = np.einsum("ij,ij->i", x[:n], x[n:], dtype=np.float64).astype(np.float32)
    drops = exact >= np.float32(0.75 - 1e-6)
    assert 100 < drops.sum() < n - 100
    report = dedup(x, threshold=0.75, normalize=False, exact=True, grouping=grouping, device=device)
    assert report.kept == [*range(n), *(n + np.flatnonzero(~drops)).tolist()]


@pytest.mark.parametrize("d", [16, 128, 512, 1024, 1536])
def test_components_join_nothing_at_the_edge_of_the_band(d: int) -> None:
    x = np.eye(2, d, dtype=np.float32)  # similarity 0
    for threshold in np.linspace(0.5, 0.99, 200):
        cut = np.float32(threshold - TOL)
        edge = np.float32(float(cut) - product_error(d))  # the scan's lowest value, rounded: in the band or just below
        groups = _Groups(x, cut)
        groups.add(np.array([0]), np.array([1]), np.array([edge], dtype=np.float32))
        assert groups.forest.find(np.arange(2)).tolist() == [0, 1]
        assert np.isneginf(groups.row_max).all()


def test_the_leader_rule_finds_a_duplicate_that_rounding_left_out_of_the_list() -> None:
    d, t, left_out = 768, 0.75, 0
    for seed in range(150):
        rng = np.random.default_rng(seed)
        basis = np.linalg.qr(rng.standard_normal((d, 15)))[0].T
        x = np.concatenate([t * basis[:1] + np.sqrt(1 - t * t) * basis[1:], basis[:1]]).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)  # 14 rows, 0.56 from each other, then one 0.75 from all of them
        exact = (x[:14].astype(np.float64) @ x[14].astype(np.float64)).astype(np.float32)
        best = int(exact.argmax())
        left_out += best not in np.argsort(-(x @ x.T)[14, :14], kind="stable")[:8]
        absorber, _ = leader_dedup(x, np.arange(15), np.zeros((15, 1), dtype=np.int64), float(exact[best]) + TOL)
        assert (absorber[:14] == KEPT).all()
        assert absorber[14] != KEPT
    assert left_out  # otherwise the search of kept rows was not needed
