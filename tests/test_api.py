"""The public API: what is exported, argument checks, and the helpers added in emeans-core."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest

import emeans_core
from emeans_core import (
    DedupReport,
    ExternalMatches,
    ReferenceVectors,
    backend_info,
    dedup,
    fit,
    l2_normalize,
    match_external,
    nearest_centroids,
    prepare,
)

EXPECTED = {
    "DEFAULT_GPU_THRESHOLD",
    "DedupReport",
    "DuplicateDrop",
    "EmbeddingCache",
    "ExternalMatches",
    "FitOutput",
    "GpuMemoryError",
    "ReferenceVectors",
    "__version__",
    "as_matrix",
    "backend_info",
    "clamp_k",
    "collect_env",
    "dedup",
    "fit",
    "l2_normalize",
    "match_external",
    "nearest_centroids",
    "prepare",
    "reset_backend_cache",
    "warn_once",
    "Backend",
    "EnvInfo",
    "detect_environment",
    "PairGroups",
    "connected_pairs",
    "find_probes",
    "GpuRung",
    "clear_probe_cache",
    "default_rungs",
    "select_backend",
    "Assigner",
    "make_assigner",
    "fp32_matmul_reduced",
    "BlockSimilarities",
}


def _rows(n: int = 60, d: int = 8, seed: int = 0) -> np.ndarray:
    return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)


def test_public_names_are_exactly_the_contract() -> None:
    assert set(emeans_core.__all__) == EXPECTED
    for name in EXPECTED:
        assert hasattr(emeans_core, name)


def test_public_import_loads_no_engine() -> None:
    code = (
        "import sys, emeans_core;"
        "bad=[m for m in sys.modules if m.split('.')[0] in ('faiss','torch','emeans_rocm','triton','sklearn')];"
        "print(bad); raise SystemExit(1 if bad else 0)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert out.returncode == 0, out.stdout + out.stderr


def test_fit_default_seed_is_1234() -> None:
    x = prepare(_rows(), True)
    a = fit(x, 4, spherical=True, device="cpu")
    b = fit(x, 4, spherical=True, device="cpu", seed=1234)
    assert np.array_equal(a.centroids, b.centroids) and np.array_equal(a.labels, b.labels)


def test_prepare() -> None:
    x = _rows() * 3
    assert np.array_equal(prepare(x, True), l2_normalize(x))
    raw = prepare(x.astype(np.float64), False)
    assert raw.dtype == np.float32 and np.array_equal(raw, x)


def test_nearest_centroids_public_names() -> None:
    x = prepare(_rows(), True)
    c = x[:5]
    got = nearest_centroids(x, c, 2)
    assert got.shape == (60, 2) and got.dtype == np.int64
    assert np.array_equal(got[:5, 0], np.arange(5))
    assert nearest_centroids(x, c).shape == (60, 1)
    with pytest.raises(ValueError, match="device"):
        nearest_centroids(x, c, device="tpu")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="metric"):
        nearest_centroids(x, c, metric="cos")  # type: ignore[arg-type]


def test_backend_info_without_gpu_query() -> None:
    info = backend_info(include_gpu=False)
    assert info["gpu_available"] is None
    assert info["cpu_engine"].startswith("faiss-cpu ")
    assert info["emeans_rocm_supported"] == ">=0.2.5,<0.3.0"


# ---------------------------------------------------------------------------- dedup


def test_dedup_empty_and_basic() -> None:
    empty = {"check_device": "cpu", "grouping": "leader", "neighbor_clusters": 0}
    assert dedup(np.zeros((0, 4), dtype=np.float32)) == DedupReport([], [], [], 0, "none", empty)
    x = _rows(20)
    x[7] = x[3]
    report = dedup(x, device="cpu")
    assert [(d.index, d.kept_index) for d in report.drops] == [(7, 3)]
    assert report.kept == [i for i in range(20) if i != 7]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"threshold": 1.5}, "threshold"),
        ({"max_cluster_size": 0}, "max_cluster_size"),
        ({"block_size": 0}, "block_size"),
        ({"num_clusters": 0}, "num_clusters"),
        ({"neighbor_clusters": -1}, "neighbor_clusters"),
        ({"keep": "last"}, "keep"),
        ({"reference": np.zeros((2, 8))}, "reference"),
        ({"device": "tpu"}, "device"),
        ({"precision": "fp8"}, "precision"),
        ({"init": "random"}, "init"),
        ({"lengths": [1, 2]}, "lengths"),
        ({"keep": "longest"}, "lengths"),
    ],
)
def test_dedup_rejects_bad_arguments(kwargs: dict[str, object], match: str) -> None:
    with pytest.raises(ValueError, match=match):
        dedup(_rows(10), **kwargs)  # type: ignore[arg-type]


def test_dedup_rejects_bad_matrices() -> None:
    with pytest.raises(ValueError, match="2-D"):
        dedup(np.zeros(4, dtype=np.float32))
    x = _rows(40000, 4)
    x[[5, 20000, 39999], 1] = np.nan
    with pytest.raises(ValueError, match=r"row\(s\) \[5, 20000, 39999\]"):
        dedup(x)


def test_dedup_external_rows_are_dropped_first() -> None:
    x = _rows(10)
    x[4] = x[1]
    matched = np.zeros(10, dtype=bool)
    matched[1] = True
    scores = np.zeros(10, dtype=np.float32)
    scores[1] = 0.97
    ids: list[str | None] = [None] * 10
    ids[1] = "stored-1"
    report = dedup(x, external=ExternalMatches(matched, scores, ids))
    drops = {d.index: d for d in report.drops}
    assert drops[1].reference_id == "stored-1" and drops[1].score == pytest.approx(0.97)
    # Row 1 is gone, so row 4 (its copy) is kept: external rows absorb nothing in the batch.
    assert 4 in report.kept
    with pytest.raises(ValueError, match="one entry per row"):
        dedup(x, external=ExternalMatches(matched[:5], scores, ids))


def test_dedup_reference_vectors() -> None:
    x = _rows(10)
    ref = ReferenceVectors(np.stack([x[2] * 2.0, _rows(1, seed=9)[0]]), ["a", "b"])
    report = dedup(x, reference=ref)
    assert [(d.index, d.reference_id) for d in report.drops] == [(2, "a")]


# ---------------------------------------------------------------------------- match_external


@pytest.mark.parametrize("low", [-1, 0])
@pytest.mark.parametrize("count", [2, 40])
def test_match_external_finds_exact_copies(low: int, count: int) -> None:
    rng = np.random.default_rng(0)
    x = np.where(rng.random((200, 3072)) < 0.5, np.float32(1), np.float32(low))
    sets = [x[(i + np.arange(count)) % 200] for i in range(200)]  # the copy first
    m = match_external(x, sets, [[str(j) for j in range(count)]] * 200, 1.0)
    assert m.matched.all()
    assert m.ids == ["0"] * 200


def test_match_external() -> None:
    x = _rows(4)
    near = x[0] + 0.001
    candidates = [np.stack([_rows(1, seed=5)[0], near, near]), np.zeros((0, 8)), _rows(2, seed=6), [x[3] * 5.0]]
    ids = [["far", "near", "near-tie"], [], ["r0", "r1"], ["scaled"]]
    m = match_external(x, candidates, ids, 0.95)
    assert m.matched.tolist() == [True, False, False, True]
    assert list(m.ids) == ["near", None, None, "scaled"]  # equal scores go to the earlier candidate
    assert m.scores.dtype == np.float32 and 1.0 - 1e-6 <= m.scores[3] <= 1.0  # a scaled copy, up to FP32 rounding
    assert m.scores[1] == 0 and m.scores[2] == 0


def test_match_external_threshold_includes_fp32_rounding() -> None:
    x = l2_normalize(_rows(1))
    m = match_external(x, [x.copy()], [["self"]], 1.0)
    assert m.matched.tolist() == [True]


def test_match_external_rejects_mismatches() -> None:
    x = _rows(2)
    with pytest.raises(ValueError, match="candidate sets"):
        match_external(x, [x], [["a"]], 0.9)
    with pytest.raises(ValueError, match="ids"):
        match_external(x, [x, x], [["a"], ["b", "c"]], 0.9)
    with pytest.raises(ValueError, match="dimension"):
        match_external(x, [_rows(1, 4), _rows(1)], [["a"], ["b"]], 0.9)


def test_nearest_centroids_cuda_without_gpu_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
    from emeans_core import _backend

    monkeypatch.setattr(_backend, "gpu_available", lambda: False)
    x = prepare(_rows(), True)
    with pytest.raises(RuntimeError, match="no usable GPU"):
        nearest_centroids(x, x[:3], device="gpu")


def test_match_external_rejects_non_finite_rows() -> None:
    x = _rows(3)
    x[1, 2] = np.nan
    with pytest.raises(ValueError, match=r"row\(s\) \[1\]"):
        match_external(x, [x[:1], x[:1], x[:1]], [["a"], ["a"], ["a"]], 0.9)


def test_env_module_runs_without_runpy_warning() -> None:
    out = subprocess.run(
        [sys.executable, "-W", "error::RuntimeWarning", "-m", "emeans_core.env", "--alias", "t", "--no-gpu"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert out.returncode == 0, out.stderr
    assert "found in sys.modules" not in out.stderr
    assert emeans_core.collect_env is emeans_core.env.collect_env


def test_dir_lists_the_public_names() -> None:
    assert set(emeans_core.__all__) <= set(dir(emeans_core))
