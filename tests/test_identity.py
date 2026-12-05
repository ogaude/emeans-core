"""Result-identity options: float64 normalisation, ids in errors, dedup tie_break, fp32_matmul_reduced()."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest

from emeans_core import _vectors, as_matrix, dedup, fp32_matmul_reduced, l2_normalize, prepare
from emeans_core._dedup_core import KEPT, encode_ref, leader_dedup


def _haystack_normalize(x: np.ndarray) -> np.ndarray:
    """emeans-haystack's normalize_rows, without its zero-row check."""
    x64 = np.asarray(x, dtype=np.float64)
    scale = np.abs(x64).max(axis=1) if x64.shape[1] else np.zeros(x64.shape[0])
    scaled = x64 / scale[:, None]
    scaled /= np.linalg.norm(scaled, axis=1, keepdims=True)
    return np.ascontiguousarray(scaled.astype(np.float32))


@pytest.mark.parametrize("source", [np.float32, np.float64])
def test_float64_normalisation_is_bit_equal_to_haystack(monkeypatch: pytest.MonkeyPatch, source: type) -> None:
    monkeypatch.setattr(_vectors, "_CHUNK", 7)  # several chunks, one partial
    rng = np.random.default_rng(0)
    x = rng.standard_normal((40, 33)).astype(source)
    x[0] *= 1e-30
    x[1] *= 1e30
    x[2] = 0.0
    x[2, 5] = -3.0  # one non-zero entry
    out = l2_normalize(x, dtype=np.float64)
    assert out.dtype == np.float32
    assert np.array_equal(out.view(np.uint32), _haystack_normalize(x).view(np.uint32))
    assert np.array_equal(prepare(x, True, normalize_dtype=np.float64), out)
    assert np.array_equal(prepare(x, False, normalize_dtype=np.float64), x.astype(np.float32))
    assert np.allclose(l2_normalize(x), out, atol=1e-6)  # float32 default: same up to rounding
    with pytest.raises(ValueError, match="float32 or float64"):
        l2_normalize(x, dtype=np.float16)


def test_errors_name_ids_when_given() -> None:
    ids = [f"doc-{i}" for i in range(6)]
    x = np.ones((6, 3), np.float32)
    x[[1, 4]] = 0.0
    with pytest.raises(ValueError, match=r"document id\(s\) \['doc-1', 'doc-4'\]"):
        l2_normalize(x, ids=ids)
    with pytest.raises(ValueError, match=r"document index\(es\) \[1, 4\]"):
        l2_normalize(x)
    with pytest.raises(ValueError, match=r"document id\(s\) \['doc-1', 'doc-4'\]"):
        dedup(x, ids=ids)
    bad = [[1.0, 2.0], [float("nan"), 0.0]]
    with pytest.raises(ValueError, match=r"document id\(s\) \['b'\]"):
        as_matrix(bad, ids=["a", "b"])
    nan = np.ones((3, 2), np.float32)
    nan[2, 0] = np.inf
    with pytest.raises(ValueError, match=r"document id\(s\) \['z'\]"):
        dedup(nan, ids=["x", "y", "z"])
    with pytest.raises(ValueError, match=r"row\(s\) \[2\]"):  # 0.1 wording kept without ids
        dedup(nan)
    for call in (
        lambda: l2_normalize(x, ids=ids[:2]),
        lambda: dedup(x, ids=ids[:2]),
        lambda: as_matrix(bad, ids=["a"]),
    ):
        with pytest.raises(ValueError, match="ids has"):
            call()


# ---------------------------------------------------------------- tie_break


def _signs(n: int, rng: np.random.Generator) -> np.ndarray:
    """Rows of +-0.5 in 4 dimensions: unit norm and similarities in {-1, -0.5, 0, 0.5, 1}, all exact."""
    return (rng.integers(0, 2, size=(n, 4)) - 0.5).astype(np.float32)


def _brute(
    x: np.ndarray,
    order: np.ndarray,
    probes: np.ndarray,
    threshold: float,
    ref_x: np.ndarray,
    ref_labels: np.ndarray,
    by_index: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """The leader rule row by row, every candidate compared, ties broken as documented."""
    n = len(x)
    absorber = np.full(n, KEPT, dtype=np.int64)
    score = np.zeros(n, dtype=np.float32)
    pos = np.empty(n, dtype=np.int64)
    pos[order] = np.arange(len(order))
    filed: dict[int, list[tuple[int, int]]] = {}  # cluster -> [(rank, code)] in filing order
    for r, c in enumerate(ref_labels.tolist()):
        filed.setdefault(c, []).append((r - (1 << 40), int(encode_ref(r))))
    vec = {int(encode_ref(r)): ref_x[r] for r in range(len(ref_x))}
    for j in order.tolist():
        best: tuple[float, ...] | None = None
        cols: dict[int, int] = {}
        for col, c in enumerate(probes[j].tolist()):
            cols.setdefault(c, col)
        for c, col in cols.items():
            for rank, code in filed.get(c, []):
                s = float(np.dot(vec[code], x[j]))
                key = (-s, rank) if by_index else (-s, col, rank)
                if best is None or key < best[0]:
                    best = (key, s, code)  # type: ignore[assignment]
        if best is not None and best[1] >= threshold - 1e-6:
            absorber[j], score[j] = best[2], best[1]
        else:
            filed.setdefault(int(probes[j, 0]), []).append((int(pos[j]), j))
            vec[j] = x[j]
    return absorber, score


@pytest.mark.parametrize("tie_break", ["probe", "index"])
@pytest.mark.parametrize("seed", range(6))
def test_tie_break_matches_a_row_loop_on_exact_ties(tie_break: str, seed: int) -> None:
    rng = np.random.default_rng(seed)
    n, clusters = int(rng.integers(50, 3000)), int(rng.integers(1, 6))
    x = _signs(n, rng)
    probes = rng.integers(0, clusters, size=(n, 2)).astype(np.int64)
    order = rng.permutation(n) if seed % 2 else np.arange(n)
    ref_x = _signs(int(rng.integers(0, 20)), rng)
    ref_labels = rng.integers(0, clusters, size=len(ref_x)).astype(np.int64)
    threshold = float(rng.choice([0.5, 1.0]))
    got = leader_dedup(
        x,
        order,
        probes,
        threshold,
        ref_x=ref_x,
        ref_labels=ref_labels,
        block=int(rng.integers(8, 200)),
        tie_break=tie_break,
    )
    want = _brute(x, order, probes, threshold, ref_x, ref_labels, tie_break == "index")
    assert np.array_equal(got[0] == KEPT, want[0] == KEPT)  # the same rows drop either way
    assert np.array_equal(got[1], want[1])
    assert np.array_equal(got[0], want[0])


def test_tie_break_index_on_dedup() -> None:
    a, b = np.zeros(8, np.float32), np.zeros(8, np.float32)
    a[0], b[1] = 1.0, 1.0
    probe_row = (a + b) / np.sqrt(np.float32(2))
    x = np.stack([b, a, probe_row])
    # Rows 0 and 1 are both kept; row 2 is equally similar to both (cos 0.707 each).
    by_index = dedup(x, threshold=0.7, tie_break="index", num_clusters=2, neighbor_clusters=1)
    assert [d.kept_index for d in by_index.drops] == [0]
    by_probe = dedup(x, threshold=0.7, num_clusters=2, neighbor_clusters=1)
    assert [d.kept_index for d in by_probe.drops] == [1]  # row 2 is filed with row 1: its first probe
    with pytest.raises(ValueError, match="tie_break"):
        dedup(x, tie_break="first")  # type: ignore[arg-type]
    with pytest.raises(ValueError, match="tie_break"):
        leader_dedup(x, np.arange(3), np.zeros((3, 1), np.int64), 0.5, tie_break="lowest")


# ---------------------------------------------------------------- fp32_matmul_reduced()


def _fake_torch(precision: str) -> types.ModuleType:
    torch = types.ModuleType("torch")
    matmul = types.SimpleNamespace(fp32_precision=precision, allow_tf32=False)
    torch.backends = types.SimpleNamespace(fp32_precision="ieee", cuda=types.SimpleNamespace(matmul=matmul))  # type: ignore[attr-defined]
    torch.get_float32_matmul_precision = lambda: "highest" if precision == "ieee" else "high"  # type: ignore[attr-defined]
    return torch


def test_fp32_matmul_reduced_without_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delitem(sys.modules, "torch", raising=False)
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    assert fp32_matmul_reduced() is False
    assert "torch" not in sys.modules  # not imported to answer
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    assert fp32_matmul_reduced() is True
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "0")
    assert fp32_matmul_reduced() is False
    for ignored in ("false", "off", "true", "2"):  # torch honours "1" only
        monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", ignored)
        assert fp32_matmul_reduced() is False


def test_fp32_matmul_reduced_reads_a_loaded_torch(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", raising=False)
    monkeypatch.setitem(sys.modules, "torch", _fake_torch("ieee"))
    assert fp32_matmul_reduced() is False
    monkeypatch.setitem(sys.modules, "torch", _fake_torch("tf32"))
    assert fp32_matmul_reduced() is True
    monkeypatch.setitem(sys.modules, "torch", _fake_torch("ieee"))
    monkeypatch.setenv("TORCH_ALLOW_TF32_CUBLAS_OVERRIDE", "1")
    assert fp32_matmul_reduced() is True
