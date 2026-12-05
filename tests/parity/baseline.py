"""Record, then check, CPU outputs of emeans-langchain for the move of its core into emeans-core.

``record`` runs against emeans-langchain 0.1.1 (before the move) and writes a ``.npz`` baseline.
``check`` re-runs the same cases against the current code and requires bit-identical results:
kept sets, absorbers, scores, cluster labels and counts, centroids, nearest centroids,
normalised matrices, and the documents (text, order, metadata) returned by every component.

Low-level functions come from ``emeans_core`` when it is installed, else from emeans-langchain's
private modules. Components always come from emeans-langchain's public API.

Results depend on the machine as well as on the numpy and faiss-cpu versions: BLAS and faiss pick
kernels for the CPU they run on, and rounding follows. ``record`` therefore also writes the machine's
fingerprint (see :func:`machine`) next to the baseline, as ``<name>.machine.json``.

Usage::

    python tests/parity/baseline.py record tests/parity/langchain-0.1.1-cpu.npz
    python tests/parity/baseline.py check tests/parity/langchain-0.1.1-cpu.npz
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import platform
import sys
from collections.abc import Callable, Iterator
from importlib import metadata
from typing import Any

import numpy as np

# Timing fields vary run to run; everything else must match.
_VOLATILE = {"train_ns", "transfer_ns"}
# The ``info`` keys emeans-langchain 0.1.1 reported on the CPU (fit and dedup). Later keys are additions
# with their own tests; parity compares these, so a changed value of any of them still fails.
_COMPARED_INFO = {
    "batch_size",
    "engine",
    "exact",
    "init",
    "neighbor_clusters",
    "nepochs",
    "resplits",
}
# Arrays larger than this are stored as a SHA-256 digest of their bytes, with dtype and shape.
_HASH_ABOVE = 256 * 1024


def _low_level() -> tuple[Any, Any, str]:
    try:
        from emeans_core import _backend, _vectors  # type: ignore[import-not-found]

        return _backend, _vectors, "emeans_core"
    except ImportError:
        from emeans_langchain import _backend, _vectors

        return _backend, _vectors, "emeans_langchain"


# --------------------------------------------------------------------------- data


def blobs(n_clusters: int, per: int, dim: int, spread: float, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    centers = rng.standard_normal((n_clusters, dim))
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    x = np.repeat(centers, per, axis=0) + spread * rng.standard_normal((n_clusters * per, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


def with_duplicates(n: int, dim: int, seed: int, *, scaled: bool = False) -> np.ndarray:
    """Random rows plus near-duplicates, exact copies and a pile of identical rows, shuffled."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n, dim)).astype(np.float32)
    near = base[rng.integers(n, size=n // 4)] + 0.02 * rng.standard_normal((n // 4, dim)).astype(np.float32)
    exact = base[rng.integers(n, size=n // 10)]
    pile = np.repeat(base[rng.integers(n, size=1)], max(8, n // 8), axis=0)
    x = np.concatenate([base, near, exact, pile])
    x = x[rng.permutation(len(x))]
    if scaled:  # non-unit norms, for normalize=False
        x = x * rng.uniform(0.5, 3.0, size=(len(x), 1)).astype(np.float32)
    return np.ascontiguousarray(x, dtype=np.float32)


def graded(n: int, dim: int, seed: int) -> np.ndarray:
    """Duplicates at graded distances (cosine about 0.85 to 0.995) and chains of duplicates of
    duplicates, so thresholds, neighbour probes and the leader rule all change the outcome."""
    rng = np.random.default_rng(seed)
    base = rng.standard_normal((n, dim)).astype(np.float32)
    base /= np.linalg.norm(base, axis=1, keepdims=True)
    rows = [base]
    scale = 1.0 / np.sqrt(dim)  # unit row + eps * N(0, 1/d) per component: cosine about 1/sqrt(1 + eps^2)
    for eps in (0.1, 0.2, 0.3, 0.45, 0.6):  # cosine about 0.995, 0.98, 0.96, 0.91, 0.86
        src = base[rng.integers(n, size=n // 6)]
        rows.append(src + eps * scale * rng.standard_normal(src.shape).astype(np.float32))
    chain = base[rng.integers(n, size=n // 10)]
    for _ in range(4):  # each link about 0.96 from the previous one
        chain = chain + 0.3 * scale * rng.standard_normal(chain.shape).astype(np.float32)
        chain /= np.linalg.norm(chain, axis=1, keepdims=True)
        rows.append(chain.copy())
    x = np.concatenate(rows)
    return np.ascontiguousarray(x[rng.permutation(len(x))], dtype=np.float32)


def dense_pile(n: int, dim: int, seed: int) -> np.ndarray:
    """A tight blob where most rows are above any usual threshold: exercises the kept-rows route."""
    rng = np.random.default_rng(seed)
    center = rng.standard_normal(dim)
    x = center + 0.01 * rng.standard_normal((n, dim))
    return (x / np.linalg.norm(x, axis=1, keepdims=True)).astype(np.float32)


# --------------------------------------------------------------------------- serialisation


def _info(info: dict[str, Any]) -> dict[str, Any]:
    return {str(k): _clean(v) for k, v in sorted(info.items()) if k in _COMPARED_INFO}


def _clean(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(k): _clean(v) for k, v in sorted(value.items()) if k not in _VOLATILE}
    if isinstance(value, (list, tuple)):
        return [_clean(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def _report(report: Any) -> dict[str, Any]:
    return {
        "kept": list(report.kept),
        "drops": [[d.index, float(d.score).hex(), d.kept_index, d.reference_id] for d in report.drops],
        "cluster_ids": list(report.cluster_ids),
        "num_clusters": report.num_clusters,
        "backend": report.backend,
        "info": _info(report.info),
    }


def _docs(docs: Any) -> list[Any]:
    out = []
    for doc in docs:
        meta = {k: v for k, v in doc.metadata.items() if k != "embedding"}
        out.append([doc.id, doc.page_content, json.dumps(_clean(meta), sort_keys=True, default=_jsonable)])
    return out


def _jsonable(value: Any) -> Any:
    if isinstance(value, float):
        return value.hex()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)


def _json(value: Any) -> np.ndarray:
    """Floats are stored as hex strings so they compare bit for bit."""

    def floats(v: Any) -> Any:
        if isinstance(v, float):
            return v.hex()
        if isinstance(v, dict):
            return {k: floats(x) for k, x in v.items()}
        if isinstance(v, list):
            return [floats(x) for x in v]
        return v

    return np.frombuffer(json.dumps(floats(value), sort_keys=True).encode(), dtype=np.uint8).view("S1").copy()


def load_json(arr: np.ndarray) -> Any:
    """Decode a JSON case stored by ``_json``."""
    return json.loads(arr.tobytes().decode())


# --------------------------------------------------------------------------- cases


def _fit_cases(backend: Any, vectors: Any) -> Iterator[tuple[str, Any]]:
    specs = [
        # name, data, k, normalize, init, nepochs, seed
        ("blobs-small", blobs(5, 10, 16, 0.05, 0), 5, True, "auto", None, 1234),
        ("blobs-small-sample", blobs(5, 10, 16, 0.05, 0), 5, True, "sample", None, 1234),
        ("blobs-small-kpp-5ep", blobs(5, 10, 16, 0.05, 0), 5, True, "k-means++", 5.0, 7),
        ("blobs-l2", blobs(8, 40, 32, 0.2, 1), 8, False, "auto", None, 1234),
        ("blobs-mid", blobs(20, 100, 64, 0.3, 2), 20, True, "auto", None, 99),
        ("random-k1", np.random.default_rng(3).standard_normal((30, 8)).astype(np.float32), 1, True, "auto", None, 1),
        ("random-kn", np.random.default_rng(4).standard_normal((12, 8)).astype(np.float32), 12, True, "auto", None, 2),
    ]
    for name, x, k, normalize, init, nepochs, seed in specs:
        data = vectors.l2_normalize(x) if normalize else x
        out = backend.fit(data, k, spherical=normalize, seed=seed, device="cpu", nepochs=nepochs, init=init)
        yield f"fit/{name}/centroids", out.centroids
        yield f"fit/{name}/labels", out.labels
        yield f"fit/{name}/meta", _json({"backend": out.backend, "precision": out.precision, "info": _info(out.info)})
        for m in (1, 3):
            yield f"assign/{name}/ip{m}", backend.nearest_centroids(data, out.centroids, m)
        yield f"assign/{name}/l2", backend.nearest_centroids(x, out.centroids, 2, metric="l2")
    yield "kmeanspp/blobs-mid", backend.kmeans_plusplus(blobs(20, 100, 64, 0.3, 2), 20, 5)


def _vector_cases(vectors: Any) -> Iterator[tuple[str, Any]]:
    rng = np.random.default_rng(10)
    x = rng.standard_normal((40000, 24)).astype(np.float32) * rng.uniform(0.1, 10.0, size=(40000, 1)).astype(np.float32)
    yield "l2_normalize/chunked", vectors.l2_normalize(x)
    yield "as_matrix/lists", vectors.as_matrix([row.tolist() for row in x[:50]])
    yield "as_matrix/float64", vectors.as_matrix(list(x[:50].astype(np.float64)))


def _langchain_dedup() -> tuple[Callable[..., Any], Any]:
    from emeans_langchain import EMeansDedupTransformer, ReferenceVectors

    def run(data: np.ndarray, lengths: np.ndarray | None, **params: Any) -> Any:
        return EMeansDedupTransformer(device="cpu", **params).find_duplicates_vectors(data, lengths=lengths)

    return run, ReferenceVectors


def _core_dedup() -> tuple[Callable[..., Any], Any]:
    from emeans_core import ReferenceVectors, dedup  # type: ignore[import-not-found]

    def run(data: np.ndarray, lengths: np.ndarray | None, **params: Any) -> Any:
        return dedup(data, lengths=lengths, device="cpu", **params)

    return run, ReferenceVectors


def _dedup_cases(engine: Callable[[], tuple[Callable[..., Any], Any]] = _langchain_dedup) -> Iterator[tuple[str, Any]]:
    run, ReferenceVectors = engine()

    x = with_duplicates(1600, 32, 0)
    lengths = np.random.default_rng(5).integers(10, 500, size=len(x))
    ref_rng = np.random.default_rng(6)
    ref = ReferenceVectors(
        vectors=np.concatenate([x[ref_rng.integers(len(x), size=40)], ref_rng.standard_normal((60, 32))]).astype(
            np.float32
        ),
        ids=[f"ref-{i}" for i in range(100)],
    )
    scaled = with_duplicates(900, 16, 1, scaled=True)
    pile = dense_pile(6000, 16, 2)
    hard = graded(3000, 48, 3)
    cases: list[tuple[str, np.ndarray, dict[str, Any], np.ndarray | None]] = []
    for nb in (0, 1, 2):
        cases.append((f"dup-k40-nb{nb}", x, {"num_clusters": 40, "neighbor_clusters": nb}, None))
    cases += [
        ("dup-exact", x, {}, None),
        ("dup-auto-k-small-max", x, {"max_cluster_size": 64}, None),
        ("dup-longest", x, {"num_clusters": 40, "keep": "longest"}, lengths),
        ("dup-t095-block64", x, {"num_clusters": 40, "threshold": 0.95, "block_size": 64}, None),
        ("dup-reference", x, {"num_clusters": 40, "reference": ref}, None),
        ("dup-reference-exact", x, {"reference": ref}, None),
        ("dup-k1-split", x, {"num_clusters": 1, "max_cluster_size": 200}, None),
        ("scaled-nonorm", scaled, {"num_clusters": 20, "normalize": False}, None),
        (
            "scaled-nonorm-ref",
            scaled,
            {
                "num_clusters": 20,
                "normalize": False,
                "reference": ReferenceVectors(scaled[:30] * 2.0, [f"r{i}" for i in range(30)]),
            },
            None,
        ),
        ("graded-exact-t092", hard, {"threshold": 0.92, "max_cluster_size": 8192}, None),
        ("graded-exact-t095", hard, {"threshold": 0.95, "max_cluster_size": 8192}, None),
        ("graded-k60-nb0-t092", hard, {"num_clusters": 60, "neighbor_clusters": 0, "threshold": 0.92}, None),
        ("graded-k60-nb1-t092", hard, {"num_clusters": 60, "neighbor_clusters": 1, "threshold": 0.92}, None),
        ("graded-k60-nb2-t092", hard, {"num_clusters": 60, "threshold": 0.92}, None),
        ("graded-k60-nb2-t095", hard, {"num_clusters": 60, "threshold": 0.95}, None),
        ("graded-k60-t09-block32", hard, {"num_clusters": 60, "threshold": 0.9, "block_size": 32}, None),
        (
            "graded-longest-t09",
            hard,
            {"num_clusters": 60, "threshold": 0.9, "keep": "longest"},
            np.random.default_rng(9).integers(10, 500, size=len(hard)),
        ),
        ("pile-k4", pile, {"num_clusters": 4, "threshold": 0.9}, None),
        ("pile-exact", pile, {"threshold": 0.99, "max_cluster_size": 8192}, None),
    ]
    for name, data, params, lens in cases:
        yield f"dedup/{name}", _json(_report(run(data, lens, **params)))


def _document_cases() -> Iterator[tuple[str, Any]]:
    from emeans_langchain import EMeansClusteringFilter, EMeansDedupTransformer, EMeansDiversityCompressor
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings

    class KeyedEmbeddings(Embeddings):
        def __init__(self, table: dict[str, list[float]], dim: int) -> None:
            self.table, self.dim = table, dim

        def _vector(self, text: str) -> list[float]:
            if text in self.table:
                return list(self.table[text])
            seed = int.from_bytes(hashlib.sha256(text.encode()).digest()[:8], "little")
            return np.random.default_rng(seed).standard_normal(self.dim).astype(np.float32).tolist()

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self._vector(t) for t in texts]

        def embed_query(self, text: str) -> list[float]:
            return self._vector(text)

    def make(x: np.ndarray, seed: int) -> tuple[Callable[[], list[Any]], KeyedEmbeddings]:
        rng = np.random.default_rng(seed)
        texts = [f"doc-{i}-" + "x" * int(rng.integers(0, 50)) for i in range(len(x))]
        emb = KeyedEmbeddings({t: v.tolist() for t, v in zip(texts, x)}, x.shape[1])

        def docs() -> list[Any]:  # fresh documents per call: components must not depend on earlier calls
            return [Document(page_content=t, metadata={"source": f"s{i}"}, id=f"id-{i}") for i, t in enumerate(texts)]

        return docs, emb

    x = with_duplicates(300, 16, 7)
    docs, emb = make(x, 7)
    for mode in ("drop", "report"):
        for keep in ("first", "longest"):
            t = EMeansDedupTransformer(embeddings=emb, device="cpu", num_clusters=10, mode=mode, keep=keep)
            yield f"docs/dedup-{mode}-{keep}", _json(_docs(t.transform_documents(docs())))
    t = EMeansDedupTransformer(embeddings=emb, device="cpu")
    yield "docs/dedup-default-async", _json(_docs(asyncio.run(t.atransform_documents(docs()))))

    # A VectorStore reference: stored texts are near or exact copies of some batch rows, plus noise.
    from langchain_core.vectorstores import VectorStore

    class FixedStore(VectorStore):
        """Deterministic exact top-k by cosine; documents keep the ids given (``None`` allowed)."""

        def __init__(self, docs: list[Any], vectors: np.ndarray) -> None:
            self.docs = docs
            self.unit = vectors / np.linalg.norm(vectors, axis=1, keepdims=True)

        def similarity_search_by_vector(self, embedding: list[float], k: int = 4, **kwargs: Any) -> list[Any]:
            q = np.asarray(embedding, dtype=np.float64)
            order = np.lexsort((np.arange(len(self.docs)), -(self.unit @ (q / np.linalg.norm(q)))))
            return [self.docs[i] for i in order[:k]]

        def similarity_search(self, query: str, k: int = 4, **kwargs: Any) -> list[Any]:
            raise NotImplementedError

        def add_texts(self, texts: Any, metadatas: Any = None, **kwargs: Any) -> list[str]:
            raise NotImplementedError

        @classmethod
        def from_texts(cls, texts: Any, embedding: Any, metadatas: Any = None, **kwargs: Any) -> Any:
            raise NotImplementedError

    rng = np.random.default_rng(11)
    picks = rng.choice(len(x), size=60, replace=False)
    stored = np.concatenate(
        [x[picks[:30]], x[picks[30:]] + 0.05 * rng.standard_normal((30, x.shape[1])), rng.standard_normal((40, 16))]
    ).astype(np.float32)
    store_texts = [f"stored-{i}" for i in range(len(stored))]
    store_emb = KeyedEmbeddings({**emb.table, **{t: v.tolist() for t, v in zip(store_texts, stored)}}, 16)
    # Absorber ids: the document id (i % 3 == 1), else its source (i % 3 == 0), else a content hash.
    store = FixedStore(
        [
            Document(
                page_content=t,
                metadata={"source": f"src-{i}"} if i % 3 == 0 else {},
                id=f"store-{i}" if i % 3 == 1 else None,
            )
            for i, t in enumerate(store_texts)
        ],
        stored,
    )
    for k_ref in (1, 4):
        t = EMeansDedupTransformer(
            embeddings=store_emb, device="cpu", num_clusters=10, reference=store, reference_k=k_ref, mode="report"
        )
        yield f"docs/dedup-store-k{k_ref}", _json(_docs(t.transform_documents(docs())))
    t = EMeansDedupTransformer(embeddings=store_emb, device="cpu", reference=store, threshold=0.95)
    yield "docs/dedup-store-async", _json(_docs(asyncio.run(t.atransform_documents(docs()))))

    y = blobs(6, 15, 16, 0.1, 8)
    ydocs, yemb = make(y, 8)
    for params in (
        {},
        {"num_clusters": 6, "num_closest": 2, "sorted": True},
        {"num_clusters": 6, "remove_duplicates": True, "num_closest": 3},
        {"num_clusters": 4, "normalize": False, "random_state": 3},
    ):
        f = EMeansClusteringFilter(embeddings=yemb, device="cpu", **params)
        key = ",".join(f"{k}={v}" for k, v in sorted(params.items())) or "default"
        yield f"docs/filter[{key}]", _json(_docs(f.transform_documents(ydocs())))
    f = EMeansClusteringFilter(embeddings=yemb, device="cpu", num_clusters=6)
    yield "docs/filter-async", _json(_docs(asyncio.run(f.atransform_documents(ydocs()))))

    for params in ({}, {"top_n": 5, "num_clusters": 4, "docs_per_cluster": 2}, {"top_n": 4, "normalize": False}):
        c = EMeansDiversityCompressor(embeddings=yemb, device="cpu", **params)
        key = ",".join(f"{k}={v}" for k, v in sorted(params.items())) or "default"
        yield f"docs/diversity[{key}]", _json(_docs(c.compress_documents(ydocs(), "what about doc 3")))
    c = EMeansDiversityCompressor(embeddings=yemb, device="cpu", top_n=4)
    yield "docs/diversity-async", _json(_docs(asyncio.run(c.acompress_documents(ydocs(), "query two"))))


def run_all(*, core_only: bool = False) -> tuple[dict[str, np.ndarray], str]:
    """Run every case. ``core_only``: only the engine-level cases, with dedup through ``emeans_core.dedup``
    (no emeans-langchain needed)."""
    backend, vectors, source = _low_level()
    out: dict[str, np.ndarray] = {}
    if core_only:
        gens: tuple[Iterator[tuple[str, Any]], ...] = (
            _fit_cases(backend, vectors),
            _vector_cases(vectors),
            _dedup_cases(_core_dedup),
        )
    else:
        gens = (_fit_cases(backend, vectors), _vector_cases(vectors), _dedup_cases(), _document_cases())
    for gen in gens:
        for key, value in gen:
            if key in out:
                raise RuntimeError(f"duplicate case key {key}")
            arr = np.asarray(value)
            if arr.dtype.kind != "S" and arr.nbytes > _HASH_ABOVE:  # keep the file small; equality stays bit for bit
                arr = np.array(f"sha256:{hashlib.sha256(arr.tobytes()).hexdigest()} {arr.dtype} {arr.shape}")
            out[key] = arr
    return out, source


def _versions() -> dict[str, str | None]:
    names = ("numpy", "faiss-cpu", "langchain-core", "emeans-langchain", "emeans-core")
    found: dict[str, str | None] = {}
    for name in names:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            found[name] = None
    found["python"] = sys.version.split()[0]
    return found


def machine() -> dict[str, object]:
    """What decides which CPU kernels numpy and faiss use here: the CPU features numpy detects,
    and the faiss build that was loaded."""
    import faiss
    from numpy._core._multiarray_umath import __cpu_features__  # type: ignore[attr-defined]

    return {
        "arch": platform.machine(),
        "cpu_features": sorted(name for name, on in __cpu_features__.items() if on),
        "faiss": faiss.get_compile_options(),
    }


def machine_path(baseline: str) -> str:
    return baseline.removesuffix(".npz") + ".machine.json"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("action", choices=("record", "check"))
    parser.add_argument("path")
    args = parser.parse_args(argv)
    results, source = run_all()
    versions = _versions()
    if args.action == "record":
        np.savez_compressed(args.path, __versions__=np.array(json.dumps(versions, sort_keys=True)), **results)
        with open(machine_path(args.path), "w", encoding="utf-8") as fh:
            json.dump(machine(), fh, indent=1, sort_keys=True)
            fh.write("\n")
        print(f"recorded {len(results)} cases from {source} into {args.path}")
        print(json.dumps(versions, sort_keys=True))
        return 0
    with np.load(args.path, allow_pickle=False) as stored:
        recorded_versions = json.loads(str(stored["__versions__"]))
        expected = {k: stored[k] for k in stored.files if k != "__versions__"}
    for name in ("numpy", "faiss-cpu"):
        if recorded_versions.get(name) != versions.get(name):
            print(f"warning: {name} {versions.get(name)} differs from the baseline's {recorded_versions.get(name)}")
    failures = []
    for key in sorted(expected.keys() | results.keys()):
        if key not in results:
            failures.append(f"{key}: missing from this run")
        elif key not in expected:
            failures.append(f"{key}: not in the baseline")
        else:
            a, b = expected[key], results[key]
            if a.dtype != b.dtype or a.shape != b.shape or a.tobytes() != b.tobytes():
                failures.append(f"{key}: differs (dtype {a.dtype}/{b.dtype}, shape {a.shape}/{b.shape})")
    print(f"checked {len(expected)} cases against {source}: {len(failures)} difference(s)")
    for line in failures:
        print("  " + line)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
