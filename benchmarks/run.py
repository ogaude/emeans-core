"""Run emeans-core benchmarks and append self-describing JSON lines.

Engine-level workloads: ``dedup`` on synthetic vectors, the e-means backend, the small-input
seeding defaults, ``dedup``'s exact and components modes, and the first-fit cost of GPU
selection. The first three moved from emeans-langchain 0.1.1 (``benchmarks/run.py``); the workloads that
run through a framework's components stay in each integration.

Examples::

    # CPU, everything that fits a laptop (writes benchmarks/results/<date>_<alias>.jsonl)
    python benchmarks/run.py --alias my-laptop --device cpu all

    # GPU (on a machine with a ROCm or CUDA torch): every precision
    python benchmarks/run.py --alias rx9060xt --device cuda --precisions fp32,bf16,fp16 dedup-synth backend

Each line holds the sanitised platform manifest, the run parameters, timing statistics,
peak memory and quality metrics. ``python benchmarks/report.py`` turns the files into
BENCHMARKS.md.
"""

from __future__ import annotations

import argparse
import functools
import gc
import inspect
import sys
import time
import traceback
import warnings
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import data as bench_data
import harness

from emeans_core import _backend, dedup
from emeans_core.env import collect_env

WORKLOADS = ("dedup-synth", "backend", "init", "selection", "dedup-modes")
EXTRA_WORKLOADS = ("seeding",)
"""Run only when named (not by ``all``): long, and best with real embeddings (``--embeddings``)."""
DEDUP_DEFAULTS = {
    name: p.default
    for name, p in inspect.signature(dedup).parameters.items()
    if p.default is not inspect.Parameter.empty
}


def _quality_vs_reference(x: np.ndarray, ref: _backend.FitOutput, got: _backend.FitOutput) -> dict[str, Any]:
    """Centroid deviation (after optimal matching), ARI/NMI and inertia delta vs the FP32 CPU fit."""
    from scipy.optimize import linear_sum_assignment
    from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

    a, b = ref.centroids, got.centroids
    cost = -(a @ b.T)
    rows, cols = linear_sum_assignment(cost)
    diff = np.abs(a[rows] - b[cols])

    def inertia(fit: _backend.FitOutput) -> float:
        total = 0.0
        for b0 in range(0, len(x), 65536):
            rows_ = x[b0 : b0 + 65536]
            total += float(np.sum(1.0 - np.einsum("ij,ij->i", rows_, fit.centroids[fit.labels[b0 : b0 + 65536]])))
        return total / len(x)

    ref_inertia, got_inertia = inertia(ref), inertia(got)
    return {
        "centroid_max_abs_dev": float(diff.max()),
        "centroid_mean_abs_dev": float(diff.mean()),
        "ari_vs_fp32_cpu": float(adjusted_rand_score(ref.labels, got.labels)),
        "nmi_vs_fp32_cpu": float(normalized_mutual_info_score(ref.labels, got.labels)),
        "inertia": got_inertia,
        "inertia_rel_delta_vs_fp32_cpu": (got_inertia - ref_inertia) / ref_inertia if ref_inertia else 0.0,
    }


def _dedup_params(settings: dict[str, Any], n: int, d: int, **extra: Any) -> dict[str, Any]:
    t = {**DEDUP_DEFAULTS, **settings}
    return {
        "device": t["device"],
        "precision": t["precision"],
        "normalize": t["normalize"],
        "num_clusters": t["num_clusters"],
        "k_rule": "round(sqrt(n))" if t["num_clusters"] is None else "fixed",
        "nepochs": t["nepochs"],
        "nepochs_rule": "None -> 20 if n*k <= 1e7 else 5",
        "tolerance": "n/a (e-means runs a fixed epoch budget)",
        "init": t["init"],
        "seed": t["seed"],
        "threshold": t["threshold"],
        "max_cluster_size": t["max_cluster_size"],
        "neighbor_clusters": t["neighbor_clusters"],
        "batch_size": t["block_size"],
        "keep": t["keep"],
        "n": n,
        "d": d,
        **extra,
    }


def _record(args: argparse.Namespace, manifest: dict[str, Any], workload: str, **fields: Any) -> None:
    harness.write_record(args.out, {"workload": workload, "manifest": manifest, **fields})
    status = fields.get("status", "ok")
    params = fields.get("params", {})
    timing = fields.get("timing", {}).get("end_to_end_ms") or {}
    print(
        f"[{workload}] {status} n={params.get('n')} d={params.get('d')} dev={params.get('device')} "
        f"prec={params.get('precision')} median={timing.get('median', float('nan')):.1f} ms",
        flush=True,
    )


def _fit_info_ns(report: Any) -> int | None:
    value = report.info.get("train_ns") if hasattr(report, "info") else None
    return int(value) if value is not None else None


def _dedup_synthetic_quality(report: Any, group: np.ndarray) -> dict[str, Any]:
    drops = report.drops
    tp = sum(1 for drop in drops if group[drop.index] == group[drop.kept_index])
    ideal = len(group) - len(np.unique(group))
    return {
        "drops": len(drops),
        "true_drops": tp,
        "ideal_drops": int(ideal),
        "precision": tp / len(drops) if drops else 1.0,
        "recall": tp / ideal if ideal else 1.0,
        "num_clusters": report.num_clusters,
        "resplits": report.info.get("resplits"),
    }


def _exact_drops(x: np.ndarray, threshold: float, device: str) -> tuple[dict[int, int], float]:
    """Exact leader rule (every row against every earlier kept row), keep order = row order.

    Runs the multi-probe check with a single cluster that every row probes, which gives the
    leader rule's answer (tests check it against the row-by-row loop); on a GPU its products run there."""
    from emeans_core._dedup_core import KEPT, leader_dedup

    n = len(x)
    start = time.perf_counter()
    absorber, _ = leader_dedup(
        x, np.arange(n), np.zeros((n, 2), dtype=np.int64), threshold, device="gpu" if device == "cuda" else "cpu"
    )
    seconds = time.perf_counter() - start
    dropped = np.flatnonzero(absorber != KEPT)
    return dict(zip(dropped.tolist(), absorber[dropped].tolist(), strict=True)), seconds


def run_dedup_synth(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    for n in args.sizes:
        for d in args.dims:
            gc.collect()
            data = bench_data.synthetic(n, d, dup_rate=args.dup_rate, seed=args.seed)
            ref_fit = None
            exact: set[int] | None = None
            if args.exact_baseline:
                threshold = DEDUP_DEFAULTS["threshold"]
                params = {"n": n, "d": d, "device": args.device, "precision": "fp32", "threshold": threshold}
                params["method"] = "exact leader rule, one cluster probed by every row (timed once)"
                params["data_seed"] = args.seed
                try:
                    found, seconds = _exact_drops(data.x, threshold, args.device)
                    exact = set(found)
                    tp = sum(1 for i, k in found.items() if data.group[i] == data.group[k])
                    ideal = len(data.group) - len(np.unique(data.group))
                    quality = {
                        "drops": len(found),
                        "true_drops": tp,
                        "ideal_drops": int(ideal),
                        "precision": tp / len(found) if found else 1.0,
                        "recall": tp / ideal if ideal else 1.0,
                    }
                    _record(
                        args,
                        manifest,
                        "dedup-synth-exact",
                        params=params,
                        quality=quality,
                        status="ok",
                        timing={"end_to_end_ms": {"median": 1e3 * seconds, "n": 1}, "embedding_included": False},
                    )
                except Exception as error:
                    _record(args, manifest, "dedup-synth-exact", params=params, status="error", error=_err(error))
            for neighbors, precision in [(nb, p) for nb in args.neighbors for p in args.precisions]:
                if args.device == "cpu" and precision != "fp32":
                    continue
                if neighbors != 1 and precision != "fp32":
                    continue  # the neighbour sweep is a recall/time trade-off: FP32 only
                settings = {
                    "device": args.device,
                    "precision": precision,
                    "seed": args.seed,
                    "neighbor_clusters": neighbors,
                }
                params = _dedup_params(
                    settings, n, d, dup_rate=args.dup_rate, noise_scale=list(data.noise), data_seed=args.seed
                )
                params["generator"] = "synthetic-v1: gaussian unit rows + noisy copies"
                try:
                    report, measured = harness.measure(
                        lambda settings=settings, x=data.x: dedup(x, **settings),
                        device=args.device,
                        warmup=args.warmup,
                        repeats=args.repeats,
                        compute_ns=_fit_info_ns,
                    )
                    quality = _dedup_synthetic_quality(report, data.group)
                    quality["backend_used"] = report.backend
                    if exact is not None:
                        ours = {drop.index for drop in report.drops}
                        quality["share_of_exact_drops"] = len(ours & exact) / len(exact) if exact else 1.0
                    if args.precision_metrics and neighbors == 1:
                        k = report.num_clusters
                        if ref_fit is None:
                            ref_fit = _backend.fit(data.x, k, spherical=True, seed=args.seed, device="cpu")
                        if args.device != "cpu":
                            got = _backend.fit(
                                data.x, k, spherical=True, seed=args.seed, device=args.device, precision=precision
                            )
                            quality.update(_quality_vs_reference(data.x, ref_fit, got))
                            quality["precision_used"] = got.precision
                    _record(args, manifest, "dedup-synth", params=params, quality=quality, status="ok", **measured)
                except Exception as error:  # record failures (e.g. out of memory) instead of hiding them
                    _record(args, manifest, "dedup-synth", params=params, status="error", error=_err(error))
            del data
            gc.collect()


DEDUP_MODES = {
    "blocked leader (default)": {},
    "exact leader": {"exact": True},
    "blocked components": {"grouping": "components"},
    "exact components": {"exact": True, "grouping": "components"},
}


def run_dedup_modes(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    """``dedup``'s modes at emeans-dify's sizes on ``--device``: the default blocked leader rule,
    ``exact=True``, and ``grouping="components"`` blocked and exact. Synthetic rows with known
    duplicates; the blocked modes also report their share of the exact mode's drops."""
    for n in args.mode_sizes:
        for d in args.mode_dims:
            gc.collect()
            data = bench_data.synthetic(n, d, dup_rate=args.dup_rate, seed=args.seed)
            exact_drops: dict[str, set[int]] = {}
            for mode in ("exact leader", "blocked leader (default)", "exact components", "blocked components"):
                settings = {"device": args.device, "seed": args.seed, **DEDUP_MODES[mode]}
                params = _dedup_params(
                    settings, n, d, dup_rate=args.dup_rate, noise_scale=list(data.noise), data_seed=args.seed
                )
                params["mode"] = mode
                params["generator"] = "synthetic-v1: gaussian unit rows + noisy copies"
                try:
                    report, measured = harness.measure(
                        lambda settings=settings, x=data.x: dedup(x, **settings),
                        device=args.device,
                        warmup=args.warmup,
                        repeats=args.repeats,
                    )
                    quality = _dedup_synthetic_quality(report, data.group)
                    quality["check_device"] = report.info.get("check_device")
                    quality["backend_used"] = report.backend
                    ours = {drop.index for drop in report.drops}
                    grouping = "components" if "components" in mode else "leader"
                    if mode.startswith("exact"):
                        exact_drops[grouping] = ours
                    elif grouping in exact_drops:
                        base = exact_drops[grouping]
                        quality["share_of_exact_drops"] = len(ours & base) / len(base) if base else 1.0
                    _record(args, manifest, "dedup-modes", params=params, quality=quality, status="ok", **measured)
                except Exception as error:
                    _record(args, manifest, "dedup-modes", params=params, status="error", error=_err(error))
            del data
            gc.collect()


_COLD_SCRIPT = """
import sys, time
t0 = time.perf_counter()
import numpy as np
from emeans_core import _backend
x = np.random.default_rng(0).standard_normal((int(sys.argv[2]), 384)).astype(np.float32)
x /= np.linalg.norm(x, axis=1, keepdims=True)
t1 = time.perf_counter()
_backend.fit(x, int(sys.argv[3]), spherical=True, seed=1, device=sys.argv[1])
t2 = time.perf_counter()
_backend.fit(x, int(sys.argv[3]), spherical=True, seed=1, device=sys.argv[1])
t3 = time.perf_counter()
print((t2 - t1) * 1e3, (t3 - t2) * 1e3)
"""


def run_backend(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    """e-means fit time against ``n * k`` on the CPU and the GPU (the ``device="auto"`` threshold),
    the first-call cost in a fresh process, and single-threaded against OpenMP CPU fits on small
    inputs (``SINGLE_THREAD_MAX_WORK``)."""
    import math
    import statistics
    import subprocess

    devices = ["cpu", "cuda"] if args.device == "cuda" else ["cpu"]
    rng = np.random.default_rng(args.seed)
    for d in (384, 1024):
        for n in (100, 500, 1000, 2000, 5000, 10000, 20000, 50000, 100000):
            k = max(2, round(math.sqrt(n)))
            x = rng.standard_normal((n, d)).astype(np.float32)
            x /= np.linalg.norm(x, axis=1, keepdims=True)
            for device in devices:
                params = {"n": n, "d": d, "k": k, "n_times_k": n * k, "device": device, "precision": "fp32"}
                params.update({"init": "auto", "nepochs": "auto", "seed": 1, "note": "warm process; fit only"})
                try:
                    _, measured = harness.measure(
                        lambda x=x, k=k, device=device: _backend.fit(x, k, spherical=True, seed=1, device=device),
                        device=device,
                        warmup=1,
                        repeats=max(args.repeats, 7) if n <= 10000 else args.repeats,
                    )
                    _record(args, manifest, "backend-fit", params=params, status="ok", **measured)
                except Exception as error:
                    _record(args, manifest, "backend-fit", params=params, status="error", error=_err(error))

    for device in devices:  # first fit in a fresh process: imports, backend and GPU start-up
        n, k = 1000, 32
        params = {"n": n, "d": 384, "k": k, "device": device, "precision": "fp32", "runs": 5}
        params["note"] = "fresh interpreter per run; first and second fit after importing emeans_core"
        try:
            firsts, seconds = [], []
            for _ in range(5):
                out = subprocess.run(
                    [sys.executable, "-c", _COLD_SCRIPT, device, str(n), str(k)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                first, second = (float(v) for v in out.stdout.split()[-2:])
                firsts.append(first)
                seconds.append(second)
            quality = {
                "first_fit_ms_median": statistics.median(firsts),
                "second_fit_ms_median": statistics.median(seconds),
                "first_fit_ms": firsts,
                "second_fit_ms": seconds,
            }
            _record(args, manifest, "backend-cold", params=params, quality=quality, status="ok")
        except Exception as error:
            _record(args, manifest, "backend-cold", params=params, status="error", error=_err(error))

    # CPU fits single-threaded against OpenMP, across the SINGLE_THREAD_MAX_WORK limit (2e8 = n*k*d)
    for n in (20, 50, 100, 200, 1000, 2000, 5000, 10000, 20000):
        k = max(2, round(math.sqrt(n)))
        x = rng.standard_normal((n, 384)).astype(np.float32)
        x /= np.linalg.norm(x, axis=1, keepdims=True)
        for mode in ("single-thread (default)", "openmp"):
            params = {"n": n, "d": 384, "k": k, "device": "cpu", "precision": "fp32", "threads": mode}
            saved = _backend.SINGLE_THREAD_MAX_WORK
            try:
                if mode == "openmp":
                    _backend.SINGLE_THREAD_MAX_WORK = -1.0
                _, measured = harness.measure(
                    lambda x=x, k=k: _backend.fit(x, k, spherical=True, seed=1, device="cpu"),
                    device="cpu",
                    warmup=3,
                    repeats=max(args.repeats, 21 if n <= 1000 else 5),
                )
                _record(args, manifest, "backend-threads", params=params, status="ok", **measured)
            except Exception as error:
                _record(args, manifest, "backend-threads", params=params, status="error", error=_err(error))
            finally:
                _backend.SINGLE_THREAD_MAX_WORK = saved


_SELECT_SCRIPT = """
import sys, time
import torch
torch.zeros(1, device="cuda"); torch.cuda.synchronize()  # GPU start-up, paid by any GPU fit
from emeans_core import _backend, _select
_backend.gpu_engine()  # engine import, paid by any GPU fit
n, k = int(sys.argv[1]), int(sys.argv[2])
t0 = time.perf_counter()
_select.detect_environment()
t1 = time.perf_counter()
chosen = _select.select_backend(device="cuda", n=n, k=k)
t2 = time.perf_counter()
_select.select_backend(device="cuda", n=n, k=k)
t3 = time.perf_counter()
print(chosen.name, (t1 - t0) * 1e3, (t2 - t1) * 1e3, (t3 - t2) * 1e3)
"""


def _cold_pair(device: str, n: int, k: int, src: str | None) -> tuple[float, float, str]:
    import os
    import subprocess

    env = dict(os.environ)
    if src is not None:  # another emeans_core source tree, same interpreter and packages
        env["PYTHONPATH"] = src + os.pathsep + env.get("PYTHONPATH", "")
    script = _COLD_SCRIPT + "import emeans_core; print(emeans_core.__version__)\n"
    out = subprocess.run(
        [sys.executable, "-c", script, device, str(n), str(k)], capture_output=True, text=True, check=True, env=env
    ).stdout.split()
    return float(out[-3]), float(out[-2]), out[-1]


def run_selection(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    """What 0.2.0's GPU selection adds (GPU only): the first and second fit in a fresh process,
    alternating with an older emeans_core tree (``--baseline-src``) in the same environment; the
    rung probe alone, after GPU start-up and the engine import; and the GPU memory check alone."""
    import statistics
    import subprocess

    if args.device != "cuda":
        print("[selection] skipped: needs --device cuda", flush=True)
        return
    n, k, runs = 1000, 32, 9
    params = {"n": n, "d": 384, "k": k, "device": "cuda", "precision": "fp32", "runs": runs}
    params["note"] = "fresh interpreter per run, alternating trees; Triton kernel cache as left by earlier runs"
    try:
        trees = {"current": None} | ({"baseline": str(args.baseline_src)} if args.baseline_src else {})
        got: dict[str, dict[str, list[float]]] = {name: {"first": [], "second": []} for name in trees}
        versions: dict[str, str] = {}
        for _ in range(runs):
            for name, src in trees.items():
                first, second, version = _cold_pair("cuda", n, k, src)
                got[name]["first"].append(first)
                got[name]["second"].append(second)
                versions[name] = version
        quality: dict[str, Any] = {"versions": versions}
        for name, values in got.items():
            quality[f"{name}_first_fit_ms_median"] = statistics.median(values["first"])
            quality[f"{name}_second_fit_ms_median"] = statistics.median(values["second"])
            quality[f"{name}_first_fit_ms"] = values["first"]
        _record(args, manifest, "selection-cold", params=params, quality=quality, status="ok")
    except Exception as error:
        _record(args, manifest, "selection-cold", params=params, status="error", error=_err(error))

    params = {"n": n, "k": k, "device": "cuda", "runs": runs, "note": "fresh interpreter per run; after GPU start-up"}
    try:
        rows = []
        for _ in range(runs):
            out = subprocess.run(
                [sys.executable, "-c", _SELECT_SCRIPT, str(n), str(k)], capture_output=True, text=True, check=True
            ).stdout.split()
            rows.append((out[-4], float(out[-3]), float(out[-2]), float(out[-1])))
        quality = {
            "rung": rows[-1][0],
            "detect_ms_median": statistics.median(r[1] for r in rows),
            "first_select_ms_median": statistics.median(r[2] for r in rows),
            "second_select_ms_median": statistics.median(r[3] for r in rows),
            "first_select_ms": [r[2] for r in rows],
        }
        _record(args, manifest, "selection-probe", params=params, quality=quality, status="ok")
    except Exception as error:
        _record(args, manifest, "selection-probe", params=params, status="error", error=_err(error))

    torch = _backend._torch()
    module = _backend.gpu_engine()
    for n_rows, d, k_check in ((100_000, 384, 316), (1_000_000, 1024, 1000)):
        params = {"n": n_rows, "d": d, "k": k_check, "device": "cuda", "note": "warm process; check only"}
        try:
            em = module.QuantizedEmeans(d, k_check, spherical=True, quantizer=None, unused_threshold=0.1)
            estimate, measured = harness.measure(
                lambda em=em, n_rows=n_rows, d=d, k_check=k_check: _backend._memory_check(
                    module,
                    torch,
                    em,
                    n=n_rows,
                    k=k_check,
                    precision="fp32",
                    budget=(1.0, False),
                    mpc=None,
                    steps=_backend._steps_outside_training(module, torch, n_rows, d, k_check, True, None, False),
                ),
                device="cuda",
                warmup=3,
                repeats=max(args.repeats, 21),
            )
            _record(
                args,
                manifest,
                "selection-memory",
                params=params,
                quality={"estimate_bytes": estimate},
                status="ok",
                **measured,
            )
        except Exception as error:
            _record(args, manifest, "selection-memory", params=params, status="error", error=_err(error))


def run_init(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    """Partition quality of the ``init="auto"`` / ``nepochs=None`` defaults on retrieval-sized
    inputs (k-means++ seeding, 20 epochs) against e-means' own sampled seeding and 5 epochs, and
    each setting alone. Noisy clusters with known truth; 30 seeds per case; CPU, FP32."""
    import statistics

    from sklearn.metrics import adjusted_rand_score

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from tests.conftest import blobs

    configs = {
        "default (k-means++, 20 epochs)": ("k-means++", 20.0),
        "k-means++, 5 epochs": ("k-means++", 5.0),
        "sampled seeds, 20 epochs": ("sample", 20.0),
        "e-means plain (sampled seeds, 5 epochs)": ("sample", 5.0),
    }
    seeds = range(30)
    for n, k in ((20, 4), (48, 4), (100, 4), (100, 10), (200, 10), (1024, 32)):  # n divisible by k
        for spread in (0.03, 0.05):  # per-dimension noise: norm about 0.6 and 1.0 against unit centres
            per_config: dict[str, dict[str, list[float]]] = {c: {"inertia": [], "ari": []} for c in configs}
            for seed in seeds:
                assert n % k == 0, (n, k)
                x = blobs(k, n // k, dim=384, spread=spread, seed=1000 + seed)
                x /= np.linalg.norm(x, axis=1, keepdims=True)
                truth = np.repeat(np.arange(k), n // k)
                for name, (init, nepochs) in configs.items():
                    out = _backend.fit(x, k, spherical=True, seed=seed, device="cpu", init=init, nepochs=nepochs)
                    c = out.centroids / np.maximum(np.linalg.norm(out.centroids, axis=1, keepdims=True), 1e-12)
                    inertia = float(np.mean(1.0 - np.einsum("ij,ij->i", x, c[out.labels])))
                    per_config[name]["inertia"].append(inertia)
                    per_config[name]["ari"].append(float(adjusted_rand_score(truth, out.labels)))
            base = per_config["default (k-means++, 20 epochs)"]
            for name, values in per_config.items():
                params = {
                    "n": n,
                    "d": 384,
                    "k": k,
                    "spread": spread,
                    "config": name,
                    "init": configs[name][0],
                    "nepochs": configs[name][1],
                    "seeds": len(seeds),
                    "device": "cpu",
                    "precision": "fp32",
                }
                quality = {
                    "inertia_mean": statistics.fmean(values["inertia"]),
                    "ari_vs_truth_mean": statistics.fmean(values["ari"]),
                    "ari_vs_truth_min": min(values["ari"]),
                    "inertia_rel_vs_default_mean": statistics.fmean(
                        v / b - 1.0 for v, b in zip(values["inertia"], base["inertia"], strict=True)
                    ),
                    "seeds_worse_than_default": sum(
                        v > b * (1 + 1e-6) for v, b in zip(values["inertia"], base["inertia"], strict=True)
                    ),
                }
                _record(args, manifest, "init", params=params, quality=quality, status="ok")


def _groups(n: int, d: int, groups: int) -> np.ndarray:
    """``n`` unit rows around ``groups`` random unit centres, noise 0.05 per dimension, random sizes."""
    rng = np.random.default_rng(0)
    centres = rng.normal(size=(groups, d))
    centres /= np.linalg.norm(centres, axis=1, keepdims=True)
    x = (centres[rng.integers(groups, size=n)] + 0.05 * rng.normal(size=(n, d))).astype(np.float32)
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def _embeddings(spec: str, n: int) -> np.ndarray:
    """The first ``n`` rows of an embeddings file, normalised: ``path.npy``, or ``path.f32:d`` (raw float32)."""
    from emeans_core import l2_normalize

    try:
        if spec.endswith(".npy"):
            rows = np.load(spec, mmap_mode="r")[:n].copy()
        else:
            path, d = spec.rsplit(":", 1)
            rows = np.array(np.memmap(path, dtype=np.float32, mode="r")[: n * int(d)]).reshape(-1, int(d))
    except Exception as error:  # the recorded error must not hold the local path
        msg = f"could not read the embeddings file ({type(error).__name__})"
        raise RuntimeError(msg) from None
    return l2_normalize(rows)


def _pool_seeds(x: np.ndarray, k: int, seed: int, *, pool: int) -> np.ndarray:
    return _backend._kmeans_plusplus_pools(x, k, seed, pool)


def run_seeding(args: argparse.Namespace, manifest: dict[str, Any]) -> None:
    """k-means++ by pools (from ``n * k = 5e5``) against the greedy seeding of 0.2.8: final inertia of
    a 20-epoch CPU fit and seeding time, the same seeds for both. Synthetic groups (k half, equal to and
    twice their number; 600 seeds where equal), and the embeddings of ``--embeddings`` (150 seeds)."""
    import statistics

    cases: list[tuple[str, int, int, int, Callable[[int], np.ndarray]]] = [
        ("groups:100", 20000, 50, 150, functools.partial(_groups, d=384, groups=100)),
        ("groups:100", 20000, 100, 600, functools.partial(_groups, d=384, groups=100)),
        ("groups:100", 20000, 200, 150, functools.partial(_groups, d=384, groups=100)),
    ]
    for item in filter(None, (args.embeddings or "").split(",")):
        name, spec = item.split("=", 1)
        cases += [
            (name, 10000, 100, 150, functools.partial(_embeddings, spec)),
            (name, 20000, 100 if "openai" in name else 250, 150, functools.partial(_embeddings, spec)),
        ]
    for name, n, k, seeds, make in cases:
        x = make(n)
        pool = _backend._pool_size(n, _backend._kmeans_plusplus_trials(k))
        seeders: dict[str, Callable[[int], np.ndarray]] = {
            "greedy": functools.partial(_backend._kmeans_plusplus_greedy, x, k),
            "pools": functools.partial(_pool_seeds, x, k, pool=pool),
        }
        inertia: dict[str, list[float]] = {m: [] for m in seeders}
        seed_ms: dict[str, list[float]] = {m: [] for m in seeders}
        for seed in range(seeds):
            for method, seeder in seeders.items():
                start = time.perf_counter()
                init = seeder(seed)
                seed_ms[method].append((time.perf_counter() - start) * 1e3)
                out = _backend.fit(
                    x, k, spherical=True, seed=seed, device="cpu", init="k-means++", _init_centroids=init
                )
                assert out.scores is not None  # labels="fp32", the default
                inertia[method].append(float((1.0 - out.scores.astype(np.float64)).sum()))
        g, q = np.array(inertia["greedy"]), np.array(inertia["pools"])
        se = float(np.sqrt(g.var(ddof=1) / len(g) + q.var(ddof=1) / len(q)) / g.mean())
        params = {"data": name, "n": n, "d": int(x.shape[1]), "k": k, "seeds": seeds, "pool": pool, "device": "cpu"}
        quality = {
            "inertia_greedy_mean": float(g.mean()),
            "inertia_pools_mean": float(q.mean()),
            "inertia_rel_change": float(q.mean() / g.mean() - 1.0),
            "inertia_rel_se": se,
            "seeding_ms_greedy_median": statistics.median(seed_ms["greedy"]),
            "seeding_ms_pools_median": statistics.median(seed_ms["pools"]),
        }
        _record(args, manifest, "seeding", params=params, quality=quality, status="ok")


def _err(error: BaseException) -> dict[str, str]:
    return {"type": type(error).__name__, "message": str(error)[:500], "trace": traceback.format_exc()[-1500:]}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("workloads", nargs="+", choices=(*WORKLOADS, *EXTRA_WORKLOADS, "all"))
    parser.add_argument("--alias", required=True, help="host alias recorded instead of the hostname")
    # "cuda" is the label of GPU runs (any GPU) in every recorded result, kept so runs line up; the
    # library's deprecation of device="cuda" on AMD GPUs does not concern these runs.
    warnings.filterwarnings("ignore", message="device='cuda' on an AMD", category=FutureWarning)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu", help="cuda: any GPU torch sees")
    parser.add_argument("--precisions", default="fp32", help="comma list of fp32,bf16,fp16")
    parser.add_argument("--sizes", default="100000,1000000", help="dedup-synth row counts")
    parser.add_argument("--dims", default="384,768,1024", help="dedup-synth dimensions")
    parser.add_argument("--dup-rate", type=float, default=0.1)
    parser.add_argument("--neighbors", default="1", help="dedup-synth neighbor_clusters values (comma list)")
    parser.add_argument(
        "--exact-baseline", action="store_true", help="dedup-synth: also run the exact leader rule (slow on a CPU)"
    )
    parser.add_argument(
        "--baseline-src", type=Path, default=None, help="selection: an older emeans_core src/ tree to alternate with"
    )
    parser.add_argument("--mode-sizes", default="20000,50000", help="dedup-modes row counts")
    parser.add_argument("--mode-dims", default="384,1024", help="dedup-modes dimensions")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--no-precision-metrics", dest="precision_metrics", action="store_false")
    parser.add_argument(
        "--embeddings",
        default="",
        help="seeding: name=path.npy or name=path.f32:dim, comma list (only the name is recorded)",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.repeats < 5:
        parser.error("--repeats must be >= 5 (methodology)")
    args.precisions = [p.strip() for p in args.precisions.split(",") if p.strip()]
    args.sizes = [int(v) for v in args.sizes.split(",")]
    args.dims = [int(v) for v in args.dims.split(",")]
    args.neighbors = [int(v) for v in args.neighbors.split(",")]
    args.mode_sizes = [int(v) for v in args.mode_sizes.split(",")]
    args.mode_dims = [int(v) for v in args.mode_dims.split(",")]
    args.out = args.out or harness.default_output(args.alias)
    manifest = collect_env(args.alias, include_gpu=args.device == "cuda")
    import emeans_core

    # The code that runs, which may be a source tree on PYTHONPATH rather than the installed package.
    manifest.setdefault("packages", {})["emeans-core"] = emeans_core.__version__
    manifest["run_started_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    workloads = WORKLOADS if "all" in args.workloads else tuple(args.workloads)
    runners = {
        "dedup-synth": run_dedup_synth,
        "backend": run_backend,
        "init": run_init,
        "selection": run_selection,
        "dedup-modes": run_dedup_modes,
        "seeding": run_seeding,
    }
    failed = 0
    for workload in workloads:
        try:
            runners[workload](args, manifest)
        except Exception as error:  # keep going: one broken workload must not hide the others
            failed += 1
            _record(args, manifest, workload, params={}, status="error", error=_err(error))
    print(f"results appended to {args.out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
