"""Generate BENCHMARKS.md from benchmarks/results/*.jsonl.

Every cell of the expected grid is shown; a cell without a result says "not run". Nothing is
estimated or extrapolated.
"""

from __future__ import annotations

import argparse
import json
import math
from collections.abc import Iterable
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RESULTS = Path(__file__).resolve().parent / "results"
NOT_RUN = "not run"

SYNTH_SIZES = (100_000, 1_000_000)
SYNTH_DIMS = (384, 768, 1024)
BACKENDS = (("cpu", "fp32"), ("cuda", "fp32"), ("cuda", "bf16"), ("cuda", "fp16"))
NEIGHBOURS = (0, 1, 2)

METHODOLOGY = """\
## Methodology

- **Timing**: `time.perf_counter_ns`; warm-up runs are excluded, then at least 5 timed repeats,
  except where a section says otherwise. Tables show the median, with p95 / min / stdev in the raw JSONL.
- **GPU**: the GPU is synchronised before a timer stops. *End-to-end* includes host-to-device
  transfer and the duplicate check (its similarity products on the GPU, the leader rule on the
  CPU); *compute* is e-means training alone as measured by
  the backend.
- **Embeddings are not included**: every workload uses precomputed vectors.
- **Memory**: peak host RSS sampled every 5 ms during the timed runs; peak VRAM from
  `torch.cuda.max_memory_allocated` (GPU runs only).
- **Quality**: dedup precision / recall against the injected duplicates. For reduced precisions: centroid deviation
  (after optimal matching), ARI / NMI and inertia delta against the FP32 CPU fit of the same data.
- **Platform**: every JSONL line carries the sanitised manifest from `collect_env()` (OS, CPU,
  RAM, GPU, driver, ROCm/HIP, library versions, BLAS, git SHA, allowlisted environment
  variables). Hosts are identified by an alias only.
- Duplicate decisions use FP32 cosine similarities, computed again in float64 near the threshold, whatever
  precision e-means trains in.
"""


PROVENANCE = """\
Every table shows the latest run of its workload. All but the GPU selection table were re-run on 2026-12-15 with
faiss-cpu 1.16.1, emeans-rocm 0.2.16 and the code that follows emeans-core 0.2.8 with k-means++ by pools (commit
`3c0f9a1`; the k-means++ by pools table `4736058`; the two fp16 cells below: `b125833`; their fits are the same),
with the same parameters as the earlier runs, which stay in `benchmarks/results/` (emeans-langchain's, whose code
emeans-core 0.1.0 holds unchanged, those of emeans-core 0.1.0, 0.2.0 and 0.2.6, and those of 2026-12-14, before
the pools). CPU timings come from CPU-only runs, GPU timings from GPU runs (except the columns of the backend
section marked as GPU runs); the CPU-only runs do not import torch.

**The GPU selection table was not re-run**: it dates from 2026-12-11, with emeans-core 0.2.6 and faiss-cpu 1.16.0.

The backend and dedup-modes workloads were run three times, in fresh processes, CPU and GPU runs alternated.
**Their tables show the last of the three runs**, not the median: from 17% below to 19% above it in the fits of
the backend table, from 11% below to 7% above in the dedup modes, and from 22% below to 26% above in the threads
table. README.md gives medians, with ranges for the dedup modes; all runs are in the files. The k-means++ by pools
table and the CPU synthetic dedup were run once. The small-input defaults table ran in the CPU-only and in the GPU
process, with the same figures; it shows the GPU process's. The GPU synthetic dedup cells of fp32 with one
neighbour ran twice (the recall run repeats them), and the table shows the second run; two other GPU cells ran
three times (a table's platform line names the commit of its last record, `b125833` for the GPU synthetic dedup,
whose other cells ran at `3c0f9a1`):

**fp16 at 1,000,000 x 768 and 1,000,000 x 1024 were slow** (10.6 and 18.7 s, then 8.8 and 18.8 s run again alone):
the range check of fp16 fits copied all the rows (4 GB at 1,024 dimensions) on a machine short of memory. With the
fix (commit `b125833`) they took 5.2 and 6.4 s, with the same drops, precision and recall; the tables show these
runs. The check dates from 2026-12-04, so the earlier runs of these cells paid it too.

Against the tables of 2026-12-14 (same libraries, before the pools and the one-thread row check of `fit`),
medians of the three runs for the backend and dedup-modes workloads, the run each table showed otherwise:

- Fits from `n * k = 5e5` to `1e7`, which now seed by pools: GPU fits take 0.41 to 0.78 times as long (20,000 rows
  into 141 clusters: 0.41 and 0.54 times), CPU fits 0.85 to 1.07 times (CPU-only runs). Seeding runs on the CPU,
  so it weighs most in GPU fits. Above `1e7`, seeded by a sample as before: 0.99 to 1.02 times on the GPU, 0.93 to
  1.10 on the CPU.
- Fits below `5e5`, whose seeds did not change: 1.01 to 1.16 times as long on the CPU (CPU-only runs), 1.07 to 1.36
  on the GPU.
- The threads table: 0.81 to 2.29 times as long, as between earlier runs of it (0.87 to 1.03 in its 10,000 and
  20,000 rows, which seed by pools).
- Blocked dedup modes, whose fits of 20,000 rows seed by pools, take 0.49 to 1.03 times as long on the GPU and
  0.85 to 1.08 times on the CPU; the exact modes 0.96 to 1.08 times.
- Synthetic dedup takes 0.94 to 1.07 times as long, apart from the fp16 cells above (0.75 and 0.50 times).
- Drops, precision, recall and share of exact drops are unchanged in the synthetic dedup and the dedup modes, and
  so is the small-input defaults table (its fits are all below `n * k = 5e5`).
"""


def load(paths: Iterable[Path]) -> list[dict[str, Any]]:
    records = []
    for path in paths:
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                record = json.loads(line)
                record["_file"] = path.name
                records.append(record)
    # "Latest" means latest run, whichever file holds it (stable within a run).
    records.sort(key=lambda r: str(r.get("manifest", {}).get("run_started_utc") or ""))
    return records


def _ms(record: dict[str, Any] | None, key: str = "end_to_end_ms") -> str:
    if record is None:
        return NOT_RUN
    if record.get("status") != "ok":
        return f"error ({record.get('error', {}).get('type', '?')})"
    stats = (record.get("timing") or {}).get(key)
    if not stats:
        return "n/a"
    median = stats["median"]
    return f"{median / 1000:.2f} s" if median >= 1000 else f"{median:.1f} ms"


def _pct(value: Any) -> str:
    return "n/a" if value is None else f"{100 * value:.1f}%"


def _platform(manifest: dict[str, Any]) -> str:
    cpu = manifest.get("cpu", {})
    gpu = manifest.get("gpu", {})
    os_ = manifest.get("os", {})
    pkgs = manifest.get("packages", {})
    blas = (manifest.get("blas") or {}).get("blas")
    gpu_text = (
        f"{gpu.get('name')} ({gpu.get('vram_gib')} GiB, {gpu.get('gfx_target') or ''}, {_gpu_stack(gpu)})"
        if gpu.get("available")
        else "none used"
    )
    versions = ", ".join(
        f"{name} {pkgs[name]}"
        for name in ("emeans-core", "emeans-langchain", "emeans-rocm", "faiss-cpu", "numpy", "torch")
        if name in pkgs
    )
    if manifest.get("emeans_core_git_sha") or "emeans-langchain" not in pkgs:
        git = f"emeans-core git {str(manifest.get('emeans_core_git_sha') or '?')[:10]}"
    else:  # recorded by emeans-langchain before the core moved here
        git = f"emeans-langchain git {str(manifest.get('emeans_langchain_git_sha') or '?')[:10]}"
    return (
        f"**{manifest.get('host_alias')}**: {cpu.get('model')} ({cpu.get('physical_cores')} cores / "
        f"{cpu.get('logical_cores')} threads, {cpu.get('ram_gib')} GiB RAM, governor {cpu.get('governor')}); "
        f"GPU: {gpu_text}; {os_.get('distro')}, kernel {os_.get('kernel')}, {os_.get('virtualization')}; "
        f"Python {manifest.get('python', {}).get('version')}; {versions}; BLAS {blas}; "
        f"{git}"
    )


def _latest(records: list[dict[str, Any]], **match: Any) -> dict[str, Any] | None:
    found = None
    for record in records:
        params = record.get("params", {})
        if all(params.get(k) == v for k, v in match.items()):
            found = record
    return found


def _platforms(records: list[dict[str, Any]]) -> list[str]:
    seen: dict[str, str] = {}
    for record in records:
        manifest = record.get("manifest", {})
        alias = manifest.get("host_alias", "?")
        device = record.get("params", {}).get("device", "cpu")
        seen[f"{alias}/{device}"] = _platform(manifest)
    return [f"- {text}" for text in dict.fromkeys(seen.values())]


def _gpu_stack(gpu: dict[str, Any]) -> str:
    if gpu.get("torch_hip"):
        system = gpu.get("rocm_version")
        return f"torch HIP {gpu['torch_hip']}" + (f", system ROCm {system}" if system else "")
    return f"CUDA {gpu.get('torch_cuda') or '-'}"


def _verdict(fp32: dict[str, Any] | None, low: dict[str, Any] | None) -> str:
    """Judge a reduced-precision run on what dedup needs: the same recall and precision as FP32 and
    a fit of the same quality (inertia). ARI is shown but not used: synthetic unit Gaussians have no
    cluster structure, so two equally good fits (even GPU FP32 against CPU FP32) disagree on labels."""
    if low is None or fp32 is None or low.get("status") != "ok" or fp32.get("status") != "ok":
        return NOT_RUN
    q, ref = low.get("quality", {}), fp32.get("quality", {})
    inertia = q.get("inertia_rel_delta_vs_fp32_cpu")
    recall_drop = (ref.get("recall") or 0) - (q.get("recall") or 0)
    precision_drop = (ref.get("precision") or 0) - (q.get("precision") or 0)
    if inertia is None:
        return "no precision metrics recorded"
    detail = f"recall {_pct(q.get('recall'))} vs {_pct(ref.get('recall'))}, inertia {inertia:+.2%}"
    if recall_drop <= 0.01 and precision_drop <= 0.001 and abs(inertia) <= 0.01:
        return f"safe here ({detail})"
    return f"not safe here ({detail})"


def _neighbours(record: dict[str, Any]) -> int:
    return int(record.get("params", {}).get("neighbor_clusters", 1))


def dedup_synth(records: list[dict[str, Any]]) -> list[str]:
    rows = [r for r in records if r.get("workload") == "dedup-synth" and _neighbours(r) == 1]
    out = [
        "## Dedup, synthetic vectors",
        "",
        "Unit Gaussian rows with 10% injected noisy copies (cosine to the original about 0.94-0.995), "
        "threshold 0.92, `num_clusters=round(sqrt(n))`, `neighbor_clusters=1`, `max_cluster_size=4096`, "
        "keep first. End-to-end time per call of `dedup` (median; records made by emeans-langchain "
        "time `EMeansDedupTransformer.find_duplicates_vectors`, the same code).",
        "",
    ]
    out += _platforms(rows) or ["- no results yet"]
    header = "| n | d | " + " | ".join(f"{dev} {prec}" for dev, prec in BACKENDS) + " |"
    out += ["", header, "|" + "---|" * (2 + len(BACKENDS))]
    for n in SYNTH_SIZES:
        for d in SYNTH_DIMS:
            cells = [_ms(_latest(rows, n=n, d=d, device=dev, precision=p)) for dev, p in BACKENDS]
            out.append(f"| {n:,} | {d} | " + " | ".join(cells) + " |")
    out += ["", "Compute-only (e-means training), peak memory and quality:", ""]
    out += [
        "| n | d | backend | compute | peak RSS | peak VRAM | precision | recall | clusters | ARI vs fp32 CPU |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for n in SYNTH_SIZES:
        for d in SYNTH_DIMS:
            for dev, p in BACKENDS:
                record = _latest(rows, n=n, d=d, device=dev, precision=p)
                if record is None or record.get("status") != "ok":
                    out.append(f"| {n:,} | {d} | {dev} {p} | {_ms(record)} | | | | | | |")
                    continue
                q, m = record.get("quality", {}), record.get("memory", {})
                vram = m.get("peak_vram_mib")
                ari = q.get("ari_vs_fp32_cpu")
                vram_text = "-" if vram is None else f"{vram} MiB"
                ari_text = "reference" if dev == "cpu" else ("n/a" if ari is None else f"{ari:.3f}")
                out.append(
                    f"| {n:,} | {d} | {dev} {p} | {_ms(record, 'compute_ms')} | {m.get('peak_rss_mib')} MiB | "
                    f"{vram_text} | {_pct(q.get('precision'))} | {_pct(q.get('recall'))} | "
                    f"{q.get('num_clusters')} | {ari_text} |"
                )
    out += [
        "",
        "Verdict per reduced precision (GPU; safe = recall within 1 point and precision within 0.1 point "
        "of GPU FP32, inertia within 1% of the FP32 CPU fit). ARI is near 0 for every GPU run, FP32 "
        "included: these random vectors have no cluster structure, so equally good fits label points "
        "differently.",
        "",
    ]
    out += ["| n | d | bf16 | fp16 |", "|---|---|---|---|"]
    for n in SYNTH_SIZES:
        for d in SYNTH_DIMS:
            fp32 = _latest(rows, n=n, d=d, device="cuda", precision="fp32") or _latest(
                rows, n=n, d=d, device="cpu", precision="fp32"
            )
            cells = [_verdict(fp32, _latest(rows, n=n, d=d, device="cuda", precision=p)) for p in ("bf16", "fp16")]
            out.append(f"| {n:,} | {d} | " + " | ".join(cells) + " |")
    return out


def dedup_tradeoff(records: list[dict[str, Any]]) -> list[str]:
    rows = [r for r in records if r.get("workload") == "dedup-synth"]
    exact_rows = [r for r in records if r.get("workload") == "dedup-synth-exact"]
    out = [
        "### Recall against the exact leader rule",
        "",
        "Same synthetic data, GPU, FP32. *Exact* compares every row with every earlier kept row (timed "
        "once). *Found* is the share of the exact rule's drops that blocking also makes; recall is "
        "against the injected copies. Searching more neighbouring clusters finds more of them at a "
        "time cost.",
        "",
        "| n | d | exact: time, recall | "
        + " | ".join(f"{nb} neighbour{'s' if nb != 1 else ''}: time, recall, found" for nb in NEIGHBOURS)
        + " |",
        "|" + "---|" * (3 + len(NEIGHBOURS)),
    ]
    for n in SYNTH_SIZES:
        for d in SYNTH_DIMS:
            exact = _latest(exact_rows, n=n, d=d, device="cuda")
            cells = [
                f"{_ms(exact)}, {_pct(exact['quality']['recall'])}"
                if exact and exact.get("status") == "ok"
                else NOT_RUN
            ]
            for nb in NEIGHBOURS:
                record = _latest([r for r in rows if _neighbours(r) == nb], n=n, d=d, device="cuda", precision="fp32")
                with_exact = _latest(
                    [r for r in rows if _neighbours(r) == nb and "share_of_exact_drops" in r.get("quality", {})],
                    n=n,
                    d=d,
                    device="cuda",
                    precision="fp32",
                )
                q = (record or {}).get("quality", {})
                found = with_exact["quality"]["share_of_exact_drops"] if with_exact else None
                if record is None or record.get("status") != "ok":
                    cells.append(NOT_RUN)
                else:
                    cells.append(f"{_ms(record)}, {_pct(q['recall'])}, {_pct(found) if found is not None else '-'}")
            out.append(f"| {n:,} | {d} | " + " | ".join(cells) + " |")
    return out


def _run_key(record: dict[str, Any]) -> str:
    return str(record.get("manifest", {}).get("run_started_utc") or "")


def _utc(run: str) -> str:
    return run[:16].replace("T", " ") + " UTC"


def _torch_first_note(mid: list[float], large: list[float], cpu_runs: set[str]) -> list[str]:
    text = (
        "Two CPU columns, from two kinds of run on the same machine. *CPU-only run*: a process that did "
        "not import torch. *GPU run*: the CPU fits of the run that also timed the GPU, in a process that had "
        "imported faiss, then torch (for the platform manifest)."
    )
    if cpu_runs:
        text += " The CPU-only columns show the run started " + " and ".join(_utc(r) for r in sorted(cpu_runs)) + "."
    if mid and large:
        spread = max(max(large), 1 / min(large)) - 1
        low, high = math.floor(100 * min(mid)) / 100, math.ceil(100 * max(mid)) / 100
        text += (
            f" In this table, CPU fits of 500 to 5,000 rows took {low:.2f} to {high:.2f} times as long "
            f"in the GPU run as in the CPU-only run (bounds rounded outward), and from 10,000 rows on the two "
            f"were within {math.ceil(100 * spread)}% either way."
        )
    text += (
        " Importing torch before faiss is another matter: it slows most CPU fits of 500 to 5,000 rows "
        '(measured apart, not recorded here; see "Import faiss before torch" in README.md). '
        "Each speed-up divides times from one run only."
    )
    return [text]


def backend(records: list[dict[str, Any]]) -> list[str]:
    backend_records = [r for r in records if str(r.get("workload", "")).startswith("backend-")]
    gpu_runs = {
        _run_key(r) for r in backend_records if r.get("workload") == "backend-fit" and r["params"]["device"] == "cuda"
    }
    # CPU timings from a GPU run were taken in a process that had imported torch (before faiss in the runs
    # recorded before 2026-12-11); they are shown apart from CPU-only runs, never mixed in a ratio.
    in_gpu_run = [r for r in backend_records if _run_key(r) in gpu_runs]
    cpu_only = [r for r in backend_records if _run_key(r) not in gpu_runs]
    fits_cpu = [r for r in cpu_only if r.get("workload") == "backend-fit"]
    fits_gpu = [r for r in in_gpu_run if r.get("workload") == "backend-fit"]
    cold = [r for r in backend_records if r.get("workload") == "backend-cold"]
    threads_cpu = [r for r in cpu_only if r.get("workload") == "backend-threads"]
    threads_gpu = [r for r in in_gpu_run if r.get("workload") == "backend-threads"]
    out = [
        "## Backend: CPU against GPU, first call, threads",
        "",
        "e-means fit alone (`_backend.fit`, fp32, spherical, `k = round(sqrt(n))`, default `init` and "
        '`nepochs`), warm process. This is what the `device="auto"` threshold (`n * k >= 1e6`) is '
        "chosen from. Up to `n * k = 1e7` the defaults seed with k-means++ and run 20 epochs, above it "
        "e-means' sampled seeds and 5 epochs: hence the faster fits at 50,000 rows than at 20,000.",
        "",
    ]
    note_at = len(out)
    out += (_platforms(fits_cpu + fits_gpu) or ["- no results yet"]) + [""]
    out += [
        "| d | n | k | n*k | cpu, CPU-only run | cpu, GPU run | cuda, GPU run | GPU speed-up within the GPU run |",
        "|---|---|---|---|---|---|---|---|",
    ]
    shapes = sorted({(r["params"]["d"], r["params"]["n"], r["params"]["k"]) for r in fits_cpu + fits_gpu})
    small: list[float] = []
    mid: list[float] = []
    large: list[float] = []
    cpu_runs: set[str] = set()
    for d, n, k in shapes:
        alone = _latest(fits_cpu, d=d, n=n, device="cpu")
        gpu = _latest(fits_gpu, d=d, n=n, device="cuda")
        cpu = None
        if gpu is not None:  # the CPU fit of the same run as the GPU fit shown
            cpu = _latest([r for r in fits_gpu if _run_key(r) == _run_key(gpu)], d=d, n=n, device="cpu")
        ratio = NOT_RUN
        if cpu and gpu and cpu.get("status") == gpu.get("status") == "ok":
            ratio = f"{cpu['timing']['end_to_end_ms']['median'] / gpu['timing']['end_to_end_ms']['median']:.2f}x"
        out.append(f"| {d} | {n:,} | {k} | {n * k:.1e} | {_ms(alone)} | {_ms(cpu)} | {_ms(gpu)} | {ratio} |")
        if alone is not None:
            cpu_runs.add(_run_key(alone))
        if alone and cpu and alone.get("status") == cpu.get("status") == "ok":
            slowdown = cpu["timing"]["end_to_end_ms"]["median"] / alone["timing"]["end_to_end_ms"]["median"]
            (mid if 500 <= n <= 5000 else large if n >= 10000 else small).append(slowdown)
    for group in (threads_cpu,):  # the threads table's CPU-only column, also the latest run
        for record in group:
            if _latest(group, n=record["params"]["n"], threads=record["params"]["threads"]) is record:
                cpu_runs.add(_run_key(record))
    out[note_at:note_at] = [*_torch_first_note(mid, large, cpu_runs), ""]
    out += ["", "First fit in a fresh process (imports, backend and GPU start-up; median of 5 processes):", ""]
    out += ["| device | run | n | k | first fit | second fit |", "|---|---|---|---|---|---|"]
    # The CPU row from a CPU-only run when there is one (torch imported first slows CPU work).
    ok_cold = [r for r in cold if r.get("status") == "ok"]
    latest_cold = {r["params"]["device"]: r for r in ok_cold}
    cpu_only_cold = [r for r in ok_cold if r["params"]["device"] == "cpu" and _run_key(r) not in gpu_runs]
    if cpu_only_cold:
        latest_cold["cpu"] = cpu_only_cold[-1]
    for record in latest_cold.values():
        p, q = record["params"], record["quality"]
        out.append(
            f"| {p['device']} | {'GPU run' if _run_key(record) in gpu_runs else 'CPU-only run'}, "
            f"{_utc(_run_key(record))} | {p['n']:,} | {p['k']} | {q['first_fit_ms_median']:.0f} ms | "
            f"{q['second_fit_ms_median']:.1f} ms |"
        )
    out += ["", "CPU fits, d=384: single-threaded (the default when `n * k * d <= 2e8`) against OpenMP:", ""]
    out += [
        "| n | k | n*k*d | single-thread, CPU-only run | OpenMP, CPU-only run "
        "| single-thread, GPU run | OpenMP, GPU run |",
        "|---|---|---|---|---|---|---|",
    ]
    for n in sorted({r["params"]["n"] for r in threads_cpu + threads_gpu}):
        cells, k = [], None
        for group in (threads_cpu, threads_gpu):
            for mode in ("single-thread (default)", "openmp"):
                record = _latest(group, n=n, threads=mode)
                k = k or (record or {}).get("params", {}).get("k")
                cells.append(_ms(record))
        work = f"{n * k * 384:.1e}" if isinstance(k, int) else "?"
        out.append(f"| {n:,} | {k or '?'} | {work} | " + " | ".join(cells) + " |")
    return out


def init_quality(records: list[dict[str, Any]]) -> list[str]:
    runs = [r for r in records if r.get("workload") == "init" and r.get("status") == "ok"]
    out = [
        "## Small-input defaults: seeding and epochs",
        "",
        'Partition quality of the small-input defaults (`init="auto"`: k-means++, `nepochs=None`: 20 '
        "epochs, used when `n * k <= 1e7`), measured here for `n * k` up to 3.3e4. Noisy "
        "clusters of equal size around random unit centres (d=384, per-dimension noise `spread`, "
        "normalised), `_backend.fit` on the CPU, FP32, spherical, 30 data and fit seeds per case. "
        "Inertia is the mean `1 - cosine` to the assigned centroid (lower is better; the change is the "
        "mean per-seed change against the default); ARI is against the true clusters; *worse* counts "
        "the seeds where the setting's inertia is higher than the default's.",
        "",
    ]
    out += (_platforms(runs) or ["- no results yet"]) + [""]
    out += [
        "| n | k | spread | setting | inertia | change | ARI mean | ARI min | worse |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    cases = sorted({(r["params"]["n"], r["params"]["k"], r["params"]["spread"]) for r in runs})
    configs = list(dict.fromkeys(r["params"]["config"] for r in runs))
    for n, k, spread in cases:
        for config in configs:
            record = _latest(runs, n=n, k=k, spread=spread, config=config)
            if record is None:
                continue
            q = record["quality"]
            out.append(
                f"| {n:,} | {k} | {spread} | {config} | {q['inertia_mean']:.4f} | "
                f"{100 * q['inertia_rel_vs_default_mean']:+.1f}% | {q['ari_vs_truth_mean']:.3f} | "
                f"{q['ari_vs_truth_min']:.2f} | {q['seeds_worse_than_default']}/{record['params']['seeds']} |"
            )
    return out


def dedup_modes(records: list[dict[str, Any]]) -> list[str]:
    """dedup's modes: exact at any size and connected-pairs grouping."""
    rows = [r for r in records if r.get("workload") == "dedup-modes"]
    out = [
        "## Dedup modes: exact and components",
        "",
        "`dedup` on synthetic rows (10% noisy copies, cosine about 0.94-0.995 to their original; "
        "threshold 0.92) at emeans-dify's sizes: the default blocked leader rule, `exact=True`, and "
        '`grouping="components"`, blocked and exact. Recall and precision are against the known copies; '
        "the share is the blocked mode's share of the exact mode's drops (same grouping). CPU timings "
        "come from a CPU-only run, GPU timings from a GPU run (`check` is where the duplicate check ran).",
        "",
    ]
    if not rows:
        return [*out, "- no results yet"]
    out += [*_platforms(rows), ""]
    out += [
        "| n | d | device | mode | time | check | drops | recall | precision | share of exact drops |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = {
        name: i
        for i, name in enumerate(("blocked leader (default)", "exact leader", "blocked components", "exact components"))
    }
    keys = sorted(
        {(r["params"]["n"], r["params"]["d"], r["params"]["device"], r["params"]["mode"]) for r in rows},
        key=lambda t: (t[0], t[1], t[2], order.get(t[3], 9)),
    )
    for n, d, device, mode in keys:
        record = _latest(rows, n=n, d=d, device=device, mode=mode)
        q = (record or {}).get("quality", {})
        share = q.get("share_of_exact_drops")
        out.append(
            f"| {n:,} | {d} | {device} | {mode} | {_ms(record)} | {q.get('check_device', '?')} | "
            f"{q.get('drops', '?')} | {_pct(q.get('recall'))} | {_pct(q.get('precision'))} | "
            f"{_pct(share) if share is not None else '—'} |"
        )
    return out


def selection(records: list[dict[str, Any]]) -> list[str]:
    """What GPU selection adds to a GPU run: the rung probe and the memory check."""
    ok = [r for r in records if str(r.get("workload", "")).startswith("selection-") and r.get("status") == "ok"]
    out = ["## GPU selection: first-fit cost", ""]
    if not ok:
        return [*out, "- no results yet"]
    out += [*_platforms(ok), ""]
    cold = [r for r in ok if r["workload"] == "selection-cold"]
    if cold:
        record = cold[-1]
        q, p = record["quality"], record["params"]
        versions = q.get("versions", {})
        out += [
            f"First and second GPU fit in a fresh process (n={p['n']:,}, d={p['d']}, k={p['k']}, fp32; median of "
            f"{p['runs']} processes, the two source trees alternating in the same environment):",
            "",
            "| emeans-core | first fit | second fit |",
            "|---|---|---|",
        ]
        for name in ("baseline", "current"):
            if f"{name}_first_fit_ms_median" in q:
                out.append(
                    f"| {versions.get(name, name)} | {q[f'{name}_first_fit_ms_median']:.0f} ms | "
                    f"{q[f'{name}_second_fit_ms_median']:.1f} ms |"
                )
        out.append("")
    probe = [r for r in ok if r["workload"] == "selection-probe"]
    if probe:
        q, p = probe[-1]["quality"], probe[-1]["params"]
        out += [
            f"`select_backend` alone in a fresh process, after GPU start-up and the engine import (median of "
            f"{p['runs']} processes): environment detection {q['detect_ms_median']:.1f} ms, first call (probe "
            f"of rung `{q['rung']}`) {q['first_select_ms_median']:.0f} ms, second call (cached) "
            f"{q['second_select_ms_median']:.2f} ms.",
            "",
        ]
    memory = [r for r in ok if r["workload"] == "selection-memory"]
    if memory:
        out += ["GPU memory check alone (estimates of every step and free-memory query), warm process:", ""]
        out += ["| n | d | k | estimate | check time |", "|---|---|---|---|---|"]
        for record in memory:
            if _latest(memory, n=record["params"]["n"]) is not record:
                continue
            p, q = record["params"], record["quality"]
            estimate = q.get("estimate_bytes")  # None: the engine has no memory_estimate (stock faiss)
            shown = "-" if estimate is None else f"{estimate / 2**30:.2f} GiB"
            out.append(
                f"| {p['n']:,} | {p['d']} | {p['k']} | {shown} | "
                f"{record['timing']['end_to_end_ms']['median'] * 1000:.0f} µs |"
            )
    return out


def seeding(records: list[dict[str, Any]]) -> list[str]:
    runs = [r for r in records if r.get("workload") == "seeding" and r.get("status") == "ok"]
    out = [
        "## k-means++ by pools",
        "",
        "From `n * k = 5e5`, k-means++ draws its candidates by pools (up to 64 rows at once, kept at later "
        "steps by rejection) instead of one small draw per step. Final inertia (sum of `1 - cosine` to the "
        "assigned centroid) of a 20-epoch CPU fit, FP32, spherical, after each seeding with the same seeds; "
        "*change* is the pools' mean against the greedy seeding of 0.2.8, with its standard error. Synthetic "
        "groups: random unit centres in 384 dimensions, noise 0.05 per dimension, `k` half, equal to and "
        "twice their number. Text embeddings: the first rows of two embedding sets. Seeding time is the median "
        "over the seeds.",
        "",
    ]
    out += (_platforms(runs) or ["- no results yet"]) + [""]
    out += [
        "| data | n | d | k | seeds | inertia, greedy | change with pools | seeding, greedy | seeding, pools |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    cases = list(dict.fromkeys((r["params"]["data"], r["params"]["n"], r["params"]["k"]) for r in runs))
    for data, n, k in cases:
        record = _latest(runs, data=data, n=n, k=k)
        if record is None:
            continue
        q, prm = record["quality"], record["params"]
        out.append(
            f"| {data} | {n:,} | {prm['d']} | {k} | {prm['seeds']} | {q['inertia_greedy_mean']:,.1f} | "
            f"{100 * q['inertia_rel_change']:+.3f}% (se {100 * q['inertia_rel_se']:.3f}%) | "
            f"{q['seeding_ms_greedy_median']:.0f} ms | {q['seeding_ms_pools_median']:.0f} ms |"
        )
    return out


def render(records: list[dict[str, Any]]) -> str:
    files = sorted({r["_file"] for r in records})
    lines = [
        "# Benchmarks",
        "",
        "Generated by `python benchmarks/report.py` from "
        + (", ".join(f"`benchmarks/results/{f}`" for f in files) if files else "no result files")
        + ". Do not edit by hand. Cells marked *not run* have no measurement; nothing here is estimated.",
        "",
        PROVENANCE,
        METHODOLOGY,
    ]
    for section in (dedup_synth, dedup_tradeoff, dedup_modes, backend, selection, init_quality, seeding):
        lines += [*section(records), ""]
    lines += [
        "## Reproduce",
        "",
        "```bash",
        "uv sync --group bench --inexact  # keeps a GPU torch build installed",
        "python benchmarks/run.py --alias <your-host-alias> --device cpu all",
        "# on a GPU machine (ROCm or CUDA torch installed):",
        "python benchmarks/run.py --alias <alias> --device cuda --precisions fp32,bf16,fp16 dedup-synth backend",
        "# the recall table (slow on a CPU):",
        "python benchmarks/run.py --alias <alias> --device cuda --neighbors 0,1,2 --exact-baseline dedup-synth",
        "python benchmarks/run.py --alias <alias> --device cpu dedup-modes  # then --device cuda on a GPU machine",
        "git worktree add /tmp/core-0.1.1 v0.1.1  # selection: compare with an older tree",
        "python benchmarks/run.py --alias <alias> --device cuda --baseline-src /tmp/core-0.1.1/src selection",
        "# k-means++ by pools (synthetic groups; add text embeddings with --embeddings name=file.npy):",
        "python benchmarks/run.py --alias <alias> --device cpu seeding",
        "python benchmarks/report.py",
        "```",
        "",
    ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--results", type=Path, default=RESULTS)
    parser.add_argument("--out", type=Path, default=ROOT / "BENCHMARKS.md")
    args = parser.parse_args(argv)
    records = load(sorted(args.results.glob("*.jsonl")))
    args.out.write_text(render(records), encoding="utf-8")
    print(f"wrote {args.out} from {len(records)} records")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
