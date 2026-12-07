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
- Duplicate decisions are always FP32 cosine similarities, whatever precision e-means trains in.
"""


PROVENANCE = """\
## Where these results come from

Every table shows the latest run of its workload. All were re-run on 2026-12-05 with pre-release
emeans-core 0.2.0 code (manifests name emeans-core commit `4888d4c`, or `5bc0791` and `0b06f3a` for
the dedup-modes and selection workloads; the GPU dedup runs on synthetic vectors were run once more
on 2026-12-06, and the selection workload on 2026-12-07, see below), with the same parameters as the
earlier runs: CPU timings from a CPU-only run (torch not installed), GPU timings from a GPU run, so
torch is never imported before faiss in a CPU-only figure. The earlier records stay in
`benchmarks/results/`: emeans-langchain's runs at commits `6aa2086` (dedup and backend) and
`f06b40c` (seeding defaults), whose code emeans-core 0.1.0 holds unchanged, and two CPU-only backend
runs of emeans-core 0.1.0. Between those and 0.2.0, dedup end-to-end times moved by a few percent
either way (GPU: -9% to +6%), and CPU-only backend fits by -6% to +27% depending on the earlier run
compared with, changes beyond 6% only at 5,000 rows or fewer (1,000 x 384: 58 to 64 ms in the
earlier runs, 74 ms in 0.2.0); fits of a few milliseconds, the GPU run's backend fits and the OpenMP
rows of the threads table at small n vary more from run to run, and the first GPU fit of a process
is about 0.23 s longer (GPU selection's probe; 0.28 s in the 2026-12-07 run). The quality columns
(precision, recall, ARI, share of exact drops) are unchanged.

The GPU fp16 dedup runs at 1,000,000 rows (d=768 and 1024, the runs with the most host memory:
about 10.8 and 13.6 GiB) were slow in the first pass while the machine was short of free memory
(at d=1024, 10.7 s, then 10.0 s on a first retry, against 8.2 s in the 0.1 run; training time
unchanged; timing 0.1.1 and 0.2.0 alternately gave the same times for both). They were repeated
with more free memory (the d=1024 case at commit `d5523da`, same code); the 2026-12-06 runs below
have since replaced them in the tables, and all these records stay in the file.

The GPU dedup runs on synthetic vectors (precisions, neighbour clusters and the exact baseline)
were run again on 2026-12-06, first at emeans-core commit `aed1e99` (faiss imported before
torch), then at `38a08e8`, the 0.2.0 code on the benchmarked paths (float32 input without
references; later commits change argument checks, memory handling for other inputs and references,
and `EmbeddingCache`, not these paths), which copies fp16 rows to the GPU in float16
(no float32 copy on the GPU: fp16 peak VRAM at 1,000,000 x 1024 went from 5.83 to 3.97 GiB). The
tables show the `38a08e8` runs. Drops, precision, recall, cluster counts and share of exact drops
are unchanged from 2026-12-05; at 1,000,000 rows the fits themselves differ slightly (inertia
within 0.004% of the FP32 CPU fit in every run). End-to-end times are within -3% to +7% of
2026-12-05. The fp16 run at 1,000,000 x 1024 was repeated: 9.2 s the first time (training time
unchanged; probably host memory pressure, as on 2026-12-05), 7.9 s the second; both records stay
in the file. The CPU reference of those tables is the CPU-only run of 2026-12-05.

The GPU selection workload was run again on 2026-12-07 at emeans-core commit `c05babc`, development
code after 0.2.0 (its table still says 0.2.0), with emeans-rocm 0.2.13: the memory check, now for
the whole fit, takes about 0.26 ms (0.09 before, for training only and with emeans-rocm 0.2.11).
Both source trees were slower than on 2026-12-05 (first fit: 0.1.1 at 1.73 s against 1.58 s). The
other tables were not re-run: that code also frees the training data on the GPU before labelling, so
their peak VRAM can be higher than it would be now.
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
        "imported torch (for the platform manifest) before faiss. Torch and faiss each load their own "
        "OpenMP runtime."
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
        " A separate check (not recorded here) reproduced the slowdown with `import torch` alone, "
        "and none with faiss imported before torch: an application that imports torch before its first fit is in the "
        "GPU run's situation. Each speed-up divides times from one run only."
    )
    return [text]


def backend(records: list[dict[str, Any]]) -> list[str]:
    backend_records = [r for r in records if str(r.get("workload", "")).startswith("backend-")]
    gpu_runs = {
        _run_key(r) for r in backend_records if r.get("workload") == "backend-fit" and r["params"]["device"] == "cuda"
    }
    # CPU timings from a GPU run were taken in a process that had imported torch before faiss,
    # which slows faiss' CPU fits; they are shown apart from CPU-only runs, never mixed in a ratio.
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
    """dedup's modes (0.2.0): exact at any size and connected-pairs grouping."""
    rows = [r for r in records if r.get("workload") == "dedup-modes"]
    out = [
        "## Dedup modes: exact and components (0.2.0)",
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
    """What GPU selection (0.2.0) adds to a GPU run: the rung probe and the memory check."""
    ok = [r for r in records if str(r.get("workload", "")).startswith("selection-") and r.get("status") == "ok"]
    out = ["## GPU selection: first-fit cost (0.2.0)", ""]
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
    for section in (dedup_synth, dedup_tradeoff, dedup_modes, backend, selection, init_quality):
        lines += [*section(records), ""]
    lines += [
        "## Reproduce",
        "",
        "```bash",
        "uv sync --group bench --inexact  # keeps a GPU torch build installed",
        "python benchmarks/run.py --alias <your-host-alias> --device cpu all",
        "# on a GPU machine (ROCm or CUDA torch installed):",
        "python benchmarks/run.py --alias <alias> --device cuda --precisions fp32,bf16,fp16 dedup-synth backend",
        "python benchmarks/run.py --alias <alias> --device cpu dedup-modes  # then --device cuda on a GPU machine",
        "git worktree add /tmp/core-0.1.1 v0.1.1  # selection: compare with an older tree",
        "python benchmarks/run.py --alias <alias> --device cuda --baseline-src /tmp/core-0.1.1/src selection",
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
