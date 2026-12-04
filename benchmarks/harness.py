"""Timing, memory and record helpers shared by every benchmark workload.

Methodology (also in BENCHMARKS.md): warm-up runs are excluded, then >= 5 timed repeats with
``time.perf_counter_ns``; median, p95, min and stdev are reported. GPU work is synchronised
before a timer stops. End-to-end time includes host<->device transfer; compute-only time is
e-means training as reported by the backend. Embedding time is never included: inputs are
precomputed vectors.
"""

from __future__ import annotations

import json
import os
import statistics
import threading
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

SCHEMA = 1
_PAGE = os.sysconf("SC_PAGE_SIZE") if hasattr(os, "sysconf") else 4096


def _rss_bytes() -> int:
    try:
        with open("/proc/self/statm") as f:
            return int(f.read().split()[1]) * _PAGE
    except OSError:
        return 0


class PeakRSS:
    """Sample resident memory every few milliseconds in a background thread."""

    def __init__(self, interval: float = 0.005) -> None:
        self.interval = interval
        self.peak = 0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        while not self._stop.is_set():
            self.peak = max(self.peak, _rss_bytes())
            time.sleep(self.interval)

    def __enter__(self) -> PeakRSS:
        self.peak = _rss_bytes()
        self._thread.start()
        return self

    def __exit__(self, *exc: object) -> None:
        self._stop.set()
        self._thread.join()
        self.peak = max(self.peak, _rss_bytes())


def _torch_if_gpu(device: str) -> Any | None:
    if device != "cuda":
        return None
    import torch

    return torch


def stats_ms(samples_ns: list[int]) -> dict[str, float | int] | None:
    if not samples_ns:
        return None
    ms = sorted(s / 1e6 for s in samples_ns)
    return {
        "median": statistics.median(ms),
        "p95": float(np.percentile(ms, 95)),
        "min": ms[0],
        "stdev": statistics.stdev(ms) if len(ms) > 1 else 0.0,
        "n": len(ms),
    }


def measure(
    fn: Callable[[], Any],
    *,
    device: str,
    warmup: int,
    repeats: int,
    compute_ns: Callable[[Any], int | None] | None = None,
) -> tuple[Any, dict[str, Any]]:
    """Run ``fn`` warm-up + repeat times; return the last result and timing/memory statistics."""
    torch = _torch_if_gpu(device)
    for _ in range(warmup):
        fn()
    if torch is not None:
        torch.cuda.synchronize()
    end_to_end: list[int] = []
    compute: list[int] = []
    peak_rss = 0
    peak_vram = 0
    result = None
    for _ in range(repeats):
        if torch is not None:
            torch.cuda.reset_peak_memory_stats()
        with PeakRSS() as rss:
            start = time.perf_counter_ns()
            result = fn()
            if torch is not None:
                torch.cuda.synchronize()
            end_to_end.append(time.perf_counter_ns() - start)
        peak_rss = max(peak_rss, rss.peak)
        if torch is not None:
            peak_vram = max(peak_vram, int(torch.cuda.max_memory_allocated()))
        if compute_ns is not None:
            value = compute_ns(result)
            if value is not None:
                compute.append(int(value))
    timing = {
        "warmup": warmup,
        "repeats": repeats,
        "end_to_end_ms": stats_ms(end_to_end),
        "compute_ms": stats_ms(compute),
        "embedding_included": False,
    }
    memory = {
        "peak_rss_mib": round(peak_rss / 2**20, 1),
        "peak_vram_mib": round(peak_vram / 2**20, 1) if torch is not None else None,
    }
    return result, {"timing": timing, "memory": memory}


def default_output(alias: str) -> Path:
    day = time.strftime("%Y-%m-%d", time.gmtime())
    safe = "".join(ch if ch.isalnum() or ch in "-_" else "-" for ch in alias)
    return Path(__file__).parent / "results" / f"{day}_{safe}.jsonl"


def write_record(path: Path, record: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    record = {"schema": SCHEMA, **record}
    with path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record, sort_keys=True, default=_json_default) + "\n")


def _json_default(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    raise TypeError(type(value).__name__)
