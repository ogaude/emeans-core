"""emeans-core reproduces, bit for bit, the CPU outputs of emeans-langchain 0.1.1.

Results depend on the numpy and faiss-cpu versions and on the machine (BLAS and faiss choose kernels
for the CPU). The stored baseline (tests/parity/) records one machine: against it, a difference fails
only under the same versions on a machine with the same fingerprint, and skips elsewhere.

``EMEANS_PARITY_BASELINE`` names a baseline recorded from emeans-langchain 0.1.1 on this machine
(``python tests/parity/baseline.py record <path>`` in an environment with it installed): the
comparison is then strict, and any difference fails. CI does this on every run.

Cases in ``CHANGED`` differ on purpose since a release: they are compared without the fields that
release changed, and the rest must still match bit for bit.
"""

from __future__ import annotations

import json
import os
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

PARITY = Path(__file__).parent / "parity"
STORED = PARITY / "langchain-0.1.1-cpu.npz"
FRESH = os.environ.get("EMEANS_PARITY_BASELINE")

sys.path.insert(0, str(PARITY))
try:
    import baseline
except ImportError:  # the sdist has no tests/parity
    baseline = None
finally:
    sys.path.remove(str(PARITY))


def _load(path: Path) -> tuple[dict[str, str], dict[str, np.ndarray]]:
    with np.load(path, allow_pickle=False) as stored:
        versions = json.loads(str(stored["__versions__"]))
        return versions, {k: stored[k] for k in stored.files if k != "__versions__"}


@pytest.fixture(scope="module")
def engine_results() -> dict[str, np.ndarray]:
    if baseline is None or not (FRESH or STORED.exists()):
        pytest.skip("parity baseline not present (sdist)")
    results, source = baseline.run_all(core_only=True)
    assert source == "emeans_core"
    return results


CHANGED = {
    # 0.2.10: neighbour clusters within FP32 rounding of each other are ranked by float64 products, equal ones by
    # lowest id, so this tight pile (4 clusters of nearly one point) compares a row in another of its tied clusters:
    # the same rows drop, in the same order, some against another kept row (6 of 5,998 on the baseline's machine).
    "dedup/pile-k4": "0.2.10",
}


def _same_but_kept_rows(expected: np.ndarray, result: np.ndarray) -> bool:
    """A ``dedup`` case equal but for which kept row (and similarity) some drops are reported against."""
    a, b = baseline.load_json(expected), baseline.load_json(result)
    if {k: v for k, v in a.items() if k != "drops"} != {k: v for k, v in b.items() if k != "drops"}:
        return False
    if [d[0] for d in a["drops"]] != [d[0] for d in b["drops"]]:
        return False
    kept = set(b["kept"])
    return all(da == db or (db[2] in kept and db[3] == da[3]) for da, db in zip(a["drops"], b["drops"], strict=True))


def _differ(expected: dict[str, np.ndarray], results: dict[str, np.ndarray]) -> list[str]:
    engine_keys = {k for k in expected if not k.startswith("docs/")}
    assert engine_keys == set(results)
    return [
        k
        for k in sorted(engine_keys)
        if expected[k].tobytes() != results[k].tobytes()
        and not (k in CHANGED and _same_but_kept_rows(expected[k], results[k]))
    ]


def test_changed_cases_exist() -> None:
    if baseline is None or not STORED.exists():
        pytest.skip("parity baseline not present (sdist)")
    assert set(CHANGED) <= set(_load(STORED)[1])


def test_engine_outputs_match_langchain_0_1_1(engine_results: dict[str, np.ndarray]) -> None:
    if FRESH:
        _, expected = _load(Path(FRESH))
        differ = _differ(expected, engine_results)
        assert not differ, f"{len(differ)} case(s) differ from {FRESH}: {differ[:10]}"
        return
    versions, expected = _load(STORED)
    differ = _differ(expected, engine_results)
    if differ:
        # Another library version or another CPU may round differently: not a regression of this code.
        other = [
            f"{n} {metadata.version(n)} (baseline {versions[n]})"
            for n in ("numpy", "faiss-cpu")
            if metadata.version(n) != versions[n]
        ]
        recorded = json.loads(Path(baseline.machine_path(str(STORED))).read_text(encoding="utf-8"))
        if baseline.machine() != recorded:
            other.append("another machine than the baseline's")
        if other:
            pytest.skip(f"{len(differ)} case(s) differ under {', '.join(other)}; set EMEANS_PARITY_BASELINE")
    assert not differ, f"{len(differ)} case(s) differ: {differ[:10]}"
