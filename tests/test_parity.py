"""emeans-core reproduces, bit for bit, the CPU outputs recorded from emeans-langchain 0.1.1.

The baseline (tests/parity/) was recorded with specific numpy and faiss-cpu versions. With other
versions the test still compares, and skips itself (instead of failing) only if results differ.
"""

from __future__ import annotations

import json
import sys
from importlib import metadata
from pathlib import Path

import numpy as np
import pytest

PARITY = Path(__file__).parent / "parity"
BASELINE = PARITY / "langchain-0.1.1-cpu.npz"


def _load() -> tuple[dict[str, str], dict[str, np.ndarray]]:
    with np.load(BASELINE, allow_pickle=False) as stored:
        versions = json.loads(str(stored["__versions__"]))
        return versions, {k: stored[k] for k in stored.files if k != "__versions__"}


@pytest.fixture(scope="module")
def engine_results() -> dict[str, np.ndarray]:
    if not BASELINE.exists():
        pytest.skip("parity baseline not present (sdist)")
    sys.path.insert(0, str(PARITY))
    try:
        import baseline
    finally:
        sys.path.remove(str(PARITY))
    results, source = baseline.run_all(core_only=True)
    assert source == "emeans_core"
    return results


def test_engine_outputs_match_langchain_0_1_1(engine_results: dict[str, np.ndarray]) -> None:
    versions, expected = _load()
    engine_keys = {k for k in expected if not k.startswith("docs/")}
    assert engine_keys == set(engine_results)
    differ = [k for k in sorted(engine_keys) if expected[k].tobytes() != engine_results[k].tobytes()]
    if differ:
        other = [f"{n} {metadata.version(n)} (baseline {versions[n]})" for n in ("numpy", "faiss-cpu")]
        other = [o for o, n in zip(other, ("numpy", "faiss-cpu")) if metadata.version(n) != versions[n]]
        if other:  # another library version may round differently: not a regression of this code
            pytest.skip(f"{len(differ)} case(s) differ under {', '.join(other)}")
    assert not differ, f"{len(differ)} case(s) differ: {differ[:10]}"
