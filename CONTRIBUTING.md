# Contributing

## Tests on a CPU

```bash
uv sync --inexact            # Python 3.12 by default (.python-version); dev tools included
uv run pytest                # no network, no GPU
uv run ruff format --check src tests benchmarks && uv run ruff check src tests benchmarks
uv run mypy
```

`--inexact` keeps a GPU torch build (and emeans-rocm) that you installed yourself: plain
`uv sync` removes them. `uv run --no-sync` is the safe habit on a GPU machine.

Tests marked `gpu` skip themselves when torch sees no GPU. CI runs the CPU suite on Python 3.11
to 3.14.

`tests/test_parity.py` checks that the engine still gives, bit for bit, the CPU outputs of
emeans-langchain 0.1.1: centroids, labels, duplicate decisions, and the run-report keys that 0.1.1
already had on the CPU (keys added since are checked by their own tests). Those outputs depend on the numpy and faiss-cpu versions and on the CPU, so
the stored baseline (`tests/parity/`) is strict only under its versions on a machine with the same
fingerprint (`*.machine.json`), and a difference elsewhere skips the test. To compare strictly on any
machine, record a baseline from emeans-langchain 0.1.1 in a separate environment and point the test
at it. Both environments must have the same Python, numpy and faiss-cpu: the versions below are those `uv.lock`
gives for Python 3.12 and later.

```bash
uv venv /tmp/lc-0.1.1 && VIRTUAL_ENV=/tmp/lc-0.1.1 uv pip install \
  "emeans-langchain==0.1.1" "numpy==2.5.5" "faiss-cpu==1.16.1"
/tmp/lc-0.1.1/bin/python tests/parity/baseline.py record /tmp/lc-0.1.1.npz
EMEANS_PARITY_BASELINE=/tmp/lc-0.1.1.npz CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= \
  uv run --no-sync python -m pytest -q tests/test_parity.py
```

On the machine the stored baseline was recorded on, `EMEANS_PARITY_BASELINE=tests/parity/langchain-0.1.1-cpu.npz`
in the same command compares strictly against it.

CI runs that comparison on every push to `main` or `dev` and every pull request. A deliberate change of results needs a new baseline and a
CHANGELOG entry.

## GPU tests and benchmarks

On a machine with a ROCm (or CUDA) build of torch:

```bash
uv sync --group bench --inexact
uv pip install "emeans-rocm>=0.2.12,<0.3"        # AMD; skip for NVIDIA (stock faiss e-means)
uv run --no-sync pytest -m gpu -ra                # GPU tests (fits by tolerance, duplicate decisions exact)
uv run --no-sync python benchmarks/run.py --alias <host-alias> --device cuda \
    --precisions fp32,bf16,fp16 dedup-synth backend
uv run --no-sync python benchmarks/run.py --alias <host-alias> --device cuda \
    --precisions fp32 --neighbors 0,1,2 --exact-baseline dedup-synth   # recall against the exact rule
uv run --no-sync python benchmarks/report.py      # regenerates BENCHMARKS.md
```

`--device cuda` means a GPU run on any GPU torch sees, AMD included: it is the label every recorded
result carries, so the benchmarks keep it (and silence the library's warning about `"cuda"` on
an AMD GPU).

The `dedup-modes` workload times `dedup`'s four modes (blocked or `exact=True`, leader or `grouping="components"`)
at 20,000 and 50,000 rows;
run it once with `--device cpu`, in a process that does not import torch (it may be installed; importing
it before faiss slows CPU work), and once with `--device cuda`.

The `selection` workload measures what GPU selection adds to a first GPU fit; it alternates fresh
processes between this tree and an older one in the same environment:

```bash
git worktree add /tmp/core-0.1.1 v0.1.1
uv run --no-sync python benchmarks/run.py --alias <host-alias> --device cuda \
    --baseline-src /tmp/core-0.1.1/src selection
```

GPU selection (`tests/test_select.py`) is tested with simulated environments for every rung; on a
real GPU only the rungs that apply there run (on AMD with emeans-rocm: `rocm-triton`, `native`,
`native-stock`). No NVIDIA GPU is used in testing so far, so a change to the NVIDIA rungs needs
someone with one to run the GPU tests.

Results are appended to `benchmarks/results/<date>_<host-alias>.jsonl`, one line per run with the
sanitised platform manifest. Pick an alias that does not identify you. Commit a workload change
before the run you quote, so that the manifest's commit contains it, and close memory-hungry
programs first: in the 0.2.0 runs, the blocked 1M-row dedup runs peaked at 3.3 to 8.4 GiB of
RAM on the CPU and, with a GPU, 5.0 to 10.1 GiB of host RAM in FP32 and up to 13.7 GiB in FP16
(d=384 to 1024; the exact-rule runs recorded no memory).

The `seeding` workload (k-means++ by pools against the step-by-step seeding) is not part of `all`: name it, and add
text embeddings with `--embeddings name=file.npy` (or `name=file.f32:dim`); only the name is recorded.

Never edit `BENCHMARKS.md` by hand, and never add numbers that were not measured.

## Changes

Pull requests target the `dev` branch; `main` only moves at a release. Small commits with clear messages; update
`CHANGELOG.md` under *Unreleased*. The integrations
depend on `emeans_core.__all__` and on `emeans_core.env` and `emeans_core.cache`: an incompatible change there, or a
change of results, is a breaking change (minor version bump while in 0.x). A change to the public API updates `API.md` in the same commit:
`tests/test_api_doc.py` fails when a public name, a signature, a dataclass field or a run report
key is missing from it.

A release changes the version in `pyproject.toml`, `uv.lock`, `src/emeans_core/__init__.py`, `CHANGELOG.md` (section
and link), `README.md` (status line and the table under *Versioning*) and `API.md`: `tests/test_release.py` and
`tests/test_api_doc.py` fail when one of them is missed. They cannot tell whether the text is complete: compare the code changes since the last tag with
the documentation, the list of changed results under *Versioning* included.
