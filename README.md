# emeans-core

The framework-free engine behind the emeans integrations: an
[e-means](https://github.com/ogaude/e-means-rocm) clustering backend and a near-duplicate
check built on it. e-means is Meta FAIR's mini-batch k-means
([paper](https://arxiv.org/abs/2611.09501)), shipped in faiss as `contrib/e_means`.
emeans-core works on plain numpy matrices. It runs on the CPU out of the box; an AMD
(ROCm) or NVIDIA GPU can be used for large inputs.

Each integration is a separate package that adds the layer of its framework: documents, embedding
models, vector stores, metadata (see the
[emeans repositories](https://github.com/ogaude?tab=repositories&q=e-means)). Use emeans-core directly
when you already have embedding matrices, or to build another integration.

It offers:

- `dedup` and `match_external`: near-duplicate rows to drop, within a batch, against vectors already
  indexed, or against a vector store's hits.
- `connected_pairs`: groups of similar rows with their similarities, for merging rather than dropping.
- `fit` and `nearest_centroids`: e-means clustering and nearest-centroid assignment.
- GPU selection with a fallback to the CPU, and a report of how each run went.

Status: alpha (0.2.10). While in 0.x, a minor version can break the API (see [Versioning](#versioning)). The
[CHANGELOG](https://github.com/ogaude/emeans-core/blob/main/CHANGELOG.md) says what each release changes.

## Install

```bash
pip install emeans-core            # CPU: numpy, faiss-cpu
```

The CPU backend is e-means itself (`NumpyEmeans`, which ships with `faiss-cpu`), not a different
k-means. A GPU is optional, and needs a GPU build of torch that you install first:

```bash
# AMD GPU (ROCm): install a ROCm build of torch, then the emeans-rocm port.
# Example for an RX 9060-series card (gfx1200) on ROCm 10.1; see the emeans-rocm README for other targets.
pip install --index-url https://stable.repo.amd.com/rocm/whl-next/ "torch[device-gfx1200]==2.14.0+rocm10.1.0"
pip install "emeans-core[rocm]"

# NVIDIA GPU: install a CUDA build of torch; emeans-core then uses the stock faiss e-means GPU code.
```

Python 3.11 to 3.14. `[rocm]` adds `emeans-rocm` (`>=0.2.12,<0.3`; AMD kernels through Triton; emeans-core
accepts an installed 0.2.5 or later, with a less complete GPU memory check) and does not install torch.
There is no extra that installs torch: `pip install torch` without an index URL takes the PyPI wheel (a
CUDA build on Linux x86-64, never ROCm), so pick the torch build for your GPU yourself. torch and
emeans-rocm are detected the first time a run considers a GPU; `import emeans_core` imports neither, nor
faiss.

**Supported GPUs**: AMD through ROCm, as covered by emeans-rocm. NVIDIA through CUDA uses upstream faiss
e-means, which supports it, but **this package has not been tested on an NVIDIA GPU**. Intel GPUs (torch's
`"xpu"` device) are not supported: neither GPU engine runs on them, so they count as no GPU
(`device="auto"` uses the CPU; a GPU `device` raises unless `cpu_fallback=True`). GPU tests skip
themselves when torch sees no GPU.

**Choosing the device**: `device="gpu"` asks for any GPU torch sees, `device="rocm"` for an AMD GPU
only (another GPU counts as none), `device="cpu"` for the CPU and `device="auto"` (the default) lets
the size decide. `device="cuda"` is torch's name, which torch's ROCm builds also give AMD GPUs: in
0.2 it still means any GPU, but on an AMD GPU it warns once (`FutureWarning`); from 0.3 it will mean
an NVIDIA GPU only, so AMD users should move to `"gpu"` or `"rocm"`. Every name is listed in
[API.md](https://github.com/ogaude/emeans-core/blob/main/API.md#device-names).

### Dependency versions

`numpy>=2.0,<3` and `faiss-cpu>=1.16.1,<2` are the only dependencies, capped below their next
major version on purpose:

- **faiss-cpu.** The CPU engine is `faiss.contrib.e_means`, a contrib module that this package
  imports by path, with `faiss.knn` and faiss's OpenMP thread controls. Contrib modules sit
  outside faiss's core API, and a major release is where a module path or a constructor
  argument would change. Under the cap, an incompatible faiss can't arrive with a routine
  `pip install -U`. The floor, 1.16.1, is the faiss release the parity baseline was recorded with. It makes
  most CPU fits faster than 1.16.0, and gives other, equally valid clusters in some of them.
- **numpy.** Results are meant to be reproducible for a given seed. The parity test compares
  centroids, labels and duplicate decisions bit for bit with emeans-langchain 0.1.1, and its
  baseline is strict only under the numpy and faiss versions, and on the CPU, it was recorded with.
  numpy does not promise the same random streams or rounding across releases, and a major release is
  the most likely to change them, so a new major is adopted only after the test suite and the parity
  comparison have run against it.
- **The cost.** A cap can hold back an application that wants the new major. When numpy 3 or
  faiss 2 ships, the cap is raised in a release once the tests pass against it, with the
  CHANGELOG noting any change of results. The integrations set floors only and inherit these
  caps through emeans-core.

## Examples

### Near-duplicate rows of a matrix

```python
import numpy as np
from emeans_core import dedup

rng = np.random.default_rng(0)
x = rng.standard_normal((20_000, 64)).astype(np.float32)
x[10_000:10_050] = x[:50] + 0.05 * rng.standard_normal((50, 64)).astype(np.float32)  # near-copies

report = dedup(x, threshold=0.95)
print(len(report.kept), "kept,", len(report.drops), "dropped,", report.num_clusters, "clusters")
drop = report.drops[0]
print(drop.index, "duplicates", drop.kept_index, f"(cosine {drop.score:.3f})")
```

```text
19950 kept, 50 dropped, 141 clusters
10000 duplicates 0 (cosine 0.999)
```

`report.kept` lists the rows to keep, in input order; each `DuplicateDrop` names the kept row (or
the reference entry) that absorbs it, with the FP32 cosine similarity. `report.cluster_ids` gives
each row's blocking cluster.

### Against vectors already indexed

```python
from emeans_core import ReferenceVectors

indexed = ReferenceVectors(vectors=x[:100], ids=[f"doc-{i}" for i in range(100)])
report = dedup(x[10_000:10_100], reference=indexed)
print(len(report.drops), "of 100 new rows are already indexed; first:", report.drops[0].reference_id)
```

```text
50 of 100 new rows are already indexed; first: doc-0
```

When the indexed vectors live in a vector store that can only return each row's nearest
neighbours, compare each row with its own neighbours with `match_external`, then pass the result
to `dedup(..., external=...)`: those rows are dropped first, with the same threshold rule.

```python
from emeans_core import match_external

batch = x[10_000:10_003]
neighbours = [x[:2], x[5:7], np.empty((0, 64))]  # what the store returned for each row
ids = [["doc-0", "doc-1"], ["doc-5", "doc-6"], []]
matches = match_external(batch, neighbours, ids, threshold=0.95)
print(matches.matched.tolist(), list(matches.ids))
report = dedup(batch, external=matches)
print(report.kept, [(d.index, d.reference_id) for d in report.drops])
```

```text
[True, False, False] ['doc-0', None, None]
[1, 2] [(0, 'doc-0')]
```

### Groups of similar rows

`connected_pairs` drops nothing: it returns the groups, for a caller that merges rows or wants to look at
them first. Without `blocking`, it compares every pair.

```python
from emeans_core import connected_pairs

rows = np.concatenate([x[:3], x[10_000:10_003]])  # rows 3 to 5 are near-copies of rows 0 to 2
groups = connected_pairs(rows, 0.95, device="cpu")
print(groups.pair_count, "pairs; group of each row:", groups.group.tolist())
print("closest row:", groups.partner.tolist(), f"(row 0: cosine {groups.highest[0]:.3f})")
```

```text
3 pairs; group of each row: [0, 1, 2, 0, 1, 2]
closest row: [3, 4, 5, 0, 1, 2] (row 0: cosine 0.999)
```

### Rows already of unit norm

`dedup`, `connected_pairs` and `match_external` normalise their rows themselves, so give them the raw rows.
When only unit rows are at hand, `unit_rows=True` (new in 0.2.6) uses them as they are, after checking their
norms: normalising again can change their last bits. `find_probes` (new in 0.2.6) returns the clusters that
`connected_pairs` compares each row in with `blocking=`.

### Clustering

```python
from emeans_core import fit, nearest_centroids, prepare

unit = prepare(x[:2_000], normalize=True)  # unit rows; normalize=False: float32, values unchanged
out = fit(unit, 8, spherical=True)
print(out.centroids.shape, out.labels.shape, out.backend, out.precision, out.info["init"])
print(nearest_centroids(unit[:3], out.centroids, 2).shape)
```

```text
(8, 64) (2000,) cpu fp32 k-means++
(3, 2)
```

`fit` takes data already prepared: pass `spherical=True` for unit rows (cosine geometry),
`False` for raw Euclidean k-means. By default, labels come from an FP32 assignment.

- `unused_threshold`: e-means' revival threshold for clusters that stop receiving rows. `None`
  keeps the default (0.1, or 0 when `d <= 2`); any value in `[0, 1)` is accepted, and 0 turns
  revival off. `dedup` takes it too.
- `max_points_per_centroid`: train on a random subset of `max_points_per_centroid × k` rows when
  `n` is larger; every row is still labelled, and `info["n_train"]` says how many rows trained.
- `labels="train"` (new in 0.2.2): skip the FP32 labelling pass and return the labels of the last
  training pass, without `scores`. On a GPU with many clusters that pass can take longer than
  training. Some rows are then not with their nearest final centroid, so use it when labels only
  choose which rows to compare. It needs `nepochs >= 1` and training on every row.
- `cpu_fallback`: see [Backends, precision and determinism](#backends-precision-and-determinism).

### Run report

`FitOutput.info` and `DedupReport.info` report how a run went: the backend and GPU rung that ran,
timings, e-means' recipe, versions, and why a run that could use a GPU ran on the CPU
(`fallback_code`, `fallback_reason`; for the duplicate check, `check_device`,
`check_fallback_code` and `check_fallback_reason`). On an AMD GPU without emeans-rocm, `hint` (new in
0.2.3) says what to install. Every key, and when it is present, is in
[API.md](https://github.com/ogaude/emeans-core/blob/main/API.md#run-report).

## API

[API.md](https://github.com/ogaude/emeans-core/blob/main/API.md) is the reference: every public
name with its signature, parameters, results, `info` keys and errors (a test keeps it in step
with the code). In short:

- `dedup`, `DedupReport`, `DuplicateDrop`, `ReferenceVectors`, `match_external`,
  `ExternalMatches`: the near-duplicate check, against the batch, indexed vectors or a vector
  store's hits.
- `connected_pairs`, `PairGroups`, `find_probes`: groups of similar rows with
  their similarities (and, on request, their pairs), for merging rather than dropping, and the clusters each row is compared in.
- `fit`, `FitOutput`, `GpuMemoryError`, `nearest_centroids`, `make_assigner`, `Assigner`: e-means
  clustering on prepared data and nearest-centroid assignment.
- `select_backend`, `Backend`, `default_rungs`, `GpuRung`, `EnvInfo`, `detect_environment`,
  `clear_probe_cache`, `fp32_matmul_reduced`, `DEFAULT_GPU_THRESHOLD`: GPU selection.
- `prepare`, `l2_normalize`, `as_matrix`, `clamp_k`, `BlockSimilarities`: vectors and blocks.
- `EmbeddingCache`, `backend_info`, `collect_env`, `warn_once`, `reset_backend_cache`,
  `__version__`, and the `emeans_core.env` and `emeans_core.cache` modules: utilities for
  integrations. Modules whose name starts with an underscore are private.

### Versioning

Semantic versioning, and while in 0.x a breaking change bumps the minor version. Pin
`emeans-core>=0.2,<0.3`, with a higher floor for what a later release added:

| Floor | For |
|---|---|
| `>=0.2.1` | `gpu_memory_strict`, `GpuMemoryError` |
| `>=0.2.2` | `fit(labels=...)`, `info["check_fallback_code"]` |
| `>=0.2.3` | `detect_environment`, `l2_normalize(zero_rows=...)`, `Backend.hint` |
| `>=0.2.4` | `connected_pairs` |
| `>=0.2.5` | `l2_normalize(method="direct")` |
| `>=0.2.6` | `unit_rows`, `find_probes` |
| `>=0.2.7` | a warning each time `fit` replaces a failed or over-budget GPU run with a CPU run |
| `>=0.2.8` | `fit(on_cpu_fallback=...)`, `info["check_fallback_code"]` also for `device="auto"` without a usable GPU (checks without clustering) |
| `>=0.2.9` | faiss-cpu 1.16.1; faster k-means++ seeding from `n × k = 5e5`, CPU lookups and `connected_pairs` (no new API) |
| `>=0.2.10` | `info["neighbor_device"]`, `info["neighbor_fallback_reason"]` in `dedup`; the same FP32 neighbour clusters on every device; faster GPU `dedup(blocking=...)`, CPU `nearest_centroids` and first GPU fit |

Within 0.2, these releases can change the results of an unchanged call:

- **0.2.1**: the GPU memory check covers the whole run, so a run whose labelling needs more GPU memory than
  its training can go to the CPU, where 0.2.0 trained it on the GPU.
- **0.2.2**: `dedup`'s duplicate check and its lookup of neighbour clusters go to the CPU when they exceed the
  GPU memory budget and `cpu_fallback` allows it (the default with `device="auto"`). After a lookup on the CPU,
  a row can get another of two nearly tied clusters, which can change which rows drop.
- **0.2.4**: `dedup` and `match_external` decide pairs within rounding of the threshold (4.8e-5 at 768
  dimensions) in float64. Scores with `grouping="components"` can differ in their last bits.
  `dedup(types=...)` no longer compares rows whose type names differ only by trailing NUL characters.
- **0.2.5**: on ROCm with Triton, GPU lookups of neighbour clusters on large inputs (up to 3 neighbour clusters in
  `dedup` and `connected_pairs`, more than 8 centroids, at least 2^27 row-centroid pairs) rank by float64 products,
  so a row whose nearest clusters are within rounding of each other can get another of them.
- **0.2.6**: `l2_normalize`, `prepare(x, normalize=True)` and `match_external` give non-C-contiguous input
  (Fortran-ordered arrays, slices) the result of its C-contiguous copy, which can change its last bits.
  `dedup` and `match_external` find exact copies that could be missed at a `threshold` above 0.999998, and
  `match_external` rejects a `threshold` outside [-1, 1].
- **0.2.7**: `dedup`, `connected_pairs` and `find_probes` find the right neighbour clusters for centroids
  whose norm is above about 1.8e19 or below about 1e-20: those you give (`blocking`, or `find_probes`'s
  `centroids`), or `dedup`'s own with `normalize=False` on rows that small. From there up to 1e-12, only
  nearly tied clusters can change. Other centroids give the same results as before.
  With `num_clusters=1`, when the single cluster cannot be split (a pile of identical rows), `dedup` reports
  the clustering run that tried, and after a GPU run checks the rows on the GPU instead of the CPU: the same
  rows drop, but scores can differ in their last bits.
- **0.2.9**: from `n × k = 5e5`, k-means++ seeding (`init="k-means++"`, or `"auto"` up to `n × k = 1e7`) draws its
  candidates by pools, so a seed gives other centroids: `fit` and `dedup` give other clusters, and `dedup` can drop
  other rows. faiss-cpu 1.16.1, now the minimum, gives other clusters than 1.16.0 in some fits for the same seed. On
  the CPU, `connected_pairs` without `blocking` and `types` on at least 10,000 rows of more than 384 dimensions finds
  the same pairs and groups, but similarities can differ in their last bits, and with them which of two nearly tied
  rows is `partner`.
- **0.2.10**: `dedup(blocking=...)` looks up neighbour clusters on the GPU when its check runs
  there, as `connected_pairs` does, and `dedup(reference=...)` places reference rows in their cluster on the GPU when
  the rows' clusters came from it. Neighbour-cluster lookups (`nearest_centroids` in FP32, `find_probes`, the lookups
  of `dedup` and `connected_pairs`) now rank clusters within FP32 rounding of each other by float64 products, equal
  ones by lowest cluster id, on every device: a row whose nearest clusters are that close can get another of them,
  which can change which rows drop or which kept row a drop is reported against (in the strict comparison with
  emeans-langchain 0.1.1, 6 of 5,998 drops of a tight pile in 4 clusters got another kept row and similarity),
  and from then on gets the same ones on the CPU and the GPU. With `precision="fp16"` (`nearest_centroids`,
  `find_probes`) and `connected_pairs(neighbor_precision="fp16")`, the certified path on ROCm with Triton now applies
  from `n × k × d = 3e9` multiply-adds (5e11 for one neighbour) instead of `n × k = 2^27`: lookups that move onto it
  get the exact ranking, those that leave it (one neighbour, or fewer than 23 dimensions) the float16 kernel's, in
  which nearly tied clusters can swap.

**0.2.8** changes no result, but a report: on a machine without a usable GPU, large checks without clustering
(`dedup(exact=True)`, `dedup(blocking=...)` and `connected_pairs`) with `device="auto"` now have
`info["check_fallback_code"] = "no_gpu"`. Code that takes any value of it as a problem can
ignore this one with `device="auto"` on machines meant to have no GPU. Elsewhere it can mean a GPU that is hidden or
does not start: `info["check_fallback_reason"]` says which.

**From 0.1**: 0.2 removes nothing, but some errors and warnings changed. The main ones: `device="cuda"` on
an AMD GPU warns once (use `"gpu"`), NaN or infinite values raise `ValueError` in the rows of `fit` and
`nearest_centroids` and in the candidate vectors of `match_external`, and a GPU `device` without a
usable GPU raises for small `dedup` inputs too. The [0.2.0 section of the
CHANGELOG](https://github.com/ogaude/emeans-core/blob/main/CHANGELOG.md#020---2026-12-06) has the full
list.

## How the duplicate check works

- **Leader rule.** Rows are visited in keep order: input order with `keep="first"`, longest text
  first with `keep="longest"` (pass `lengths`; ties keep input order). A row is dropped when its
  FP32 cosine similarity to an earlier *kept* row, or to a reference vector, is at least
  `threshold`, with a 1e-6 margin for FP32 rounding. Only kept rows absorb others, so there are no
  chains, and every drop is a real pair at or above the threshold, within that margin.
- **Near the threshold.** Similarities within the rounding bound of an FP32 product of the threshold
  (4.8e-5 at 768 dimensions) are computed again in float64, so the CPU and the GPU decide them the same way.
  Exact copies are found at any `threshold`: above 0.999998, the margin grows for the whole batch if a
  row's copy would miss it (by less than 1e-6 on every row measured). A copy's score can be up to about
  2e-6 below 1, so below `threshold`, for rows with one dominant value and for rows given with
  `unit_rows=True`, whose scores are inner products.
- **Blocking.** With `num_clusters=None`, inputs of at most `max_cluster_size` rows are compared
  exactly. Larger inputs are split into `round(sqrt(n))` e-means clusters (clusters larger than
  `max_cluster_size` are split again, up to 4 rounds), and each row is compared with the rows of
  its own cluster and of the `neighbor_clusters` clusters whose centroids are nearest. Blocking
  never produces a drop without a real pair above the threshold, but it can miss drops, and a
  missed duplicate that is kept can then absorb rows that the exact rule would have kept.
  The share of the exact rule's drops that blocking finds, for 0, 1 and 2 neighbours, is measured
  in [BENCHMARKS.md](https://github.com/ogaude/emeans-core/blob/main/BENCHMARKS.md).
- **Other ways to block.** `info["check_device"]` says where the check ran.
  - `exact=True` skips blocking whatever the size: every row is checked against every earlier kept row
    (every pair with `grouping="components"`), up to `n²` similarities, in blocks. It runs on the GPU with a
    GPU `device`, a GPU `backend`, or `device="auto"` when torch sees a GPU and `n² >= gpu_threshold`.
  - `cluster_size` asks for clusters of about that many rows (`num_clusters = round(n / cluster_size)`).
  - `blocking=(labels, centroids)` uses a blocking computed by the caller as it is: no e-means, no
    re-splitting, centroids in the space clustering would use, neighbour clusters chosen from them. The
    check's device follows the rule of `exact=True`, with `n × k` as the work; from 0.2.10 the neighbour
    clusters are looked up on that device too, or on the CPU when that is over the GPU memory budget or fails
    (before, always on the CPU; `info["neighbor_device"]` says where).
- **Exact or blocked?** Clustering costs more than it saves on smaller inputs, on the GPU above all. Measured on one machine
  (RX 9060 XT; synthetic rows, d=384, threshold 0.92; medians of three runs with their range, where
  [BENCHMARKS.md](https://github.com/ogaude/emeans-core/blob/main/BENCHMARKS.md) shows the last run only):

  | Rows | Check | CPU | GPU |
  |---|---|---|---|
  | 20,000 | default blocking | 0.63 s (0.57 to 0.70) | 230 ms (229 to 242) |
  | 20,000 | `exact=True` | 0.63 s (0.61 to 0.72) | 80 ms (78 to 84) |
  | 50,000 | default blocking | 0.69 s (0.65 to 0.71) | 250 ms (250 to 261) |
  | 50,000 | `exact=True` | 4.01 s (3.88 to 4.20) | 372 ms (347 to 372) |
  | 50,000 | `exact=True`, components | 2.51 s (2.46 to 2.75) | 318 ms (303 to 328) |

  At 50,000 rows, blocking found 99.9 to 100% of the exact drops.
- **Grouping.** The default `grouping="leader"` drops a row only when a kept earlier row is
  similar enough, so every drop has its kept row at or above the threshold.
  `grouping="components"` connects every pair at or above the
  threshold that the blocking compares, and each connected group keeps its earliest row (a
  reference row, lowest index first, when the group has one; otherwise the earliest in keep
  order). Groups are transitive: in a chain a ~ b ~ c, c drops even when it is not similar to a,
  and its `score` is its highest similarity within the group, not its similarity to the kept
  row. Memory stays linear in the rows (a union-find, no list of pairs, blocks built batch by
  batch), and the products run in padded batches through `BlockSimilarities`. Time is not: components
  compares every pair in a block, so a cluster that cannot be split (a large pile of near-identical
  rows) or `exact=True` costs every pair of its rows. The leader rule also compares most pairs on
  ordinary data, but resolves such piles against kept rows only. Pairs between reference rows are not compared, and
  `tie_break` does not apply. To merge rows instead of dropping them, `connected_pairs`
  returns the same kind of groups with each row's highest and lowest similarity, its closest row, and, with
  `list_pairs_up_to`, the pairs of small groups.
- **Types.** `types=` (one value per row, compared as strings) restricts every comparison to rows
  of the same type, in either grouping: the result is that of one `dedup` run per type, on a
  clustering of all the rows. With `reference`, give the reference vectors their types too
  (`ReferenceVectors(vectors, ids, types=...)`). Rows matched by `match_external` are not checked
  against types.
- **Ties** between equal similarities go to the earlier probed cluster, then to the row filed
  earlier in keep order, references first, so the fast path gives the result of a row-by-row
  reference loop, up to float rounding of the similarities (fuzz-tested for exact equality on
  vectors whose similarities are exact, ties included). `tie_break="index"` sends them to the
  earliest kept row in keep order instead, references first (with `keep="first"`, the lowest
  row index). Only the reported `kept_index` (or `reference_id`) of such a
  drop changes; which rows drop does not.
- **Memory.** With the leader rule, similarities are computed in blocks of `block_size` rows (at least
  4096 on a GPU) against tiles of earlier rows, never as an `n × n` matrix; `grouping="components"` sizes
  its batches itself and ignores `block_size`. Piles of identical or near-identical rows are resolved
  against kept rows only, which keeps their memory bounded (tested; their run time is not benchmarked).
- **GPU.** When e-means trains on a GPU, the candidate similarity products run there too (the small-input
  exact path, without clustering, stays on the CPU; `exact=True` and a given `blocking` choose their own
  device, see "Other ways to block"); the leader rule and input normalisation always run on the CPU. If the host
  process has enabled reduced-precision matrix products (TF32 or bf16 through
  `torch.backends.cuda.matmul.allow_tf32`, `torch.set_float32_matmul_precision`, torch >= 2.9's
  `fp32_precision` flags, global or `torch.backends.cuda.matmul`, or the
  `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` environment variable), GPU candidates are kept down to `threshold -
  0.02` and all recomputed in float64 on the CPU, so decisions stay exact as long as the reduced-precision
  error stays below 0.02 (the code's estimate: about 1e-3 for TF32, 8e-3 for bf16; not measured here: on
  the GPU used, an RX 9060 XT, torch's `fp32_precision` flag changed nothing for TF32 and was refused for
  bf16).
- **Inputs.** NaN or infinite values raise `ValueError` naming the rows (the first 10; their ids with
  `ids=`), in `dedup` and also in `fit`, `match_external` (rows and candidates), `nearest_centroids` and
  `make_assigner(...).assign`. Scores use L2-normalised FP32 copies, or with `unit_rows=True` the rows
  themselves after a float64 check that their norms are within 1e-6 of 1 (similarities are then their
  inner products: see `unit_rows` in API.md). Either way all-zero rows raise `ValueError` ("no direction
  to compare"). `normalize=False` only changes the clustering, which then uses raw Euclidean distances
  (`unit_rows` is independent of it).

## Backends, precision and determinism

| | CPU (default) | AMD GPU, `[rocm]` | NVIDIA GPU |
|---|---|---|---|
| Engine | faiss-cpu `NumpyEmeans` | `emeans_rocm` (Triton) | faiss `contrib.e_means` (torch) |
| `precision="fp32"` | yes | yes | yes (untested here) |
| `precision="bf16"` / `"fp16"` | falls back to fp32 (one warning) | yes | yes (untested here) |
| `precision="bf16-centered"` | falls back to fp32 (one warning) | yes | `spherical=False` only (untested here) |
| Bit-identical repeats (same seed) | yes, tested | not guaranteed | not guaranteed |

- `device="auto"` uses a GPU only when torch sees one **and** `n × k >= gpu_threshold` (default 1e6). In a
  warm process, the recorded GPU fits were slower than the CPU fits of the same run up to `n × k = 1.1e4`
  and, for d=384, at 3.2e4 (0.77 times the CPU's speed, median of three runs). The GPU led from 9e4 up, and was
  4.1 to 5.0 times as fast at 1e6.
  The first GPU fit in a process also pays a start-up cost (torch import, GPU initialisation and GPU
  selection, about 1.9 s here) that the threshold is meant to pay back, so retrieval-sized inputs stay on
  the CPU (backend section of
  [BENCHMARKS.md](https://github.com/ogaude/emeans-core/blob/main/BENCHMARKS.md)). A GPU `device`
  (`"gpu"`, `"rocm"`, `"cuda"`) forces the GPU and raises if none of that kind is usable (unless
  `cpu_fallback=True`). `dedup`'s small-input exact path (no clustering) checks that GPU too but compares
  on the CPU, faster at that size than starting a GPU (`exact=True` follows `device`). The active backend
  is logged once on the `emeans_core` logger.
- `cpu_fallback` decides whether a GPU problem may send the run to the CPU instead of raising:
  the GPU run raising, or, with a GPU `device`, no usable GPU of that kind. The default (`None`)
  keeps the behaviour of 0.1: yes for `device="auto"` (with a warning when the GPU run failed), no
  for a GPU `device` (the error propagates). `cpu_fallback=False` makes a failing GPU run raise
  under `"auto"`; `cpu_fallback=True` lets a GPU `device` fall back. Under `"auto"`, a run without a usable
  GPU runs on the CPU whatever `cpu_fallback` is. Every fallback is reported in
  `info["fallback_code"]` and `info["fallback_reason"]`. From 0.2.7, when a GPU run
  that failed or was over the memory budget is redone on the CPU, a warning is logged each time (in `dedup`,
  once per call for each of the two) before the CPU run, which can take much longer. From 0.2.8,
  `fit(on_cpu_fallback=...)` calls your function with the code and the reason before every CPU run that has a
  `fallback_code`, instead of the warnings: log it your own way, or raise to refuse the CPU run. That includes
  `"no_gpu"`, on a machine without a GPU: ignore the codes you do not want.
- In `dedup`, `cpu_fallback` covers the clustering run, whether a GPU must be present for the duplicate
  check when no clustering runs (`exact=True`, `blocking=`, or a small input), and whether a check over
  the memory budget (below) goes to the CPU. A GPU duplicate check that fails once started (out of GPU
  memory, a driver error) is redone on the CPU, which drops the same rows; scores can differ in their last
  bits, and with them which of two equally similar kept rows is reported. (When the host itself runs out of
  memory, `MemoryError` is raised instead, from 0.2.4.) Each kind of failure warns once per process
  (from 0.2.7, running out of GPU memory no longer hides the warning of another error), and
  `info["check_fallback_code"]` (new in 0.2.2) and `info["check_fallback_reason"]` say why. If the lookup
  of neighbouring clusters before it fails on the GPU, the CPU does the lookup and the check, reported the
  same way; from 0.2.10, with the same clusters (FP32 lookups rank near-ties alike on both). From 0.2.10 a given
  `blocking` and `reference` rows are the exception: their lookup alone goes to the CPU, and
  `info["neighbor_device"]` and `info["neighbor_fallback_reason"]` say so.
- **GPU memory check.** Before a GPU run uploads the data, emeans-core estimates the GPU memory the
  run needs: the largest of training (emeans-rocm's `memory_estimate`), fitting the `bf16-centered`
  mean and labelling the rows (a step that `labels="train"` skips). The estimate is in
  `info["memory_estimate_bytes"]`. From 0.2.8, a GPU run that fails when the CPU may not take over raises its
  error with the estimate in a note (`__notes__`, shown in the traceback).
  - Over `gpu_memory_fraction` (default 1.0) of the free GPU memory, the run goes to the CPU when
    `cpu_fallback` allows it (`fallback_code="gpu_memory"`, with a warning before
    the CPU run; `info["fallback_reason"]` has the same details). Otherwise it trains on
    the GPU anyway (logged at info level), or, with `gpu_memory_strict=True` (new in 0.2.1), raises
    `GpuMemoryError` before the upload, with the estimate and the budget (`estimate_bytes`,
    `limit_bytes`).
  - Free memory includes what torch's allocator holds for the process but does not use. A cap set
    with `torch.cuda.set_per_process_memory_fraction` is respected with torch 2.6 or later, which
    can report it (a version limit that was not re-checked for this release).
  - The estimate bounds the memory the run allocates, and torch reserves more than that. emeans-rocm
    advises leaving 25% above its estimate, which is `gpu_memory_fraction=0.8`, or 50% with its graph
    replay, which is `0.66`. Graph replay is opt-in on AMD GPUs (`EMEANS_ROCM_GRAPH_REPLAY=1`) and the
    default on NVIDIA ones, where emeans-rocm runs only if you install it.
  - Use emeans-rocm 0.2.12 or later: its estimate counts memory that earlier versions missed, and
    covers `precision="bf16-centered"` and `max_points_per_centroid` subsets, which are not checked
    with earlier versions.
  - There is no check with stock faiss, which has no estimate. A missing or failing estimate never
    stops a run, strict or not: `info["memory_estimate_bytes"]` is then `None`.
  - The bounds for the mean and for labelling were measured on one AMD GPU (RX 9060 XT).
  - From 0.2.2, `dedup`, and from 0.2.4 `connected_pairs`, apply the same budget, with any engine, to the duplicate
    check and to the neighbour-cluster lookup before it (`check_fallback_code="gpu_memory"` when the CPU takes over;
    from 0.2.10 the lookup of a given `blocking` or of `reference` rows goes to the CPU alone, reported in
    `info["neighbor_fallback_reason"]`). Their bounds are computed from the sizes of the tensors, for the worst case
    (most checks need much less), and were checked against the measured peak on one AMD GPU (RX 9060 XT). They are not
    in `info["memory_estimate_bytes"]`.
- `precision` affects GPU training only, apart from the centroid lookups: `nearest_centroids` (below) and
  `find_probes` with `precision="fp16"`, and `connected_pairs` with `neighbor_precision="fp16"`.
  - Labels come from an FP32 assignment (except with `fit(labels="train")`, which returns training's own,
    in the training precision) and every duplicate decision is an FP32 cosine similarity, or a float64 one
    near the threshold. This holds even when the host process lets torch run FP32 products in reduced
    precision (`torch.backends.cuda.matmul.fp32_precision = "tf32"` or the older
    `allow_tf32`/`set_float32_matmul_precision`): those GPU labels, `make_assigner` and
    `nearest_centroids(device="gpu")` (in FP32) then take candidates from the product and rank them again
    with exact FP32 arithmetic, and rows where a centroid left out could still win are ranked on the CPU.
  - `"bf16-centered"` trains on a BF16 cast of the rows minus their mean (fitted on the first 100,000
    rows), which keeps resolution on unit vectors packed in a narrow cone where a plain BF16 cast loses it.
    With `spherical=True` it needs emeans-rocm: stock faiss centres Euclidean data only, and the run then
    trains in fp32 with a warning.
  - `nearest_centroids(precision="fp16")` scores in float16 on the GPU and is not ranked again, except
    where the certified path applies (ROCm with Triton, up to 4 neighbours, large inputs; see API.md),
    which ranks by float64 products at about the same cost. It is meant for blocking. A chunk of rows, sized
    for about 1 GB on the GPU in float16 (about 2 GB when scored in FP32), is scored in FP32 when its rows or
    the centroids could exceed the float16 range, with one warning per process.
- `Backend.supported_precisions()` lists the training precisions to choose from with a backend, so an
  integration can choose one itself (for example bf16 when it is listed, fp32 otherwise). The CPU
  answers `("fp32",)`. So do the `native` rungs, by choice, as the FP32 fallback: `fit` does not enforce it, and
  trains there in another precision if asked. With emeans-rocm the answer comes from its
  `supported()`, which reads device facts without running a kernel; with stock faiss it is a
  static table (fp32 and fp16; with BF16 support in torch also bf16, and bf16-centered with
  `spherical=False`). `probe=True` also trains a small model per precision (cached per process) and keeps those
  that pass.
- `init="auto"` seeds with k-means++ when `n × k <= 1e7`, and with e-means' seeded sample of rows
  otherwise; `nepochs=None` means 20 epochs for those small problems and 5 otherwise (e-means'
  batch laws pick very small batches on tiny inputs). The small-input section of BENCHMARKS.md
  compares these defaults with plain e-means.
- k-means++ seeding runs on the CPU, also when the fit runs on the GPU, where it can take most of the time.
  From `n × k = 5e5` it draws its candidates by pools, which took 0.27 to 0.51 times as long as the step-by-step
  draws in the k-means++ by pools section of BENCHMARKS.md, with mean inertia within 0.05%. `init="sample"` skips it.
  Median of 10 fits (fp32, 20 epochs, text embeddings with d=768, 10-core CPU, RX 9060 XT with Triton, warm
  process, faiss-cpu 1.16.1; k-means++ by pools in the last three rows; not recorded in BENCHMARKS.md):

  | Rows × clusters | CPU, k-means++ | CPU, `"sample"` | GPU, k-means++ | GPU, `"sample"` |
  |---|---|---|---|---|
  | 1,000 × 32 | 0.047 s | 0.040 s | 0.045 s | 0.036 s |
  | 10,000 × 100 | 0.45 s | 0.34 s | 0.097 s | 0.054 s |
  | 10,000 × 1,000 | 2.18 s | 1.62 s | 0.622 s | 0.103 s |
  | 100,000 × 100 | 4.05 s | 3.50 s | 0.681 s | 0.213 s |

  What it brings depends on the data. On these embeddings the two ended with the same inertia (medians within
  0.2%). On synthetic, well separated clusters (1,024 to 100,000 rows, d=384, 30 seeds), `"sample"` ended 0.6% to
  17% higher on average with `k` equal to their number, 0.5% to 2.2% higher with half as many, and about the same
  with twice as many (measured for 0.2.8 with faiss-cpu 1.16.0, before k-means++ by pools; not recorded in
  BENCHMARKS.md). So use k-means++ when the data has distinct groups and `k` is at most about their number: it
  is the default up to `n × k = 1e7`, above that pass `init="k-means++"`. For repeated GPU fits of embeddings
  without such groups, try `init="sample"` and compare.
- CPU fits with `n × k × d <= 2e8` run faiss single-threaded, scoped to the calling thread: OpenMP
  start-up dominates fits of up to about a thousand rows; for larger fits up to that limit, see the
  threads table of BENCHMARKS.md.
- From 0.2.10, `nearest_centroids` on the CPU with `"ip"` runs lookups of `n × k × d >= 9e8` with at least 12,000 rows
  (or `n × k × d >= 1e10`) in chunks of 512 rows (when there are at least as many chunks as threads) by the calling
  thread and threads started for the call, one per core the process may use, each running faiss on one thread: a core
  that finishes takes the next chunk, where faiss splits the work evenly and waits for the slowest core. On an Intel
  Core Ultra 5 225 (6 performance and 4 efficiency cores), `nearest_centroids` took 169 ms instead of 237 for 100,000
  × 768 rows and 316 centroids, and 1.6 s instead of 2.3 for 500,000 × 768 rows and 707. The lookups of `dedup`,
  `find_probes` and `connected_pairs` keep one faiss call: in a CPU `dedup` of 100,000 × 768 rows sharing made them
  take 155 to 187 ms instead of 241 to 261, within the variation of the whole call (2.7 to 4.7 s), so no gain was
  measured. For lookups under this rule, limited to its 6 performance cores they took 9 to 26% less, to its 4
  efficiency cores 0 to 6% less. The results are the same: near-ties are ranked again in float64. Setting faiss to one
  thread in the calling thread (`faiss.omp_set_num_threads(1)`) turns this off; more threads than faiss's setting or
  `OMP_THREAD_LIMIT` are not used. An error in one chunk, or an interrupt, stops the other threads after their current
  chunk. L2 lookups and training keep faiss's own threads.
- **Import faiss before torch** if your application uses both: torch and faiss each load their own OpenMP
  runtime, and `import faiss` before `import torch` avoided the slowdown below.
  - Speed: when torch was imported first, CPU fits of 500 to 5,000 rows after the first one took 1.25 to
    2.58 times as long (medians of 3 rounds in fresh processes; single rounds 1.13 to 2.64), except at 5,000
    rows of 1,024 dimensions (0.93); from 10,000 rows on, 0.85 to 1.02 times. A separate check (other random
    rows, a new process per shape) measured up to 3.27 times, at 500 rows of 1,024 dimensions. Both were
    measured for 0.2.6 with faiss-cpu 1.16.0 and are not recorded in BENCHMARKS.md.
  - Results: with torch loaded first, CPU fits can give a different, equally valid clustering than without
    torch (faiss's threads then sum in another order); with faiss first they give the same centroids, bit
    for bit.
  - emeans-core's own torch import is safe: it imports faiss first, unless torch is already loaded. On the
    benchmark machine, CPU fits of 1,000 × 384 after it took about 57 ms, as without torch, against about
    109 ms with torch first (fresh processes, faiss-cpu 1.16.0, not recorded in BENCHMARKS.md).
  - It imports torch only to use or look for a GPU: with a GPU `device`, with `device="auto"` once
    `n × k >= gpu_threshold` (when torch is installed; for `dedup(exact=True)` and `connected_pairs` the work
    is `n²`, so from about 1,000 rows at the default threshold, and `n × k` for a given `blocking=`), in
    `detect_environment()`, and in `backend_info()` and `collect_env()` unless `include_gpu=False`. With
    `device="cpu"` it does not.
- `deterministic=True` requests PyTorch deterministic algorithms while training on a GPU
  (process-wide while it runs; deterministic fits in several threads are serialised, and the
  previous setting is restored after each). GPU fits are not expected to match CPU fits bit for bit: tests
  compare them by partition agreement (ARI). GPU duplicate decisions are tested for exact
  equality with the reference loop.

### GPU selection

When a run may use a GPU, `select_backend` (called by `fit` and `dedup` unless you pass
`backend=`) tries the rungs of a GPU ladder in order and takes the first usable one:

| Rung | Engine | e-means `assignment_backend` | Tried when |
|---|---|---|---|
| `rocm-triton` | emeans-rocm | `"auto"` (Triton) | ROCm build of torch and emeans-rocm usable |
| `nvidia-auto` | default | `"auto"` | not ROCm |
| `nvidia-triton` | default | `"triton"` | not ROCm |
| `native` | default | `"native"` (PyTorch kernels) | always |
| `native-stock` | stock faiss | `"native"` | emeans-rocm is the default engine (so a GPU where every emeans-rocm rung fails still runs before the CPU) |

"Default" is emeans-rocm when it is installed in the supported range, otherwise stock faiss
e-means. A rung is accepted once a probe succeeds on it: a one-epoch fit of 1024 random rows of
dimension 64 into 16 clusters, run once per process for each rung (and
precision), its result cached. From 0.2.10, `fit` (and so `dedup` and the other clustering calls) probes only in the
spherical mode of its run, and a later run in the other mode probes that mode then; `select_backend` alone probes both
modes. A probe failure that mentions running out of memory or a busy
device is not cached. With `"auto"`, a probe running out of GPU memory counts as that rung
failing. The probe covers neither every shape nor every mode, so a rung that passes it can still
fail on real data; that goes through `cpu_fallback` like any GPU error. Without emeans-rocm, the
first usable rung (`nvidia-auto`, or `native` on ROCm) runs the kernels 0.1 picked, so GPU selection
changes no FP32 result there.

Cost, measured on one machine (RX 9060 XT, ROCm, emeans-rocm; see
[BENCHMARKS.md](https://github.com/ogaude/emeans-core/blob/main/BENCHMARKS.md)): in 0.2.6, the probe of the
`rocm-triton` rung in both modes took about 0.94 s on its own in a fresh process, but the first GPU fit paid only
about 0.26 s more than with 0.1.1 (1.87 s against 1.61 s for 1,000 rows), because the probe also
does start-up work that the fit would otherwise do. From 0.2.10, probing only the fit's mode saves about
0.22 s more on that first fit (1,804 ms against 2,028 for 10,000 × 384 rows into 100 clusters, medians of four fresh
processes). Later fits in the process cost the same as
before, and the memory check takes about 0.23 to 0.27 ms (medians of three runs; BENCHMARKS.md shows
the last one). Other GPUs and engines were not measured.

**The first GPU call of a process** costs much more than the next ones. Measured on the same machine (warm caches,
10,000 × 384 rows, 100 clusters, emeans-rocm 0.2.16, Triton 3.8.0):

- A first `fit` took about 1.8 s, a second one 0.06 to 0.1 s. Most of the first is outside emeans-core: importing
  torch (about 0.7 s, 2 s with a cold disk cache), starting the GPU runtime (about 0.1 s) and Triton's warm-up (about
  0.8 s, paid inside the GPU probe, including Triton hashing its own 977 MB library once per process).
- The GPU lookups and checks (`nearest_centroids`, `connected_pairs`, `dedup`'s pair check) also pay torch's first
  GPU matrix product: about 1.1 s in FP32, and about 0.5 s more for the first one in FP16. A first `dedup` with
  clustering took about 3 s, the next ones 0.12 to 0.18 s.
- A first fit of a much larger shape adds 0.1 to 0.2 s once, in any process (torch loads its sort kernels for that
  size), for example 100,000 × 1,024 rows into 1,000 clusters.
- **An empty Triton cache** (the first run after installing or upgrading Triton or emeans-rocm, or a container or CI
  job that starts without one) adds about 1.9 s to the first fit, because Triton compiles its kernels then; it also
  builds a small launcher with the system C compiler. Keep the cache directory between runs (`~/.triton/cache`, or
  the directory `TRITON_CACHE_DIR` names) to pay this once.
- To take these costs at start-up rather than on a first request, run one small call of each kind the service makes,
  on the GPU, with the real number of dimensions, the same `spherical` mode and the same precision: for example a
  `fit` of a few thousand rows and a `nearest_centroids` call. The probe alone does not compile the kernels a fit of
  another dimension needs.

Other GPUs, drivers and engines were not measured; the costs above are those of this machine.

`select_backend(rungs=...)` takes a filtered or reordered `default_rungs()`, or your own objects following
`GpuRung` (`name`, `assignment_backend`, `usable(env)` returning `None` or a reason, and optionally
`engine` and `applies(env)`); with `device="auto"`, an `applies` or `usable` that raises counts as that
rung failing and the next one is tried. When torch sees no GPU although one seems present, the reason (a
torch build for the other vendor or a CPU-only build, `*_VISIBLE_DEVICES` hiding it, missing device
permissions, a broken torch install) is detected from the device nodes and torch's build information,
logged once, and given in `fallback_reason`, in the error a GPU `device` raises and in
`backend_info()["gpu_problem"]`. From 0.2.8, `dedup(exact=True)`, `dedup(blocking=...)` and `connected_pairs` do
the same with `device="auto"`: when the work reaches `gpu_threshold` and no GPU is usable, the CPU runs the check,
that reason is logged (once, shared with `fit`), and `info["check_fallback_code"]` is `"no_gpu"`, with the reason in
`info["check_fallback_reason"]`. On a machine without a GPU they report it too, and log nothing. Before, only
`info["check_device"]` told.

The NVIDIA rungs are tested with simulated environments only; the AMD rungs and `native-stock`
run on an RX 9060 XT in the GPU tests.

### Several processes

Start worker processes with `spawn` or `forkserver`, not with `fork`, which is Python's default on Linux up to 3.13
(for example `ProcessPoolExecutor(mp_context=multiprocessing.get_context("spawn"))`).

With `fork`:

- **CPU: a call can hang, without an error.** It happens when the parent process has already made a large CPU call and
  the forked process makes one too. `fit`, `dedup`, `nearest_centroids` and an assigner's `assign` all hung in our
  tests. For `fit`, large means `n × k × d` above 2e8; smaller fits run faiss on one thread and did not hang. The cause is in
  faiss's threads: `faiss.knn` alone hangs the same way (seen with faiss-cpu 1.16.1 on Linux).
- **GPU: a forked process cannot use the GPU once its parent has.** With `device="gpu"`, torch's `RuntimeError` is
  raised. With `device="auto"`, large `fit` and `dedup` calls ran on the CPU, with `fallback_code="gpu_error"`.

## Benchmarks

[BENCHMARKS.md](https://github.com/ogaude/emeans-core/blob/main/BENCHMARKS.md): dedup on 100k and 1M
synthetic vectors (CPU, GPU, three precisions), recall against the exact rule for 0 to 2 neighbouring
clusters, CPU against GPU fit times, first-call cost, threads, the small-input seeding defaults, k-means++ by pools,
`dedup`'s exact and components modes, and the first-fit cost of GPU selection, each with its platform
manifest. All tables but the GPU selection one were recorded on 2026-12-15 with faiss-cpu 1.16.1, emeans-rocm
0.2.16 and the code that follows emeans-core 0.2.8, with k-means++ by pools; GPU selection dates from 2026-12-11
(0.2.6, faiss-cpu 1.16.0). The backend, modes and
selection workloads were run three times, and their tables show the last run: the figures quoted above from
them are medians of the three. The earlier runs (emeans-langchain's, on the code that
moved here, those of emeans-core 0.1.0, 0.2.0 and 0.2.6, and those of 2026-12-14, before k-means++ by pools) stay
in `benchmarks/results/`, and the file says
which runs each table comes from.

## Bug reports

Please include the sanitised platform manifest:

```bash
python -m emeans_core.env --alias my-machine
```

It replaces the hostname, username and home directory in every field, identifies the host only by
the alias you give (`--alias` or `EMEANS_HOST_ALIAS`), and reads environment variables from a short
allowlist only (thread counts, visible devices, the ROCm GFX override, PyTorch allocator settings).

## License

MIT. e-means comes from faiss (MIT, Meta Platforms) and, optionally, emeans-rocm (MIT); see
[THIRD_PARTY_NOTICES.md](https://github.com/ogaude/emeans-core/blob/main/THIRD_PARTY_NOTICES.md).
