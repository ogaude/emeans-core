# emeans-core API reference

Every public name of `emeans_core` (its `__all__`), with its signature, parameters, results and
errors. The [README](README.md) explains how the duplicate check works, how backends and
precision are chosen, and gives worked examples; this file is the reference.

The public API is `emeans_core.__all__`, plus the `emeans_core.env` and `emeans_core.cache`
modules. Modules whose name starts with an underscore are private. Versioning is semantic; while
in 0.x a breaking change bumps the minor version, so integrations pin `emeans-core>=0.2,<0.3`
(or a later 0.2 release as the floor, for names marked as new in it).
`tests/test_api_doc.py` checks that every public name is documented here, that each signature
below matches the code, and that the run report lists every key.

Contents:

- [Device names](#device-names): `"cpu"`, `"auto"`, `"gpu"`, `"rocm"`, `"cuda"`
- [Duplicate checks](#duplicate-checks): `dedup`, `DedupReport`, `DuplicateDrop`,
  `ReferenceVectors`, `match_external`, `ExternalMatches`, `connected_pairs`, `PairGroups`, `find_probes`
- [Clustering](#clustering): `fit`, `FitOutput`, [run report](#run-report), `GpuMemoryError`,
  `nearest_centroids`, `make_assigner`, `Assigner`
- [GPU selection](#gpu-selection): `select_backend`, `Backend`, `default_rungs`, `GpuRung`,
  `EnvInfo`, `detect_environment`, `clear_probe_cache`, `fp32_matmul_reduced`, `DEFAULT_GPU_THRESHOLD`
- [Vectors and blocks](#vectors-and-blocks): `prepare`, `l2_normalize`, `as_matrix`, `clamp_k`,
  `BlockSimilarities`
- [Utilities](#utilities): `EmbeddingCache`, `backend_info`, `collect_env`, `warn_once`,
  `reset_backend_cache`, `__version__`, the `emeans_core.env` module

Conventions: vectors are `(n, d)` array-likes, converted to float32, except for `fit`, which takes
a 2-D numpy array. Duplicate similarities are FP32 cosine similarities of L2-normalised copies, or with
`unit_rows=True` of the rows as given, already of unit norm
(`BlockSimilarities` computes raw inner products of what it is given). Errors are `ValueError` for
bad arguments (Python's own `TypeError` or `AttributeError` for inputs of the wrong type, such as
scalar entries in `as_matrix` or a list given to `fit`) and `RuntimeError` for a GPU that was
required but is not usable, or (its subclass `GpuMemoryError`, opt-in) has too little free memory.

## Device names

Wherever a function takes `device`:

| Name | Meaning |
|---|---|
| `"cpu"` | The CPU |
| `"auto"` | A GPU when the work reaches `gpu_threshold` and one is usable, otherwise the CPU (`fit`, `dedup`, `connected_pairs`, `select_backend`) |
| `"gpu"` | Any GPU torch sees: AMD through ROCm or NVIDIA through CUDA |
| `"rocm"` | An AMD GPU through ROCm; another GPU counts as no usable GPU (the error says why) |
| `"cuda"` | In 0.2, any GPU, as in torch, whose ROCm builds also call an AMD GPU `"cuda"`. On an AMD GPU it is deprecated: it still works, with one `FutureWarning` per process. From 0.3 it means an NVIDIA GPU only |

"A GPU device" below means `"gpu"`, `"rocm"` or `"cuda"`. An Intel GPU (torch's `"xpu"`) is not
supported and counts as no GPU: `"auto"` uses the CPU, a GPU device raises unless
`cpu_fallback=True`. NVIDIA GPUs go through upstream faiss e-means and are not tested on
real hardware here (see the README).

## Duplicate checks

### `dedup`

```python
dedup(x, *, threshold=0.92, keep="first", lengths=None, num_clusters=None, max_cluster_size=4096, neighbor_clusters=2, reference=None, external=None, normalize=True, device="auto", precision="fp32", nepochs=None, init="auto", seed=1234, deterministic=False, gpu_threshold=1e6, block_size=1024, cpu_fallback=None, unused_threshold=None, backend=None, gpu_memory_fraction=1.0, gpu_memory_strict=False, tie_break="probe", ids=None, exact=False, cluster_size=None, blocking=None, grouping="leader", types=None, unit_rows=False)
```

Near-duplicate rows of an `(n, d)` embedding matrix. Returns a [`DedupReport`](#dedupreport).

Rows are visited in keep order. With the default `grouping="leader"`, a row drops when its
similarity to an earlier *kept* row, or to a `reference` vector, is at least `threshold` (up to
FP32 rounding: `threshold - 1e-6`), so every drop is a real pair and there are no chains.
e-means splits the rows into clusters (blocking), and each row is compared within its own
cluster and its `neighbor_clusters` nearest others. Inputs of at most `max_cluster_size` rows
(with no `num_clusters`, `cluster_size` or `blocking`) are compared exactly, without clustering.
See the README's "How the duplicate check works" for recall and cost.

| Parameter | Default | Meaning |
|---|---|---|
| `x` | | `(n, d)` array-like of embeddings; NaN or infinite values raise |
| `threshold` | `0.92` | Cosine similarity at or above which two rows are duplicates, in `[-1, 1]`. From 0.2.4, similarities within the rounding bound of an FP32 product (4.8e-5 at 768 dimensions) are computed again in float64. Rows match from `threshold - 1e-6`. From 0.2.6, identical rows match at any `threshold`: above 0.999998, that margin grows for the whole batch if a row's copy would miss it (by less than 1e-6 on every row measured). A copy's score can then be up to about 2e-6 below 1, so below `threshold` |
| `keep` | `"first"` | `"first"`: keep order is the input order. `"longest"`: longest first (needs `lengths`), ties by index |
| `lengths` | `None` | Text length of each row, for `keep="longest"` |
| `num_clusters` | `None` | Blocking clusters (>= 1; values above `n` are cut to `n`, with a warning once per process). `None`: `round(sqrt(n))`, or no clustering when `n <= max_cluster_size` |
| `max_cluster_size` | `4096` | Clusters larger than this are split again with e-means (up to 4 rounds); also the size up to which no clustering runs |
| `neighbor_clusters` | `2` | Extra nearest clusters searched for each row (0: own cluster only): the nearest ones other than its own, which counts even when another centroid is nearer. Clamped to `k - 1` without an error (`info["neighbor_clusters"]` gives the value used) |
| `reference` | `None` | [`ReferenceVectors`](#referencevectors) already indexed: rows similar to one drop against it. Each reference row is placed in its nearest cluster (by cosine, or by L2 with `normalize=False`) and compared with the rows that probe that cluster; from 0.2.10 on the GPU when the rows' clusters came from it (else, and with `normalize=False`, on the CPU). From 0.2.10 a reference row and an identical row get the same clusters, on any device, by cosine (see `nearest_centroids`): before, a reference copy of a row whose nearest clusters were within FP32 rounding of each other could land in a cluster the row was not compared in |
| `external` | `None` | [`ExternalMatches`](#externalmatches) (from `match_external`): those rows drop first and are not compared with the batch |
| `normalize` | `True` | Cluster L2-normalised rows (`False`: raw rows, Euclidean). Duplicate scores use normalised FP32 copies (the rows themselves with `unit_rows=True`), so all-zero rows raise either way (unlike `prepare(normalize=False)`). With `normalize=False`, `reference` rows get their own cluster by L2 distance between their raw vectors and the centroids |
| `device` | `"auto"` | Where clustering trains: `"cpu"`, `"auto"` (a GPU when `n * k >= gpu_threshold` and one is usable) or a [GPU device](#device-names) |
| `precision` | `"fp32"` | GPU training precision: `"fp32"`, `"bf16"`, `"fp16"`, `"bf16-centered"`. The CPU always trains in FP32. Duplicate decisions use FP32 similarities, computed again in float64 near `threshold` |
| `nepochs` | `None` | e-means passes, a positive number, can be fractional (see `fit`); `None`: 20 when `n * k <= 1e7`, else 5 |
| `init` | `"auto"` | `"k-means++"`, `"sample"` (e-means' seeded rows) or `"auto"` (k-means++ when `n * k <= 1e7`). From 0.2.9 and `n * k = 5e5`, k-means++ draws its candidates by pools: the same law, faster, but other rows for a seed than 0.2.8 and earlier. k-means++ runs on the CPU, also for a GPU fit, where it can take most of the time: see "Backends, precision and determinism" in README.md |
| `seed` | `1234` | e-means seed |
| `deterministic` | `False` | On a GPU, request PyTorch deterministic algorithms while training |
| `gpu_threshold` | `1e6` | With `device="auto"`, a GPU is considered only when the work (`n * k`; `n * n` with `exact=True`) reaches it |
| `block_size` | `1024` | Rows compared per matrix product in the leader check (at least 4096 on a GPU; `grouping="components"` sizes its batches itself and ignores it); bounds peak memory, not which rows drop; scores can differ in their last bits, and with them which of two equally similar kept rows is reported (leader grouping only) |
| `cpu_fallback` | `None` | Whether clustering may run on the CPU when the GPU is missing or fails; `None`: only with `device="auto"`. With `exact=True` or `blocking=`, whether a GPU device may run the check on the CPU when no GPU of that kind is usable. Always: whether a duplicate check or neighbour-cluster lookup over the memory budget goes to the CPU (see `gpu_memory_fraction`). The lookup of a given `blocking` and of `reference` rows is the exception (from 0.2.10): over the budget or failing on the GPU, it runs on the CPU alone, whatever `cpu_fallback` and `gpu_memory_strict` say, and is reported in `neighbor_device` and `neighbor_fallback_reason` only |
| `unused_threshold` | `None` | e-means' revival threshold in `[0, 1)`; `None`: 0.1, or 0 when `d <= 2` |
| `backend` | `None` | A [`Backend`](#backend) from `select_backend` for every clustering run; `None`: chosen per run |
| `gpu_memory_fraction` | `1.0` | Share of the free GPU memory a clustering run (see `fit`) may need, in `(0, 1]`. From 0.2.2 it also applies to the duplicate check and its neighbour-cluster lookup, with any engine: a step that needs more goes to the CPU if `cpu_fallback` allows it, otherwise runs on the GPU anyway (or raises, see `gpu_memory_strict`); not the lookup of a given `blocking` or of `reference` rows (see `cpu_fallback`) |
| `gpu_memory_strict` | `False` | New in 0.2.1. `True`: a clustering run (a re-split included) or, from 0.2.2, a duplicate check or neighbour-cluster lookup that needs more than that and may not use the CPU raises [`GpuMemoryError`](#gpumemoryerror) instead of running anyway. The check comes after clustering, so it can raise once clustering is done. A check or lookup that fails once started still falls back to the CPU, except a check during which the host ran out of memory (`MemoryError`). The lookup of a given `blocking` or of `reference` rows never raises here (see `cpu_fallback`) |
| `tie_break` | `"probe"` | Which kept row a duplicate is reported against when several are exactly as similar: `"probe"` the one in the row's nearest probed cluster, then the earliest; `"index"` the earliest in keep order, reference rows first. Which rows drop never changes (leader grouping only) |
| `ids` | `None` | One id per row; errors then name ids instead of row indexes |
| `exact` | `False` | Compare every pair, whatever the size (no clustering; `n * n` similarities in blocks) |
| `cluster_size` | `None` | Target rows per blocking cluster: `num_clusters = round(n / cluster_size)`, at least 1 |
| `blocking` | `None` | Precomputed `(labels, centroids)`: each row's cluster id in `[0, k)` and the `(k, d)` centroids, in the space clustering would use (normalised rows unless `normalize=False`). e-means and re-splitting are skipped. Neighbour clusters are found by cosine: the normalised rows (or, with `unit_rows=True`, the given rows) against the centroids divided by their norms here (all-zero ones stay zero), even with `normalize=False`. To get these clusters, use [`find_probes`](#find_probes)`(x, labels, centroids, neighbor_clusters, unit_rows=unit_rows)`, with `device="gpu"` when `info["neighbor_device"]` is `"gpu"`: from 0.2.10, `dedup` looks these clusters up on the device of its check, or on the CPU when that GPU lookup is over the memory budget or fails (before, always on the CPU). `reference` rows are then placed in their cluster on the same device. From 0.2.10 this lookup ranks clusters alike on every device and path (see `nearest_centroids`), so `find_probes` on either device gives the clusters compared, and a reference copy of a row lands in a cluster the row is compared in. With `nearest_centroids`, which takes centroids as given: convert the centroids with `np.ascontiguousarray(centroids, dtype=np.float32)` first, divide them by `np.where(norms > 0, norms, 1)`, with `norms = np.linalg.norm(centroids, axis=1, keepdims=True)` of the float32 centroids (from 0.2.7, those whose norm overflows or is at most 1e-12 are instead normalised with `l2_normalize(centroids, zero_rows="keep")`), normalise the rows as `l2_normalize(np.ascontiguousarray(x, dtype=np.float32))` (with `unit_rows=True`, take them as given), ask for `m + 1` clusters, with `m = min(neighbor_clusters, k - 1)`, on the device of `info["neighbor_device"]`, and keep the row's own label first, then only the first `m` of the others, in order (the row's own cluster is not always among the nearest) |
| `grouping` | `"leader"` | `"leader"`: the rule above. `"components"`: every pair at or above `threshold` within the blocking joins one group, which keeps its earliest row in keep order (a reference row first); groups are transitive |
| `types` | `None` | One type per row (compared as strings): rows are only compared with rows and references of the same type. Clustering still uses every row; with `reference`, the references need `types` too |
| `unit_rows` | `False` | New in 0.2.6. `True`: the rows (and `reference` vectors) are already of unit norm: checked (float64 norms within 1e-6 of 1, else `ValueError` naming the rows, before clustering) and used as given, bits unchanged. Independent of `normalize`, which only chooses what the clustering sees. Similarities are then inner products of the given rows, which can differ from cosines by about 2e-6: between candidates that close, the one of larger norm can be reported, even over an exact copy. Exact copies match at any `threshold` (see `threshold`), and score down to about 1 - 2e-6. Rows from `l2_normalize` with its default `method` and `dtype` give the default's results bit for bit, with `normalize=True`. Rows read back from float16 or bfloat16 stores may be rejected: leave `False` for them |

`exact`, `blocking` and `num_clusters`/`cluster_size` are alternatives: give at most one of them.

Where the check runs: after clustering, on the device clustering used. With `exact=True` or
`blocking=` (no clustering), on the GPU with a GPU device, a GPU `backend`, or `device="auto"`
when a GPU is usable and the work (`n * n`, or `n * k` for `blocking`) reaches `gpu_threshold`. When the
work reaches it and no GPU is usable, the CPU runs the check, reported from 0.2.8 as `"no_gpu"` in
`info["check_fallback_code"]`, with one warning per process when a GPU seems present but cannot be used.
An input compared exactly only because it is small (at most `max_cluster_size` rows, without
`exact=True`), or a single cluster of at most `max_cluster_size` rows, is compared on the CPU,
faster at that size than starting a GPU. A GPU device is still checked for it: without a usable
GPU of that kind it raises unless `cpu_fallback=True`, and with `cpu_fallback=True` nothing is
reported, since the check was going to run on the CPU anyway (in 0.1 the device was ignored). A single cluster
larger than `max_cluster_size` is re-split by e-means, which follows `device`. A GPU check that fails once
started, or whose neighbour-cluster lookup fails, is done on the CPU (after a failed check the same rows drop, but scores can
differ in their last bits, and with them which of two equally similar kept rows is reported; after a failed lookup, nearly
tied neighbour clusters could differ before 0.2.10; from 0.2.4, the host running
out of memory during the check raises `MemoryError` instead, once the GPU memory is released), reported in
`info["check_fallback_code"]` and `info["check_fallback_reason"]`, as is one over the memory budget. The memory the check
reserved on the GPU is returned to the driver when it ends, except the workspace torch keeps for matrix products (80 MiB
measured on ROCm, 112 MiB when the clustering ran there too). A
given `backend` takes precedence over `device`: with `exact=True` or `blocking=`, its kind
decides where the check runs; clustering runs check where clustering ran; small inputs and a single
small cluster stay on the CPU whatever the backend, and the small-input check of a GPU `device` is
skipped.

Raises `ValueError` for: a threshold outside `[-1, 1]`; `max_cluster_size`, `block_size` or
`cluster_size` below 1; `num_clusters` below 1; negative `neighbor_clusters`; an unknown `keep`,
`device`, `precision`, `init`, `tie_break` or `grouping`; `keep="longest"` without `lengths`;
`gpu_memory_fraction` outside `(0, 1]`; `unused_threshold` outside `[0, 1)`; a `nepochs` that is
not positive and finite (checked only when clustering runs); both `num_clusters`
and `cluster_size`, or more than one of `exact`, `blocking` and a cluster count; a `reference`
that is not `ReferenceVectors`, or an `external` that is not `ExternalMatches`; a matrix that is not 2-D, NaN or infinite values, or all-zero
rows, or rows off unit norm with `unit_rows=True`, in `x` or the references (naming rows or `ids`); `ids`, `lengths`, `types` or `external` of
the wrong length; reference vectors and `ids` of different lengths; reference `types` and `ids` of
different lengths (checked when `types` is given); `types` with a non-empty `reference` that has no `types`; reference vectors of another dimension; a malformed `blocking`. `RuntimeError` for
a GPU device when no GPU of that kind is usable, or, when clustering runs, no GPU rung passes its probe, and
`cpu_fallback` is not `True`, with the reason (for example a torch build for the other vendor, a
GPU torch reports but cannot start, or an NVIDIA GPU with `device="rocm"`). A GPU clustering run
that fails when the CPU is not allowed (see `cpu_fallback`) raises its own error, as in `fit`, and
`GpuMemoryError` with `gpu_memory_strict=True` when its memory estimate, or that of the duplicate
check or its lookup (with clustering), is over budget. `MemoryError` when the host runs out of memory during a GPU
check.

An empty `(0, d)` `x` returns an empty report. Only the checks of the scalar ranges and names, the
types of `reference` and `external`, the alternatives rule and the length of `ids` run before that:
`blocking`, `types`, `lengths` and `keep="longest"` without `lengths` are not checked for an empty
input. A flat empty sequence such as `[]` is not 2-D and raises.

### `DedupReport`

What a check keeps and drops (a dataclass).

| Field | Meaning |
|---|---|
| `kept` | Indexes of the kept rows, in input order |
| `drops` | [`DuplicateDrop`](#duplicatedrop) for each dropped row, by index |
| `cluster_ids` | Each row's blocking cluster: the given labels with `blocking=`, all 0 when no clustering ran |
| `num_clusters` | Number of blocking clusters: `k` with `blocking=`, 1 when no clustering ran, 0 for an empty input |
| `backend` | Where clustering ran: `"cpu"`, `"gpu"`, or `"none"` (no clustering) |
| `info` | The run report: the [clustering run report](#run-report) when clustering ran, plus the keys below. It describes the first clustering run; if only a re-split fell back to the CPU, `fallback_code` and `fallback_reason` are the re-split's and the other keys still the first run's. From 0.2.7, a re-split that could not divide its cluster (a pile of identical rows) counts too; before, its fallback was left out, and with `num_clusters=1` so was the whole run, with `backend="none"` |

`info` keys of `dedup`:

| Key | When | Value |
|---|---|---|
| `check_device` | always | `"cpu"` or `"gpu"`: where the duplicate check ran |
| `grouping` | always | `"leader"` or `"components"` |
| `neighbor_clusters` | always | Extra clusters actually searched per row: the parameter, at most `k - 1` (0 for an exact comparison or a single cluster) |
| `exact` | the input was compared as one block (`exact=True`, or a small input) | `True`; there is then no clustering report |
| `resplits` | the input was split into clusters (a single cluster included), or `blocking=` | Clusters split again because they were larger than `max_cluster_size` (0 for a given blocking) |
| `blocking` | `blocking=` | `"given"` |
| `neighbor_device` | `blocking=` | New in 0.2.10. `"cpu"` or `"gpu"`: where the neighbour clusters were looked up (where they would be, when no lookup is needed: a single cluster or `neighbor_clusters=0`). The check's device, unless that GPU lookup was over the memory budget or failed: then the CPU looked them up, without moving the check (`check_device` keeps the check's own device) |
| `neighbor_fallback_reason` | a GPU lookup of the neighbour clusters (`blocking=`) or of the `reference` rows ran on the CPU | New in 0.2.10. A sentence explaining it |
| `types` | `types=` | Number of distinct types |
| `check_fallback_code` | the CPU ran a check meant for the GPU | New in 0.2.2. `"no_gpu"` (a GPU device with `cpu_fallback=True` found no usable GPU of that kind; from 0.2.8 also `device="auto"` with `exact=True`, `blocking=` or `connected_pairs`, when the work reaches `gpu_threshold` and no GPU is usable), `"gpu_memory"` (the GPU check or, with clustering, its neighbour-cluster lookup was over the memory budget, or ran out of memory), `"host_memory"` (new in 0.2.4: the host ran out of memory during the lookup, which the CPU did with less), `"gpu_error"` (it raised another error) |
| `check_fallback_reason` | with `check_fallback_code` | A sentence explaining it |

### `DuplicateDrop`

One dropped row (a frozen dataclass).

| Field | Meaning |
|---|---|
| `index` | Index of the dropped row in `x` |
| `score` | FP32 cosine similarity to the absorber (with `unit_rows=True`, the inner product of the given rows). With `grouping="components"`: the row's highest similarity to any member of its group |
| `kept_index` | Index of the kept row that absorbs it, or `None` for a reference or external match |
| `reference_id` | Id of the reference vector (converted with `str`) or of the external match (as given) that absorbs it, or `None` for an in-batch match |

### `ReferenceVectors`

```python
ReferenceVectors(vectors, ids, types=None)
```

Vectors already indexed, to check new rows against (incremental ingestion). `vectors` is an
`(m, d)` array-like from the same embedding model as the rows; `ids` has one id per vector,
reported as the absorber; `types` (optional) is one type per vector, for `dedup(types=...)`.
`matrix()` returns the vectors as a float32 matrix; it raises `ValueError` when the vector and
id counts differ, or for mixed dimensions and NaN or infinite values (`dedup` calls it).

### `match_external`

```python
match_external(x, candidates, candidate_ids, threshold, *, unit_rows=False)
```

Compares each row with its own external candidates (typically the vectors a vector store
returned for it), by FP32 cosine similarity. Row `i` matches when its best similarity to
`candidates[i]` (an `(m_i, d)` matrix, possibly empty) is at least `threshold - 1e-6`; ties go to
the earlier candidate. From 0.2.4, similarities near the threshold are computed again in float64, as in `dedup`; from 0.2.6, exact copies match at any `threshold`, as there. `x` holds raw finite rows, normalised here (with `unit_rows=True`, rows and candidates already of unit norm are checked and used as given, and similarities are their inner products, with the limits given for `unit_rows` in [`dedup`](#dedup): new in 0.2.6). Returns
[`ExternalMatches`](#externalmatches), to pass to `dedup(external=...)`. Raises `ValueError` for
a `threshold` outside [-1, 1] (from 0.2.6), when the row, candidate-set and id-set counts differ, when a row's candidates and ids differ in count (rows without candidates are not checked),
when a candidate's dimension differs, for NaN or infinite values in rows or candidate vectors,
for all-zero rows or candidate vectors, and, with `unit_rows=True`, for rows or candidate vectors off unit
norm (float64 norm more than 1e-6 from 1).

### `ExternalMatches`

Rows already matched outside the batch (a frozen dataclass): `matched` (`(n,)` booleans),
`scores` (`(n,)` float32 cosine similarity to the matched entry, or with `unit_rows=True` the inner product of the given vectors; 0 where unmatched) and `ids` (the
matched entry's id per row, `None` where unmatched). `dedup` drops these rows first, with these
scores and ids, and does not compare them with the batch.

### `connected_pairs`

```python
connected_pairs(
    x, threshold, *, blocking=None, neighbor_clusters=2, neighbor_precision="fp32", types=None,
    list_pairs_up_to=0, zero_rows="raise", device="auto", gpu_threshold=1e6, cpu_fallback=None,
    gpu_memory_fraction=1.0, gpu_memory_strict=False, ids=None, unit_rows=False
)
```

New in 0.2.4. Groups the rows connected by pairs whose FP32 cosine similarity is at least `threshold`, and
returns [`PairGroups`](#pairgroups): the groups, each row's highest and lowest similarity, and optionally the
pairs. Nothing is dropped. The groups follow the rule of `dedup(grouping="components")`, with two differences:
the threshold has no tolerance (`dedup` accepts pairs down to `threshold - 1e-6`), and without `blocking`
every pair is compared (`dedup` clusters inputs above `max_cluster_size` rows). They are transitive:
in a chain a ~ b ~ c, a and c share a group even when they are not similar.

| Parameter | Default | Meaning |
|---|---|---|
| `x` | | `(n, d)` embeddings, normalised here unless `unit_rows=True`. Rows normalised before change in the last bits when normalised again (see `l2_normalize`), which can change a row's neighbour clusters where two are near-tied: pass the raw rows, or the unit rows with `unit_rows=True` |
| `threshold` | | Used as given, without `dedup`'s tolerance of 1e-6. Similarities near it (within 2e-5, or the rounding bound of an FP32 product when that is more: 4.8e-5 at 768 dimensions, 1.9e-4 at 3,072) are computed again in float64, so identical rows reach 1 |
| `blocking` | `None` | `(labels, centroids)`, for example from `fit`: rows are compared within their cluster and their nearest other clusters. `None` compares every pair. Neighbour clusters are found by cosine: the normalised rows (or, with `unit_rows=True`, the given rows) against the centroids divided by their norms here (all-zero ones stay zero). To get these clusters, use [`find_probes`](#find_probes)`(x, labels, centroids, neighbor_clusters, unit_rows=unit_rows, zero_rows=zero_rows, precision=neighbor_precision)` on the same device as `connected_pairs` (on the CPU, leave `precision` out). With `nearest_centroids`, which takes centroids as given: convert the centroids with `np.ascontiguousarray(centroids, dtype=np.float32)` first, divide them by `np.where(norms > 0, norms, 1)`, with `norms = np.linalg.norm(centroids, axis=1, keepdims=True)` of the float32 centroids (from 0.2.7, those whose norm overflows or is at most 1e-12 are instead normalised with `l2_normalize(centroids, zero_rows="keep")`), normalise the rows as `l2_normalize(np.ascontiguousarray(x, dtype=np.float32), zero_rows=zero_rows)` (with `unit_rows=True`, take them as given), ask for `m + 1` clusters, with `m = min(neighbor_clusters, k - 1)`, on the same device as `connected_pairs` and with `precision=neighbor_precision` on a GPU (the CPU only takes `"fp32"`), and keep the row's own label first, then only the first `m` of the others, in order (the row's own cluster is not always among the nearest) |
| `neighbor_clusters` | `2` | How many other clusters, with `blocking`: a row's own cluster (its label), plus the nearest clusters other than it. Clamped to `k - 1` without an error (`info["neighbor_clusters"]` gives the value used) |
| `neighbor_precision` | `"fp32"` | `"fp16"` finds them in float16 on the GPU (near-ties may swap). The CPU always uses FP32. On ROCm with Triton, for up to 3 neighbour clusters on large inputs, both values take `nearest_centroids`'s certified path (exact ranking at float16 cost) |
| `types` | `None` | One value per row, compared as strings: only rows of the same type are compared |
| `list_pairs_up_to` | `0` | List the pairs of groups of at most this many rows. `None` lists every pair: their number can grow with the square of a group's size, and so does the memory |
| `zero_rows` | `"raise"` | `"keep"`: all-zero rows are compared with nothing, instead of raising |
| `device`, `gpu_threshold`, `cpu_fallback`, `gpu_memory_fraction`, `gpu_memory_strict` | as in `dedup` | As for the duplicate check of `dedup`. With `"auto"` the work is `n * k` with `blocking`, else `n * n` |
| `ids` | `None` | One id per row, named in errors |
| `unit_rows` | `False` | New in 0.2.6. `True`: the rows are already of unit norm (for example from `l2_normalize`); they are checked (norms computed in float64 must be within 1e-6 of 1, else `ValueError` naming the rows) and used as given, so their bits and neighbour clusters are those of the caller. Similarities are then inner products of the given rows (they can differ from cosines by about 2e-6), except that those computed again in float64 near `threshold` are cosines, so identical rows reach 1 there. Between pairs whose similarities are that close (about 2e-6), which one is `highest` or `partner` can depend on the norms; which pairs join does not. Rows read back from float16 or bfloat16 stores may be rejected: leave `False` for them |

Without listed pairs, or with a fixed `list_pairs_up_to`, memory follows the number of rows (times the
clusters each is compared in), however many pairs there are, plus one block of at most about 17 million similarities (64 MB) and
the masks of a part of it (about 50 MB on the CPU). Since 0.2.5 a part of the block where most cells are similar pairs, such as a pile of
near-identical rows, is reduced where it lies instead of being read pair by pair (0.2.4 took 1 to 2 GB there). Time follows the number of
pairs compared: a large pile of near-identical rows costs every pair of its rows. Pairs that near the threshold take longer, unless their rows are identical. Similarities can differ in the last bits between the CPU and the GPU, and with them which
of two equally similar rows is `partner`. Which of the compared pairs reach the threshold does not depend on the device. With `blocking`, the
neighbouring clusters can: when two clusters are equally near to a row, up to rounding, the CPU and the GPU can pick different ones, and
compare different pairs, with `neighbor_precision="fp16"` (from 0.2.10 FP32 lookups pick the same ones on both).

From 0.2.9, on the CPU, a call without `blocking` and `types` on at least 10,000 rows of more than 384 dimensions first compares the
rows on 192 leading directions of the data plus the norm of the rest. This gives an upper bound of each similarity, and only pairs whose
bound reaches the threshold are computed in full, so no pair is missed. It is tried on a sample first, and
blocks where the bound leaves too many pairs are compared in full. Median times on a 10-core CPU with faiss-cpu 1.16.1, text embeddings
of 768 (Cohere) and 1,024 (OpenAI) dimensions, without and with the bound:

| Rows | `threshold` | Cohere | OpenAI |
|---|---|---|---|
| 10,000 | 0.92 | 0.23 s, 0.13 s | 0.31 s, 0.18 s |
| 20,000 | 0.92 | 0.81 s, 0.35 s | 0.96 s, 0.40 s |
| 50,000 | 0.92 | 4.5 s, 1.6 s | 5.3 s, 1.5 s |
| 50,000 | 0.88 | 4.6 s, 2.7 s | not measured |
| 50,000 | 0.85 | 4.6 s, 4.8 s | not measured |
| 10,000 | 0.85 | 0.24 s, 0.29 s | not measured |

At low thresholds on rows that resemble each other the sample turns it off. It holds 772 more bytes per row, 39 MB for 50,000 rows. Similarities can differ in their last bits from those
of the full comparison.

Raises `ValueError` for values out of range, unknown names, a matrix that is not 2-D, NaN or infinite
values, all-zero rows (unless kept), rows off unit norm with `unit_rows=True`, `ids` or `types` of the wrong length and a
malformed `blocking`; `RuntimeError`, `GpuMemoryError` and `MemoryError` as `dedup`'s check does. An empty `(0, d)` `x` gives an empty result (a GPU `device` is not checked then).

### `PairGroups`

The result of `connected_pairs` (a dataclass). Rows are indexes of `x`.

| Field | Meaning |
|---|---|
| `group` | int64, per row: the lowest row of its group (itself when nothing is similar to it) |
| `highest` | float32, per row: its highest similarity among its pairs, NaN without one |
| `partner` | int64, per row: the row that gives `highest` (the lowest one when the computed similarities are equal; rounding can give identical rows slightly different ones), -1 without one |
| `lowest` | float32, per row: its lowest similarity among its pairs (all at or above the threshold), NaN without one |
| `pair_count` | Distinct pairs at or above the threshold |
| `comparisons` | Distinct pairs of rows compared |
| `pairs` | `(i, j, similarity)` arrays of the listed pairs, `i < j`, sorted by `i` then `j`; empty when none are listed |
| `info` | `check_device`, `neighbor_clusters`, `exact`, `blocking`, `types`, `check_fallback_code` and `check_fallback_reason`, with the meanings they have [in `dedup`](#dedupreport) |

### `find_probes`

```python
find_probes(x, labels, centroids, neighbor_clusters=2, *, unit_rows=False, zero_rows="raise", device="cpu", precision="fp32")
```

New in 0.2.6. The clusters each row is compared in by `connected_pairs(blocking=(labels, centroids))`, as an
int64 `(n, m + 1)` array with `m = min(neighbor_clusters, k - 1)`: column 0 is the row's own cluster (its
label, even where another centroid is nearer), then the nearest other clusters by cosine, nearest first,
padded with the own cluster. The rows are normalised as `connected_pairs` normalises them (or, with
`unit_rows=True`, checked and used as given), and the centroids are divided by their norms (all-zero ones
stay zero), so the same arguments give the probes `connected_pairs` uses, bit for bit, on the same device.
`connected_pairs` defaults to `device="auto"`: pass the same device to both. `types` are not applied
(`connected_pairs` splits the clusters by type after this lookup).

| Parameter | Default | Meaning |
|---|---|---|
| `x` | | `(n, d)` embeddings, normalised here unless `unit_rows=True` |
| `labels` | | One cluster id per row, in `[0, k)`, as in `connected_pairs`'s `blocking` |
| `centroids` | | `(k, d)` centroids, as in `connected_pairs`'s `blocking`; divided by their norms here |
| `neighbor_clusters` | `2` | How many other clusters per row; clamped to `k - 1` without an error |
| `unit_rows` | `False` | As in `connected_pairs`: rows already of unit norm, checked (within 1e-6 of 1) and used as given |
| `zero_rows` | `"raise"` | `"keep"`: all-zero rows are kept (as in `connected_pairs`), instead of raising |
| `device` | `"cpu"` | `"cpu"` or a GPU device (`"gpu"`, `"rocm"`, `"cuda"`), as in `nearest_centroids` |
| `precision` | `"fp32"` | `"fp16"` (a GPU device only) finds the clusters in float16, as `connected_pairs`'s `neighbor_precision` |

Unlike `nearest_centroids`, a GPU lookup that fails runs on the CPU, as it does in `connected_pairs`: with
one warning per process for each kind of failure, and a record at INFO level in the `emeans_core` log each time.
With `precision="fp16"`, near-tied clusters can then differ from those of the GPU lookup (from 0.2.10 FP32 lookups
give the same ones on both). A lookup whose memory estimate exceeds the free GPU memory is still tried on
the GPU, as `connected_pairs` does with a GPU `device` and the default `cpu_fallback`. GPU memory is released afterwards.
An empty `(0, d)` `x` gives a `(0, m + 1)` result (a GPU `device` is not checked then).

Raises `ValueError` for an unknown `device`, `precision` or `zero_rows`, `"fp16"` without a GPU device, a
negative `neighbor_clusters`, a matrix that is not 2-D, NaN or infinite values, all-zero rows (unless kept),
rows off unit norm with `unit_rows=True`, and malformed labels or centroids (the `blocking` errors of
`connected_pairs`); `RuntimeError` for a GPU device when no GPU of that kind is usable.

## Clustering

### `fit`

```python
fit(x, k, *, spherical, seed=1234, device="auto", precision="fp32", nepochs=None, deterministic=False, gpu_threshold=1e6, init="auto", cpu_fallback=None, unused_threshold=None, max_points_per_centroid=None, backend=None, gpu_memory_fraction=1.0, gpu_memory_strict=False, labels="fp32", on_cpu_fallback=None)
```

e-means on prepared data (float32; unit rows when `spherical`), labelling every row. Returns a
[`FitOutput`](#fitoutput). By default, labels come from an FP32 assignment to the final centroids,
whatever `precision` training used (see `labels`).

| Parameter | Default | Meaning |
|---|---|---|
| `x` | | `(n, d)` float32 numpy array, already normalised when `spherical=True` (see `prepare`) |
| `k` | | Clusters, in `[1, n]` |
| `spherical` | | `True`: cosine geometry on unit rows; `False`: Euclidean k-means |
| `seed` | `1234` | e-means seed |
| `device` | `"auto"` | `"cpu"`, `"auto"` (a GPU when `n * k >= gpu_threshold` and one is usable) or a GPU device: `"gpu"`, `"rocm"`, `"cuda"` |
| `precision` | `"fp32"` | GPU training precision: `"fp32"`, `"bf16"`, `"fp16"`, `"bf16-centered"` (a BF16 cast centred on the first 100,000 rows). Falls back to FP32 with a warning on the CPU, and where the GPU path cannot run it (e.g. `"bf16-centered"` with `spherical=True` without emeans-rocm, or values beyond the fp16 range) |
| `nepochs` | `None` | e-means passes, a positive number; `None`: 20 when `n * k <= 1e7`, else 5. A fractional value runs its partial pass before the last one, which covers every training row (2.5: full, half, full); below 1, the only pass is partial. `info["recipe"]["epoch_rows"]` lists the rows of each pass |
| `deterministic` | `False` | On a GPU, request PyTorch deterministic algorithms while training |
| `gpu_threshold` | `1e6` | With `device="auto"`, a GPU only when `n * k` reaches it |
| `init` | `"auto"` | `"k-means++"`, `"sample"` (e-means' seeded rows) or `"auto"` (k-means++ when `n * k <= 1e7`). From 0.2.9 and `n * k = 5e5`, k-means++ draws its candidates by pools: the same law, faster, but other rows for a seed than 0.2.8 and earlier. k-means++ runs on the CPU, also for a GPU fit, where it can take most of the time: see "Backends, precision and determinism" in README.md |
| `cpu_fallback` | `None` | Whether a GPU problem may send the run to the CPU instead of raising: the GPU run raising, a memory refusal, or (a GPU device) no usable GPU of that kind, such as an NVIDIA GPU with `"rocm"`. `None`: `True` only for `"auto"` (so `False` for a GPU device, and for `"cpu"` with a GPU `backend`). Under `"auto"`, a run without a usable GPU runs on the CPU whatever this is |
| `unused_threshold` | `None` | e-means' revival threshold in `[0, 1)`; `None`: 0.1, or 0 when `d <= 2`; 0 turns revival off |
| `max_points_per_centroid` | `None` | Train on a random subset of `max_points_per_centroid * k` rows when `n` is larger; every row is still labelled |
| `backend` | `None` | A [`Backend`](#backend) from `select_backend`. When given, `gpu_threshold` is ignored and `device` only sets the default of `cpu_fallback` |
| `gpu_memory_fraction` | `1.0` | In `(0, 1]`. When the engine can estimate training memory (emeans-rocm), a run needing (for training, fitting the `bf16-centered` centre or, unless `labels="train"`, labelling, whichever is largest) more than this share of the free GPU memory (memory torch's allocator holds unused counts as free, and a cap set with `torch.cuda.set_per_process_memory_fraction` is respected with torch 2.6 or later, a limit that was not re-checked for this release) goes to the CPU if `cpu_fallback` allows it, otherwise trains on the GPU anyway (or raises, see `gpu_memory_strict`). The estimate bounds allocated memory and torch reserves more: emeans-rocm advises 25% above it, which is `0.8` here, or 50% with its graph replay (the default on NVIDIA GPUs, opt-in on AMD ones), which is `0.66`. No check with stock faiss (no estimate) or, before emeans-rocm 0.2.12, on a `max_points_per_centroid` subset or with `precision="bf16-centered"` |
| `gpu_memory_strict` | `False` | New in 0.2.1. `True`: a run over that budget that may not use the CPU raises [`GpuMemoryError`](#gpumemoryerror) before the data is uploaded. No effect when `cpu_fallback` allows the CPU, or when there is no estimate (the run trains, with `info["memory_estimate_bytes"]` `None`) |
| `labels` | `"fp32"` | New in 0.2.2. `"fp32"`: an FP32 assignment of every row to the final centroids. `"train"`: no such pass; the labels of the last training pass, with `scores` `None`. They were taken while the centroids still moved, in the training precision, so some rows are not with their nearest final centroid: meant for choosing which rows to compare, when the pairs are checked afterwards. Needs `nepochs >= 1` and training on every row |
| `on_cpu_fallback` | `None` | New in 0.2.8. A function called with `(code, reason)` before every CPU run whose report has a `fallback_code`, instead of the warnings on the `emeans_core` logger: to log it your own way, or to refuse a slow CPU run. The two values are those of `info["fallback_code"]` and `info["fallback_reason"]` (see the [run report](#run-report) for the codes). It is called for every code, each time: `"no_gpu"` comes on every machine without a usable GPU once `n * k` reaches `gpu_threshold` (with a GPU `device` and `cpu_fallback=True`, at any size), so ignore the codes you do not want. If it raises, `fit` raises that error and the CPU run does not start. A torch install that fails to load is also still logged once per process |

Raises `ValueError` for `k` outside `[1, n]`, an unknown `device`, `precision` or `init`,
`unused_threshold` outside `[0, 1)`, `gpu_memory_fraction` outside `(0, 1]`, a
`max_points_per_centroid` that is not a positive integer, a `nepochs` that is not positive and finite, an unknown `labels`, `labels="train"` with
`nepochs` below 1 or a `max_points_per_centroid` subset smaller than `n` (some rows would have no
label), or NaN or infinite values in `x` (naming the first rows). `RuntimeError` for a GPU device without a usable GPU of that kind, or
when no GPU rung passes its probe, when `cpu_fallback` is not `True`. `GpuMemoryError` with
`gpu_memory_strict=True` (above). A GPU run that fails when the CPU is not allowed raises its own error.
`TypeError` for an `on_cpu_fallback` that is not callable.

### `FitOutput`

Result of one clustering run (a frozen dataclass).

| Field | Meaning |
|---|---|
| `centroids` | FP32 centroids, `(k, d)` |
| `labels` | int64 cluster id of each row, `(n,)`: the nearest centroid from an FP32 assignment, or with `labels="train"` the row's cluster in the last training pass |
| `backend` | `"cpu"` or `"gpu"`: where training ran |
| `precision` | Precision training ran in (always `"fp32"` on the CPU) |
| `info` | The [run report](#run-report) |
| `scores` | float32 score of each row against its centroid, from the same assignment as `labels`: inner product when `spherical=True` (the cosine similarity for unit rows), otherwise squared Euclidean distance, `(n,)`. `None` with `labels="train"` |

### Run report

`FitOutput.info` has every key below on every run (`None` when a value does not apply).
`DedupReport.info` adds [its own keys](#dedupreport). Values read from e-means that are missing or
of an unexpected type in another engine version are `None` rather than an error.

| Key | Value |
|---|---|
| `backend_detail` | `"cpu"`, or the GPU kernel family that ran: `"gpu-triton"`, `"gpu-pytorch"`, `"gpu-cute"` (`"gpu-<label>"` for another engine label, `"gpu"` without one) |
| `device_name` | `"cpu"`, or the GPU name torch reports |
| `engine` | Engine and version, e.g. `"faiss-cpu 1.16.1 NumpyEmeans"`, `"emeans-rocm 0.2.11"` |
| `assignment_backend` | e-means' own label for the assignment code (`"faiss"` on the CPU) |
| `init` | `"k-means++"` or `"sample"` |
| `nepochs`, `batch_size`, `alpha0`, `n_splits`, `imbalance` | e-means' recipe and final statistics |
| `recipe` | e-means' full recipe (a dict) |
| `unused_threshold` | The revival threshold used |
| `n_train` | Rows trained on (`n`, or the `max_points_per_centroid` subset) |
| `train_ns`, `transfer_ns`, `assign_ns` | Training, host-to-GPU copy (GPU only) and labelling times, in nanoseconds (`assign_ns` is 0 with `labels="train"`) |
| `labels` | Which labels the run returned: `"fp32"` or `"train"` (`fit`'s `labels`; always `"fp32"` in `dedup`) |
| `faiss_version`, `torch_version`, `emeans_rocm_version` | Versions involved (`torch_version` on GPU runs only; `emeans_rocm_version` only when emeans-rocm ran) |
| `rung` | GPU runs: the rung of the GPU ladder that ran (e.g. `"rocm-triton"`, `"native"`) |
| `selection_note` | GPU runs: set when the stock faiss engine ran because the emeans-rocm rungs failed, or a native rung ran because `rocm-triton` failed its probe on ROCm; else `None` |
| `hint` | New in 0.2.3. GPU runs: what to install when an AMD GPU ran a native rung because emeans-rocm is missing or outside the supported range (or to restart the process, when it was installed since); else `None` |
| `memory_estimate_bytes` | The GPU memory the run needs: the largest of training (the engine's estimate), fitting the `bf16-centered` centre and labelling the rows (not with `labels="train"`) (emeans-rocm only; `None` with stock faiss, when no GPU was tried, when the estimate failed, or, before emeans-rocm 0.2.12, on a `max_points_per_centroid` subset or with `precision="bf16-centered"`) |
| `fallback_code` | `None`, or why a run that could use a GPU ran on the CPU: `"no_gpu"` (no usable GPU, none of the kind `device` asks for, or torch missing), `"no_gpu_backend"` (a GPU is visible but no rung passed its probe), `"gpu_memory"` (the memory estimate exceeded the budget), `"gpu_error"` (the GPU run raised) |
| `fallback_reason` | A sentence explaining `fallback_code`, or `None`. For `"gpu_memory"` and `"gpu_error"`, from 0.2.7 a warning on the `emeans_core` logger also says why before each CPU run, unless `fit` has an `on_cpu_fallback` (in `dedup`, the first one of each code in a call; its other re-splits log at INFO level) |

### `GpuMemoryError`

New in 0.2.1. A `RuntimeError` raised by `fit`, `dedup` and `connected_pairs` with `gpu_memory_strict=True`, before the data is
uploaded, when a GPU run's memory estimate exceeds `gpu_memory_fraction` of the free GPU
memory and the CPU is not allowed. `estimate_bytes` is the estimate (as `memory_estimate_bytes` in the
[run report](#run-report)) and `limit_bytes` the budget it exceeded; the message names the step that
needs the memory: training, fitting the centre or labelling, and in `dedup` (from 0.2.2) also the
neighbour-cluster lookup or the duplicate check, and in `connected_pairs` that lookup or the pair comparison.

Any other error of a GPU training run that the CPU may not replace is raised as it is. From 0.2.8 it has a note (`__notes__`,
shown in the traceback) with the run's memory estimate, when there is one. The note is for reading: its text can change.

### `nearest_centroids`

```python
nearest_centroids(x, centroids, m=1, *, metric="ip", device="cpu", precision="fp32")
```

The `m` nearest centroids of every row, nearest first, as an int64 `(n, m')` array with `m'` =
`m` clamped to `[1, len(centroids)]`. `metric="ip"`: largest inner product (cosine for unit
rows); `"l2"`: smallest Euclidean distance. A GPU device (`"gpu"`, `"rocm"`, `"cuda"`) runs `"ip"` on the GPU; `"l2"`
always runs on the CPU (faiss). Ranking is FP32 (exact even when the host enables TF32); from 0.2.10, with `"ip"` in
FP32 it is the ranking by float64 products of the FP32 inputs, equal products by lowest centroid id, on the CPU and the
GPU alike and whatever the batch of rows: a row whose FP32 scores are within twice the FP32 rounding bound
(`2.02 × (d × 2^-24 × |x| × |c|max + d × 2^-126)`) of each other is ranked again by float64 products (a few
percent of rows: 0 to 0.1% with `m = 1`, 5 to 9% with `m = 3` on synthetic data). Before, two centroids within FP32
rounding could come in either order depending on the device, the path and the batch (on near-tied centroids, 22 to 55%
of the rows tied that way got another order on another path). The cost grows with `m`: more of a row's candidates
fall within the rounding bound of a neighbour, and each takes a float64 product on the CPU. With `m` of 1 to 4 (the
lookups of `dedup` and `connected_pairs` use `neighbor_clusters + 1`, so 3 by default) a lookup of 100,000 x 768 rows
and 316 centroids took 60 ms instead of 32 on an RX 9060 XT (273 instead of 199 on the CPU). With many neighbours, as
when routing search queries to clusters, it costs more: for 20,000 x 384 rows and 500 centroids, 0.09 s at `m = 20`,
0.34 s at `m = 100` and 1.9 s at `m = 499`, where the FP32 lookup alone took 0.04, 0.07 and 0.10 s. From 0.2.10 a CPU
lookup with `"ip"` of `n × k × d >= 9e8` and at least 12,000 rows (or `n × k × d >= 1e10`), with at least as many
512-row chunks as threads, runs in chunks over
threads started for the call (one per core the process may use, at most faiss's thread count in the calling thread and
`OMP_THREAD_LIMIT`; see the README's notes on threads), with the same result. The lookups of `dedup`, `find_probes`
and `connected_pairs` do not: no gain was measured on whole calls.
`precision="fp16"` (a GPU device and `"ip"` only) scores in float16 where its own kernel runs (below the certified
path described next, or with `m` above 4), but rows whose nearest centroids are near-ties can get them in another
order, or another one; meant for blocking, where pairs are checked again in FP32. On an RX 9060 XT it paid off with
many neighbours: for 100,000 x 768 rows and 316 centroids, with `m` of 8 to 16, it took a quarter to a tenth of the
time of the FP32 lookup (52 to 69 ms instead of 196 to 637), with 3 to 11% of rows getting other clusters; for 20,000
x 384 rows with `m = 8`, a third to a half. With `m = 3` it depended on the dimension: at 768 it took 0.4 to 0.9 of
the time (9 to 19 ms instead of 12 to 30 for 20,000 to 30,000 rows), at 384 (10,000 to 50,000 rows) about as long or
longer (the FP32 lookup took 24% less to 6% more), with 0.2 to 0.6% of rows getting other clusters. Where the
certified path runs, both precisions take it and cost the same.
Since 0.2.5, on ROCm with Triton (shipped with
torch's ROCm builds), for `m` up to 4, more than 8 centroids and at least 3e9 multiply-adds (`n × k × d`; 5e11 for `m = 1`; before 0.2.10, 2^27 row-centroid pairs), both precisions take a certified path instead:
a fused kernel keeps each row's 8 best centroids from float16 products summed in FP32, they are scored again in
float64, and a bound on the float16 error proves no other centroid can enter; rows it cannot prove (none to a
few per hundred, more with `m = 4` and on spread-out data) take their 8 best by FP32 products, ranked again in
float64. Its result is the ranking by float64 products of the FP32 inputs (from 0.2.10 also for the rows not
proved; before, unless FP32 rounding put one of the `m` nearest below the 8th place), at about the cost of `"fp16"` (1.3 s for 500,000 x 768 rows and 50,000
centroids on an RX 9060 XT, 1.7 s for the first call of a process, against 6.9 to 7.1 s in FP32), and before 0.2.10 it could differ from the FP32 ranking where two products
were within FP32 rounding (since 0.2.10 both rank them alike, except where two float64 products differ only in their
last bits, about 1e-15 apart, which the certified path, computing them on the GPU, can order differently). It falls back to the
paths above when it fails (one warning per process) or when the rows or the centroids could exceed the float16
range. Exactly equal scores go to the lowest centroid id from 0.2.10 with `"ip"` in FP32 and on the certified path.
With `"l2"` and with `precision="fp16"` off the certified path, they still have no fixed order: it depends on the
device, `m` and the path taken, which can change which clusters a row gets when the tie falls at the `m`-th place. A chunk of rows (sized for about 1 GB on the GPU
in float16, about 2 GB when scored in FP32) is scored in FP32 when its rows or the centroids could exceed the
float16 range (judged from their norms), with one warning per process. `x` may be any sequence of rows.
Raises `ValueError` for an unknown `device`, `metric` or `precision`, `"fp16"` without
a GPU device and `"ip"`, empty or non-2-D centroids, NaN or infinite values in `x` or the centroids, or rows
whose dimension differs from the centroids'; `RuntimeError` for a GPU device (with `"ip"`) when no GPU of that kind is
usable. Without rows (`as_matrix([])` included), the result is empty, of shape `(0, m')` (from 0.2.8; before, rows of
another dimension raised an `AssertionError` on the CPU).

### `make_assigner`

```python
make_assigner(centroids, *, spherical, backend=None)
```

A reusable nearest-centroid [`Assigner`](#assigner) for fixed `(k, d)` centroids: build it once
per set of centroids and call it many times. `backend` is a [`Backend`](#backend) from
`select_backend`; `None` or a CPU backend gives the CPU assigner. Raises `ValueError` for empty,
non-2-D or non-finite centroids; with a GPU backend and no working GPU, the import or torch error propagates unwrapped
(`ModuleNotFoundError` without torch, for instance).

A CPU assigner can be pickled, so it can be sent to a process pool. A GPU assigner cannot: build it inside each
process that uses it. In both cases start the processes with `spawn` or `forkserver`, not `fork`, with which
`assign` can hang: see "Several processes" in the README.

### `Assigner`

The protocol `make_assigner` returns. `assign(x)` returns `(scores, labels)` for each row:
float32 scores (cosine similarity when spherical, for unit rows; otherwise squared L2 distance)
and int64 centroid ids, from an FP32 assignment. Rows with NaN or infinite values, or of another
dimension than the centroids, raise `ValueError`. When the host lets torch run FP32 products in
reduced precision (TF32), the GPU assigner ranks candidates again exactly.

## GPU selection

The README's "GPU selection" section explains the ladder and what a probe covers.

### `select_backend`

```python
select_backend(*, device="auto", n, k, gpu_threshold=1e6, rungs=None, warn=True)
```

The [`Backend`](#backend) for a run of `n` rows into `k` clusters, to pass to `fit(backend=...)`,
`dedup(backend=...)` or `make_assigner(backend=...)`. `device="cpu"` gives the CPU; `"auto"`
considers a GPU only when `n * k >= gpu_threshold`; a GPU device (`"gpu"`, `"rocm"`, `"cuda"`)
always does. The GPU is chosen
through the first usable rung of `rungs` (default: `default_rungs()`), each checked once per
process by a small cached probe fit. Called directly, `select_backend` probes in both spherical modes; from 0.2.10 a
clustering call such as `fit` probes only in the mode of its run, and a later run in the other mode probes that mode
then.

With `"auto"`, no usable GPU gives the CPU with `fallback_code` and `fallback_reason`; a probe
running out of GPU memory, or a rung's `applies` or `usable` raising, counts as that rung failing
(failures that mention running out of memory or a busy device are not cached). With a GPU device, no usable GPU of that kind, or no usable rung, raises `RuntimeError`, and
errors from a rung propagate. An unknown `device` raises `ValueError`. `warn=False` silences the selection warnings.

### `Backend`

The backend chosen for a run (a frozen dataclass).

| Field | Meaning |
|---|---|
| `name` | `"cpu"`, or the GPU rung's name (e.g. `"rocm-triton"`, `"native"`) |
| `device_name` | `"cpu"`, or the GPU name torch reports |
| `assignment_backend` | The e-means `assignment_backend` the rung asks for; `None` for the CPU |
| `engine` | GPU engine: `None` for the default (emeans-rocm when usable), `"faiss"` for stock faiss |
| `fallback_code` | For a CPU choice although a GPU was considered: `"no_gpu"` or `"no_gpu_backend"` |
| `fallback_reason` | Why the CPU was chosen; for a GPU choice, set only when the stock faiss engine or a native rung was chosen after emeans-rocm rungs failed |
| `hint` | New in 0.2.3. What to install when an AMD GPU gets a native rung because emeans-rocm is missing or outside the supported range (or to restart the process, when it was installed since); else `None` |

`kind` (property): `"cpu"` or `"gpu"`.

`supported_precisions(*, spherical=True, probe=False)`: the training precisions to choose from with
this backend, in the order fp32, bf16, fp16, bf16-centered. The CPU: `("fp32",)`. Native rungs: `("fp32",)` too, by
choice, as the FP32 fallback; `fit` does not enforce it and trains there in another precision if asked. With
emeans-rocm, its `supported()` answers from device facts without running a kernel; with stock
faiss, a static table (fp32 and fp16, bf16 when torch reports BF16 support, `"bf16-centered"` with BF16
support and `spherical=False` only). `probe=True` also trains a small probe per precision, in the mode asked
about (cached per process), and keeps those that pass: the reliable answer, at the cost of GPU
work on the first call.

### `default_rungs`

```python
default_rungs()
```

The GPU ladder `select_backend` tries, in order: `rocm-triton` (emeans-rocm,
`assignment_backend="auto"`), `nvidia-auto`, `nvidia-triton`, `native` (PyTorch kernels), all on
the default engine, then `native-stock` (stock faiss e-means on the GPU), tried only when
emeans-rocm is the default engine. Filter or reorder the tuple, or add your own
[`GpuRung`](#gpurung) objects, and pass it to `select_backend(rungs=...)`.

### `GpuRung`

The protocol of a rung: `name` (short name for reports), `assignment_backend` (what it asks
e-means for: `"auto"`, `"triton"`, `"native"`...) and `usable(env)`, which takes an
[`EnvInfo`](#envinfo) and returns `None` when the rung can run, otherwise the reason it cannot.
Optional: `engine` (`None` or `"faiss"`) and `applies(env)`, returning `False` to skip the rung
silently. Under `device="auto"`, an `applies` or `usable` that raises counts as that rung
failing.

### `EnvInfo`

What the environment offers, as `select_backend` and the rungs see it (a frozen dataclass):
`torch_importable`, `gpu_available` (torch sees a GPU and could start it), `is_rocm`,
`emeans_rocm` (emeans-rocm installed in the supported range), `device_name`, `torch_version`,
`hip_version`, `cuda_version`, `arch` (of the current GPU) and `mismatch_reason` (why a GPU that
seems present cannot be used: a torch build for the other vendor, a hidden device, a GPU that
could not start..., or `None`).

### `detect_environment`

```python
detect_environment()
```

New in 0.2.3. The [`EnvInfo`](#envinfo) of this process, as `select_backend` sees it. Inspected once per process
(`reset_backend_cache()` forgets it). Imports torch when it is installed, and starts the GPU to read
its name; a missing or broken GPU or torch does not raise (see `mismatch_reason`).

### `clear_probe_cache`

```python
clear_probe_cache()
```

Forgets every remembered probe outcome. It keeps the detected environment: after a driver
change, use `reset_backend_cache()`, which forgets both.

### `fp32_matmul_reduced`

```python
fp32_matmul_reduced()
```

Whether torch may run FP32 GPU matrix products in reduced precision (TF32 and the like) in this
process, as the host's settings stand. Reads torch's `fp32_precision` flags (torch >= 2.9),
`get_float32_matmul_precision()`, `matmul.allow_tf32` and `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE`
(counted when `"1"`, as in torch). Does not import torch: when torch is not loaded, only the
environment variable counts. emeans-core's own labels (except `fit(labels="train")`, which returns
training's) and duplicate decisions stay FP32 either way; this is for integrations running GPU products of their own.

### `DEFAULT_GPU_THRESHOLD`

`1e6`: the default `gpu_threshold` of `fit`, `dedup`, `connected_pairs` and `select_backend`. With `device="auto"`,
a GPU is used only when the work (`n * k`, or `n * n` when every pair is compared) reaches it (the measurements behind it are in the constant's
docstring and BENCHMARKS.md).

## Vectors and blocks

### `prepare`

```python
prepare(x, normalize, *, normalize_dtype=np.float32, ids=None)
```

The matrix `fit` expects: with `normalize=True`, `l2_normalize(x, dtype=normalize_dtype)`;
otherwise the input as float32, values unchanged (all-zero rows allowed). Does not check for NaN
or infinite values.

### `l2_normalize`

```python
l2_normalize(x, *, dtype=np.float32, ids=None, zero_rows="raise", method="scaled")
```

Unit-norm float32 rows, in row chunks. With `method="scaled"` (the default) each row is divided by its largest
absolute value, then by its norm: emeans-langchain 0.1.1's results, bit for bit (for C-contiguous input). `method="direct"` (new in
0.2.5, float32 arithmetic only) multiplies each row by one over its norm, whose squares are summed in float64:
about 1.1 to 1.2 times faster at 500,000 x 768 and at 10,000 (one CPU), and closer to the exact
result (largest difference 1.7e-8 against 2.2e-8, norms within 5.9e-8 of 1 against 1.3e-7, at 500,000 x
768 Gaussian rows), but different from `"scaled"` in the last bits; rows with a norm below 2^-100 or above 2^100, or with
NaN or infinite values, take the scaled path. `dtype=np.float64` reads the input as float64, computes in float64 and casts the
result to float32 (emeans-haystack's steps, bit for bit, for C-contiguous input). All-zero rows have no direction: with
`zero_rows="raise"` they raise `ValueError` (naming rows, or `ids`); with `"keep"` (new in 0.2.3) they stay
zero, so their similarity to every row is 0. `ValueError` also for input that is not a 2-D matrix of non-empty rows (an input without rows is returned empty with
its shape, whatever its number of dimensions; rows of no values raise), `ids` of the wrong length, an unknown
`zero_rows` or `method`, a `dtype` other than float32 or float64, and `method="direct"` with `dtype=np.float64`. `dedup` itself still rejects all-zero rows.
Non-C-contiguous input gives the same result as its C-contiguous copy (from 0.2.6).
Does not check for NaN or infinite values. In float32 arithmetic (`dtype=np.float32`, either method) it is
not idempotent bit for bit: normalising unit rows again changes some values in their last bits (up to 4 ulp with
`"scaled"` and 2 with `"direct"`, at most 1.2e-7, measured on rows of 2 to 4,096 values): for 600 Gaussian rows of
32 values, 3,951 of the 19,200 values with `"scaled"` and 2,816 with `"direct"`. With `dtype=np.float64`
normalising again changed nothing in rows of 128 values or more; in shorter rows it changed a few values by 1 ulp
(fewer than 1 in 10,000 at 32 and 64 values per row, fewer than 1 in 200 at 2 to 16). `dedup`, `connected_pairs` and `match_external` normalise their input themselves unless
given `unit_rows=True`, so give them the raw rows, or rows already of unit norm with `unit_rows=True`: rows
normalised again give similarities that can differ in the last bits, other neighbour clusters where two are
near-tied, and in `dedup` other clusters too (e-means trains on those rows).

### `as_matrix`

```python
as_matrix(vectors, *, ids=None)
```

Stacks a sequence of vectors into a float32 `(n, d)` matrix. Raises `ValueError` for mixed
dimensions, empty or non-1-D vectors, NaN or infinite values, and `ids` of the wrong length
(scalar entries raise `TypeError`); `ids` (one per vector) makes errors name ids instead of
indexes. An empty sequence gives a `(0, 0)` matrix.

### `clamp_k`

```python
clamp_k(k, n, *, what)
```

`k` clamped to `n`, with a one-time warning naming `what` when it was larger.

### `BlockSimilarities`

```python
BlockSimilarities(x, threshold, *, device="cpu", verify=None)
```

Inner products of padded index blocks of `x` (cosine similarities when its rows have unit norm),
on the CPU (numpy) or the GPU (torch), FP32 at and above `threshold - 0.02` even when the host
enables TF32. `x` is converted to float32 (a C-contiguous float32 array is used without a copy:
do not modify it while the object is in use), and uploaded whole to a GPU when small enough, otherwise per block.
`verify` forces the reduced-precision recomputation on or off (`None`: reads
`fp32_matmul_reduced`).

- `similarities(rows, cols)`: for `(b, m)` and `(b, n)` int64 index blocks (`-1` pads),
  `sims[b, r, c] = x[rows[b, r]] . x[cols[b, c]]`, a numpy array on the CPU or a torch tensor on
  the GPU. Padding and self-pair cells are not recomputed: callers mask them.
- `pairs(rows, cols)`: `(i, j, sim)` for the cells at or above `threshold`, padding and
  self-pairs excluded (a pair appears in both orders when the blocks overlap).

Raises `ValueError` for a `device` other than `"cpu"` or a GPU device (`"gpu"`, `"rocm"`,
`"cuda"`), an `x` that is not 2-D, or malformed index blocks; `RuntimeError` for a GPU device when
no GPU of that kind is usable.

## Utilities

### `EmbeddingCache`

```python
EmbeddingCache(maxsize=10000, namespace="")
```

Thread-safe LRU cache of embeddings keyed by text, for one embedding model (also importable from
`emeans_core.cache`). `namespace` is mixed into every key (for example the model name).
`get_many(texts)` returns each text's cached vector or `None`; `put_many(texts, vectors)` stores
vectors (any iterables, one vector of numbers per text; otherwise it raises and stores nothing), evicting the least recently used beyond `maxsize`;
`clear()` empties it and resets the `hits` and `misses` counters; `len(cache)` is the number of
entries. Vectors come back as new lists of floats (editing one does not change the cache). `maxsize` below 1 raises `ValueError`. In memory
only.

### `backend_info`

```python
backend_info(*, include_gpu=True)
```

Facts about the backends, without running anything: a dict with `cpu_engine`, `gpu_available`,
`gpu_problem` (why a GPU that seems present cannot be used, or `None`), `gpu_device`,
`gpu_engine`, `emeans_rocm_usable`, `emeans_rocm_supported` (the supported version range) and
`gpu_threshold`. `include_gpu=True` imports torch when it is installed and, when torch sees a
GPU, starts it to read its name; with `False`, `gpu_available`, `gpu_problem` and `gpu_device`
are `None`.

### `collect_env`

```python
collect_env(alias=None, *, include_gpu=True, project=None, project_file=None, extra_packages=())
```

The sanitised platform manifest benchmark results carry (home directory, user and host name
replaced). `alias` names the host (default: `EMEANS_HOST_ALIAS`, else `"unnamed"`);
`include_gpu` queries torch for GPU facts (from 0.2.8, a GPU that torch sees but cannot start is given as not available,
with the type of the error in `reason`; `backend_info()["gpu_problem"]` has its message); `project` (a distribution name such as
`"emeans-langchain"`) records its version and source commit, found through `project_file` (a
module at `<root>/src/<package>/`; give both or neither, else `ValueError`); `extra_packages`
records further versions. The manifest also records an allowlist of environment variables
(thread counts, device visibility, allocator settings, `HSA_OVERRIDE_GFX_VERSION`). Also `python -m emeans_core.env`.

### `warn_once`

```python
warn_once(key, msg, *args)
```

Logs a warning on the `emeans_core` logger once per process for `key` (for integrations).

### `reset_backend_cache`

```python
reset_backend_cache()
```

Forgets loaded engines, one-time log keys, the detected environment and GPU availability, and
remembered GPU probe outcomes (for tests, or after a driver change).

### `__version__`

The installed emeans-core version, e.g. `"0.2.10"`.

### `emeans_core.env`

The manifest module, for integrations that offer their own manifest command:
`main(argv=None, *, prog="python -m emeans_core.env", **project)` prints `collect_env(**project)`
as JSON (options `--alias` and `--no-gpu`) and returns 0; `sanitize(value, pairs=None)` replaces
home directory, user and host name in every string of `value`; `git_sha(dist, module_file)` is
the source commit of a checkout of `dist` (an installed copy inside another repository does not
count), otherwise the commit a pip install from git recorded, if any. `import emeans_core.env` to use them.
