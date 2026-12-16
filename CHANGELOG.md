# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html); while in 0.x, a breaking change bumps
the minor version.

## [Unreleased]

### Fixed

- `dedup` with clustering: when the rows' neighbour-cluster lookup fell back to the CPU after an earlier step had
  already reported a fallback, the reference rows were still looked up on the GPU. They now follow the rows' lookup.
  Results are the same (both devices rank alike since 0.2.10).

### Documentation

- API.md's figures for `nearest_centroids(precision="fp16")` were measured with CPU lookups running between the GPU
  calls, which slowed them. Measured again without: FP16 pays off with many neighbours (a quarter to a tenth of the
  time with `m` of 8 to 16); with `m = 3` it took 0.4 to 0.9 of the time at 768 dimensions, and about as long or
  longer at 384.

## [0.2.10] - 2026-12-16

### Changed

- `dedup(blocking=...)` looks up neighbour clusters on the GPU when its duplicate check runs there, as
  `connected_pairs` does; before, this lookup always ran on the CPU. A lookup over the GPU memory budget
  (`gpu_memory_fraction`) or failing on the GPU runs on the CPU, as before, and the check keeps its device: unlike
  `connected_pairs`, it does not move the check nor raise `GpuMemoryError`. The new `info["neighbor_device"]` says
  where the lookup ran, `info["neighbor_fallback_reason"]` why it used the CPU. With synthetic 768-dimension rows and
  the default 2 neighbour clusters on an RX 9060 XT, a call took 449 ms instead of 584 ms for 100,000 rows and 2.1 s
  instead of 3.7 s for 500,000 (1,024 dimensions: 0.96 s instead of 1.5 s for 200,000); calls on 1,000 to 10,000 rows
  were as fast or a little faster, and the first call of a process was not slower. In those runs the same rows
  dropped; the clusters compared differed for at most 1 row in 200,000. Compared with 0.2.9, a row whose nearest
  clusters are within rounding of each other can get another of them, which can change which rows drop.
  `find_probes(..., device=info["neighbor_device"])` gives the clusters it compares.
- `dedup(reference=...)`: reference rows are placed in their cluster on the GPU when the rows' clusters came from it
  (clustering on the GPU, or a given `blocking` looked up there), instead of always on the CPU; if that lookup is over
  the GPU memory budget or fails, the CPU places them (`info["neighbor_fallback_reason"]`). A reference row whose
  nearest clusters are within FP32 rounding of each other can go to another of them than in 0.2.9, which can change
  which rows drop. The rows' lookup and the reference lookup now rank such ties alike (see the ranking entry below),
  so a reference copy of a row is compared with it.
- Neighbour clusters are ranked the same way on every device, path and batch: `nearest_centroids` with `"ip"` in FP32
  (and so `find_probes` and the lookups of `dedup`, `dedup(reference=...)` and `connected_pairs`) ranks centroids by
  float64 products of the FP32 inputs, equal products by lowest id. Only rows whose FP32 scores are within twice the
  FP32 rounding bound of each other are ranked again in float64 (0 to 0.1% of rows with `m = 1`, 5 to 9% with `m = 3`,
  on synthetic data); before, such rows could get their clusters in another order on the CPU and the GPU or in another
  batch (22 to 55% of the rows near pairs of tied centroids). A reference copy of a row is now always compared with it
  (up to the last bits of float64 products, which the certified path sums in another order), also with
  `neighbor_clusters=1`. The certified GPU path ranks equal products by lowest id too, and its rows not proved now get
  the same exact ranking. A row whose nearest clusters are within FP32 rounding of each other can get another of them,
  which can change which rows drop or which kept row a drop is reported against: in the strict comparison with
  emeans-langchain 0.1.1, 6 of 5,998 drops of a tight pile in 4 clusters (`dedup/pile-k4`) name another kept row, 5 of
  them a more similar one. On an RX 9060 XT, a `dedup` call took between 2% less and 6% more time on the GPU (469 ms
  instead of 442 for 100,000 x 768 rows with given blocking, 2.16 s instead of 2.15 for 500,000), with the same drops
  in every run; a lookup alone (one faiss call on the CPU) took 60 ms instead of 32 for 100,000 x 768 rows and 316
  centroids with 3 neighbours (273 instead of 199 on the CPU). The cost grows with `m`: `nearest_centroids` with many
  neighbours (20,000 x 384 rows, 500 centroids) took 0.09 s at `m = 20`, 0.34 s at `m = 100` and 1.9 s at `m = 499`,
  against 0.04, 0.07 and 0.10 s for the FP32 lookup alone. All-zero rows take the lowest ids directly.
- `nearest_centroids` on the CPU with `"ip"` runs lookups of `n × k × d >= 9e8` with at least 12,000 rows (or
  `n × k × d >= 1e10`), when there are at least as many chunks as threads, in chunks of 512 rows by the calling thread
  and threads started for the call, one per core the process may use (at most faiss's thread count in the calling
  thread and `OMP_THREAD_LIMIT`), each running faiss on one thread, with the same results. On an Intel Core Ultra 5
  225 (6 performance and 4 efficiency cores), `nearest_centroids` (with the exact ranking in both runs) took 29 to 31%
  less from 20,000 rows (169 ms instead of 237 for 100,000 × 768 rows and 316 centroids), and between 12% less and 9%
  more at 12,000 rows, depending on the run; the lookups of `dedup`, `find_probes` and `connected_pairs` keep one
  faiss call (in a CPU `dedup` of 100,000 × 768 rows, sharing them saved about 80 ms, within the variation of the
  whole call). For lookups under this rule, on its 6 performance cores alone 9 to 26% less, on its 4 efficiency cores
  alone 0 to 6% less.
- The certified GPU lookup is used from `n × k × d` of 3e9 multiply-adds (5e11 for one neighbour) instead of `n × k`
  of 2^27: with exact ranking on both paths it was faster from there (13 ms instead of 15 for 20,000 x 768 rows and
  316 centroids, 70 instead of 126 for 100,000 x 768 and 2,000). With `precision="fp16"` (and
  `connected_pairs(neighbor_precision="fp16")`), lookups that move onto it get the exact ranking, and those that leave
  it (one neighbour, or fewer than 23 dimensions) the float16 kernel's, in which nearly tied clusters can swap.

- **First GPU fit 0.22 s faster**: `fit` (and the calls that cluster through it) now probes each GPU rung only in the
  spherical mode of its run, not in both. A first GPU fit of 10,000 × 384 rows into 100 clusters took 1,804 ms instead
  of 2,028 (medians of four fresh processes, RX 9060 XT). A later run in the other mode probes that mode then;
  `select_backend` alone still probes both. Results are unchanged.

### Documentation

- `nearest_centroids(precision="fp16")` was described as much faster on large inputs; large inputs with `m`
  up to 4 take the certified path in both precisions on ROCm with Triton, at the same cost. API.md now gives where
  FP16 is faster, with measured figures, and how many rows got other clusters there. The CPU fallback of an FP16
  lookup stays FP32, as documented: an exact ranking of FP16 candidates was slower than the FP32 lookup itself.
- README describes the cost of the first GPU call of a process (torch import, GPU runtime start, Triton
  warm-up and an empty Triton cache, torch's first GPU matrix product), with measured figures and how to pay it at
  start-up.

## [0.2.9] - 2026-12-15

### Changed

- `faiss-cpu` 1.16.1 is the minimum version (1.16.0 before). A new install already got it. It makes most CPU fits
  faster, and gives other clusters than 1.16.0 in some fits for the same seed, because faiss places split
  clusters differently and shuffles the rows differently for seed 0. In `dedup`, other clusters can change which
  rows are compared, and so which drop. With 1.16.1 on both sides, the CPU results are still those of
  emeans-langchain 0.1.1, bit for bit, below `n × k = 5e5` and for fits seeded by a sample (`init="sample"`, or `"auto"` above `n × k = 1e7`);
  see k-means++ by pools below.
- `connected_pairs` is faster on the CPU when it compares every pair (no `blocking`, no `types`) of at least 10,000
  rows of more than 384 dimensions: 50,000 text embeddings at a `threshold` of 0.92 took 1.6 s instead of 4.5 s
  (768 dimensions) and 1.5 s instead of 5.3 s (1,024). A cheaper product first gives an upper bound of each similarity, and
  only the pairs that can reach the threshold are computed in full. The pairs and groups are the same.
  Similarities can differ in their last bits, and with them which of two nearly tied rows is `partner`. It holds 772
  more bytes per row. `dedup`, and `connected_pairs` with `blocking` or on the GPU, do not change.
- `nearest_centroids` and the assigners of `make_assigner` are faster on the CPU from about 1,000 rows. Among 100
  centroids, at 768 dimensions: a lookup took 0.7 ms instead of 38 ms for 1,000 rows, 8 ms instead of 86 ms for
  10,000, and 91 ms instead of 156 ms for 100,000. With thousands of centroids the gain is small. `find_probes` gains
  too on the CPU. The check for NaN and infinite values used numpy's threads, which then slowed faiss's down; in
  these calls it now runs on one thread. Rows of at most 4 values are checked column by column. Results and
  errors are the same.
- `fit` checks the rows on one thread too when it is known to run on the CPU (`device="cpu"`, a CPU `backend`, or
  `"auto"` below `gpu_threshold`). Fits seeded with `init="sample"` gain most: 4,000 rows of
  768 dimensions into 100 clusters took 0.10 s instead of 0.19 s. Fits seeded with k-means++ (the default up to `n × k = 1e7`) do not
  gain, as seeding uses numpy's threads itself; running it on one thread was slower overall. Results are the same.
- k-means++ seeding draws its candidates by pools from `n × k = 5e5` (`init="k-means++"`, or `"auto"` up to
  `n × k = 1e7`): up to 64 rows at once, their distances to every row in one product, kept at later steps by
  rejection so that each step's candidates follow the same law as before. Seeding took 0.27 to 0.51 times as long
  (10,000 and 20,000 rows, `k` from 50 to 250), and GPU fits of 20,000 rows into 141 clusters 0.41 to 0.54 times.
  It runs on the CPU for GPU fits too. **From that size a seed gives other rows, so `fit` and `dedup` give other clusters (and
  `dedup` can drop other rows) than before.** On average they fit as well: over 150 to 600 seeds per case, on
  synthetic groups and two sets of text embeddings, the mean final inertia stayed within 0.05% of the step-by-step
  seeding's, and within 1.5 standard errors of it (BENCHMARKS.md, k-means++ by pools). Below `n × k = 5e5` the seeds are unchanged,
  and with them the results of emeans-langchain 0.1.1. A pool holds up to 256 MiB of distances, fewer candidates
  beyond that, but never fewer than one step's `2 + log(k)`.
- GPU fits with `precision="fp16"` check that the rows fit float16's range without a temporary copy of them
  (4 GB at 1,000,000 x 1,024). `dedup` of 1,000,000 synthetic rows of 1,024 dimensions with fp16 peaked 1.3 to 1.7 GB
  lower and took 8.9 to 16.2 s instead of 15.3 to 29.8 s (nine calls each, old and new code alternated in fresh
  processes, on a machine short of memory); in BENCHMARKS.md, 6.4 s instead of 18.8 s, and 5.2 s instead of 8.8 s at
  768 dimensions. Results are the same.
- The check for NaN and infinite values looks at suspect rows in blocks of about 16 MB, instead of copying them
  all at once when most rows are suspect.

### Documentation

- BENCHMARKS.md, and the figures README.md quotes from it, were measured again with faiss-cpu 1.16.1, except the GPU
  selection table. On the benchmark machine, in the runs of 2026-12-14 (before k-means++ by pools), CPU fits took 0.33
  to 0.72 times as long as with 0.2.6 and faiss-cpu 1.16.0, and blocked `dedup` on the CPU 0.44 to 0.84 times. The GPU's lead is smaller: 4.1 to 5.0 times the
  CPU's speed at `n * k = 1e6`, the default `gpu_threshold` (with k-means++ by pools on both; medians of three runs),
  instead of 7.4 to 7.6.
  The default does not change.
- README: "Several processes" says to start worker processes with `spawn` or `forkserver`. With `fork`, large CPU
  calls can hang, and the GPU cannot be used once the parent process has used it. No change of behaviour.
- API.md: a CPU assigner from `make_assigner` can be pickled (now tested), a GPU assigner cannot.
- README.md, API.md, CONTRIBUTING.md and BENCHMARKS.md checked against the code and the benchmark records, and
  corrected where they were inexact. API.md: `block_size` applies to the leader check only (at least 4096 rows on a
  GPU), `num_clusters` above `n` warns once per process, `types` raises only with a non-empty `reference` without
  types, `l2_normalize` returns any input without rows empty, `grouping="components"` keeps the earliest row in keep
  order, an empty input to `connected_pairs` or `find_probes` does not check a GPU `device`. README.md: the 0.2.5 entry under *Versioning* concerns large inputs only, `connected_pairs` lists pairs only
  with `list_pairs_up_to`. No change of behaviour.

## [0.2.8] - 2026-12-13

### Added

- `fit(on_cpu_fallback=...)`: a function called with `(code, reason)` before every CPU run whose report has a
  `fallback_code`, instead of the warnings on the `emeans_core` logger. The values are those of
  `info["fallback_code"]` and `info["fallback_reason"]`. It is called for every code, `"no_gpu"` on a machine
  without a GPU included. If it raises, the CPU run does not start and `fit` raises that error. Without it,
  nothing changes.
- A GPU run of e-means that fails when the CPU may not take over (`cpu_fallback=False`, or a GPU `device`) raises its
  error with the run's memory estimate, when there is one, in a note (`__notes__`, shown in the traceback). The type
  and message of the error are unchanged.

### Changed

- `dedup(exact=True)`, `dedup(blocking=...)` and `connected_pairs` with `device="auto"` say when they use the CPU
  because no GPU is usable, as `fit` does: when the work reaches `gpu_threshold`, `info["check_fallback_code"]` is
  `"no_gpu"` and `info["check_fallback_reason"]` says why. When a GPU seems present but cannot be used (hidden, not
  started by PyTorch, a PyTorch build for something else), the reason is also logged as a warning, once per process
  for `fit` and these checks together. Before, only `info["check_device"]` told. Machines without a GPU get the two
  `info` keys and no warning: code that takes any `check_fallback_code` as a problem can ignore `"no_gpu"` there, but
  not on a machine meant to have a GPU. The rows that drop, groups and scores are the same.

### Fixed

- `python -m emeans_core.env` and `collect_env` no longer fail when PyTorch sees a GPU that it cannot start: the GPU
  is given as not available, with the type of the error as the reason.
- `nearest_centroids` gives an empty result for input without rows whose dimension is not the centroids', such as
  `as_matrix([])`. It raised an `AssertionError` without a message on the CPU.

### Documentation

- README.md lists 0.2.2 among the releases that can change the results of an unchanged call.
- README.md gives the time k-means++ seeding takes, which runs on the CPU also for a fit on the GPU, and says when
  `init="sample"` is worth trying.

## [0.2.7] - 2026-12-13

### Changed

- `fit` logs a warning before every CPU run that replaces a GPU run that failed or was over the memory budget.
  It did so for the first of each kind in a process only; later ones showed in `info` alone, after a CPU run
  that can take much longer than the GPU's. In its clustering, `dedup` warns once per call for each of the two
  kinds, however many clusters it splits again. The message when no GPU is usable still comes once per process.
- A GPU duplicate check or neighbour-cluster lookup that fails and moves to the CPU warns once per process for
  each function and kind of failure. Running out of GPU memory and any other error shared one warning, so the
  second of them showed in `info["check_fallback_code"]` alone.
- README.md, API.md, BENCHMARKS.md and docstrings were checked against the code, and wrong or unclear statements
  corrected; no behaviour changes. Among them: the order of exactly equal scores in `nearest_centroids` is not
  fixed, `BlockSimilarities` uses a C-contiguous float32 `x` without copying it, the leader rule compares most
  pairs on ordinary data, and a duplicate check redone on the CPU drops the same rows but can give scores that
  differ in their last bits.

### Fixed

- `dedup`, `connected_pairs` and `find_probes` find the right neighbour clusters when the centroids given
  (`blocking`, or `find_probes`'s `centroids`) have extreme norms. Dividing them by a float32 norm overflowed
  above 1.8e19 and lost precision from about 1e-20 down, without an error: multiplying 20 centroids by 1e19
  changed the clusters of 1,993 of 2,000 rows, and by 1e-23, those of 1,781. Centroids whose norm overflows or is at
  most 1e-12 are now scaled first; the others keep their bits, and their results. `dedup(normalize=False)`
  scales the centroids of its own clustering the same way, so its drops can change when the raw rows have
  norms of about 1e-20 or less, or a little more: a centroid's norm is usually below that of its rows. From
  there up to 1e-12, only last bits change, which matters only where two clusters are nearly tied.
- `dedup` reports the clustering of a cluster it could not split further, such as a pile of identical rows.
  When that run fell back to the CPU, `info["fallback_code"]` and `info["fallback_reason"]` did not say so, and
  with a single starting cluster (`num_clusters=1`) the report had `backend="none"` and no clustering report.
  In that last case the duplicate check now follows the clustering's device, as documented: after a GPU run it
  runs on the GPU, where it used the CPU. The same rows drop; scores can differ in their last bits.

## [0.2.6] - 2026-12-11

### Added

- `unit_rows=False` keyword on `dedup` (rows and `reference` vectors), `connected_pairs` and
  `match_external` (rows and candidate vectors). `True` takes rows already of unit norm as given, after
  checking in float64 that each norm is within 1e-6 of 1 (`ValueError` naming the rows otherwise; all-zero
  rows follow the usual rules). Their bits are not changed, so their neighbour clusters are the caller's.
  Similarities are then inner products of the given rows, which can differ from cosines by about 2e-6:
  between candidates that close, the one of larger norm can be reported. In `dedup` and `match_external`,
  rows from `l2_normalize` with its default arguments give the default's results bit for bit (in `dedup`, with
  `normalize=True`). In `connected_pairs`, the similarities computed again in float64
  near the threshold are cosines.
  Rows read back from float16 or bfloat16 stores may be rejected: leave `False` for them.
- `find_probes(x, labels, centroids, neighbor_clusters=2, *, unit_rows=False, zero_rows="raise",
  device="cpu", precision="fp32")`: the clusters each row is compared in by
  `connected_pairs(blocking=(labels, centroids))`, the same bit for bit on the same device.

### Fixed

- `match_external` converts its rows and candidate vectors to C-contiguous float32
  (`np.ascontiguousarray`), as `dedup` and `connected_pairs` do, so a non-C-contiguous input gives the same
  unit rows and results as its C-contiguous copy; before, Fortran-ordered arrays and their slices could differ in
  the last bits. Results for C-contiguous input are unchanged. Float64 values
  beyond the float32 range are still rejected, now without numpy's cast-overflow `RuntimeWarning`.
- `match_external([], [], [], threshold)` returns an empty result; it raised `IndexError`.
- `dedup` and `match_external` find exact copies at any `threshold`. At one above 0.999998, rows with one
  dominant value could miss theirs: normalising leaves their squared norm up to 1.8e-6 below 1 (the most measured), over the
  margin of 1e-6. The margin now grows for the whole batch when a row's copy would miss it (up
  to about 2e-6); the copy's score can then be below `threshold`. Other results are unchanged.
- `l2_normalize`, and `prepare(x, normalize=True)` with it, gives non-C-contiguous input the same result as its C-contiguous copy. Fortran-ordered rows had
  less accurate norms (off 1 by up to 1.4e-6 at 3,072 values per row, against 1.1e-7, on 4,000 Gaussian rows).
  Results for C-contiguous input are unchanged.
- `match_external` raises `ValueError` for a `threshold` outside [-1, 1] or NaN, as `dedup` does; before,
  one up to about 1 + 1e-6 still matched exact copies, a higher one or NaN matched nothing, and one below -1 matched
  every row with candidates. Clamp thresholds that rounding can take out of range.
- `dedup` and `match_external` keep their margin of 1e-6 when `threshold` is a numpy float16 scalar; it was lost
  in float16 rounding, so `np.float16(1.0)` missed exact copies.

### Documentation

- `dedup`, `connected_pairs` and `match_external` normalise their rows themselves. `l2_normalize` in
  float32 arithmetic is not idempotent bit for bit: normalising unit rows again changes some values by up
  to 4 ulp with `"scaled"` and 2 with `"direct"` (for 600 Gaussian rows of 32 values, 3,951 and 2,816 of 19,200;
  float64 arithmetic gave the same bits from 128 values per row, and changed a few values by 1 ulp in shorter
  rows). Rows normalised before can therefore get other clusters where two
  are near-tied: pass the raw rows, or `unit_rows=True` for rows already of unit norm. With `blocking`,
  neighbour clusters are found against the centroids divided by their norms, as `find_probes` returns them;
  API.md gives the exact `nearest_centroids` steps that reproduce them.
- The figures of README.md, API.md and BENCHMARKS.md were measured again with 0.2.6. Corrected, among others: a
  GPU fit is slower than a CPU fit at `n * k = 1.1e4` too (d=384), not only at 1e3, and `dedup`'s exact components
  take 2.46 s on the CPU at 50,000 x 384 (5.7 s with 0.2.0). The figures that could not be measured here say so.

## [0.2.5] - 2026-12-09

### Added

- `l2_normalize(method="direct")` multiplies each row by one over its norm, with the squares summed in
  float64: 0.50 to 0.53 s at 500,000 x 768 Gaussian rows against 0.56 to 0.59 s for the (now faster)
  default, and 8.2 to 8.9 ms against 9.1 to 9.3 at 10,000, on the benchmark machine, each in a fresh process
  (not recorded in BENCHMARKS.md); closer to the exact result (largest difference 1.7e-8 against 2.2e-8;
  norms within 5.9e-8 of 1 against 1.3e-7). It differs from the default in the last bits,
  so the default (`method="scaled"`) stays as it was: bit-identical to emeans-langchain 0.1.1.

### Changed

- `l2_normalize` (the default `method="scaled"`) works in arrays allocated once per call instead of new
  temporaries for every block of rows: a block's temporary (1 MB) is above glibc's mmap threshold, so each
  block took new pages from the system. In a fresh process, 300,000 x 768 rows took 0.35 s instead of 0.81 s
  and 500,000 x 768 0.56 to 0.59 s instead of 1.33 s (a plain `x / np.linalg.norm(x, axis=1, keepdims=True)`:
  0.37 s at 300,000). Results are bit-identical (36 inputs compared, among them extreme values, zero rows,
  float64 work and other memory layouts, which keep numpy's own temporaries).
- GPU neighbour-cluster lookups (`nearest_centroids` on the GPU, and the probes of `dedup` and
  `connected_pairs`) take a certified path on ROCm with Triton, for up to 4 neighbours, more than 8
  centroids and at least 2^27 row-centroid pairs: a fused Triton kernel keeps each row's 8 best centroids from float16 products summed
  in FP32, without writing the score matrix; a second kernel scores them again in float64; a bound on the
  float16 error proves that no other centroid can enter; the rows it cannot prove take their 8 best by FP32
  products, ranked again in float64. The result is the ranking by float64 products of the FP32 inputs
  (for those rows, unless FP32 rounding put one of the nearest below the 8th place). At
  500,000 x 768 rows and 50,000 centroids on an RX 9060 XT: 1.27 to 1.32 s in both precisions, against
  6.93 s for the FP32 path and 1.33 s for the float16 one; on the first 20,000 rows, all had the exact 3
  nearest, against 99.995% (FP32) and 97.8% (float16). On random unit rows (the hardest case, all
  products near 0) about 0.5% of rows take the FP32 fallback. On 7,633 real name embeddings with 764
  centroids (below the size limit: the path was forced there), with 3 neighbours none (bge-m3) and 0.35%
  (embeddinggemma) did, with 4 neighbours 0.05% and 2.3%; every row exact. `connected_pairs` on 500,000 x 768
  rows with 2 neighbour clusters took 2.80 to 2.84 s, as with 0.2.4, with the same groups and pairs. The FP32 and float16 paths remain for other GPUs, larger `m`, smaller
  inputs, rows beyond the float16 range, and as the fallback when the kernel fails (one warning per
  process). Exactly equal products list the lower centroid index first there, except in rows ranked from
  FP32 candidates. Not recorded in BENCHMARKS.md.
- `connected_pairs` reduces the dense parts of its blocks where they lie (on the GPU when it runs there),
  instead of reading every similar pair out of them: a pile of near-identical rows now takes memory for its
  rows, not for its pairs. A pile of 9,000 rows among 18,000 (64 dimensions, 40.5 million similar pairs)
  took 1.2 s and 245 MB of process memory instead of 4.2 s and 1,770 MB on the CPU, and 0.76 s instead of
  4.1 s on an RX 9060 XT (host memory 2,036 MB instead of 3,295). Results are identical (groups, pair count,
  similarities, partners, listed pairs) in every case compared; times on ordinary data are unchanged
  (500,000 x 768 rows: 2.81 s against 2.84 s on the GPU; 200,000 x 768: 24.9 s against 24.8 s on the CPU,
  medians of 3 alternating runs). Not recorded in BENCHMARKS.md.

### Fixed

- Tests: the fresh-process memory test (`test_real_estimate_covers_the_workspaces_torch_keeps`) allows
  the peak up to 1.5 times emeans-rocm's estimate when `EMEANS_ROCM_GRAPH_REPLAY=1`, the margin the
  docs give for graph replay. It failed with replay on (a 404 MB peak against a 381 MB estimate),
  with emeans-rocm 0.2.12 to 0.2.16; the library is unchanged.

## [0.2.4] - 2026-12-09

### Added

- `connected_pairs(x, threshold)` groups the rows connected by similar pairs and returns `PairGroups`:
  each row's group, highest and lowest similarity and closest row, the number of distinct pairs and
  comparisons, and the pairs of groups up to a given size. It takes a given `blocking` (or compares every
  pair) and `types`, and runs on the CPU or the GPU. 200,000 x 768 rows in 20,000 given clusters took
  1.7 s on an RX 9060 XT and 25 s on the CPU (not recorded in BENCHMARKS.md).

### Changed

- Comparing every pair is faster: `dedup(grouping="components")` with `exact=True` or a large cluster splits
  both sides of the comparison instead of copying the whole cluster for every few rows. 200,000 x 256 rows
  took 27 s instead of 118 s on the CPU and 3.2 s instead of 7.0 s on an RX 9060 XT (not recorded in
  BENCHMARKS.md). Scores can differ in their last bits (by up to about 1e-6 in these runs); the
  groups were the same in every comparison made.

### Fixed

- `dedup(types=...)` compared rows whose type names differ only by trailing NUL characters, and one long
  type name took its width in memory for every row.
- `dedup` decides pairs near the threshold by a similarity computed again in float64, with both groupings and on
  both devices. Rounding made it keep exact duplicates at `threshold=1.0`: 16 of 6,000 at 768 dimensions on a
  GPU, all 2,000 for rows of signs, and about a quarter of rows of zeros and ones on the CPU too. "Near" is the rounding bound
  of an FP32 product, 4.8e-5 at 768 dimensions: results can change for pairs that close to the threshold, and
  an input where most pairs are that close takes much longer (12,000 such rows: 16 to 46 s instead of less than 1 s).
- `match_external` does the same: it missed exact copies at `threshold=1.0` (with 2 candidates at 3,072
  dimensions, every row of signs).
- `check_fallback_code` is `"host_memory"` when the host, not the GPU, ran out of memory during the
  neighbour-cluster lookup.
- `nearest_centroids(precision="fp16")` frees each chunk's scores before the next one, about 1 GB less GPU
  memory at its peak.
- `dedup`'s check on a GPU raises `MemoryError` when the host runs out of memory, instead of reporting a GPU
  failure and starting again on the CPU.

## [0.2.3] - 2026-12-07

### Added

- `l2_normalize(zero_rows="keep")` leaves all-zero rows at zero instead of raising (`"raise"`, the
  default, unchanged).
- `detect_environment()` is public: the `EnvInfo` that `select_backend` uses (GPU, torch build,
  emeans-rocm, and why a GPU cannot be used).
- `Backend.hint` and `info["hint"]` say what to install when an AMD GPU trains on a native rung
  because emeans-rocm is missing or outside the supported range.

### Changed

- `l2_normalize` works on smaller blocks of rows, which stay in the CPU cache: 0.35 s instead
  of 0.70 for 300,000 x 768 on the benchmark machine (not recorded in BENCHMARKS.md), against its own
  earlier code. A plain `x / np.linalg.norm(x, axis=1, keepdims=True)` takes about as long once the
  allocator reuses memory, and was about twice as fast in a fresh process (0.37 s against 0.81 s, measured
  for 0.2.5, which fixes that). Results are
  bit-identical.
- `dedup` with `reference`: the check before clustering reads the vectors in chunks instead of
  converting and normalising all of them, which is then done once, after clustering. Preparing 100,000
  x 768 references given as an array takes 0.15 s instead of 0.65 (same machine, not recorded either);
  Python lists gain about 10%, since reading them is the slow part. Errors are unchanged.
- `l2_normalize` and `prepare(x, True)` raise `ValueError` for input that is not a 2-D matrix. A 3-D array
  used to be normalised along its second axis.

### Fixed

- `ReferenceVectors` accepts an object array of equal-length rows (a pandas column's `to_numpy()`),
  which failed with "setting an array element with a sequence". A missing embedding in it raises
  `ValueError` naming its id.
- Run reports name the GPU engine that was loaded. When emeans-rocm was installed or upgraded in a
  running process, they named the newly installed package.
- Vectors of dimension 0 raise an error that gives the shape, not numpy's "zero-size array".

## [0.2.2] - 2026-12-07

### Added

- `fit(labels="train")`: return the labels of the last training pass instead of labelling every row
  again in FP32 (`labels="fp32"`, the default, unchanged). `scores` is then `None`, `assign_ns` 0, and
  the GPU memory check leaves out the labelling step. It raises `ValueError` when the last pass would
  not cover every row (`nepochs` below 1, or a `max_points_per_centroid` subset). `info["labels"]`
  says which labels a run returned
  ([#25](https://github.com/ogaude/emeans-core/issues/25)).
- `DedupReport.info["check_fallback_code"]`, next to `check_fallback_reason`: `"no_gpu"`,
  `"gpu_memory"` (over the memory budget, or out of memory) or `"gpu_error"`.

### Changed

- `dedup` applies `gpu_memory_fraction` and `gpu_memory_strict` to the duplicate check and its
  neighbour-cluster lookup, not only to clustering. A step over budget goes to the CPU when
  `cpu_fallback` allows it (the default with `device="auto"`); otherwise it runs on the GPU anyway, or
  raises `GpuMemoryError` with `gpu_memory_strict=True`. Which rows are dropped does not depend on where the check
  runs, but a lookup on the CPU can give a row another of two nearly tied neighbour clusters, and so change it.
- The `rocm` extra asks for emeans-rocm 0.2.12 or later, whose memory estimate covers every
  precision and training subsets. An installed 0.2.5 or later is still accepted as the GPU engine.

### Fixed

- `dedup` returns the GPU memory its duplicate check reserved to the driver when the check ends, as
  `fit` does. Before, torch's allocator kept it until something else emptied its cache: after an exact
  check of 50,000 x 384 rows on an RX 9060 XT, 706 MiB (leader) and 756 MiB (components) stayed reserved,
  against 80 MiB now (the workspace torch keeps for matrix products).
- `fit` (and `dedup` when it clusters) rejects a `nepochs` that is zero, negative, infinite or NaN
  with a `ValueError`. Such values raised unrelated engine errors (`ZeroDivisionError` for 0), with
  `device="auto"` on a GPU after a misleading warning that the GPU had failed.

### Documentation

- `API.md` says how a fractional `nepochs` runs: the partial pass comes before the last one, which
  covers every training row; only a value below 1 ends with a partial pass.

## [0.2.1] - 2026-12-07

### Added

- `gpu_memory_strict` (`fit` and `dedup`, default `False`): when a GPU run's memory
  estimate exceeds `gpu_memory_fraction` of the free GPU memory and the CPU is not allowed, raise
  the new `GpuMemoryError` (a `RuntimeError` with `estimate_bytes` and `limit_bytes`) before the
  data is uploaded, instead of training anyway. Runs without an estimate still train.
- The GPU memory check covers `precision="bf16-centered"` and `max_points_per_centroid` subsets
  with emeans-rocm 0.2.12 or later, so such a run can now go to the CPU
  (`fallback_code="gpu_memory"`) when `cpu_fallback` allows it. Earlier emeans-rocm versions still
  skip the check for them.

### Changed

- The GPU memory check covers the whole run. emeans-rocm's estimate is for training only; fitting
  the `bf16-centered` centre and labelling the rows can need more, and the largest of the three now
  counts (and is `info["memory_estimate_bytes"]`). The message names the step. A run whose labelling
  needs more than its training can therefore go to the CPU (`fallback_code="gpu_memory"`) where 0.2.0
  trained it on the GPU, when `cpu_fallback` allows it.
- `fit` frees the training data and the model on the GPU before it labels the rows, which lowers
  the peak memory of runs where labelling needed the most.
- GPU labels ranked again in FP32 (when torch may run products in reduced precision, such as TF32)
  need less memory: temporaries are freed as soon as they are used. Results are unchanged.
- k-means++ seeding runs after the GPU memory check, so `GpuMemoryError` normally comes without
  waiting for it (a run sent to the CPU still needs the seeds). When the run may raise or go to the
  CPU, the free memory is checked again after seeding.

### Fixed

- The GPU memory check respects a cap set with `torch.cuda.set_per_process_memory_fraction`,
  with torch 2.6 or later (earlier versions cannot report it).
- `dedup`: a GPU failure while looking up neighbouring clusters no longer ends the call. The CPU
  does the lookup and the check, and `info["check_fallback_reason"]` says why.
- Pre-release and two-part versions of emeans-rocm are compared correctly (`0.2.11rc1` counted as
  later than 0.2.12, and `0.3` as supported).

### Documentation

- The memory estimate bounds allocated memory, not what torch reserves: README and API.md give the
  `gpu_memory_fraction` that leaves the headroom emeans-rocm advises (0.8, or 0.66 with graph
  replay, the default on NVIDIA GPUs). The default stays 1.0.
- `API.md`: `info["resplits"]` counts the clusters that were split again, not the rounds.
- Benchmarks: the GPU selection workload re-run with emeans-rocm 0.2.13: the memory check, now for the
  whole run, takes about 0.26 ms (0.09 ms before, for training only and with emeans-rocm 0.2.11).

## [0.2.0] - 2026-12-06

Additions requested by the integrations (emeans-haystack, emeans-dify, emeans-lightrag). Results at
default settings are those of 0.1.1 (the parity test against emeans-langchain 0.1.1 still passes);
nothing is removed; `device="cuda"` on an AMD GPU is deprecated (see Deprecated).

### Added

- `fit(cpu_fallback=...)`: whether a run that would use a GPU may run on the CPU when the GPU
  is missing, unusable or fails. The default keeps 0.1's behaviour (yes for `device="auto"`, no
  for a GPU `device`); `True` lets a GPU `device` fall back; `False` makes a failing GPU run under
  `"auto"` raise (a machine without a GPU still runs `"auto"` on the CPU). `dedup` takes it too.
- Fallbacks are reported: `info["fallback_code"]` (`"no_gpu"`, `"no_gpu_backend"`,
  `"gpu_memory"`, `"gpu_error"`) and `info["fallback_reason"]`; `DedupReport.info["check_fallback_reason"]` when the GPU duplicate
  check failed and the CPU redid it.
- A complete run report in `FitOutput.info`, the same keys on every run (see the README's "Run
  report"): `backend_detail`, `device_name`, `assign_ns`, `recipe`, `alpha0`, `n_splits`,
  `imbalance`, `unused_threshold`, `n_train`, `faiss_version`, `torch_version`,
  `emeans_rocm_version`, besides the keys of 0.1, whose values are unchanged.
- `fit(unused_threshold=...)` and `dedup(unused_threshold=...)`: e-means' revival threshold
  (`None` keeps the default rule; 0 turns revival off).
- `fit(max_points_per_centroid=...)`: train on a random subset of large inputs; `info["n_train"]`.
- GPU selection: `select_backend()` returns a `Backend` for `fit(backend=...)` and
  `dedup(backend=...)`, chosen through a GPU ladder (`default_rungs()`: `rocm-triton`,
  `nvidia-auto`, `nvidia-triton`, `native`, then `native-stock`, stock faiss e-means on the GPU
  when emeans-rocm is the default engine). Each rung is checked once per process by a small
  cached probe fit; out-of-memory probe failures are not cached. Custom ladders follow the
  `GpuRung` protocol and see an `EnvInfo` (under `device="auto"`, a rung whose `usable` raises is
  skipped); `clear_probe_cache()` forgets the probes. `fit` and
  `dedup` select this way when no backend is given. `info["rung"]`, `info["selection_note"]`, and
  the fallback code `"no_gpu_backend"`.
- GPU memory check: before a GPU run, emeans-rocm's `memory_estimate` is compared with
  `gpu_memory_fraction` (new `fit` and `dedup` argument, default 1.0) of the free GPU memory
  (counting memory torch's allocator holds for the process but does not use); over budget, the
  run goes to the CPU when `cpu_fallback` allows it (`fallback_code="gpu_memory"`), otherwise it
  trains on the GPU anyway. No check with stock faiss (no estimate), `precision="bf16-centered"`
  or a `max_points_per_centroid` subset. `info["memory_estimate_bytes"]`.
- `Backend.supported_precisions(*, spherical=True, probe=False)`: the training precisions a
  backend can run. emeans-rocm answers through its `supported()` (no kernel launched); stock faiss
  through a static table; `probe=True` keeps only those a small cached training probe passes. The
  CPU and the `native` rungs answer `("fp32",)`.
- `precision="bf16-centered"` for `fit` and `dedup`: a BF16 cast of the rows minus their mean
  (fitted on the first 100,000 rows), for unit vectors in a narrow cone (emeans-dify's GPU
  recipe). Spherical runs need emeans-rocm; stock faiss trains them in fp32 with a warning.
- `nearest_centroids(precision="fp16")`: float16 scores on the GPU (`metric="ip"`), repeated
  argmax for `m <= 4` and topk above (emeans-lightrag's blocking probe). A chunk of rows (about
  1 GB on the GPU) is scored in FP32 when its rows or the centroids could exceed the float16 range
  (from their norms), with one warning per process.
- `FitOutput.scores`: each row's float32 score against its centroid, from the same FP32 assignment
  as `labels` (the inner product with `spherical=True`, otherwise the squared distance).
- Benchmarks: every workload re-run with 0.2.0 (same parameters; CPU figures from a run without
  torch), and the GPU dedup runs again on the release code. Dedup end-to-end times moved by a few
  percent either way (GPU: -9% to +6%), CPU-only backend fits by -6% to +27% depending on the
  earlier run compared with (changes beyond 6% only at 5,000 rows or fewer; 1,000 x 384 took 58 to
  64 ms in the earlier runs, 74 ms in 0.2.0); quality columns unchanged.
- Benchmarks: a `dedup-modes` workload (exact and components modes, blocked and exact, at 20,000
  and 50,000 rows, CPU and GPU).
- Benchmarks: a `selection` workload, measuring what GPU selection adds to the first GPU fit of a
  process (fresh processes alternating with an older source tree), the rung probe alone and the
  memory check. On an RX 9060 XT: about 0.23 s on the first fit, nothing measurable afterwards.
- README: a "Dependency versions" section on why `numpy<3` and `faiss-cpu<2` are capped.
- `API.md`: the API reference (every public name, signature, parameter, result field, `info` key
  and error), checked against the code by `tests/test_api_doc.py`. The README keeps the guide and
  links to it; its API and run report tables moved there. It ships in the source distribution.
- `make_assigner(centroids, *, spherical, backend=None)` and the `Assigner` protocol: a reusable
  nearest-centroid assigner (CPU, or the GPU of a `select_backend` result) returning float32
  scores and int64 labels.
- GPU labels stay FP32 under a host's TF32 setting: GPU assignment, `make_assigner` and
  `nearest_centroids(device="gpu")` rank the product's candidates again in exact FP32 when
  reduced-precision products are enabled (falling back to the CPU for rows near a tie with a
  centroid left out).
- `l2_normalize(dtype=np.float64)` and `prepare(normalize_dtype=...)`: the norm computed in
  float64 before the FP32 cast, bit-equal to emeans-haystack's normalisation.
- `dedup(tie_break="index")`: equally similar kept rows resolve to the earliest in keep order
  (emeans-dify's rule); the default `"probe"` keeps 0.1's rule. Only the reported absorber changes.
- `ids=` on `dedup`, `l2_normalize`, `prepare` and `as_matrix`: errors name document ids instead
  of indexes. Without it the messages are unchanged.
- Public `fp32_matmul_reduced()`: whether torch may run FP32 GPU products in reduced precision;
  it does not import torch. `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE` now counts as reduced precision,
  also for emeans-core's own exact paths.
- `dedup(exact=True)`: every pair compared whatever the size, on the GPU with a GPU `device`, a
  GPU `backend`, or `"auto"` with a visible GPU and `n² >= gpu_threshold` (emeans-dify's exact
  mode). `dedup(cluster_size=...)`: clusters of about that many rows. `dedup(blocking=(labels,
  centroids))`: a caller's blocking used as given. `info["check_device"]`, `info["grouping"]`,
  `info["blocking"]`. In both modes a GPU `device` without a usable GPU raises, as in `fit`,
  unless `cpu_fallback=True`.
- `dedup(grouping="components")`: connected-pairs grouping (emeans-lightrag's entity grouping):
  every pair at or above the threshold within the blocking joins one group, which keeps its
  earliest row; linear memory (union-find, blocks built batch by batch); every pair in a block is
  compared. Fuzz-tested against a pair loop.
- `dedup(types=...)` and `ReferenceVectors(types=...)`: type-aware checking (emeans-lightrag's
  same-type rule): rows are only compared with rows and references of their own type, in either
  grouping; tested equal to one run per type.
- `BlockSimilarities`: inner products (cosine similarities for unit rows) of padded index blocks
  on the CPU or a torch GPU, FP32 at and above `threshold - 0.02` under TF32/bf16 products;
  `similarities()` and `pairs()`.
- Explanations when torch sees no GPU although one seems present (a torch build for the wrong
  vendor or CPU-only, `*_VISIBLE_DEVICES`, device permissions, a broken torch install): logged
  once, in `fallback_reason`, in the error a GPU `device` raises, and in
  `backend_info()["gpu_problem"]` (with `gpu_device`, the GPU name).

### Changed

- Behaviour an integration may notice (details in the entries below and above): `device="cuda"`
  on an AMD GPU warns once (Deprecated); error messages for a missing GPU name the device asked
  for and give a new reason (`device='cuda' was requested but no usable GPU: ...`, where 0.1 said
  `device='cuda' was requested but no GPU is visible to torch (install ...)`); `dedup` on a small
  input with a GPU `device` and no usable GPU of that kind raises (Fixed); `fit` and
  `nearest_centroids` raise `ValueError` for NaN or infinite rows, `match_external` for NaN or
  infinite candidates, `dedup(external=...)` of the wrong type instead of `AttributeError`, and
  `nearest_centroids` for rows of the wrong dimension instead of `AssertionError` (Fixed); errors
  about reference vectors start with `ReferenceVectors:` and name reference ids (a NaN reference
  row used to be reported as `... at document index(es) [0]`); the first GPU fit of a process takes about 0.23 s longer (GPU
  selection's probe); a GPU whose first engine fails its probe now runs on the next rung of the
  ladder instead of failing; and hosts that set `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=1` now get the
  FP32 re-check of GPU labels and candidates, which is slower.
- `precision="fp16"` GPU fits convert the rows to float16 on the host while copying them, so the
  GPU no longer holds a float32 copy as well (in the benchmark at 1,000,000 x 1024, peak GPU
  memory went from 5.83 to 3.97 GiB).
- When emeans-core imports torch itself (a GPU run or check, `backend_info()`, `collect_env()`),
  it imports faiss first unless the application already imported torch. With torch first, faiss
  CPU fits ran slower (each loads its own OpenMP runtime); on the benchmark machine, CPU fits of
  1,000 x 384 after emeans-core's own torch import took about 57 ms, the time of a process without
  torch, instead of about 103 ms (fresh processes, not recorded in BENCHMARKS.md). The cost is
  faiss's own import (about 60 ms there, once) when nothing loaded it yet. It also keeps results:
  in a process where emeans-core had loaded torch, CPU fits could give a different (equally valid)
  clustering than without torch (threads summing in another order); they now give the same
  centroids, bit for bit (checked at 300,000 x 384, k=548, on the benchmark machine). An
  application that imports torch before faiss is still affected, in speed and possibly in
  results: import faiss first.

### Deprecated

- `device="cuda"` on an AMD GPU. New device names: `device="gpu"` asks for any GPU torch sees and
  `device="rocm"` for an AMD GPU only (an NVIDIA GPU then counts as no usable GPU: an error, or the
  CPU with `cpu_fallback=True`), in `fit`, `dedup`, `select_backend`, `nearest_centroids` and
  `BlockSimilarities`. `"cuda"` keeps torch's meaning in 0.2 (any GPU, since torch's ROCm builds
  call an AMD GPU `"cuda"`), with one `FutureWarning` per process on an AMD GPU; from 0.3 it will
  mean an NVIDIA GPU only. Integrations passing `"cuda"` should move to `"gpu"`. Error messages
  now name the device asked for (`device='gpu' was requested but ...`, with the device given). The warning is attributed
  to the caller's code; under `-W error` every such call raises.

### Fixed

- `match_external` rejects candidate vectors with NaN or infinite values (`ValueError`): a NaN
  candidate won the comparison and hid a real match, so a duplicate was kept.
- `fit` and `nearest_centroids` reject NaN or infinite values, and `nearest_centroids` rows whose
  dimension differs from the centroids, with a `ValueError` naming the first rows (the new
  `make_assigner(...).assign` checks the same way). In 0.1.1, `fit` failed with an unrelated engine
  error, and `nearest_centroids` returned label -1 for such rows (which picks the last centroid
  when used as an index) or an `AssertionError` for a wrong dimension. The check streams through
  the rows, converting them once, as row sums (one matrix-vector product, then a value-by-value
  check of suspect rows only): about 3 ms for 100,000 x 384, 36 ms for 1,000,000 x 384 and 69 ms
  for 1,000,000 x 1024 on the benchmark machine (not recorded in BENCHMARKS.md); `dedup` does not
  repeat it.
- `dedup` on a small input (compared without clustering) with a GPU `device` now checks that GPU
  like every other path: without a usable GPU of that kind it raises unless `cpu_fallback=True`
  (in 0.1 the device was ignored there). Such inputs are still compared on the CPU.
- `dedup(external=...)` of the wrong type raises `ValueError` instead of `AttributeError`.
- `EmbeddingCache.get_many` returns copies: editing a returned vector changed the cache.
- `EmbeddingCache.put_many` with different numbers of texts and vectors, or a value that is not a
  number, raised after storing the first pairs and skipped the eviction, leaving the cache above
  `maxsize`; it now raises before storing anything. It takes any iterables.
- `dedup` checks `keep="longest"` without `lengths`, and reference vectors (count, dimension,
  NaN, infinite or all-zero rows), before clustering: these errors came only after a clustering
  run that could take minutes on a large input. The reference copies made for the check are
  dropped before clustering, so it needs no more memory. Errors about reference rows start with
  `ReferenceVectors:` and name their ids.
- `dedup` on rows that are not float32 (float64, lists) no longer keeps a second float32 copy of
  them while clustering runs (with `normalize=True`).
- `dedup(keep="longest")` with `lengths` as an unsigned integer array (`uint8` to `uint64`) kept
  the shortest text: negating unsigned values wraps around, so a length of 0 sorted first. Lists
  and signed or float arrays were not affected.
- `EmbeddingCache.put_many` rejects a string given as a vector (it was stored as one number per
  character) or as `texts` (one entry per character).

## [0.1.1] - 2026-12-05

### Fixed

- `dedup` on the GPU no longer falls back to the CPU when the host process set torch >= 2.9's
  `fp32_precision` flags (`torch.backends.fp32_precision` or
  `torch.backends.cuda.matmul.fp32_precision`). The reduced-precision check called the legacy
  getters (`torch.get_float32_matmul_precision()`, `allow_tf32`), which raise once those flags are
  set; the error was caught as a GPU failure, so the whole check reran on the CPU with the warning
  "GPU duplicate check failed". Results were correct, but slower. The check now reads the new
  flags first, the legacy ones only when readable, and treats a setting it cannot read as reduced
  precision (GPU candidates recomputed in FP32 on the CPU).

## [0.1.0] - 2026-12-04

First release.

### Added

- The e-means clustering backend and the near-duplicate check of emeans-langchain 0.1.1, moved
  here with unchanged results so that every emeans integration shares one copy: CPU (faiss-cpu `NumpyEmeans`)
  and GPU (emeans-rocm or stock faiss e-means through torch) backends with the same defaults
  (`init="auto"`, `nepochs=None`, `device="auto"` threshold, single-threaded small CPU fits), the
  two-pass leader-rule duplicate check with e-means blocking and neighbouring-cluster probes, the
  reduced-precision guard for GPU products, and row-chunked normalisation.
- Public API: `dedup`, `DedupReport`, `DuplicateDrop`, `ReferenceVectors`, `match_external`,
  `ExternalMatches`, `fit`, `FitOutput`, `prepare`, `nearest_centroids`, `l2_normalize`,
  `as_matrix`, `clamp_k`, `EmbeddingCache`, `backend_info`, `collect_env`, `warn_once`,
  `reset_backend_cache`, `DEFAULT_GPU_THRESHOLD`, `__version__`. Backend messages go to the
  `emeans_core` logger.
- `python -m emeans_core.env`: sanitised platform manifest; integrations add their own version and
  source commit through `collect_env(project=..., project_file=...)`.
- `[rocm]` extra (emeans-rocm, no torch).
- Tests moved with the code (fuzzing against the reference loop, exact ties, reduced-precision
  emulation, piles with a memory bound, GPU tests), a parity test against outputs of emeans-langchain
  0.1.1 (a stored baseline, and in CI a baseline recorded on the runner), and a check of every
  Python example of the README.
- Benchmarks (dedup on synthetic vectors, backend, seeding defaults) with the results
  emeans-langchain recorded on the same code, plus two CPU-only runs of the backend workload made
  with emeans-core. The backend table shows CPU fits from a CPU-only process and from the GPU run
  (torch imported first, which slowed its CPU fits of 500 to 5,000 rows) in separate columns.

[Unreleased]: https://github.com/ogaude/emeans-core/compare/v0.2.10...HEAD
[0.2.10]: https://github.com/ogaude/emeans-core/compare/v0.2.9...v0.2.10
[0.2.9]: https://github.com/ogaude/emeans-core/compare/v0.2.8...v0.2.9
[0.2.8]: https://github.com/ogaude/emeans-core/compare/v0.2.7...v0.2.8
[0.2.7]: https://github.com/ogaude/emeans-core/compare/v0.2.6...v0.2.7
[0.2.6]: https://github.com/ogaude/emeans-core/compare/v0.2.5...v0.2.6
[0.2.5]: https://github.com/ogaude/emeans-core/compare/v0.2.4...v0.2.5
[0.2.4]: https://github.com/ogaude/emeans-core/compare/v0.2.3...v0.2.4
[0.2.3]: https://github.com/ogaude/emeans-core/compare/v0.2.2...v0.2.3
[0.2.2]: https://github.com/ogaude/emeans-core/compare/v0.2.1...v0.2.2
[0.2.1]: https://github.com/ogaude/emeans-core/compare/v0.2.0...v0.2.1
[0.2.0]: https://github.com/ogaude/emeans-core/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/ogaude/emeans-core/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/ogaude/emeans-core/releases/tag/v0.1.0
