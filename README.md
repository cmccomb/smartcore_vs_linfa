# SmartCore vs Linfa

A static benchmark explorer for matched classical machine-learning workloads in Rust. The comparison measures elapsed time and retired CPU instructions for native [SmartCore](https://docs.rs/crate/smartcore/0.9.1) and [Linfa](https://docs.rs/crate/linfa/0.9.0) implementations on the same deterministic datasets, checks model parity before publication, and shows both individual cases and pooled ratios.

[Open the benchmark explorer](https://cmccomb.com/smartcore_vs_linfa/)

## Open or rebuild the explorer

Build the single-file site from the included run with Python 3.11 or later.

```sh
python3 scripts/build_site.py
```

Open `dist/index.html` directly or serve it from a static host. The site includes its data and requires no frontend dependencies. To choose a different path, use `--output path/to/index.html`. The GitHub Pages workflow builds and deploys the checked-in benchmark snapshot.

Retired-instruction counts require Apple CPU Counters from full Xcode. On macOS, regenerate them before building the site with:

```sh
python3 scripts/run_operation_counts.py
```

The operation-count workflow repeats this measurement on an Apple-silicon GitHub runner and uploads the exact-coverage JSON as a CI artifact.

## Rerun the benchmarks

Install Rust and Python 3.11 or later, then run:

```sh
python3 scripts/run_benchmarks.py
```

The runner checks every model pair, measures the libraries in both execution orders, replaces `data/run.json`, and rebuilds the explorer. A full run can take several hours because every published case receives two Criterion passes. Add `--preview` for a shorter development run over the small and medium datasets.

The saved environment records the CPU, operating system, compiler, crate versions, thread count, sampling settings, and source revision. The included measurements were collected on an Apple M3 using rustc 1.100.0, SmartCore 0.9.1, and Linfa 0.9.0.

## What is being compared

- The suite covers regression, classification, clustering, and dimensionality reduction. Small, medium, large, and extra-large fixtures contain 100 × 10, 1,000 × 50, 10,000 × 100, and 100,000 × 100 rows × features.
- Extra-large cases use 10 samples per pass. Kernel SVMs and hierarchical clustering stop at medium; Gaussian Naive Bayes and DBSCAN stop at large because their measured scaling would otherwise dominate the suite.
- Each pair receives the same deterministic records and targets. Supervised models use an independently seeded 1,024-row holdout for the quality gate.
- Timings include native fit and model teardown. DBSCAN and hierarchical clustering include producing labels, while PCA and SVD include producing their full measured outputs. Retired instructions are measured over the same logical operation in separate signposted batches, with fixture preparation outside the interval.
- Each case runs in two fresh Criterion processes, once with SmartCore first and once with Linfa first. Both passes use one Rayon thread and the same logical CPU when Linux affinity is available.
- The site combines per-sample iteration times into box plots. A pair ratio is the geometric mean of the two within-pass median ratios.
- Category pools give each algorithm equal weight after averaging its measured sizes. Size pools use the algorithms available at that size. Every pooled row can be expanded to inspect its contributors.
- Model parity is a publication gate, not a claim that the libraries expose identical APIs. The checks compare held-out predictions, fitted parameters or margins where appropriate, clustering partitions, projections, singular values, and reconstructions.

The results describe these synthetic fixtures, library versions, and one benchmark machine. Retired instructions are native hardware counts, not source-level operation counts, and should be read as a reproducible comparison of the measured workloads rather than a universal ranking.
