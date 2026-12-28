# Release history

## 0.4.0

- Added native retired-instruction measurements, pooled ratios, CSV exports, provenance, and a time/instructions switch to the explorer.
- Added Apple CPU Counter collection to CI with exact case-coverage validation and downloadable artifacts.
- Kept the expanded 100,000 × 100 workload tier and clarified per-tier coverage throughout the UI.

## 0.3.0

- Added a 100,000 × 100 extra-large dataset tier for 11 workloads, with 10 timing samples per pass.
- Kept kernel SVMs and hierarchical clustering capped at medium, and Gaussian Naive Bayes and DBSCAN capped at large, based on their measured scaling.
- Extended quality gates, pooled comparisons, downloads, documentation, and UI coverage notes to the new tier.

## 0.2.0

- Aligned the repository, README, and benchmark explorer with the matrix-inversion benchmark project.
- Replaced the checked-in Criterion report tree with one portable benchmark snapshot and a self-contained site build.
- Clarified the timing filters, pooled-ratio interpretation, model-quality evidence, downloads, provenance, and mobile layout.

## 0.1.0

- Added matched SmartCore and Linfa workloads, model-parity gates, counterbalanced Criterion runs, pooled comparisons, and the original benchmark explorer.
