# SmartCore vs Linfa

The [benchmark explorer](https://cmccomb.com/smartcore_vs_linfa/) compares fit time for classical machine learning in Rust. Filter by dataset size and task, inspect timing distributions and median confidence intervals, and download the measurements as CSV. The pooled view shows geometric mean SmartCore/Linfa time ratios by category or dataset size. Category pools combine each algorithm’s available sizes before pooling across algorithms. Size pools use the algorithms measured at that size. Timing boxes use Criterion’s per-sample time per iteration. Results include the [Criterion report](https://cmccomb.com/smartcore_vs_linfa/criterion/report/index.html), [model quality checks](https://cmccomb.com/smartcore_vs_linfa/criterion/quality.txt), and [run provenance](https://cmccomb.com/smartcore_vs_linfa/criterion/provenance.txt).

## Algorithms

| Algorithm                      | SmartCore 0.9.1 | Linfa 0.9.0  | Benchmarked here? |
|:-------------------------------|:----------------|:-------------|:------------------|
| Linear Regression              | ✓               | ✓            | ✓                 |
| Ridge Regression               | ✓               | ✓            |                   |
| LASSO Regression               | ✓               | ✓            |                   |
| Decision Tree Regression       | ✓               |              |                   |
| Random Forest Regression       | ✓               |              |                   |
| Support Vector Regression      | ✓               | ✓            | ✓                 |
| KNN Regression                 | ✓               |              |                   |
| Elastic Net Regression         | ✓               | ✓            | ✓                 |
| Partial Least Squares          |                 | ✓            |                   |
| Logistic Regression            | ✓               | ✓            | ✓                 |
| Decision Tree Classification   | ✓               | ✓            | ✓                 |
| Random Forest Classification   | ✓               | ✓            |                   |
| Support Vector Classification  | ✓               | ✓            | ✓                 |
| KNN Classification             | ✓               |              |                   |
| Gaussian Naive Bayes           | ✓               | ✓            | ✓                 |
| K-Means                        | ✓               | ✓            | ✓                 |
| DBSCAN                         | ✓               | ✓            | ✓                 |
| Hierarchical Clustering        | ✓               | ✓            |                   |
| OPTICS                         |                 | ✓            |                   |
| Gaussian Mixture Model         |                 | ✓            |                   |
| PCA                            | ✓               | ✓            | ✓                 |
| ICA                            |                 | ✓            |                   |
| SVD                            | ✓               |              |                   |
| t-SNE                          |                 | ✓            |                   |
| Diffusion Mapping              |                 | ✓            |                   |

Regression, classification, clustering, and PCA use seeded synthetic fixtures of 100 × 10, 1,000 × 50, and 10,000 × 100 (rows × features). Support vector methods use the small and medium fixture sizes. Both libraries see the same records and targets for a case. Published results cover these workloads and parameter settings on one hosted runner.

## Reproduce a run

```sh
RAYON_NUM_THREADS=1 cargo test --release --locked -- --show-output
RAYON_NUM_THREADS=1 cargo bench --locked --bench my_benchmark -- --warm-up-time 1 --measurement-time 2 --sample-size 30
```

The locked benchmark builds the Criterion report at `target/criterion/report/index.html`. For the large Gaussian Naive Bayes pair, the harness collects 10 samples per library. Timing excludes fixture generation, input conversion, and quality evaluation. Each case consumes its output through `black_box`, and teardown occurs in the timed loop. DBSCAN measures producing labels on the shared input. SmartCore uses fit and predict, and Linfa uses transform.

Binary classification uses shuffled overlapping classes with four informative features and two correlated measurements. Regression uses up to eight informative features and Gaussian response noise with standard deviation 0.3. K-means has five generating blobs at each size. DBSCAN has known clusters and 5% uniform outliers. PCA uses three known correlated latent factors with independent feature noise.

## Model parity

Each library trains and predicts on the same five folds within each medium supervised dataset. The checks require at least 95% cross-library classification agreement, or 85% for decision trees. Regression checks use cross-library prediction RMSE thresholds of 0.000001 for ordinary least squares, 0.01 for Elastic Net, and 0.09 for SVR on a unit-variance signal.

Clustering reports adjusted Rand agreement with the generating labels and between libraries at each size. A value of one means the partitions agree up to label renaming. DBSCAN checks both precision and recall for the known outliers. PCA compares the recovered subspaces against the generating directions and each other, with a minimum cross-library overlap of 0.99. This check is invariant to signs and rotations of the bases.

Elastic Net fits the same centered design and objective. SmartCore uses alpha 0.075 and L1 ratio 2/3 for its squared-error convention, equivalent to Linfa's penalty 0.05 and L1 ratio 0.5. The libraries retain their native optimizers, and seeded k-means++ initialization and stopping criteria can yield different paths to the fitted models.

## Historical report

The repository keeps the [August 2022 report](criterion/report/index.html) and its [provenance](criterion/provenance.txt). GitHub Actions publishes the current report and the explorer directly to Pages.
