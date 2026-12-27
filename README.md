# SmartCore vs Linfa

The [benchmark explorer](https://cmccomb.com/smartcore_vs_linfa/) compares fit time for classical machine learning in Rust. Filter by dataset size and task, inspect median times and confidence intervals, and download the measurements as CSV. The pooled view summarizes SmartCore/Linfa timing ratios overall, by supervised or unsupervised learning, and by task. Results include the [Criterion report](https://cmccomb.com/smartcore_vs_linfa/criterion/report/index.html), [model quality checks](https://cmccomb.com/smartcore_vs_linfa/criterion/quality.txt), and [run provenance](https://cmccomb.com/smartcore_vs_linfa/criterion/provenance.txt).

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

The locked benchmark builds the Criterion report at `target/criterion/report/index.html`. For the large Gaussian Naive Bayes pair, the harness collects 10 samples per library. Timing excludes fixture generation, input conversion, and quality evaluation. Each fit consumes its output through `black_box`, and model destruction occurs in the timed loop.

Binary classification uses overlapping Gaussian classes with four informative features. Regression uses up to eight informative features and Gaussian response noise with standard deviation 0.3. All supervised quality checks use a common 200-row holdout from the medium fixture. DBSCAN verifies the known blobs at each size. K-means compares within-cluster variance on the medium fixture, and PCA compares corresponding principal directions.

## Historical report

The repository keeps the [August 2022 report](criterion/report/index.html) and its [provenance](criterion/provenance.txt). GitHub Actions publishes the current report and the explorer directly to Pages.
