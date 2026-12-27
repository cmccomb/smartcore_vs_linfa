<div style="width:600px; height: 200px; display: table; text-align: center; margin:auto;">
    <img src="https://raw.githubusercontent.com/rust-ml/linfa/1ba884495e4e2c44d2ef68b220da1f525ad518a5/mascot.svg" width="150"> 
    <span style="display: table-cell; vertical-align: middle; font-size: 32px;">vs</span>
    <img src="https://smartcorelib.org/assets/logo/smartcore.png" width="150">
</div>

## About
This repository compares training times for selected algorithms in [SmartCore](https://docs.rs/crate/smartcore/0.9.1) and [Linfa](https://docs.rs/crate/linfa/0.9.0), two machine learning libraries for Rust.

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

The [public benchmark site](https://cmccomb.com/smartcore_vs_linfa/) shows the latest deployed run, with [benchmark provenance](https://cmccomb.com/smartcore_vs_linfa/criterion/provenance.txt) and [model quality checks](https://cmccomb.com/smartcore_vs_linfa/criterion/quality.txt). In the GitHub repository, the [checked-in Criterion report](criterion/report/index.html) and inline plots are the August 2022 archive. The table above describes the current source.

## Running the benchmarks

Run `cargo test --release --locked -- --show-output` to check the library, its examples, and the model quality checks. Run `cargo bench --locked --bench my_benchmark` to generate a fresh report at `target/criterion/report/index.html`. The lockfile records the exact dependencies used for both commands.

GitHub Actions publishes the report from `main`. It collects 30 samples per case, with 10 samples for each library in the large Gaussian Naive Bayes pair because individual fits can take tens of seconds. The model quality checks run outside timed measurements.

## Considerations Besides Execution Time
Over the process of creating this benchmark study, a few additional differences between the libraries emerged.

### Documentation
The documentation for `smartcore` is a bit more consistent across algorithms. This may be due to the fact that it is maintained in a single crate.

### Dependencies
Both libraries use their pure-Rust defaults in this suite. Linfa offers optional BLAS/LAPACK backends for algorithms that support them.

### Dataset Determinism
Benchmark datasets are generated from a fixed seed for each [dataset size](https://github.com/cmccomb/smartcore_vs_linfa/blob/main/src/utils.rs) and scenario (regression, classification, or clustering). Both libraries receive the same input data for each case.

## Results
### Regression
#### [Linear Regression](criterion/Linear%20Regression/report/index.html)
_No customization needed to equate algorithms._

![](criterion/Linear%20Regression/report/violin.svg)

#### [Elastic Net](criterion/Elastic%20Net/report/index.html)

![](criterion/Elastic%20Net/report/violin.svg)


#### [Support Vector Regression](criterion/Support%20Vector%20Regression/report/index.html)

Both implementations use a linear kernel, `C = 1`, and a loss epsilon of `0.1`. The quality check reports prediction RMSE on a shared 20% holdout from the medium fixture.

![](criterion/Support%20Vector%20Regression/report/violin.svg)



### Classification
#### [Logistic Regression](criterion/Logistic%20Regression/report/index.html)

Both implementations use L2 regularization with `alpha = 1`. Linfa uses a gradient tolerance of `1e-8` and a limit of `1000` iterations. The quality check reports accuracy on a shared 20% holdout from the medium fixture.

![](criterion/Logistic%20Regression/report/violin.svg)

#### [Decision Tree](criterion/Decision%20Tree%20Classification/report/index.html)

![](criterion/Decision%20Tree%20Classification/report/violin.svg)

#### [Gaussian Naive Bayes](criterion/Gaussian%20Naive%20Bayes/report/index.html)

![](criterion/Gaussian%20Naive%20Bayes/report/violin.svg)

#### [Support Vector Classification](criterion/Support%20Vector%20Classification/report/index.html)

![](criterion/Support%20Vector%20Classification/report/violin.svg)



### Clustering
#### [K-Means](criterion/K-Means%20Clustering/report/index.html)

Both implementations use a limit of 10 iterations. Linfa uses a single run.

![](criterion/K-Means%20Clustering/report/violin.svg)

#### [DBSCAN](criterion/DBSCAN%20Clustering/report/index.html)

Both implementations use five minimum points and a radius of `sqrt(2d)`, where `d` is the feature count. This radius is the root mean square distance between independent points from the same synthetic blob. The quality check verifies that each library recovers the known clusters at all three sizes.

![](criterion/DBSCAN%20Clustering/report/violin.svg)

### Dimensionality Reduction
#### [PCA](criterion/PCA/report/index.html)

Both libraries fit three components. Before timing, the benchmark divides the shared input by `sqrt(n - 1)`, where `n` is the sample count. This preserves the principal directions and lets Linfa's iterative solver work at the scale of the sample covariance.

![](criterion/PCA/report/violin.svg)
