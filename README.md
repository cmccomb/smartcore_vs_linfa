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

The [checked-in Criterion report](criterion/report/index.html) and the plots below show the run described in the [benchmark provenance](criterion/provenance.txt). The table above describes the versions used by the current source.

## Running the benchmarks

Run `cargo test --locked` to check the library and its examples. Run `cargo bench --locked --bench my_benchmark` to generate a fresh report at `target/criterion/report/index.html`. The lockfile records the exact dependencies used for both commands.

## Considerations Besides Execution Time
Over the process of creating this benchmark study, a few additional differences between the libraries emerged.

### Documentation
The documentation for `smartcore` is a bit more consistent across algorithms. This may be due to the fact that it is maintained in a single crate.

### Dependencies
Both libraries use their pure-Rust defaults in this suite. Linfa offers optional BLAS/LAPACK backends for algorithms that support them.

### Dataset Determinism
Benchmark datasets are generated from a fixed seed for each [dataset size](src/utils.rs) and scenario (regression, classification, or clustering). Both libraries receive the same input data for each case.

## Results
### Regression
#### [Linear Regression](criterion/Linear%20Regression/report/index.html)
_No customization needed to equate algorithms._

![](criterion/Linear%20Regression/report/violin.svg)

#### [Elastic Net](criterion/Elastic%20Net/report/index.html)

![](criterion/Elastic%20Net/report/violin.svg)


#### [Support Vector Regression](criterion/Support%20Vector%20Regression/report/index.html)

![](criterion/Support%20Vector%20Regression/report/violin.svg)



### Classification
#### [Logistic Regression](criterion/Logistic%20Regression/report/index.html)

The benchmark uses SmartCore's defaults and sets Linfa's gradient tolerance to `1e-8` and maximum iterations to `1000`.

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

![](criterion/DBSCAN%20Clustering/report/violin.svg)

### Dimensionality Reduction
#### [PCA](criterion/PCA/report/index.html)

Both libraries fit three components. Before timing, the benchmark divides the shared input by `sqrt(n - 1)`, where `n` is the sample count. This preserves the principal directions and lets Linfa's iterative solver work at the scale of the sample covariance.

![](criterion/PCA/report/violin.svg)
