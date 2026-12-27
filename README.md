# SmartCore vs Linfa

The [benchmark explorer](https://cmccomb.com/smartcore_vs_linfa/) compares native SmartCore and Linfa operations on matched machine-learning workloads. It shows timing distributions, ratios and confidence intervals for each measurement pass, and pooled ratios across the measured cases. The site includes downloadable sample and summary CSVs, both Criterion reports, [model parity checks](https://cmccomb.com/smartcore_vs_linfa/criterion/quality.txt), and [run provenance](https://cmccomb.com/smartcore_vs_linfa/criterion/provenance.txt).

## Algorithms

| Algorithm | SmartCore 0.9.1 | Linfa 0.9.0 ecosystem | Benchmark sizes |
|:---|:---|:---|:---|
| Ordinary least squares | ✓ | ✓ | All |
| Ridge regression | ✓ | Gaussian GLM | All |
| Lasso regression | ✓ | Elastic Net with L1 ratio 1 | All |
| Elastic Net | ✓ | ✓ | All |
| Support vector regression | ✓ | ✓ | Small, medium |
| Decision tree regression | ✓ | — | — |
| Random forest regression | ✓ | — | — |
| K-nearest neighbors regression | ✓ | — | — |
| Huber regression | ✓ | — | — |
| XGBoost regression | ✓ | — | — |
| Partial least squares | — | ✓ | — |
| Isotonic regression | — | ✓ | — |
| Least-angle regression | — | ✓ | — |
| Logistic regression | ✓ | ✓ | All |
| Decision stump classification | ✓ | ✓ | All |
| Deeper decision tree classification | ✓ | ✓ | — |
| Random forest classification | ✓ | Bootstrapped tree ensemble | — |
| Support vector classification | ✓ | ✓ | Small, medium |
| K-nearest neighbors classification | ✓ | — | — |
| Gaussian Naive Bayes | ✓ | ✓ | All |
| Bernoulli Naive Bayes | ✓ | ✓ | All |
| Multinomial Naive Bayes | ✓ | ✓ | All |
| Categorical Naive Bayes | ✓ | — | — |
| Extra Trees | ✓ | — | — |
| AdaBoost classification | — | ✓ | — |
| FTRL classification | — | ✓ | — |
| One-class SVM | — | ✓ | — |
| K-means | ✓ | ✓ | All |
| DBSCAN | ✓ | ✓ | All |
| Hierarchical clustering | ✓ | ✓ | Small, medium |
| OPTICS | — | ✓ | — |
| Gaussian mixture models | — | ✓ | — |
| PCA | ✓ | ✓ | All |
| Compact SVD | ✓ | linfa-linalg | All |
| Linear discriminant analysis | ✓ | — | — |
| Fast ICA | — | ✓ | — |
| t-SNE | — | ✓ | — |
| Diffusion maps | — | ✓ | — |
| Random projection | — | ✓ | — |

All sizes are 100 × 10, 1,000 × 50, and 10,000 × 100 (rows × features). Benchmark pairs use native library implementations and the same records and targets. Support vector methods use the two smaller fixtures to bound solver time. Hierarchical clustering uses those fixtures to bound the quadratic distance computation and storage. [SmartCore algorithms](https://docs.rs/crate/smartcore/0.9.1), [Linfa packages](https://docs.rs/crate/linfa/0.9.0)

## Reproduce a run

```sh
python3 scripts/run_benchmarks.py target/benchmark-run target/benchmark-site
```

The runner takes a fresh result directory and writes the explorer to the second path. Add `--preview` for short timing passes over small and medium cases. Both modes require model parity at every published size. GitHub Actions uses the full protocol on the main branch.

### Timed work

Each pair receives the same deterministic records and targets. Measurements include native fit and model teardown. SVD computes and releases both sets of singular vectors. DBSCAN and hierarchical clustering measure producing labels for the input rows. SmartCore DBSCAN calls fit followed by predict on those rows, and Linfa returns labels from one transform. Hierarchical clustering includes constructing pairwise distances or the Gaussian kernel. Fixture generation, conversion to library input formats, and parity checks take place before timing.

### Timing and uncertainty

Each case runs in two fresh Criterion processes on the same machine. SmartCore goes first in one pass and Linfa goes first in the other. The runner uses one Rayon thread and pins both passes to the same available logical CPU on Linux. In each full pass, Criterion targets a one-second warm-up and two seconds of measurement with 30 flat samples per library. Large Gaussian Naive Bayes uses 10 samples per library in each pass. Slow cases take longer than the target to collect the required sample count. On the Apple M1 validation machine, the full protocol took several minutes per pass for the slowest cases alone. Preview timing uses 0.1 seconds of warm-up and 0.25 seconds of measurement with 10 samples. [Criterion sampling modes](https://docs.rs/criterion/0.8.2/criterion/enum.SamplingMode.html)

Each sample records its elapsed time and iteration count. The box plots show the distribution of `elapsed / iterations` across both passes. Each pair's ratio is the geometric mean of its two within-pass median ratios. The site exposes both ratios and each library's Criterion bootstrap interval for the median in each pass. The intervals describe within-pass sampling uncertainty. Differences between passes expose order effects or machine drift, which can matter even for tight within-pass intervals.

Category pools average each algorithm's size ratios geometrically, then give each algorithm equal weight. Size pools use the algorithms measured at that size. The pools describe these synthetic fixtures, library versions, and machine. Rows and features both change across dataset sizes.

## Model parity

The gate checks each algorithm and size used by the timing suite. Supervised checks fit the exact timing fixture and predict on an independently seeded 1,024-row holdout with the same generating process and feature count. The checks cover seven classifiers and five regressors. Both classifiers in each pair must attain at least 70% accuracy and agree on at least 99% of holdout labels. Logistic regression also compares coefficients and intercepts. Gaussian Naive Bayes compares log odds, and SVC compares continuous margins with an RMSE bound of 0.05. The decision stump gate checks the split boundary and leaf predictions directly.

Regression requires both holdout RMSEs below 0.5 on a unit-variance signal with response noise of 0.3. Cross-library predictive RMSE must stay below 10⁻⁶ for OLS, 10⁻⁴ for ridge, 10⁻³ for lasso and Elastic Net, and 10⁻² for SVR. SVC uses a linear kernel, C = 1, and 20 SmartCore training epochs. SVR uses a linear kernel, C = 10 / training rows, and loss epsilon 0.1. Both support-vector comparisons set optimizer tolerance to 10⁻⁵. Elastic Net uses SmartCore alpha 0.075 and L1 ratio 2/3, equivalent to Linfa penalty 0.05 and L1 ratio 0.5 under their respective loss conventions.

Both trees fit one Gini split with at least ten observations to split and at least five per leaf. SmartCore's root is level one and Linfa's root is depth zero, so the corresponding limits are two and one. Deeper trees disagreed on held-out labels. SmartCore's forest considers all features at each split in the previous configuration, while Linfa's ensemble samples columns with replacement for each tree. The timing suite uses the matched stump and omits the forest/ensemble pair.

All three clustering checks require identical partitions up to label renaming. K-means also compares Linfa's reported centroids to the empirical means of SmartCore's assigned clusters. DBSCAN requires identical noise masks and checks outlier recovery against the generating labels. PCA compares projection matrices and the reconstructed centered projections. SVD compares ordered singular values and checks both reconstructions against the input.

Binary classification uses shuffled overlapping classes with four informative features and two correlated measurements. Regression uses eight informative features. Bernoulli Naive Bayes thresholds the binary classification features at zero and multinomial Naive Bayes uses Poisson counts with six informative features. K-means and hierarchical clustering use five generating blobs. DBSCAN includes 5% uniform outliers. PCA and SVD use three correlated latent factors with independent feature noise.

## Historical report

The repository keeps the [August 2022 report](criterion/report/index.html) and its [provenance](criterion/provenance.txt). GitHub Actions publishes the current report and the explorer directly to Pages.
