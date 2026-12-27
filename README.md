# SmartCore vs Linfa

The [benchmark explorer](https://cmccomb.com/smartcore_vs_linfa/) compares fit time for classical machine learning in Rust. Filter by dataset size and task, inspect timing distributions and median confidence intervals, and download the measurements as CSV. The pooled view shows geometric mean SmartCore/Linfa time ratios by category or dataset size. Category pools combine each algorithm’s available sizes before pooling across algorithms. Size pools use the algorithms measured at that size. Timing boxes use Criterion’s per-sample time per iteration. Results include the [Criterion report](https://cmccomb.com/smartcore_vs_linfa/criterion/report/index.html), [model quality checks](https://cmccomb.com/smartcore_vs_linfa/criterion/quality.txt), and [run provenance](https://cmccomb.com/smartcore_vs_linfa/criterion/provenance.txt).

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
| Decision tree classification | ✓ | ✓ | All |
| Random forest classification | ✓ | Bootstrapped tree ensemble | All |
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
RAYON_NUM_THREADS=1 cargo test --release --locked -- --show-output
RAYON_NUM_THREADS=1 cargo bench --locked --bench my_benchmark -- --warm-up-time 1 --measurement-time 2 --sample-size 30
```

The locked benchmark builds the Criterion report at `target/criterion/report/index.html`. Flat sampling uses a fixed iteration count within a case and plots the average time per iteration in each sample. For the large Gaussian Naive Bayes pair, the harness collects 10 samples per library. Timing excludes fixture generation, input conversion, and quality evaluation. Each case consumes its output through `black_box`, and teardown occurs in the timed loop. DBSCAN and hierarchical clustering measure producing labels from the shared input. Hierarchical timings include computing pairwise distances or the Gaussian kernel.

Binary classification uses shuffled overlapping classes with four informative features and two correlated measurements. Regression uses up to eight informative features and Gaussian response noise with standard deviation 0.3. Bernoulli Naive Bayes uses the same features thresholded at zero. Multinomial Naive Bayes uses Poisson counts with six informative features. K-means and hierarchical clustering have five generating blobs at each measured size. DBSCAN has known clusters and 5% uniform outliers. PCA uses three known correlated latent factors with independent feature noise.

## Model parity

Each library trains and predicts on the same five folds within each medium supervised dataset. The checks require at least 95% cross-library classification agreement, or 85% for tree models. Regression checks use cross-library prediction RMSE thresholds of 0.000001 for ordinary least squares, 0.0001 for ridge, 0.01 for lasso and Elastic Net, and 0.09 for SVR on a unit-variance signal.

Clustering reports adjusted Rand agreement with the generating labels and between libraries at each size. A value of one means the partitions agree up to label renaming. DBSCAN checks both precision and recall for the known outliers. PCA compares the recovered subspaces against the generating directions and each other, with a minimum cross-library overlap of 0.99. This check is invariant to signs and rotations of the bases. SVD compares the ordered singular values and verifies that both compact decompositions reconstruct the input.

Elastic Net fits the same centered design and objective. SmartCore uses alpha 0.075 and L1 ratio 2/3 for its squared-error convention, equivalent to Linfa's penalty 0.05 and L1 ratio 0.5. The libraries retain their native optimizers. The tree ensembles fit 15 bootstrapped Gini trees with the decision tree limits. SmartCore considers all features at each split, and Linfa draws the same number of columns with replacement per tree. K-means uses seeded k-means++ initialization and the libraries’ native stopping rules.

## Historical report

The repository keeps the [August 2022 report](criterion/report/index.html) and its [provenance](criterion/provenance.txt). GitHub Actions publishes the current report and the explorer directly to Pages.
