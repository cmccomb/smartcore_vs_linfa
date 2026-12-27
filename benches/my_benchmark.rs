use criterion::{
    criterion_group, criterion_main, measurement::WallTime, AxisScale, Bencher, BenchmarkGroup,
    Criterion, PlotConfiguration, SamplingMode,
};
use linfa::Dataset;
use ndarray::Ix1;
use smartcore::linalg::basic::matrix::DenseMatrix;
use smartcore_vs_linfa::{
    array2_to_dense_matrix, dbscan_records, elastic_net_dataset, pca_records, TestSize,
};
use std::hint::black_box;

const ALL_SIZES: [TestSize; 3] = [TestSize::Small, TestSize::Medium, TestSize::Large];
const SMALL_MEDIUM: [TestSize; 2] = [TestSize::Small, TestSize::Medium];

fn benchmark_pair(
    group: &mut BenchmarkGroup<'_, WallTime>,
    size: TestSize,
    smartcore: impl FnMut(&mut Bencher<'_, WallTime>),
    linfa: impl FnMut(&mut Bencher<'_, WallTime>),
) {
    // Flat sampling makes Criterion show average iteration time for each sample.
    group.sampling_mode(SamplingMode::Flat);
    // Alternate which library runs first across dataset sizes.
    if size == TestSize::Medium {
        group.bench_function(format!("{size}/Linfa"), linfa);
        group.bench_function(format!("{size}/Smart"), smartcore);
    } else {
        group.bench_function(format!("{size}/Smart"), smartcore);
        group.bench_function(format!("{size}/Linfa"), linfa);
    }
}

fn linear_regression_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Linear Regression");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &ALL_SIZES {
        benchmark_pair(
            &mut bm,
            *test_size,
            |b| {
                let (x, y) = smartcore_vs_linfa::get_smartcore_regression_data(test_size);
                b.iter(|| {
                    smartcore_vs_linfa::smartcore_linear_regression(black_box(&x), black_box(&y));
                });
            },
            |b| {
                let dataset = smartcore_vs_linfa::get_linfa_regression_data(test_size);
                b.iter(|| smartcore_vs_linfa::linfa_linear_regression(black_box(&dataset)));
            },
        );
    }
}

fn regularized_regression_benchmark(
    c: &mut Criterion,
    name: &str,
    dataset: fn(&TestSize) -> Dataset<f64, f64, Ix1>,
    smartcore: fn(&DenseMatrix<f64>, &Vec<f64>),
    linfa: fn(&Dataset<f64, f64, Ix1>),
) {
    let mut bm = c.benchmark_group(name);
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for size in ALL_SIZES {
        let dataset = dataset(&size);
        let dense = array2_to_dense_matrix(dataset.records()).unwrap();
        let targets = dataset.targets().to_vec();
        benchmark_pair(
            &mut bm,
            size,
            |b| b.iter(|| smartcore(black_box(&dense), black_box(&targets))),
            |b| b.iter(|| linfa(black_box(&dataset))),
        );
    }
}

fn elasticnet_regression_benchmark(c: &mut Criterion) {
    regularized_regression_benchmark(
        c,
        "Elastic Net",
        elastic_net_dataset,
        smartcore_vs_linfa::smartcore_elasticnet_regression,
        smartcore_vs_linfa::linfa_elasticnet_regression,
    );
}

fn ridge_regression_benchmark(c: &mut Criterion) {
    regularized_regression_benchmark(
        c,
        "Ridge Regression",
        smartcore_vs_linfa::get_linfa_regression_data,
        smartcore_vs_linfa::smartcore_ridge_regression,
        smartcore_vs_linfa::linfa_ridge_regression,
    );
}

fn lasso_regression_benchmark(c: &mut Criterion) {
    regularized_regression_benchmark(
        c,
        "Lasso Regression",
        elastic_net_dataset,
        smartcore_vs_linfa::smartcore_lasso_regression,
        smartcore_vs_linfa::linfa_lasso_regression,
    );
}

fn svr_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Support Vector Regression");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &SMALL_MEDIUM {
        benchmark_pair(
            &mut bm,
            *test_size,
            |b| {
                let (x, y) = smartcore_vs_linfa::get_smartcore_regression_data(test_size);
                b.iter(|| {
                    smartcore_vs_linfa::smartcore_svm_regression(black_box(&x), black_box(&y))
                });
            },
            |b| {
                let dataset = smartcore_vs_linfa::get_linfa_regression_data(test_size);
                b.iter(|| smartcore_vs_linfa::linfa_svm_regression(black_box(&dataset)));
            },
        );
    }
}

fn logistic_regression_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Logistic Regression");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &ALL_SIZES {
        benchmark_pair(
            &mut bm,
            *test_size,
            |b| {
                let (x, y) = smartcore_vs_linfa::get_smartcore_classification_data(test_size);
                b.iter(|| {
                    smartcore_vs_linfa::smartcore_logistic_regression(black_box(&x), black_box(&y));
                });
            },
            |b| {
                let dataset = smartcore_vs_linfa::get_linfa_classification_data(test_size);
                b.iter(|| smartcore_vs_linfa::linfa_logistic_regression(black_box(&dataset)));
            },
        );
    }
}

fn decision_tree_classifier_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Decision Tree Classification");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &ALL_SIZES {
        benchmark_pair(
            &mut bm,
            *test_size,
            |b| {
                let (x, y) = smartcore_vs_linfa::get_smartcore_classification_data(test_size);
                b.iter(|| {
                    smartcore_vs_linfa::smartcore_decision_tree_classifier(
                        black_box(&x),
                        black_box(&y),
                    );
                });
            },
            |b| {
                let dataset = smartcore_vs_linfa::get_linfa_classification_data(test_size);
                b.iter(|| smartcore_vs_linfa::linfa_decision_tree_classifier(black_box(&dataset)));
            },
        );
    }
}

fn gnb_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Gaussian Naive Bayes");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &ALL_SIZES {
        if *test_size == TestSize::Large {
            // A single large SmartCore fit can take tens of seconds.
            bm.sample_size(10);
        }
        benchmark_pair(
            &mut bm,
            *test_size,
            |b| {
                let (x, y) = smartcore_vs_linfa::get_smartcore_classification_data(test_size);
                b.iter(|| {
                    smartcore_vs_linfa::smartcore_gnb_classifier(black_box(&x), black_box(&y))
                });
            },
            |b| {
                let dataset = smartcore_vs_linfa::get_linfa_classification_data(test_size);
                b.iter(|| smartcore_vs_linfa::linfa_gnb_classifier(black_box(&dataset)));
            },
        );
    }
}

fn bernoulli_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Bernoulli Naive Bayes");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for size in ALL_SIZES {
        let dataset = smartcore_vs_linfa::bernoulli_dataset(size);
        let dense = array2_to_dense_matrix(dataset.records()).unwrap();
        let targets = dataset.targets().mapv(|label| label as u32).to_vec();
        benchmark_pair(
            &mut bm,
            size,
            |b| {
                b.iter(|| {
                    smartcore_vs_linfa::smartcore_bernoulli_classifier(
                        black_box(&dense),
                        black_box(&targets),
                    )
                })
            },
            |b| b.iter(|| smartcore_vs_linfa::linfa_bernoulli_classifier(black_box(&dataset))),
        );
    }
}

fn multinomial_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Multinomial Naive Bayes");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for size in ALL_SIZES {
        let dataset = smartcore_vs_linfa::multinomial_dataset(size);
        let dense = smartcore_vs_linfa::smartcore_count_records(dataset.records());
        let targets = dataset.targets().mapv(|label| label as u32).to_vec();
        benchmark_pair(
            &mut bm,
            size,
            |b| {
                b.iter(|| {
                    smartcore_vs_linfa::smartcore_multinomial_classifier(
                        black_box(&dense),
                        black_box(&targets),
                    )
                })
            },
            |b| b.iter(|| smartcore_vs_linfa::linfa_multinomial_classifier(black_box(&dataset))),
        );
    }
}

fn random_forest_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Random Forest Classification");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for size in ALL_SIZES {
        benchmark_pair(
            &mut bm,
            size,
            |b| {
                let (x, y) = smartcore_vs_linfa::get_smartcore_classification_data(&size);
                b.iter(|| {
                    smartcore_vs_linfa::smartcore_forest_classifier(black_box(&x), black_box(&y))
                });
            },
            |b| {
                let dataset = smartcore_vs_linfa::get_linfa_classification_data(&size);
                b.iter(|| smartcore_vs_linfa::linfa_forest_classifier(black_box(&dataset)));
            },
        );
    }
}

fn svc_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Support Vector Classification");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &SMALL_MEDIUM {
        benchmark_pair(
            &mut bm,
            *test_size,
            |b| {
                let (x, y) = smartcore_vs_linfa::get_smartcore_classification_data(test_size);
                b.iter(|| {
                    smartcore_vs_linfa::smartcore_svm_classifier(black_box(&x), black_box(&y))
                });
            },
            |b| {
                let dataset = smartcore_vs_linfa::get_linfa_classification_data_as_bool(test_size);
                b.iter(|| smartcore_vs_linfa::linfa_svm_classifier(black_box(&dataset)));
            },
        );
    }
}

fn kmeans_clustering_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("K-Means Clustering");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &ALL_SIZES {
        benchmark_pair(
            &mut bm,
            *test_size,
            |b| {
                let x = smartcore_vs_linfa::get_smartcore_unsupervised_data(test_size);
                b.iter(|| smartcore_vs_linfa::smartcore_kmeans(black_box(&x)));
            },
            |b| {
                let dataset = smartcore_vs_linfa::get_linfa_unsupervised_data(test_size);
                b.iter(|| smartcore_vs_linfa::linfa_kmeans(black_box(&dataset)));
            },
        );
    }
}

fn dbscan_clustering_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("DBSCAN Clustering");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &ALL_SIZES {
        let records = dbscan_records(*test_size);
        let dense = array2_to_dense_matrix(&records).expect("valid DBSCAN matrix");
        benchmark_pair(
            &mut bm,
            *test_size,
            |b| {
                b.iter(|| smartcore_vs_linfa::smartcore_dbscan(black_box(&dense)));
            },
            |b| {
                b.iter(|| smartcore_vs_linfa::linfa_dbscan(black_box(&records)));
            },
        );
    }
}

fn hierarchical_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Hierarchical Clustering");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for size in SMALL_MEDIUM {
        let records = smartcore_vs_linfa::x_unsupervised(&size);
        let dense = array2_to_dense_matrix(&records).unwrap();
        benchmark_pair(
            &mut bm,
            size,
            |b| b.iter(|| smartcore_vs_linfa::smartcore_hierarchical_clustering(black_box(&dense))),
            |b| b.iter(|| smartcore_vs_linfa::linfa_hierarchical_clustering(black_box(&records))),
        );
    }
}

fn pca_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("PCA");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &ALL_SIZES {
        let records = pca_records(*test_size);
        let x = array2_to_dense_matrix(&records).expect("valid PCA matrix");
        let dataset = Dataset::from(records);

        benchmark_pair(
            &mut bm,
            *test_size,
            |b| {
                b.iter(|| smartcore_vs_linfa::smartcore_pca(black_box(&x)));
            },
            |b| {
                b.iter(|| smartcore_vs_linfa::linfa_pca(black_box(&dataset)));
            },
        );
    }
}

fn svd_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("SVD");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for size in ALL_SIZES {
        let records = pca_records(size);
        let dense = array2_to_dense_matrix(&records).unwrap();
        benchmark_pair(
            &mut bm,
            size,
            |b| b.iter(|| smartcore_vs_linfa::smartcore_svd(black_box(&dense))),
            |b| b.iter(|| smartcore_vs_linfa::linfa_svd(black_box(&records))),
        );
    }
}

// Create a criterion group with default settings
criterion_group!(
    benches,
    linear_regression_benchmark,
    ridge_regression_benchmark,
    lasso_regression_benchmark,
    elasticnet_regression_benchmark,
    svr_benchmark,
    logistic_regression_benchmark,
    decision_tree_classifier_benchmark,
    random_forest_benchmark,
    gnb_benchmark,
    bernoulli_benchmark,
    multinomial_benchmark,
    svc_benchmark,
    kmeans_clustering_benchmark,
    dbscan_clustering_benchmark,
    hierarchical_benchmark,
    pca_benchmark,
    svd_benchmark,
);

// Generate the benchmark harness
criterion_main!(benches);
