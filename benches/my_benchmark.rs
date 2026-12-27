use criterion::{
    criterion_group, criterion_main, measurement::WallTime, AxisScale, Bencher, BenchmarkGroup,
    Criterion, PlotConfiguration,
};
use linfa::Dataset;
use smartcore_vs_linfa::{
    array2_to_dense_matrix, dbscan_records, elastic_net_dataset, pca_records, TestSize,
};
use std::hint::black_box;

fn benchmark_pair(
    group: &mut BenchmarkGroup<'_, WallTime>,
    size: TestSize,
    smartcore: impl FnMut(&mut Bencher<'_, WallTime>),
    linfa: impl FnMut(&mut Bencher<'_, WallTime>),
) {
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
    for test_size in &[TestSize::Small, TestSize::Medium, TestSize::Large] {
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

fn elasticnet_regression_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Elastic Net");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &[TestSize::Small, TestSize::Medium, TestSize::Large] {
        let dataset = elastic_net_dataset(test_size);
        let dense = array2_to_dense_matrix(dataset.records()).expect("valid Elastic Net matrix");
        let targets = dataset.targets().to_vec();
        benchmark_pair(
            &mut bm,
            *test_size,
            |b| {
                b.iter(|| {
                    smartcore_vs_linfa::smartcore_elasticnet_regression(
                        black_box(&dense),
                        black_box(&targets),
                    );
                });
            },
            |b| {
                b.iter(|| smartcore_vs_linfa::linfa_elasticnet_regression(black_box(&dataset)));
            },
        );
    }
}

fn svr_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Support Vector Regression");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &[TestSize::Small, TestSize::Medium] {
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
    for test_size in &[TestSize::Small, TestSize::Medium, TestSize::Large] {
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
    for test_size in &[TestSize::Small, TestSize::Medium, TestSize::Large] {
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
    for test_size in &[TestSize::Small, TestSize::Medium, TestSize::Large] {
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

fn svc_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("Support Vector Classification");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &[TestSize::Small, TestSize::Medium] {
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
    for test_size in &[TestSize::Small, TestSize::Medium, TestSize::Large] {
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
    for test_size in &[TestSize::Small, TestSize::Medium, TestSize::Large] {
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

fn pca_benchmark(c: &mut Criterion) {
    let mut bm = c.benchmark_group("PCA");
    bm.plot_config(PlotConfiguration::default().summary_scale(AxisScale::Logarithmic));
    for test_size in &[TestSize::Small, TestSize::Medium, TestSize::Large] {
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

// Create a criterion group with default settings
criterion_group!(
    benches,
    linear_regression_benchmark,
    elasticnet_regression_benchmark,
    svr_benchmark,
    logistic_regression_benchmark,
    decision_tree_classifier_benchmark,
    gnb_benchmark,
    svc_benchmark,
    kmeans_clustering_benchmark,
    dbscan_clustering_benchmark,
    pca_benchmark,
);

// Generate the benchmark harness
criterion_main!(benches);
