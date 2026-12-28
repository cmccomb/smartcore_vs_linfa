use linfa::Dataset;
use smartcore_vs_linfa::*;
use std::hint::black_box;
use std::thread;
use std::time::{Duration, Instant};

const MIN_BATCH: Duration = Duration::from_millis(250);
const PAUSE: Duration = Duration::from_millis(20);
const MAX_ITERATIONS: u64 = 65_536;

fn size_id(size: TestSize) -> &'static str {
    match size {
        TestSize::Small => "small",
        TestSize::Medium => "medium",
        TestSize::Large => "large",
        TestSize::ExtraLarge => "extra_large",
    }
}

fn measure(label: &str, mut operation: impl FnMut()) {
    let start = Instant::now();
    operation();
    let one = start.elapsed().max(Duration::from_nanos(1));
    let target = MIN_BATCH.as_nanos().div_ceil(one.as_nanos());
    let iterations = u64::try_from(target)
        .unwrap_or(MAX_ITERATIONS)
        .clamp(1, MAX_ITERATIONS);
    thread::sleep(PAUSE);
    operation_interval(label, iterations, || {
        for _ in 0..iterations {
            operation();
        }
    });
    thread::sleep(PAUSE);
}

fn pair(algorithm: &str, size: TestSize, mut smartcore: impl FnMut(), mut linfa: impl FnMut()) {
    eprintln!("Counting {algorithm} {size}");
    measure(
        &format!("{algorithm}|{}|Smart", size_id(size)),
        &mut smartcore,
    );
    measure(&format!("{algorithm}|{}|Linfa", size_id(size)), &mut linfa);
}

fn selected(size: TestSize, filter: Option<TestSize>) -> bool {
    filter.is_none_or(|value| value == size)
}

fn regression(filter: Option<TestSize>) {
    for size in TestSize::ALL
        .into_iter()
        .filter(|size| selected(*size, filter))
    {
        let (dense, targets) = get_smartcore_regression_data(&size);
        let dataset = get_linfa_regression_data(&size);
        pair(
            "linear_regression",
            size,
            || smartcore_linear_regression(black_box(&dense), black_box(&targets)),
            || linfa_linear_regression(black_box(&dataset)),
        );

        pair(
            "ridge_regression",
            size,
            || smartcore_ridge_regression(black_box(&dense), black_box(&targets)),
            || linfa_ridge_regression(black_box(&dataset)),
        );

        let regularized = elastic_net_dataset(&size);
        let regularized_dense = array2_to_dense_matrix(regularized.records()).unwrap();
        let regularized_targets = regularized.targets().to_vec();
        pair(
            "lasso_regression",
            size,
            || {
                smartcore_lasso_regression(
                    black_box(&regularized_dense),
                    black_box(&regularized_targets),
                )
            },
            || linfa_lasso_regression(black_box(&regularized)),
        );
        pair(
            "elastic_net",
            size,
            || {
                smartcore_elasticnet_regression(
                    black_box(&regularized_dense),
                    black_box(&regularized_targets),
                )
            },
            || linfa_elasticnet_regression(black_box(&regularized)),
        );
    }

    for size in TestSize::SMALL_MEDIUM
        .into_iter()
        .filter(|size| selected(*size, filter))
    {
        let (dense, targets) = get_smartcore_regression_data(&size);
        let dataset = get_linfa_regression_data(&size);
        pair(
            "support_vector_regression",
            size,
            || smartcore_svm_regression(black_box(&dense), black_box(&targets)),
            || linfa_svm_regression(black_box(&dataset)),
        );
    }
}

fn classification(filter: Option<TestSize>) {
    for size in TestSize::ALL
        .into_iter()
        .filter(|size| selected(*size, filter))
    {
        let (dense, targets) = get_smartcore_classification_data(&size);
        let dataset = get_linfa_classification_data(&size);
        pair(
            "logistic_regression",
            size,
            || smartcore_logistic_regression(black_box(&dense), black_box(&targets)),
            || linfa_logistic_regression(black_box(&dataset)),
        );
        pair(
            "decision_stump",
            size,
            || smartcore_decision_stump(black_box(&dense), black_box(&targets)),
            || linfa_decision_stump(black_box(&dataset)),
        );

        let bernoulli = bernoulli_dataset(size);
        let bernoulli_dense = array2_to_dense_matrix(bernoulli.records()).unwrap();
        let bernoulli_targets = bernoulli.targets().mapv(|label| label as u32).to_vec();
        pair(
            "bernoulli_naive_bayes",
            size,
            || {
                smartcore_bernoulli_classifier(
                    black_box(&bernoulli_dense),
                    black_box(&bernoulli_targets),
                )
            },
            || linfa_bernoulli_classifier(black_box(&bernoulli)),
        );

        let multinomial = multinomial_dataset(size);
        let multinomial_dense = smartcore_count_records(multinomial.records());
        let multinomial_targets = multinomial.targets().mapv(|label| label as u32).to_vec();
        pair(
            "multinomial_naive_bayes",
            size,
            || {
                smartcore_multinomial_classifier(
                    black_box(&multinomial_dense),
                    black_box(&multinomial_targets),
                )
            },
            || linfa_multinomial_classifier(black_box(&multinomial)),
        );
    }

    for size in TestSize::THROUGH_LARGE
        .into_iter()
        .filter(|size| selected(*size, filter))
    {
        let (dense, targets) = get_smartcore_classification_data(&size);
        let dataset = get_linfa_classification_data(&size);
        pair(
            "gaussian_naive_bayes",
            size,
            || smartcore_gnb_classifier(black_box(&dense), black_box(&targets)),
            || linfa_gnb_classifier(black_box(&dataset)),
        );
    }

    for size in TestSize::SMALL_MEDIUM
        .into_iter()
        .filter(|size| selected(*size, filter))
    {
        let (dense, targets) = get_smartcore_classification_data(&size);
        let dataset = get_linfa_classification_data_as_bool(&size);
        pair(
            "support_vector_classification",
            size,
            || smartcore_svm_classifier(black_box(&dense), black_box(&targets)),
            || linfa_svm_classifier(black_box(&dataset)),
        );
    }
}

fn clustering(filter: Option<TestSize>) {
    for size in TestSize::ALL
        .into_iter()
        .filter(|size| selected(*size, filter))
    {
        let dense = get_smartcore_unsupervised_data(&size);
        let dataset = get_linfa_unsupervised_data(&size);
        pair(
            "k_means",
            size,
            || smartcore_kmeans(black_box(&dense)),
            || linfa_kmeans(black_box(&dataset)),
        );
    }

    for size in TestSize::THROUGH_LARGE
        .into_iter()
        .filter(|size| selected(*size, filter))
    {
        let records = dbscan_records(size);
        let dense = array2_to_dense_matrix(&records).unwrap();
        pair(
            "dbscan",
            size,
            || smartcore_dbscan(black_box(&dense)),
            || linfa_dbscan(black_box(&records)),
        );
    }

    for size in TestSize::SMALL_MEDIUM
        .into_iter()
        .filter(|size| selected(*size, filter))
    {
        let records = x_unsupervised(&size);
        let dense = array2_to_dense_matrix(&records).unwrap();
        pair(
            "hierarchical_clustering",
            size,
            || smartcore_hierarchical_clustering(black_box(&dense)),
            || linfa_hierarchical_clustering(black_box(&records)),
        );
    }
}

fn dimensionality_reduction(filter: Option<TestSize>) {
    for size in TestSize::ALL
        .into_iter()
        .filter(|size| selected(*size, filter))
    {
        let records = pca_records(size);
        let dense = array2_to_dense_matrix(&records).unwrap();
        let dataset = Dataset::from(records.clone());
        pair(
            "pca",
            size,
            || smartcore_pca(black_box(&dense)),
            || linfa_pca(black_box(&dataset)),
        );
        pair(
            "svd",
            size,
            || smartcore_svd(black_box(&dense)),
            || linfa_svd(black_box(&records)),
        );
    }
}

fn main() {
    let filter = std::env::args().nth(1).map(|value| match value.as_str() {
        "small" => TestSize::Small,
        "medium" => TestSize::Medium,
        "large" => TestSize::Large,
        "extra_large" => TestSize::ExtraLarge,
        _ => panic!("unknown size filter: {value}"),
    });
    regression(filter);
    classification(filter);
    clustering(filter);
    dimensionality_reduction(filter);
}
