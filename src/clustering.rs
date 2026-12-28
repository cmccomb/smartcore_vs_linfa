use linfa::prelude::*;
use linfa_clustering::{Dbscan as LinfaDbscan, KMeans as LinfaKMeans};
use linfa_hierarchical::{HierarchicalCluster, Method};
use linfa_kernel::{Kernel, KernelMethod};
use ndarray::{Array1, Array2, Ix1};
use rand::distributions::Uniform;
use rand::rngs::StdRng;
use rand::seq::SliceRandom;
use rand::{Rng, SeedableRng};
use rand_distr::{Distribution, Normal};
use smartcore::{
    cluster::{
        agglomerative::{AgglomerativeClustering, AgglomerativeClusteringParameters},
        dbscan::{DBSCANParameters, DBSCAN as SCDBSCAN},
        kmeans::{KMeans as SCKMeans, KMeansParameters},
    },
    dataset::Dataset as SCDataset,
    linalg::basic::{arrays::Array, matrix::DenseMatrix},
    metrics::distance::euclidian::Euclidian,
};
use std::{collections::HashMap, hint::black_box, sync::LazyLock};

use super::{seeded_rng, TestSize, MODEL_SEED};
use crate::array2_to_dense_matrix;

const DBSCAN_MIN_POINTS: usize = 5;
const KMEANS_CLUSTERS: usize = 5;
const KMEANS_ITERATIONS: usize = 10;
type SmartcoreDbscan = SCDBSCAN<f64, i32, DenseMatrix<f64>, Vec<i32>, Euclidian<f64>>;
type SmartcoreKmeans = SCKMeans<f64, u32, DenseMatrix<f64>, Vec<u32>>;

fn fit_smartcore_kmeans(x: &DenseMatrix<f64>) -> SmartcoreKmeans {
    let params = KMeansParameters {
        seed: Some(MODEL_SEED),
        ..KMeansParameters::default()
            .with_k(KMEANS_CLUSTERS)
            .with_max_iter(KMEANS_ITERATIONS)
    };
    SmartcoreKmeans::fit(x, params).unwrap()
}

fn dbscan_radius(num_features: usize) -> f64 {
    // Two independent points in the same unit-variance blob have this RMS distance.
    // Allow a margin for the thinly sampled edges of the small blobs.
    1.2 * (2.0 * num_features as f64).sqrt()
}

fn fit_linfa_dbscan(dataset: &Array2<f64>) -> Array1<Option<usize>> {
    LinfaDbscan::params(DBSCAN_MIN_POINTS)
        .tolerance(dbscan_radius(dataset.ncols()))
        .transform(dataset)
        .expect("valid Linfa DBSCAN parameters")
}

fn smartcore_dbscan_labels(x: &DenseMatrix<f64>) -> Vec<i32> {
    let params = DBSCANParameters::default()
        .with_min_samples(DBSCAN_MIN_POINTS)
        .with_eps(dbscan_radius(x.shape().1));
    SmartcoreDbscan::fit(x, params).unwrap().predict(x).unwrap()
}

fn smartcore_hierarchical_labels(x: &DenseMatrix<f64>) -> Vec<usize> {
    let params = AgglomerativeClusteringParameters::default().with_n_clusters(KMEANS_CLUSTERS);
    AgglomerativeClustering::<f64, u32, DenseMatrix<f64>, Vec<u32>>::fit(x, params)
        .unwrap()
        .labels
}

fn linfa_hierarchical_labels(records: &Array2<f64>) -> Vec<usize> {
    // Linfa takes negative log similarity. With this kernel that preserves the
    // squared Euclidean distance ordering used by SmartCore.
    let kernel = Kernel::params()
        .method(KernelMethod::Gaussian(128.0 * records.ncols() as f64))
        .transform(records);
    HierarchicalCluster::default()
        .with_method(Method::Single)
        .num_clusters(KMEANS_CLUSTERS)
        .transform(kernel)
        .unwrap()
        .targets
}

/// Produce five single-linkage cluster labels from the SmartCore matrix.
pub fn smartcore_hierarchical_clustering(x: &DenseMatrix<f64>) {
    black_box(smartcore_hierarchical_labels(x));
}

/// Produce five single-linkage cluster labels from the records, including the kernel build.
pub fn linfa_hierarchical_clustering(records: &Array2<f64>) {
    black_box(linfa_hierarchical_labels(records));
}

/// Convert a `SmartCore` unsupervised dataset into a dense ndarray matrix.
///
/// # Panics
///
/// Panics if the dataset metadata does not align with the length of the
/// flattened feature vector.
#[must_use]
pub fn dataset_to_unsupervised_array(dataset: &SCDataset<f32, f32>) -> Array2<f64> {
    Array2::from_shape_vec(
        (dataset.num_samples, dataset.num_features),
        dataset.data.iter().map(|elem| f64::from(*elem)).collect(),
    )
    .unwrap()
}

type UnsupervisedCache = HashMap<TestSize, Array2<f64>>;

static UNSUPERVISED_DATA_CACHE: LazyLock<UnsupervisedCache> = LazyLock::new(|| {
    HashMap::from([
        (TestSize::Small, build_unsupervised_data(TestSize::Small)),
        (TestSize::Medium, build_unsupervised_data(TestSize::Medium)),
        (TestSize::Large, build_unsupervised_data(TestSize::Large)),
        (
            TestSize::ExtraLarge,
            build_unsupervised_data(TestSize::ExtraLarge),
        ),
    ])
});

fn make_seeded_blobs(
    size: TestSize,
    scenario: &str,
    num_centers: usize,
    noise_rows: usize,
) -> (Array2<f64>, Vec<usize>) {
    let (rows, features) = size.shape();
    let mut rng = seeded_rng(size, scenario);
    let centers = Array2::from_shape_fn((num_centers, features), |_| {
        Normal::new(rng.gen_range(-10.0..10.0), 1.0).unwrap()
    });
    let background = Uniform::from(-16.0..16.0);
    let mut labels: Vec<_> = (0..rows - noise_rows)
        .map(|row| row % num_centers + 1)
        .collect();
    labels.resize(rows, 0);
    labels.shuffle(&mut rng);
    let records = Array2::from_shape_fn((rows, features), |(row, feature)| {
        let label = labels[row];
        if label == 0 {
            background.sample(&mut rng)
        } else {
            centers[(label - 1, feature)].sample(&mut rng)
        }
    });
    (records, labels)
}

fn build_unsupervised_data(size: TestSize) -> Array2<f64> {
    make_seeded_blobs(size, "clustering", KMEANS_CLUSTERS, 0).0
}

fn density_fixture(size: TestSize) -> (Array2<f64>, Vec<usize>) {
    let centers = match size {
        TestSize::Small => 5,
        TestSize::Medium => 10,
        TestSize::Large => 20,
        TestSize::ExtraLarge => 40,
    };
    make_seeded_blobs(size, "density", centers, size.shape().0 / 20)
}

/// Generate DBSCAN inputs with unit-variance clusters and 5% uniform background points.
#[must_use]
pub fn dbscan_records(size: TestSize) -> Array2<f64> {
    density_fixture(size).0
}

fn unsupervised_cache(size: TestSize) -> &'static Array2<f64> {
    UNSUPERVISED_DATA_CACHE
        .get(&size)
        .expect("unsupervised data cache is populated for all test sizes")
}

#[must_use]
pub fn x_unsupervised(size: &TestSize) -> Array2<f64> {
    unsupervised_cache(*size).clone()
}

/// Retrieve `SmartCore`-compatible unsupervised inputs.
///
/// # Panics
///
/// Panics if the cached ndarray cannot be converted into a dense matrix.
#[must_use]
pub fn get_smartcore_unsupervised_data(size: &TestSize) -> DenseMatrix<f64> {
    let x = x_unsupervised(size);
    array2_to_dense_matrix(&x).expect("valid dense matrix conversion")
}

#[must_use]
pub fn get_linfa_unsupervised_data(size: &TestSize) -> Dataset<f64, (), Ix1> {
    Dataset::from(x_unsupervised(size))
}

/// Run linfa kmeans
///
/// # Panics
///
/// Panics if the Linfa K-Means solver fails to converge.
/// ```
/// use smartcore_vs_linfa::{get_linfa_unsupervised_data, linfa_kmeans, TestSize};
/// linfa_kmeans(&get_linfa_unsupervised_data(&TestSize::Small));
/// ```
pub fn linfa_kmeans(dataset: &Dataset<f64, (), Ix1>) {
    black_box(
        LinfaKMeans::params_with_rng(KMEANS_CLUSTERS, StdRng::seed_from_u64(MODEL_SEED))
            .max_n_iterations(KMEANS_ITERATIONS as u64)
            .n_runs(1)
            .fit(dataset)
            .unwrap(),
    );
}

/// Run smartcore kmeans
///
/// # Panics
///
/// Panics if the `SmartCore` K-Means solver fails to converge.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_unsupervised_data, smartcore_kmeans, TestSize};
/// smartcore_kmeans(&get_smartcore_unsupervised_data(&TestSize::Small));
/// ```
pub fn smartcore_kmeans(x: &DenseMatrix<f64>) {
    black_box(fit_smartcore_kmeans(x));
}

/// Run linfa DBSCAN
///
/// # Panics
///
/// Panics if Linfa DBSCAN fails to process the dataset.
/// ```
/// use smartcore_vs_linfa::{linfa_dbscan, TestSize, x_unsupervised};
/// linfa_dbscan(&x_unsupervised(&TestSize::Small));
/// ```
pub fn linfa_dbscan(dataset: &Array2<f64>) {
    black_box(fit_linfa_dbscan(dataset));
}

/// Run SmartCore DBSCAN and assign cluster labels to the input records.
///
/// # Panics
///
/// Panics if `SmartCore` DBSCAN fails to process the dataset.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_unsupervised_data, smartcore_dbscan, TestSize};
/// smartcore_dbscan(&get_smartcore_unsupervised_data(&TestSize::Small));
/// ```
pub fn smartcore_dbscan(x: &DenseMatrix<f64>) {
    black_box(smartcore_dbscan_labels(x));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn adjusted_rand(left: &[usize], right: &[usize]) -> f64 {
        assert_eq!(left.len(), right.len());
        let mut intersection = HashMap::new();
        let mut left_counts = HashMap::new();
        let mut right_counts = HashMap::new();
        for (&a, &b) in left.iter().zip(right) {
            *intersection.entry((a, b)).or_insert(0) += 1;
            *left_counts.entry(a).or_insert(0) += 1;
            *right_counts.entry(b).or_insert(0) += 1;
        }
        let pairs = |count: usize| (count as f64) * (count.saturating_sub(1) as f64) / 2.0;
        let both: f64 = intersection.into_values().map(pairs).sum();
        let left_pairs: f64 = left_counts.into_values().map(pairs).sum();
        let right_pairs: f64 = right_counts.into_values().map(pairs).sum();
        let expected = left_pairs * right_pairs / pairs(left.len());
        let max = (left_pairs + right_pairs) / 2.0;
        if max == expected {
            1.0
        } else {
            (both - expected) / (max - expected)
        }
    }

    #[test]
    fn benchmark_quality_hierarchical() {
        for size in TestSize::SMALL_MEDIUM {
            let (records, truth) = make_seeded_blobs(size, "clustering", KMEANS_CLUSTERS, 0);
            let smart = smartcore_hierarchical_labels(&array2_to_dense_matrix(&records).unwrap());
            let linfa = linfa_hierarchical_labels(&records);
            let smart_truth = adjusted_rand(&truth, &smart);
            let linfa_truth = adjusted_rand(&truth, &linfa);
            let parity = adjusted_rand(&smart, &linfa);
            println!("Benchmark quality | Hierarchical Clustering ({size}): Adjusted Rand versus known clusters {smart_truth:.3} for SmartCore and {linfa_truth:.3} for Linfa. Cross-library agreement {parity:.3}");
            assert!(smart_truth >= 0.99 && linfa_truth >= 0.99);
            assert_eq!(parity, 1.0, "{size}: different single-linkage partitions");
        }
    }

    #[test]
    fn benchmark_quality_kmeans() {
        for size in TestSize::ALL {
            let (records, truth) = make_seeded_blobs(size, "clustering", KMEANS_CLUSTERS, 0);
            let dense = array2_to_dense_matrix(&records).unwrap();
            let smart: Vec<_> = fit_smartcore_kmeans(&dense)
                .predict(&dense)
                .unwrap()
                .into_iter()
                .map(|label| label as usize)
                .collect();
            let dataset = Dataset::from(records);
            let model =
                LinfaKMeans::params_with_rng(KMEANS_CLUSTERS, StdRng::seed_from_u64(MODEL_SEED))
                    .max_n_iterations(KMEANS_ITERATIONS as u64)
                    .n_runs(1)
                    .fit(&dataset)
                    .unwrap();
            let linfa = model.predict(dataset.records()).to_vec();
            let smart_truth = adjusted_rand(&truth, &smart);
            let linfa_truth = adjusted_rand(&truth, &linfa);
            let parity = adjusted_rand(&smart, &linfa);
            // SmartCore updates each centroid to its assigned rows' mean.
            // Check Linfa's learned centroids against those means, allowing for label permutation.
            let mut means = Array2::<f64>::zeros(model.centroids().dim());
            let mut counts = [0; KMEANS_CLUSTERS];
            for (row, &label) in dataset.records().rows().into_iter().zip(&smart) {
                means.row_mut(label).scaled_add(1.0, &row);
                counts[label] += 1;
            }
            let mut max_centroid_gap = 0.0_f64;
            for (mut mean, count) in means.rows_mut().into_iter().zip(counts) {
                assert!(count > 0, "{size}: empty SmartCore cluster");
                mean /= count as f64;
                let nearest = model
                    .centroids()
                    .rows()
                    .into_iter()
                    .map(|center| (&center - &mean).mapv(|v| v * v).sum().sqrt())
                    .fold(f64::INFINITY, f64::min);
                max_centroid_gap = max_centroid_gap.max(nearest);
            }
            println!("Benchmark quality | K-Means Clustering ({size}): Adjusted Rand versus known clusters {smart_truth:.3} for SmartCore and {linfa_truth:.3} for Linfa. Cross-library agreement {parity:.3}, maximum matched centroid distance {max_centroid_gap:.3e}");
            assert_eq!(parity, 1.0, "{size}: different K-means partitions");
            assert!(smart_truth >= 0.99 && linfa_truth >= 0.99 && max_centroid_gap < 1e-3);
        }
    }

    #[test]
    fn benchmark_quality_dbscan() {
        for size in TestSize::THROUGH_LARGE {
            let (records, truth) = density_fixture(size);
            let expected_noise = truth.iter().filter(|&&label| label == 0).count();
            let dense = array2_to_dense_matrix(&records).unwrap();
            let smart: Vec<_> = smartcore_dbscan_labels(&dense)
                .into_iter()
                .map(|label| label as usize)
                .collect();
            let linfa: Vec<_> = fit_linfa_dbscan(&records)
                .iter()
                .map(|label| label.map_or(0, |id| id + 1))
                .collect();
            let parity = adjusted_rand(&smart, &linfa);
            let score = |library, labels: &[usize]| {
                let predicted_noise = labels.iter().filter(|&&label| label == 0).count();
                let true_noise = labels
                    .iter()
                    .zip(&truth)
                    .filter(|&(&label, &known)| label == 0 && known == 0)
                    .count();
                let recovery = adjusted_rand(&truth, labels);
                assert!(
                    recovery >= 0.95,
                    "{library} {size} adjusted Rand {recovery}"
                );
                assert!(
                    true_noise * 10 >= expected_noise * 9 && true_noise * 10 >= predicted_noise * 9,
                    "{library} {size} noise detection"
                );
                (recovery, true_noise, predicted_noise - true_noise)
            };
            let (smart_recovery, smart_outliers, smart_false) = score("SmartCore", &smart);
            let (linfa_recovery, linfa_outliers, linfa_false) = score("Linfa", &linfa);
            assert_eq!(parity, 1.0, "{size}: different DBSCAN partitions");
            assert!(
                smart
                    .iter()
                    .zip(&linfa)
                    .all(|(&a, &b)| (a == 0) == (b == 0)),
                "{size}: different DBSCAN noise masks"
            );
            println!("Benchmark quality | DBSCAN Clustering ({size}): Adjusted Rand versus known clusters {smart_recovery:.3} for SmartCore and {linfa_recovery:.3} for Linfa, with cross-library agreement {parity:.3}. Outliers recovered {smart_outliers}/{expected_noise} and {linfa_outliers}/{expected_noise}, with {smart_false} and {linfa_false} false positives");
        }
    }

    #[test]
    fn unsupervised_data_is_deterministic() {
        let data_a = super::build_unsupervised_data(TestSize::Small);
        let data_b = super::build_unsupervised_data(TestSize::Small);

        assert_eq!(data_a, data_b);
    }

    #[test]
    fn unsupervised_data_changes_with_size() {
        let small = super::build_unsupervised_data(TestSize::Small);
        let medium = super::build_unsupervised_data(TestSize::Medium);

        assert_ne!(small, medium);
    }
}
