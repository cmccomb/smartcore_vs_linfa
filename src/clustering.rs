use linfa::prelude::*;
use linfa_clustering::{Dbscan as LinfaDbscan, KMeans as LinfaKMeans};
use ndarray::{Array1, Array2, Ix1};
use rand::distributions::Uniform;
use rand::rngs::StdRng;
use rand_distr::{Distribution, Normal};
use smartcore::{
    cluster::{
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
    (2.0 * num_features as f64).sqrt()
}

fn fit_linfa_dbscan(dataset: &Array2<f64>) -> Array1<Option<usize>> {
    LinfaDbscan::params(DBSCAN_MIN_POINTS)
        .tolerance(dbscan_radius(dataset.ncols()))
        .transform(dataset)
        .expect("valid Linfa DBSCAN parameters")
}

fn fit_smartcore_dbscan(x: &DenseMatrix<f64>) -> SmartcoreDbscan {
    let params = DBSCANParameters::default()
        .with_min_samples(DBSCAN_MIN_POINTS)
        .with_eps(dbscan_radius(x.shape().1));
    SmartcoreDbscan::fit(x, params).unwrap()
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
    ])
});

#[allow(clippy::cast_precision_loss)]
fn make_seeded_blobs(
    rng: &mut StdRng,
    num_samples: usize,
    num_features: usize,
    num_centers: usize,
) -> SCDataset<f32, f32> {
    let center_box = Uniform::from(-10.0..10.0);
    let cluster_std = 1.0;
    let mut centers: Vec<Vec<Normal<f32>>> = Vec::with_capacity(num_centers);

    for _ in 0..num_centers {
        centers.push(
            (0..num_features)
                .map(|_| Normal::new(center_box.sample(rng), cluster_std).unwrap())
                .collect(),
        );
    }

    let mut y: Vec<f32> = Vec::with_capacity(num_samples);
    let mut x: Vec<f32> = Vec::with_capacity(num_samples * num_features);

    for sample_index in 0..num_samples {
        let label = sample_index % num_centers;
        y.push(label as f32);
        for feature_index in 0..num_features {
            x.push(centers[label][feature_index].sample(rng));
        }
    }

    SCDataset {
        data: x,
        target: y,
        num_samples,
        num_features,
        feature_names: (0..num_features).map(|n| n.to_string()).collect(),
        target_names: vec!["label".to_string()],
        description: "Isotropic Gaussian blobs".to_string(),
    }
}

fn build_unsupervised_data(size: TestSize) -> Array2<f64> {
    let (num_samples, num_features, num_centers) = match size {
        TestSize::Small => (100, 10, 5),
        TestSize::Medium => (1000, 50, 10),
        TestSize::Large => (10000, 100, 20),
    };

    let mut rng = seeded_rng(size, "clustering");
    let dataset = make_seeded_blobs(&mut rng, num_samples, num_features, num_centers);
    dataset_to_unsupervised_array(&dataset)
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
        LinfaKMeans::params(KMEANS_CLUSTERS)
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

/// Run smartcore dbscan
///
/// # Panics
///
/// Panics if `SmartCore` DBSCAN fails to process the dataset.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_unsupervised_data, smartcore_dbscan, TestSize};
/// smartcore_dbscan(&get_smartcore_unsupervised_data(&TestSize::Small));
/// ```
pub fn smartcore_dbscan(x: &DenseMatrix<f64>) {
    black_box(fit_smartcore_dbscan(x));
}

#[cfg(test)]
mod tests {
    use std::collections::HashSet;

    use super::*;

    #[test]
    fn benchmark_quality_kmeans() {
        let dataset = get_linfa_unsupervised_data(&TestSize::Medium);
        let records = dataset.records();
        let dense = array2_to_dense_matrix(records).unwrap();
        let smart = fit_smartcore_kmeans(&dense).predict(&dense).unwrap();
        let linfa = LinfaKMeans::params(KMEANS_CLUSTERS)
            .max_n_iterations(KMEANS_ITERATIONS as u64)
            .n_runs(1)
            .fit(&dataset)
            .unwrap()
            .predict(records);
        let total = records.var_axis(ndarray::Axis(0), 0.0).sum();
        let dispersion = |labels: Vec<usize>| {
            let mut counts = [0; KMEANS_CLUSTERS];
            let mut centers = Array2::<f64>::zeros((KMEANS_CLUSTERS, records.ncols()));
            for (row, &label) in records.outer_iter().zip(&labels) {
                counts[label] += 1;
                centers.row_mut(label).scaled_add(1.0, &row);
            }
            for (mut center, count) in centers.outer_iter_mut().zip(counts) {
                assert!(count > 0);
                center /= count as f64;
            }
            records
                .outer_iter()
                .zip(labels)
                .map(|(row, label)| {
                    (&row - &centers.row(label))
                        .mapv(|value| value * value)
                        .sum()
                })
                .sum::<f64>()
                / records.nrows() as f64
        };
        let smart_fraction =
            dispersion(smart.into_iter().map(|label| label as usize).collect()) / total;
        let linfa_fraction = dispersion(linfa.to_vec()) / total;
        println!("Benchmark quality | K-Means Clustering (medium fixture): Within-cluster variance share {:.1}% for SmartCore and {:.1}% for Linfa", smart_fraction * 100.0, linfa_fraction * 100.0);
        assert!(smart_fraction < 0.75 && linfa_fraction < 0.75);
    }

    #[test]
    fn benchmark_quality_dbscan() {
        for (size, expected_blobs) in [
            (TestSize::Small, 5),
            (TestSize::Medium, 10),
            (TestSize::Large, 20),
        ] {
            let records = x_unsupervised(&size);
            let dense = array2_to_dense_matrix(&records).unwrap();
            let smart = fit_smartcore_dbscan(&dense).predict(&dense).unwrap();
            let linfa = fit_linfa_dbscan(&records);
            let linfa_labels: Vec<_> = linfa
                .iter()
                .map(|label| label.map_or(0, |id| id as i32 + 1))
                .collect();

            for (library, labels) in [("SmartCore", smart), ("Linfa", linfa_labels)] {
                let noise = labels.iter().filter(|&&label| label == 0).count();
                let clusters = labels
                    .iter()
                    .copied()
                    .filter(|&label| label != 0)
                    .collect::<HashSet<_>>()
                    .len();
                assert_eq!(noise, 0, "{library} {size}");
                assert_eq!(clusters, expected_blobs, "{library} {size}");
                // Dataset generation assigns rows to blobs in round-robin order.
                for (row, &label) in labels.iter().enumerate() {
                    assert_eq!(
                        label,
                        labels[row % expected_blobs],
                        "{library} {size} row {row}"
                    );
                }
            }
            println!("Benchmark quality | DBSCAN ({size}): Both libraries recovered {expected_blobs} clusters across {} points, with no noise labels", records.nrows());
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
