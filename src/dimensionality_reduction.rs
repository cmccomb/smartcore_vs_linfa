use linfa::prelude::*;
use linfa_linalg::svd::{SvdSort, SVD as LinfaSvd};
use linfa_reduction::Pca as LinfaPca;
use ndarray::{Array2, Ix1};
use rand_distr::{Distribution, Normal};
use smartcore::{
    decomposition::pca::{PCAParameters, PCA as SCPCA},
    linalg::{basic::matrix::DenseMatrix, traits::svd::SVDDecomposable},
};
use std::hint::black_box;

use crate::{seeded_rng, TestSize};

const COMPONENTS: usize = 3;

fn latent_directions(features: usize) -> Array2<f64> {
    Array2::from_shape_fn((COMPONENTS, features), |(component, feature)| {
        if feature % COMPONENTS != component {
            return 0.0;
        }
        let count = (features - component).div_ceil(COMPONENTS);
        let sign = if (feature / COMPONENTS) % 2 == 0 {
            1.0
        } else {
            -1.0
        };
        sign / (count as f64).sqrt()
    })
}

/// Generate three correlated latent factors with decreasing variance and independent feature noise.
#[must_use]
pub fn pca_records(size: TestSize) -> Array2<f64> {
    let (rows, features) = size.shape();
    let mut rng = seeded_rng(size, "pca");
    let factors = [3.0, 2.0, 1.0].map(|std_dev| Normal::new(0.0, std_dev).unwrap());
    let noise = Normal::new(0.0, 0.18).unwrap();
    let scores = Array2::from_shape_fn((rows, COMPONENTS), |(_, component)| {
        factors[component].sample(&mut rng)
    });
    let mut records = scores.dot(&latent_directions(features));
    records.mapv_inplace(|value| value + noise.sample(&mut rng));
    // After centering, the Gram matrix has the scale of the sample covariance.
    records / ((rows - 1) as f64).sqrt()
}

/// Run linfa pca
///
/// # Panics
///
/// Panics if Linfa PCA fails to converge for the supplied dataset.
/// ```
/// use smartcore_vs_linfa::{get_linfa_unsupervised_data, linfa_pca, TestSize};
/// linfa_pca(&get_linfa_unsupervised_data(&TestSize::Small));
/// ```
pub fn linfa_pca(dataset: &Dataset<f64, (), Ix1>) {
    black_box(LinfaPca::params(COMPONENTS).fit(dataset).unwrap());
}

/// Run smartcore pca
///
/// # Panics
///
/// Panics if `SmartCore` PCA fails to converge for the supplied dataset.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_unsupervised_data, smartcore_pca, TestSize};
/// smartcore_pca(&get_smartcore_unsupervised_data(&TestSize::Small));
/// ```
pub fn smartcore_pca(x: &DenseMatrix<f64>) {
    black_box(SCPCA::fit(x, PCAParameters::default().with_n_components(COMPONENTS)).unwrap());
}

/// Compute the compact SVD, including both sets of singular vectors.
pub fn smartcore_svd(records: &DenseMatrix<f64>) {
    black_box(records.svd().unwrap());
}

/// Compute the compact SVD and sort the singular values and vectors in descending order.
pub fn linfa_svd(records: &Array2<f64>) {
    black_box(records.svd(true, true).unwrap().sort_svd_desc());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array2_to_dense_matrix;
    use smartcore::linalg::basic::arrays::Array;

    #[test]
    fn benchmark_quality_svd() {
        for size in [TestSize::Small, TestSize::Medium, TestSize::Large] {
            let records = pca_records(size);
            let dense = array2_to_dense_matrix(&records).unwrap();
            let smart = dense.svd().unwrap();
            let (linfa_u, linfa_s, linfa_vt) = records.svd(true, true).unwrap().sort_svd_desc();
            let matrix = |dense: &DenseMatrix<f64>| {
                Array2::from_shape_fn(dense.shape(), |(row, col)| *dense.get((row, col)))
            };
            let smart_s = ndarray::Array1::from_vec(smart.s);
            let smart_reconstructed = (matrix(&smart.U) * &smart_s).dot(&matrix(&smart.V).t());
            let linfa_reconstructed = (linfa_u.unwrap() * &linfa_s).dot(&linfa_vt.unwrap());
            let norm = |x: &Array2<f64>| x.mapv(|v| v * v).sum().sqrt();
            let scale = norm(&records);
            let smart_error = norm(&(smart_reconstructed - &records)) / scale;
            let linfa_error = norm(&(linfa_reconstructed - &records)) / scale;
            let value_gap = (&smart_s - &linfa_s)
                .mapv(|v| v.abs())
                .fold(0.0_f64, |a, &b| a.max(b));
            println!("Benchmark quality | SVD ({size}): Relative reconstruction error {smart_error:.2e} for SmartCore and {linfa_error:.2e} for Linfa. Maximum singular-value difference {value_gap:.2e}");
            assert!(smart_error < 1e-8 && linfa_error < 1e-8 && value_gap < 1e-8);
        }
    }

    #[test]
    fn benchmark_quality_pca() {
        // Squared projection overlap is invariant to sign and basis rotations.
        let overlap = |left: &Array2<f64>, right: &Array2<f64>| {
            (left.dot(&right.t()).mapv(|value| value * value).sum() / COMPONENTS as f64).min(1.0)
        };
        for size in [TestSize::Small, TestSize::Medium, TestSize::Large] {
            let records = pca_records(size);
            let features = records.ncols();
            let dense = array2_to_dense_matrix(&records).unwrap();
            let smart = SCPCA::fit(
                &dense,
                PCAParameters::default().with_n_components(COMPONENTS),
            )
            .unwrap();
            let smart_basis =
                Array2::from_shape_fn((COMPONENTS, features), |(component, feature)| {
                    *smart.components().get((feature, component))
                });
            let dataset = Dataset::from(records);
            let linfa = LinfaPca::params(COMPONENTS).fit(&dataset).unwrap();
            let truth = latent_directions(features);
            let smart_truth = overlap(&truth, &smart_basis);
            let linfa_truth = overlap(&truth, linfa.components());
            let smart_projector = smart_basis.t().dot(&smart_basis);
            let linfa_projector = linfa.components().t().dot(linfa.components());
            let projector_gap = (&smart_projector - &linfa_projector)
                .mapv(|v| v * v)
                .sum()
                .sqrt();
            let smart_projected = smart.transform(&dense).unwrap();
            let smart_projected =
                Array2::from_shape_fn((dataset.nsamples(), COMPONENTS), |(i, j)| {
                    *smart_projected.get((i, j))
                });
            let smart_reconstruction = smart_projected.dot(&smart_basis);
            let linfa_reconstruction = (dataset.records() - linfa.mean()).dot(&linfa_projector);
            let norm = |x: &Array2<f64>| x.mapv(|v| v * v).sum().sqrt();
            let reconstruction_gap =
                norm(&(smart_reconstruction - linfa_reconstruction)) / norm(dataset.records());
            println!("Benchmark quality | PCA ({size}): Known-subspace overlap {smart_truth:.4} for SmartCore and {linfa_truth:.4} for Linfa. Projector difference {projector_gap:.3e}, relative projected-data difference {reconstruction_gap:.3e}");
            assert!(smart_truth >= 0.95 && linfa_truth >= 0.95);
            assert!(
                projector_gap < 1e-4 && reconstruction_gap < 1e-4,
                "{size}: PCA fits differ"
            );
        }
    }
}
