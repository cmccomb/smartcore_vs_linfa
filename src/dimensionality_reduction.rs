use linfa::prelude::*;
use linfa_reduction::Pca as LinfaPca;
use ndarray::{Array2, Ix1};
use rand_distr::{Distribution, Normal};
use smartcore::{
    decomposition::pca::{PCAParameters, PCA as SCPCA},
    linalg::basic::matrix::DenseMatrix,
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::array2_to_dense_matrix;
    use smartcore::linalg::basic::arrays::Array;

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
            let linfa = LinfaPca::params(COMPONENTS)
                .fit(&Dataset::from(records))
                .unwrap();
            let truth = latent_directions(features);
            let smart_truth = overlap(&truth, &smart_basis);
            let linfa_truth = overlap(&truth, linfa.components());
            let parity = overlap(&smart_basis, linfa.components());
            println!("Benchmark quality | PCA ({size}): Known-subspace overlap {smart_truth:.4} for SmartCore and {linfa_truth:.4} for Linfa. Cross-library overlap {parity:.4}");
            assert!(
                smart_truth >= 0.95 && linfa_truth >= 0.95 && parity >= 0.99,
                "{size}: {smart_truth}, {linfa_truth}, {parity}"
            );
        }
    }
}
