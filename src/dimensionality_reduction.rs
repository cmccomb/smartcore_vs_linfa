use linfa::prelude::*;
use linfa_reduction::Pca as LinfaPca;
use ndarray::Ix1;
use smartcore::{
    decomposition::pca::{PCAParameters, PCA as SCPCA},
    linalg::basic::matrix::DenseMatrix,
};
use std::hint::black_box;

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
    black_box(LinfaPca::params(3).fit(dataset).unwrap());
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
    black_box(SCPCA::fit(x, PCAParameters::default().with_n_components(3)).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{array2_to_dense_matrix, x_unsupervised, TestSize};
    use smartcore::linalg::basic::arrays::Array;

    #[test]
    fn benchmark_quality_pca() {
        let mut records = x_unsupervised(&TestSize::Medium);
        records /= ((records.nrows() - 1) as f64).sqrt();
        let dense = array2_to_dense_matrix(&records).unwrap();
        let smart = SCPCA::fit(&dense, PCAParameters::default().with_n_components(3)).unwrap();
        let linfa = LinfaPca::params(3).fit(&Dataset::from(records)).unwrap();
        let minimum_alignment = linfa
            .components()
            .outer_iter()
            .enumerate()
            .map(|(component, direction)| {
                direction
                    .iter()
                    .enumerate()
                    .map(|(feature, value)| value * smart.components().get((feature, component)))
                    .sum::<f64>()
                    .abs()
            })
            .fold(1.0_f64, f64::min);
        println!("Benchmark quality | PCA (medium fixture): Minimum absolute cosine similarity {:.6} across the three corresponding directions", minimum_alignment);
        assert!(minimum_alignment > 0.999);
    }
}
