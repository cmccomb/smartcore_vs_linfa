use linfa::prelude::*;
use linfa_elasticnet::ElasticNet as LinfaElasticNet;
use linfa_linear::{
    LinearRegression as LinfaLinearRegression, TweedieRegressor, TweedieRegressorParams,
};
use linfa_svm::{Svm as LinfaSvm, SvmParams};

use ndarray::{Array1, Array2, Axis, Ix1};
use smartcore::{
    dataset::Dataset as SCDataset,
    linalg::basic::arrays::Array,
    linalg::basic::matrix::DenseMatrix,
    linear::{
        elastic_net::{ElasticNet as SCElasticNet, ElasticNetParameters},
        lasso::{Lasso as SCLasso, LassoParameters},
        linear_regression::{LinearRegression as SCLinearRegression, LinearRegressionParameters},
        ridge_regression::{RidgeRegression as SCRidge, RidgeRegressionParameters},
    },
    svm::{
        svr::{SVRParameters, SVR as SCSVR},
        Kernels,
    },
};
use std::{collections::HashMap, hint::black_box, sync::LazyLock};

use super::{make_regression, TestSize};
use crate::array2_to_dense_matrix;

const SVR_TOTAL_C: f64 = 10.0;
const SVR_LOSS_EPSILON: f64 = 0.1;
const SVR_TOLERANCE: f64 = 1e-5;
const ELASTIC_NET_PENALTY: f64 = 0.05;
const ELASTIC_NET_L1_RATIO: f64 = 0.5;
const LASSO_PENALTY: f64 = 0.05;
const RIDGE_ALPHA: f64 = 10.0;

fn smartcore_ridge_params() -> RidgeRegressionParameters<f64> {
    RidgeRegressionParameters::default()
        .with_alpha(RIDGE_ALPHA)
        .with_normalize(false)
        .with_fit_intercept(true)
}

fn linfa_ridge_params() -> TweedieRegressorParams<f64> {
    TweedieRegressor::params()
        .power(0.0)
        .alpha(RIDGE_ALPHA)
        .fit_intercept(true)
        .tol(1e-8)
        .max_iter(1000)
}

fn smartcore_lasso_params() -> LassoParameters {
    // The interior-point solver uses squared error. Linfa uses half-squared error.
    LassoParameters::default()
        .with_alpha(2.0 * LASSO_PENALTY)
        .with_normalize(false)
        .with_tol(1e-6)
        .with_max_iter(1000)
}

fn linfa_lasso_params() -> linfa_elasticnet::ElasticNetParams<f64> {
    LinfaElasticNet::params()
        .penalty(LASSO_PENALTY)
        .l1_ratio(1.0)
        .tolerance(1e-6)
        .max_iterations(1000)
}

fn smartcore_elastic_net_params() -> ElasticNetParameters {
    // SmartCore uses squared error and Linfa uses half-squared error.
    // Match the objectives by doubling SmartCore's supplied L1 coefficient.
    let l1 = 2.0 * ELASTIC_NET_PENALTY * ELASTIC_NET_L1_RATIO;
    let l2 = ELASTIC_NET_PENALTY * (1.0 - ELASTIC_NET_L1_RATIO);
    ElasticNetParameters::default()
        .with_alpha(l1 + l2)
        .with_l1_ratio(l1 / (l1 + l2))
        .with_max_iter(1000)
        .with_tol(1e-4)
        .with_normalize(false)
}

fn linfa_elastic_net_params() -> linfa_elasticnet::ElasticNetParams<f64> {
    LinfaElasticNet::params()
        .penalty(ELASTIC_NET_PENALTY)
        .l1_ratio(ELASTIC_NET_L1_RATIO)
        .max_iterations(1000)
        .tolerance(1e-4)
}

fn smartcore_svr_params(rows: usize) -> SVRParameters<f64> {
    SVRParameters::default()
        .with_kernel(Kernels::linear())
        .with_c(SVR_TOTAL_C / rows as f64)
        .with_eps(SVR_LOSS_EPSILON)
        .with_tol(SVR_TOLERANCE)
}

fn linfa_svr_params(rows: usize) -> SvmParams<f64, f64> {
    LinfaSvm::params()
        .linear_kernel()
        .eps(SVR_TOLERANCE)
        .c_svr(SVR_TOTAL_C / rows as f64, Some(SVR_LOSS_EPSILON))
}

/// Convert a `SmartCore` regression dataset into dense ndarray arrays.
///
/// # Panics
///
/// Panics if the dataset metadata and flattened data vector disagree on the
/// expected shape.
#[must_use]
pub fn dataset_to_regression_array(dataset: &SCDataset<f32, f32>) -> (Array2<f64>, Array1<f64>) {
    (
        Array2::from_shape_vec(
            (dataset.num_samples, dataset.num_features),
            dataset.data.iter().map(|elem| f64::from(*elem)).collect(),
        )
        .unwrap(),
        Array1::from_vec(dataset.target.iter().map(|elem| f64::from(*elem)).collect()),
    )
}

type RegressionData = (Array2<f64>, Array1<f64>);
type RegressionCache = HashMap<TestSize, RegressionData>;

static REGRESSION_DATA_CACHE: LazyLock<RegressionCache> = LazyLock::new(|| {
    HashMap::from([
        (TestSize::Small, build_regression_data(TestSize::Small)),
        (TestSize::Medium, build_regression_data(TestSize::Medium)),
        (TestSize::Large, build_regression_data(TestSize::Large)),
        (
            TestSize::ExtraLarge,
            build_regression_data(TestSize::ExtraLarge),
        ),
    ])
});

fn build_regression_data(size: TestSize) -> RegressionData {
    let (num_samples, num_features) = size.shape();

    let dataset = make_regression(size, num_samples, num_features, 0.3);
    dataset_to_regression_array(&dataset)
}

fn regression_cache(size: TestSize) -> &'static RegressionData {
    REGRESSION_DATA_CACHE
        .get(&size)
        .expect("regression data cache is populated for all test sizes")
}

#[must_use]
pub fn xy_regression(size: &TestSize) -> (Array2<f64>, Array1<f64>) {
    let (x, y) = regression_cache(*size);
    (x.clone(), y.clone())
}

/// Retrieve `SmartCore`-compatible regression inputs.
///
/// # Panics
///
/// Panics if the cached ndarray cannot be converted into a dense matrix.
#[must_use]
pub fn get_smartcore_regression_data(size: &TestSize) -> (DenseMatrix<f64>, Vec<f64>) {
    let (x, y) = xy_regression(size);
    let dense = array2_to_dense_matrix(&x).expect("valid dense matrix conversion");
    (dense, y.to_vec())
}

#[must_use]
pub fn get_linfa_regression_data(size: &TestSize) -> Dataset<f64, f64, Ix1> {
    let (x, y) = xy_regression(size);
    Dataset::new(x, y)
}

/// Prepare centered regression features for the common Elastic Net objective.
#[must_use]
pub fn elastic_net_dataset(size: &TestSize) -> Dataset<f64, f64, Ix1> {
    let (records, targets) = xy_regression(size);
    let (records, _) = center_records(&records);
    Dataset::new(records, targets)
}

fn center_records(records: &Array2<f64>) -> (Array2<f64>, Array1<f64>) {
    let means = records.mean_axis(Axis(0)).unwrap();
    (records - &means, means)
}

/// Smartcore linear regression
///
/// # Panics
///
/// Panics if `SmartCore`'s linear regression fit fails.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_regression_data, smartcore_linear_regression, TestSize};
/// let (x, y) = get_smartcore_regression_data(&TestSize::Small);
/// smartcore_linear_regression(&x, &y);
/// ```
pub fn smartcore_linear_regression(x: &DenseMatrix<f64>, y: &Vec<f64>) {
    black_box(SCLinearRegression::fit(x, y, LinearRegressionParameters::default()).unwrap());
}

/// Linfa linear regression
///
/// # Panics
///
/// Panics if Linfa's linear regression fit fails.
/// ```
/// use smartcore_vs_linfa::{get_linfa_regression_data, linfa_linear_regression, TestSize};
/// linfa_linear_regression(&get_linfa_regression_data(&TestSize::Small));
/// ```
pub fn linfa_linear_regression(dataset: &Dataset<f64, f64, Ix1>) {
    black_box(LinfaLinearRegression::new().fit(dataset).unwrap());
}

/// Fit ridge regression with SmartCore using an unpenalized intercept.
pub fn smartcore_ridge_regression(x: &DenseMatrix<f64>, y: &Vec<f64>) {
    black_box(SCRidge::fit(x, y, smartcore_ridge_params()).unwrap());
}

/// Fit ridge regression with Linfa's Gaussian generalized linear model.
pub fn linfa_ridge_regression(dataset: &Dataset<f64, f64, Ix1>) {
    black_box(linfa_ridge_params().fit(dataset).unwrap());
}

/// Fit lasso regression with SmartCore on centered features.
pub fn smartcore_lasso_regression(x: &DenseMatrix<f64>, y: &Vec<f64>) {
    black_box(SCLasso::fit(x, y, smartcore_lasso_params()).unwrap());
}

/// Fit lasso regression with Linfa on centered features.
pub fn linfa_lasso_regression(dataset: &Dataset<f64, f64, Ix1>) {
    black_box(linfa_lasso_params().fit(dataset).unwrap());
}

/// Smartcore linear regression
///
/// # Panics
///
/// Panics if `SmartCore`'s elastic net solver fails to converge.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_regression_data, smartcore_elasticnet_regression, TestSize};
/// let (x, y) = get_smartcore_regression_data(&TestSize::Small);
/// smartcore_elasticnet_regression(&x, &y);
/// ```
pub fn smartcore_elasticnet_regression(x: &DenseMatrix<f64>, y: &Vec<f64>) {
    black_box(SCElasticNet::fit(x, y, smartcore_elastic_net_params()).unwrap());
}

/// Linfa linear regression
///
/// # Panics
///
/// Panics if Linfa's elastic net solver fails to converge.
/// ```
/// use smartcore_vs_linfa::{get_linfa_regression_data, linfa_elasticnet_regression, TestSize};
/// linfa_elasticnet_regression(&get_linfa_regression_data(&TestSize::Small));
/// ```
pub fn linfa_elasticnet_regression(dataset: &Dataset<f64, f64, Ix1>) {
    black_box(linfa_elastic_net_params().fit(dataset).unwrap());
}

/// svm smartcore
///
/// # Panics
///
/// Panics if `SmartCore`'s SVM regression fit fails.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_regression_data, smartcore_svm_regression, TestSize};
/// let (x, y) = get_smartcore_regression_data(&TestSize::Small);
/// smartcore_svm_regression(&x, &y);
/// ```
pub fn smartcore_svm_regression(x: &DenseMatrix<f64>, y: &Vec<f64>) {
    black_box(SCSVR::fit(x, y, &smartcore_svr_params(x.shape().0)).unwrap());
}

/// svm linfa
///
/// # Panics
///
/// Panics if Linfa's SVM regression fit fails.
/// ```
/// use smartcore_vs_linfa::{get_linfa_regression_data, linfa_svm_regression, TestSize};
/// linfa_svm_regression(&get_linfa_regression_data(&TestSize::Small));
/// ```
pub fn linfa_svm_regression(dataset: &Dataset<f64, f64, Ix1>) {
    black_box(linfa_svr_params(dataset.nsamples()).fit(dataset).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::{holdout_rng, regression_fixture, HOLDOUT_ROWS};

    #[test]
    fn benchmark_quality_regression() {
        for size in TestSize::ALL {
            let train = get_linfa_regression_data(&size);
            let (records, expected) = dataset_to_regression_array(&regression_fixture(
                holdout_rng(size, "regression"),
                HOLDOUT_ROWS,
                size.shape().1,
                0.3,
            ));
            let train_x = array2_to_dense_matrix(train.records()).unwrap();
            let train_y = train.targets().to_vec();
            let holdout_x = array2_to_dense_matrix(&records).unwrap();
            let (centered, means) = center_records(train.records());
            let centered_train = Dataset::new(centered, train.targets().clone());
            let centered_holdout = &records - &means;
            let centered_train_x = array2_to_dense_matrix(centered_train.records()).unwrap();
            let centered_holdout_x = array2_to_dense_matrix(&centered_holdout).unwrap();
            let check = |name, smart: Vec<f64>, linfa: Array1<f64>, maximum_gap| {
                assert_eq!(smart.len(), expected.len());
                assert_eq!(linfa.len(), expected.len());
                let rms = |sum: f64| (sum / expected.len() as f64).sqrt();
                let smart_rmse = rms(smart
                    .iter()
                    .zip(&expected)
                    .map(|(a, b)| (a - b).powi(2))
                    .sum());
                let linfa_rmse = rms((&linfa - &expected).mapv(|v| v.powi(2)).sum());
                let gap = rms(smart.iter().zip(&linfa).map(|(a, b)| (a - b).powi(2)).sum());
                println!("Benchmark quality | {name} ({size}): Holdout RMSE {smart_rmse:.4} for SmartCore and {linfa_rmse:.4} for Linfa. Cross-library prediction RMSE {gap:.3e}");
                assert!(
                    smart_rmse < 0.5 && linfa_rmse < 0.5,
                    "{name} {size} holdout RMSE"
                );
                assert!(
                    gap < maximum_gap,
                    "{name} {size} prediction RMSE {gap} exceeds {maximum_gap}"
                );
            };
            check(
                "Linear Regression",
                SCLinearRegression::fit(&train_x, &train_y, LinearRegressionParameters::default())
                    .unwrap()
                    .predict(&holdout_x)
                    .unwrap(),
                LinfaLinearRegression::new()
                    .fit(&train)
                    .unwrap()
                    .predict(&records),
                1e-6,
            );
            check(
                "Elastic Net",
                SCElasticNet::fit(&centered_train_x, &train_y, smartcore_elastic_net_params())
                    .unwrap()
                    .predict(&centered_holdout_x)
                    .unwrap(),
                linfa_elastic_net_params()
                    .fit(&centered_train)
                    .unwrap()
                    .predict(&centered_holdout),
                1e-3,
            );
            check(
                "Ridge Regression",
                SCRidge::fit(&train_x, &train_y, smartcore_ridge_params())
                    .unwrap()
                    .predict(&holdout_x)
                    .unwrap(),
                linfa_ridge_params().fit(&train).unwrap().predict(&records),
                1e-4,
            );
            check(
                "Lasso Regression",
                SCLasso::fit(&centered_train_x, &train_y, smartcore_lasso_params())
                    .unwrap()
                    .predict(&centered_holdout_x)
                    .unwrap(),
                linfa_lasso_params()
                    .fit(&centered_train)
                    .unwrap()
                    .predict(&centered_holdout),
                1e-3,
            );
            if TestSize::SMALL_MEDIUM.contains(&size) {
                let params = smartcore_svr_params(train.nsamples());
                check(
                    "Support Vector Regression",
                    SCSVR::fit(&train_x, &train_y, &params)
                        .unwrap()
                        .predict(&holdout_x)
                        .unwrap(),
                    linfa_svr_params(train.nsamples())
                        .fit(&train)
                        .unwrap()
                        .predict(&records),
                    0.01,
                );
            }
        }
    }
}
