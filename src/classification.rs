use linfa::prelude::*;
use linfa_bayes::GaussianNb as LinfaGaussianNb;
use linfa_logistic::LogisticRegression as LinfaLogisticRegression;
use linfa_svm::Svm as LinfaSvm;
use linfa_trees::{DecisionTree as LinfaDecisionTree, SplitQuality};
use ndarray::{Array1, Array2, Ix1};
use rand::seq::SliceRandom;
use rand_distr::{Distribution, StandardNormal};
use smartcore::{
    dataset::Dataset as SCDataset,
    linalg::basic::matrix::DenseMatrix,
    linear::logistic_regression::{
        LogisticRegression as SCLogisticRegression, LogisticRegressionParameters,
    },
    naive_bayes::gaussian::{GaussianNB as SCGaussianNB, GaussianNBParameters},
    svm::{
        svc::{SVCParameters, SVC as SCSVC},
        Kernels,
    },
    tree::decision_tree_classifier::{
        DecisionTreeClassifier, DecisionTreeClassifierParameters, SplitCriterion,
    },
};
use std::{collections::HashMap, hint::black_box, sync::LazyLock};

use super::{seeded_rng, TestSize, MODEL_SEED};
use crate::array2_to_dense_matrix;

const LOGISTIC_ALPHA: f64 = 1.0;
const TREE_DEPTH: u16 = 6;
const TREE_MIN_SPLIT: usize = 10;
const TREE_MIN_LEAF: usize = 5;
const SVC_C: f64 = 1.0;
const SVC_TOLERANCE: f64 = 1e-3;

fn smartcore_logistic_params() -> LogisticRegressionParameters<f64> {
    LogisticRegressionParameters::default().with_alpha(LOGISTIC_ALPHA)
}

fn linfa_logistic_params() -> LinfaLogisticRegression<f64> {
    LinfaLogisticRegression::default()
        .alpha(LOGISTIC_ALPHA)
        .gradient_tolerance(1e-8)
        .max_iterations(1000)
}

fn smartcore_tree_params() -> DecisionTreeClassifierParameters {
    DecisionTreeClassifierParameters::default()
        .with_criterion(SplitCriterion::Gini)
        .with_max_depth(TREE_DEPTH)
        .with_min_samples_leaf(TREE_MIN_LEAF)
        .with_min_samples_split(TREE_MIN_SPLIT)
        .with_seed(MODEL_SEED)
}

fn linfa_tree_params() -> linfa_trees::DecisionTreeParams<f64, usize> {
    LinfaDecisionTree::params()
        .split_quality(SplitQuality::Gini)
        .max_depth(Some(TREE_DEPTH as usize))
        .min_weight_split(TREE_MIN_SPLIT as f32)
        .min_weight_leaf(TREE_MIN_LEAF as f32)
}

fn smartcore_svc_params() -> SVCParameters<f64, u32, DenseMatrix<f64>, Vec<u32>> {
    SVCParameters::default()
        .with_kernel(Kernels::linear())
        .with_c(SVC_C)
        .with_tol(SVC_TOLERANCE)
        .with_seed(Some(MODEL_SEED))
}

fn linfa_svc_params() -> linfa_svm::SvmParams<f64, bool> {
    LinfaSvm::params()
        .linear_kernel()
        .pos_neg_weights(SVC_C, SVC_C)
        .eps(SVC_TOLERANCE)
}

/// Convert a `SmartCore` classification dataset into dense ndarray arrays.
///
/// # Panics
///
/// Panics if the underlying data vector cannot be reshaped into a
/// `num_samples` by `num_features` matrix. This should only occur when the
/// dataset metadata is inconsistent.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
#[must_use]
pub fn dataset_to_classification_array(
    dataset: &SCDataset<f32, f32>,
) -> (Array2<f64>, Array1<usize>) {
    (
        Array2::from_shape_vec(
            (dataset.num_samples, dataset.num_features),
            dataset.data.iter().map(|elem| f64::from(*elem)).collect(),
        )
        .unwrap(),
        Array1::from_vec(dataset.target.iter().map(|elem| *elem as usize).collect()),
    )
}

type ClassificationData = (Array2<f64>, Array1<usize>);
type ClassificationCache = HashMap<TestSize, ClassificationData>;

static CLASSIFICATION_DATA_CACHE: LazyLock<ClassificationCache> = LazyLock::new(|| {
    HashMap::from([
        (TestSize::Small, build_classification_data(TestSize::Small)),
        (
            TestSize::Medium,
            build_classification_data(TestSize::Medium),
        ),
        (TestSize::Large, build_classification_data(TestSize::Large)),
    ])
});

fn build_classification_data(size: TestSize) -> ClassificationData {
    let (num_samples, num_features) = size.shape();

    let mut rng = seeded_rng(size, "classification");
    let mut labels: Vec<_> = (0..num_samples).map(|row| row % 2).collect();
    labels.shuffle(&mut rng);
    let mut records = Array2::from_shape_fn((num_samples, num_features), |(row, feature)| {
        let noise: f64 = StandardNormal.sample(&mut rng);
        if feature < 4 {
            let center = if labels[row] == 0 { -0.65 } else { 0.65 };
            noise + center
        } else {
            noise
        }
    });
    // Correlated but noisy measurements of two informative features.
    for mut row in records.outer_iter_mut() {
        row[4] = 0.6 * row[0] + 0.8 * row[4];
        row[5] = 0.6 * row[1] + 0.8 * row[5];
    }
    (records, Array1::from_vec(labels))
}

fn classification_cache(size: TestSize) -> &'static ClassificationData {
    CLASSIFICATION_DATA_CACHE
        .get(&size)
        .expect("classification data cache is populated for all test sizes")
}

#[must_use]
pub fn xy_classification(size: &TestSize) -> (Array2<f64>, Array1<usize>) {
    let (x, y) = classification_cache(*size);
    (x.clone(), y.clone())
}

/// Retrieve `SmartCore`-compatible classification inputs.
///
/// # Panics
///
/// Panics if the cached ndarray cannot be converted into a dense matrix or if
/// a class label exceeds the bounds of `u32`.
#[must_use]
pub fn get_smartcore_classification_data(size: &TestSize) -> (DenseMatrix<f64>, Vec<u32>) {
    let (x, y) = xy_classification(size);
    let dense = array2_to_dense_matrix(&x).expect("valid dense matrix conversion");
    let classes: Vec<u32> = y
        .iter()
        .map(|&elem| u32::try_from(elem).expect("class label fits into u32"))
        .collect();
    (dense, classes)
}

#[must_use]
pub fn get_linfa_classification_data(size: &TestSize) -> Dataset<f64, usize, Ix1> {
    let (x, y) = xy_classification(size);
    Dataset::new(x, y)
}

#[must_use]
pub fn get_linfa_classification_data_as_bool(size: &TestSize) -> Dataset<f64, bool, Ix1> {
    let (x, y) = xy_classification(size);
    let ybool = y.mapv(|elem| elem == 1);
    Dataset::new(x, ybool)
}

/// Logistic regression smartcore
///
/// # Panics
///
/// Panics if the `SmartCore` optimizer fails to converge.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_classification_data, smartcore_logistic_regression, TestSize};
/// let (x, y) = get_smartcore_classification_data(&TestSize::Small);
/// smartcore_logistic_regression(&x, &y);
/// ```
pub fn smartcore_logistic_regression(x: &DenseMatrix<f64>, y: &Vec<u32>) {
    let params = smartcore_logistic_params();
    black_box(SCLogisticRegression::fit(x, y, params).unwrap());
}

/// linfa logistic regression
///
/// # Panics
///
/// Panics if the Linfa optimizer fails to converge.
/// ```
/// use smartcore_vs_linfa::{get_linfa_classification_data, linfa_logistic_regression, TestSize};
/// linfa_logistic_regression(&get_linfa_classification_data(&TestSize::Small));
/// ```
pub fn linfa_logistic_regression(dataset: &Dataset<f64, usize, Ix1>) {
    black_box(linfa_logistic_params().fit(dataset).unwrap());
}

/// Decision tree smartcore
///
/// # Panics
///
/// Panics if the tree learner encounters invalid parameters.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_classification_data, smartcore_decision_tree_classifier, TestSize};
/// let (x, y) = get_smartcore_classification_data(&TestSize::Small);
/// smartcore_decision_tree_classifier(&x, &y);
/// ```
pub fn smartcore_decision_tree_classifier(x: &DenseMatrix<f64>, y: &Vec<u32>) {
    black_box(DecisionTreeClassifier::fit(x, y, smartcore_tree_params()).unwrap());
}

/// decision tree linfa
///
/// # Panics
///
/// Panics if the Linfa decision tree training fails.
/// ```
/// use smartcore_vs_linfa::{get_linfa_classification_data, linfa_decision_tree_classifier, TestSize};
/// linfa_decision_tree_classifier(&get_linfa_classification_data(&TestSize::Small));
/// ```
pub fn linfa_decision_tree_classifier(dataset: &Dataset<f64, usize, Ix1>) {
    black_box(linfa_tree_params().fit(dataset).unwrap());
}

/// gaussian naive bayes smartcore
///
/// # Panics
///
/// Panics if Gaussian Naive Bayes training fails in `SmartCore`.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_classification_data, smartcore_gnb_classifier, TestSize};
/// let (x, y) = get_smartcore_classification_data(&TestSize::Small);
/// smartcore_gnb_classifier(&x, &y);
/// ```
pub fn smartcore_gnb_classifier(x: &DenseMatrix<f64>, y: &Vec<u32>) {
    black_box(SCGaussianNB::fit(x, y, GaussianNBParameters::default()).unwrap());
}

/// gaussian naive bayes linfa
///
/// # Panics
///
/// Panics if Gaussian Naive Bayes training fails in Linfa.
/// ```
/// use smartcore_vs_linfa::{get_linfa_classification_data, linfa_gnb_classifier, TestSize};
/// linfa_gnb_classifier(&get_linfa_classification_data(&TestSize::Small));
/// ```
pub fn linfa_gnb_classifier(dataset: &Dataset<f64, usize, Ix1>) {
    black_box(
        LinfaGaussianNb::params()
            .var_smoothing(0.0)
            .fit(dataset)
            .unwrap(),
    );
}

/// svm smartcore
///
/// # Panics
///
/// Panics if the `SmartCore` SVM optimizer fails to converge.
/// ```
/// use smartcore_vs_linfa::{get_smartcore_classification_data, smartcore_svm_classifier, TestSize};
/// let (x, y) = get_smartcore_classification_data(&TestSize::Small);
/// smartcore_svm_classifier(&x, &y);
/// ```
pub fn smartcore_svm_classifier(x: &DenseMatrix<f64>, y: &Vec<u32>) {
    black_box(SCSVC::fit(x, y, &smartcore_svc_params()).unwrap());
}

/// svm linfa
///
/// # Panics
///
/// Panics if the Linfa SVM optimizer fails to converge.
/// ```
/// use smartcore_vs_linfa::{get_linfa_classification_data_as_bool, linfa_svm_classifier, TestSize};
/// linfa_svm_classifier(&get_linfa_classification_data_as_bool(&TestSize::Small));
/// ```
pub fn linfa_svm_classifier(dataset: &Dataset<f64, bool, Ix1>) {
    black_box(linfa_svc_params().fit(dataset).unwrap());
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn benchmark_quality_classification() {
        let dataset = get_linfa_classification_data(&TestSize::Medium);
        let mut scores = std::collections::BTreeMap::<&str, [usize; 3]>::new();
        for (train, holdout) in dataset.fold(5) {
            let train_x = array2_to_dense_matrix(train.records()).unwrap();
            let train_y = train.targets().mapv(|label| label as u32).to_vec();
            let holdout_x = array2_to_dense_matrix(holdout.records()).unwrap();
            let mut check = |name: &'static str, smart: Vec<u32>, linfa: Array1<usize>| {
                assert_eq!(smart.len(), holdout.nsamples());
                assert_eq!(linfa.len(), holdout.nsamples());
                let [correct_smart, correct_linfa, agreement] = scores.entry(name).or_default();
                for ((&smart, &linfa), &expected) in smart.iter().zip(&linfa).zip(holdout.targets())
                {
                    *correct_smart += usize::from(smart as usize == expected);
                    *correct_linfa += usize::from(linfa == expected);
                    *agreement += usize::from(smart as usize == linfa);
                }
            };
            check(
                "Logistic Regression",
                SCLogisticRegression::fit(&train_x, &train_y, smartcore_logistic_params())
                    .unwrap()
                    .predict(&holdout_x)
                    .unwrap(),
                linfa_logistic_params()
                    .fit(&train)
                    .unwrap()
                    .predict(holdout.records()),
            );
            check(
                "Decision Tree Classification",
                DecisionTreeClassifier::fit(&train_x, &train_y, smartcore_tree_params())
                    .unwrap()
                    .predict(&holdout_x)
                    .unwrap(),
                linfa_tree_params()
                    .fit(&train)
                    .unwrap()
                    .predict(holdout.records()),
            );
            check(
                "Gaussian Naive Bayes",
                SCGaussianNB::fit(&train_x, &train_y, GaussianNBParameters::default())
                    .unwrap()
                    .predict(&holdout_x)
                    .unwrap(),
                LinfaGaussianNb::params()
                    .var_smoothing(0.0)
                    .fit(&train)
                    .unwrap()
                    .predict(holdout.records()),
            );
            let svc_params = smartcore_svc_params();
            let svc = SCSVC::fit(&train_x, &train_y, &svc_params).unwrap();
            let bool_train = Dataset::new(
                train.records().clone(),
                train.targets().mapv(|label| label == 1),
            );
            check(
                "Support Vector Classification",
                svc.predict(&holdout_x)
                    .unwrap()
                    .into_iter()
                    .map(|label| label as u32)
                    .collect(),
                linfa_svc_params()
                    .fit(&bool_train)
                    .unwrap()
                    .predict(holdout.records())
                    .mapv(usize::from),
            );
        }

        let n = dataset.nsamples();
        for (name, [smart_correct, linfa_correct, agree]) in scores {
            println!("Benchmark quality | {name} (five medium folds): SmartCore {smart_correct}/{n} correct, Linfa {linfa_correct}/{n} correct. Cross-library label agreement {agree}/{n}");
            assert!(
                smart_correct * 100 >= n * 70 && linfa_correct * 100 >= n * 70,
                "{name} accuracy"
            );
            let minimum_agreement = if name == "Decision Tree Classification" {
                85
            } else {
                95
            };
            assert!(
                agree * 100 >= n * minimum_agreement,
                "{name} label agreement {agree}/{n}"
            );
        }
    }

    #[test]
    fn classification_data_is_deterministic() {
        let (x_a, y_a) = super::build_classification_data(TestSize::Small);
        let (x_b, y_b) = super::build_classification_data(TestSize::Small);

        assert_eq!(x_a, x_b);
        assert_eq!(y_a, y_b);
    }

    #[test]
    fn classification_data_changes_with_size() {
        let (small_x, _) = super::build_classification_data(TestSize::Small);
        let (medium_x, _) = super::build_classification_data(TestSize::Medium);

        assert_ne!(small_x, medium_x);
    }
}
