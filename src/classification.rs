use linfa::prelude::*;
use linfa_bayes::{
    BernoulliNb as LinfaBernoulli, GaussianNb as LinfaGaussianNb, MultinomialNb as LinfaMultinomial,
};
use linfa_ensemble::EnsembleLearnerParams;
use linfa_logistic::LogisticRegression as LinfaLogisticRegression;
use linfa_svm::Svm as LinfaSvm;
use linfa_trees::{DecisionTree as LinfaDecisionTree, SplitQuality};
use ndarray::{Array1, Array2, Ix1};
use rand::{rngs::StdRng, seq::SliceRandom, SeedableRng};
use rand_distr::{Distribution, Poisson, StandardNormal};
use smartcore::{
    dataset::Dataset as SCDataset,
    ensemble::{
        max_features::MaxFeatures,
        random_forest_classifier::{RandomForestClassifier, RandomForestClassifierParameters},
    },
    linalg::basic::matrix::DenseMatrix,
    linear::logistic_regression::{
        LogisticRegression as SCLogisticRegression, LogisticRegressionParameters,
    },
    naive_bayes::{
        bernoulli::{BernoulliNB as SCBernoulli, BernoulliNBParameters},
        gaussian::{GaussianNB as SCGaussianNB, GaussianNBParameters},
        multinomial::{MultinomialNB as SCMultinomial, MultinomialNBParameters},
    },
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
const STUMP_DEPTH: u16 = 1;
const TREE_MIN_SPLIT: usize = 10;
const TREE_MIN_LEAF: usize = 5;
const FOREST_TREES: u16 = 15;
const NB_SMOOTHING: f64 = 1.0;
const SVC_C: f64 = 1.0;
const SVC_TOLERANCE: f64 = 1e-5;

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

fn smartcore_forest_params() -> RandomForestClassifierParameters {
    RandomForestClassifierParameters::default()
        .with_criterion(SplitCriterion::Gini)
        .with_max_depth(TREE_DEPTH)
        .with_min_samples_split(TREE_MIN_SPLIT)
        .with_min_samples_leaf(TREE_MIN_LEAF)
        .with_n_trees(FOREST_TREES)
        .with_m(MaxFeatures::All)
        .with_seed(MODEL_SEED)
}

fn linfa_forest_params(
) -> EnsembleLearnerParams<linfa_trees::DecisionTreeParams<f64, usize>, StdRng> {
    EnsembleLearnerParams::new_fixed_rng(linfa_tree_params(), StdRng::seed_from_u64(MODEL_SEED))
        .ensemble_size(FOREST_TREES as usize)
        .bootstrap_proportion(1.0)
        .feature_proportion(1.0)
}

fn smartcore_bernoulli_params() -> BernoulliNBParameters<f64> {
    BernoulliNBParameters {
        alpha: NB_SMOOTHING,
        priors: None,
        binarize: None,
    }
}

fn linfa_bernoulli_params() -> linfa_bayes::BernoulliNbParams<f64, usize> {
    LinfaBernoulli::params().alpha(NB_SMOOTHING).binarize(None)
}

fn smartcore_svc_params() -> SVCParameters<f64, u32, DenseMatrix<f64>, Vec<u32>> {
    SVCParameters::default()
        .with_kernel(Kernels::linear())
        .with_c(SVC_C)
        .with_epoch(20)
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
        (
            TestSize::ExtraLarge,
            build_classification_data(TestSize::ExtraLarge),
        ),
    ])
});

fn build_classification_data(size: TestSize) -> ClassificationData {
    let (rows, features) = size.shape();
    classification_fixture(seeded_rng(size, "classification"), rows, features)
}

fn classification_fixture(
    mut rng: StdRng,
    num_samples: usize,
    num_features: usize,
) -> ClassificationData {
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

/// Fit a single Gini split with the shared leaf limits.
pub fn smartcore_decision_stump(x: &DenseMatrix<f64>, y: &Vec<u32>) {
    black_box(fit_smartcore_stump(x, y));
}

fn fit_smartcore_stump(
    x: &DenseMatrix<f64>,
    y: &Vec<u32>,
) -> DecisionTreeClassifier<f64, u32, DenseMatrix<f64>, Vec<u32>> {
    DecisionTreeClassifier::fit(
        x,
        y,
        smartcore_tree_params().with_max_depth(STUMP_DEPTH + 1),
    )
    .unwrap()
}

/// Fit a single Gini split with the shared leaf limits.
pub fn linfa_decision_stump(dataset: &Dataset<f64, usize, Ix1>) {
    black_box(fit_linfa_stump(dataset));
}

fn fit_linfa_stump(dataset: &Dataset<f64, usize, Ix1>) -> LinfaDecisionTree<f64, usize> {
    linfa_tree_params()
        .max_depth(Some(STUMP_DEPTH as usize))
        .fit(dataset)
        .unwrap()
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

/// Build a binary fixture by thresholding the shared overlapping class features at zero.
#[must_use]
pub fn bernoulli_dataset(size: TestSize) -> Dataset<f64, usize, Ix1> {
    let (records, targets) = xy_classification(&size);
    binary_records(records, targets)
}

fn binary_records(records: Array2<f64>, targets: Array1<usize>) -> Dataset<f64, usize, Ix1> {
    Dataset::new(records.mapv(|value| f64::from(value > 0.0)), targets)
}

/// Build a count fixture with two overlapping Poisson rates for six informative features.
#[must_use]
pub fn multinomial_dataset(size: TestSize) -> Dataset<f64, usize, Ix1> {
    let (rows, features) = size.shape();
    count_fixture(seeded_rng(size, "multinomial"), rows, features)
}

fn count_fixture(mut rng: StdRng, rows: usize, features: usize) -> Dataset<f64, usize, Ix1> {
    let mut labels: Vec<_> = (0..rows).map(|row| row % 2).collect();
    labels.shuffle(&mut rng);
    let low = Poisson::new(0.75).unwrap();
    let high = Poisson::new(1.6).unwrap();
    let background = Poisson::new(1.1).unwrap();
    let records = Array2::from_shape_fn((rows, features), |(row, feature)| {
        let distribution = if feature >= 6 {
            background
        } else if feature % 2 == labels[row] {
            high
        } else {
            low
        };
        distribution.sample(&mut rng)
    });
    Dataset::new(records, Array1::from_vec(labels))
}

/// Convert the nonnegative integral count fixture to the matrix used by SmartCore.
#[must_use]
pub fn smartcore_count_records(records: &Array2<f64>) -> DenseMatrix<u32> {
    let (rows, features) = records.dim();
    let counts = records.iter().map(|&value| value as u32).collect();
    DenseMatrix::new(rows, features, counts, false).unwrap()
}

/// Fit a SmartCore Bernoulli model on the prepared binary inputs.
pub fn smartcore_bernoulli_classifier(x: &DenseMatrix<f64>, y: &Vec<u32>) {
    black_box(SCBernoulli::fit(x, y, smartcore_bernoulli_params()).unwrap());
}

/// Fit a Linfa Bernoulli model on the prepared binary inputs.
pub fn linfa_bernoulli_classifier(dataset: &Dataset<f64, usize, Ix1>) {
    black_box(linfa_bernoulli_params().fit(dataset).unwrap());
}

/// Fit a SmartCore multinomial model on the shared counts.
pub fn smartcore_multinomial_classifier(x: &DenseMatrix<u32>, y: &Vec<u32>) {
    black_box(
        SCMultinomial::fit(
            x,
            y,
            MultinomialNBParameters::default().with_alpha(NB_SMOOTHING),
        )
        .unwrap(),
    );
}

/// Fit a Linfa multinomial model on the shared counts.
pub fn linfa_multinomial_classifier(dataset: &Dataset<f64, usize, Ix1>) {
    black_box(
        LinfaMultinomial::params()
            .alpha(NB_SMOOTHING)
            .fit(dataset)
            .unwrap(),
    );
}

/// Fit a SmartCore forest with the shared tree settings.
pub fn smartcore_forest_classifier(x: &DenseMatrix<f64>, y: &Vec<u32>) {
    black_box(RandomForestClassifier::fit(x, y, smartcore_forest_params()).unwrap());
}

/// Fit a Linfa tree ensemble with the shared tree settings.
pub fn linfa_forest_classifier(dataset: &Dataset<f64, usize, Ix1>) {
    black_box(linfa_forest_params().fit(dataset).unwrap());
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
    black_box(linfa_gnb_params().fit(dataset).unwrap());
}

fn linfa_gnb_params() -> linfa_bayes::GaussianNbParams<f64, usize> {
    LinfaGaussianNb::params().var_smoothing(0.0)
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

    use crate::{holdout_rng, HOLDOUT_ROWS};
    use linfa_bayes::NaiveBayes;
    use smartcore::linalg::basic::arrays::Array;

    fn check_labels(
        name: &str,
        size: TestSize,
        smart: Vec<u32>,
        linfa: Array1<usize>,
        expected: &Array1<usize>,
    ) {
        assert_eq!(smart.len(), expected.len());
        assert_eq!(linfa.len(), expected.len());
        let mut smart_correct = 0;
        let mut linfa_correct = 0;
        let mut agree = 0;
        for ((smart, linfa), &expected) in smart.into_iter().zip(linfa).zip(expected) {
            smart_correct += usize::from(smart as usize == expected);
            linfa_correct += usize::from(linfa == expected);
            agree += usize::from(smart as usize == linfa);
        }
        let n = expected.len();
        println!("Benchmark quality | {name} ({size}): SmartCore {smart_correct}/{n} correct on holdout, Linfa {linfa_correct}/{n} correct. Cross-library label agreement {agree}/{n}");
        assert!(
            smart_correct * 100 >= n * 70 && linfa_correct * 100 >= n * 70,
            "{name} {size} accuracy"
        );
        assert!(agree * 100 >= n * 99, "{name} {size} agreement {agree}/{n}");
    }

    #[test]
    fn benchmark_quality_discrete_naive_bayes() {
        for size in TestSize::ALL {
            let features = size.shape().1;
            let (records, targets) =
                classification_fixture(holdout_rng(size, "classification"), HOLDOUT_ROWS, features);
            let binary_holdout = binary_records(records, targets);
            let train = bernoulli_dataset(size);
            let train_y = train.targets().mapv(|label| label as u32).to_vec();
            let train_x = array2_to_dense_matrix(train.records()).unwrap();
            let holdout_x = array2_to_dense_matrix(binary_holdout.records()).unwrap();
            check_labels(
                "Bernoulli Naive Bayes",
                size,
                SCBernoulli::fit(&train_x, &train_y, smartcore_bernoulli_params())
                    .unwrap()
                    .predict(&holdout_x)
                    .unwrap(),
                linfa_bernoulli_params()
                    .fit(&train)
                    .unwrap()
                    .predict(binary_holdout.records()),
                binary_holdout.targets(),
            );

            let count_holdout =
                count_fixture(holdout_rng(size, "multinomial"), HOLDOUT_ROWS, features);
            let train = multinomial_dataset(size);
            let train_y = train.targets().mapv(|label| label as u32).to_vec();
            let train_x = smartcore_count_records(train.records());
            let holdout_x = smartcore_count_records(count_holdout.records());
            check_labels(
                "Multinomial Naive Bayes",
                size,
                SCMultinomial::fit(
                    &train_x,
                    &train_y,
                    MultinomialNBParameters::default().with_alpha(NB_SMOOTHING),
                )
                .unwrap()
                .predict(&holdout_x)
                .unwrap(),
                LinfaMultinomial::params()
                    .alpha(NB_SMOOTHING)
                    .fit(&train)
                    .unwrap()
                    .predict(count_holdout.records()),
                count_holdout.targets(),
            );
        }
    }

    #[test]
    fn benchmark_quality_classification() {
        for size in TestSize::ALL {
            let train = get_linfa_classification_data(&size);
            let (records, expected) = classification_fixture(
                holdout_rng(size, "classification"),
                HOLDOUT_ROWS,
                size.shape().1,
            );
            let train_x = array2_to_dense_matrix(train.records()).unwrap();
            let train_y = train.targets().mapv(|label| label as u32).to_vec();
            let holdout_x = array2_to_dense_matrix(&records).unwrap();
            let check = |name, smart, linfa| check_labels(name, size, smart, linfa, &expected);

            let smart =
                SCLogisticRegression::fit(&train_x, &train_y, smartcore_logistic_params()).unwrap();
            let linfa = linfa_logistic_params().fit(&train).unwrap();
            let max_coefficient_gap = linfa
                .params()
                .iter()
                .enumerate()
                .map(|(feature, weight)| (weight - smart.coefficients().get((0, feature))).abs())
                .fold(
                    (linfa.intercept() - smart.intercept().get((0, 0))).abs(),
                    f64::max,
                );
            assert!(
                max_coefficient_gap < 1e-3,
                "Logistic Regression {size}: coefficient or intercept gap {max_coefficient_gap}"
            );
            check(
                "Logistic Regression",
                smart.predict(&holdout_x).unwrap(),
                linfa.predict(&records),
            );

            let smart = fit_smartcore_stump(&train_x, &train_y);
            let linfa = fit_linfa_stump(&train);
            // SmartCore numbers the root as level 1.
            assert_eq!(smart.depth(), STUMP_DEPTH + 1);
            assert_eq!(linfa.max_depth(), STUMP_DEPTH as usize);
            let (feature, threshold, _) = linfa.root_node().split();
            let mut probes = Array2::zeros((2, records.ncols()));
            probes[(0, feature)] = threshold - 1e-12;
            probes[(1, feature)] = threshold + 1e-12;
            assert_eq!(
                smart.predict(&array2_to_dense_matrix(&probes).unwrap()).unwrap(),
                linfa.predict(&probes).mapv(|label| label as u32).to_vec(),
                "Decision Stump Classification {size}: split feature, threshold, or leaf labels differ"
            );
            check(
                "Decision Stump Classification",
                smart.predict(&holdout_x).unwrap(),
                linfa.predict(&records),
            );

            if size != TestSize::ExtraLarge {
                let smart =
                    SCGaussianNB::fit(&train_x, &train_y, GaussianNBParameters::default()).unwrap();
                let linfa = linfa_gnb_params().fit(&train).unwrap();
                let ll = linfa.joint_log_likelihood(records.view());
                for (row_id, row) in records.rows().into_iter().enumerate() {
                    let score = |class| {
                        let mut score = f64::ln(smart.class_priors()[class]);
                        for (feature, value) in row.iter().enumerate() {
                            let means: &Vec<f64> = &smart.theta()[class];
                            let variances: &Vec<f64> = &smart.var()[class];
                            score -= 0.5
                                * ((value - means[feature]).powi(2) / variances[feature]
                                    + variances[feature].ln());
                        }
                        score
                    };
                    let gap = (score(1) - score(0)) - (ll[&1][row_id] - ll[&0][row_id]);
                    assert!(
                        gap.abs() < 1e-8,
                        "Gaussian Naive Bayes {size}: log-odds gap {gap}"
                    );
                }
                check(
                    "Gaussian Naive Bayes",
                    smart.predict(&holdout_x).unwrap(),
                    linfa.predict(&records),
                );
            }

            if TestSize::SMALL_MEDIUM.contains(&size) {
                let svc_params = smartcore_svc_params();
                let smart = SCSVC::fit(&train_x, &train_y, &svc_params).unwrap();
                let linfa = linfa_svc_params()
                    .fit(&get_linfa_classification_data_as_bool(&size))
                    .unwrap();
                let scores = smart.decision_function(&holdout_x).unwrap();
                let sum: f64 = records
                    .rows()
                    .into_iter()
                    .zip(scores)
                    .map(|(row, score)| (score - (linfa.weighted_sum(&row) - linfa.rho)).powi(2))
                    .sum();
                let gap = (sum / expected.len() as f64).sqrt();
                println!("Support Vector Classification ({size}) margin RMSE {gap:.3e}");
                assert!(
                    gap < 0.05,
                    "Support Vector Classification {size} margin RMSE {gap}"
                );
                check(
                    "Support Vector Classification",
                    smart
                        .predict(&holdout_x)
                        .unwrap()
                        .into_iter()
                        .map(|label| label as u32)
                        .collect(),
                    linfa.predict(&records).mapv(usize::from),
                );
            }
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
