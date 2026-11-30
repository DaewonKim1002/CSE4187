"""Small sklearn-compatible outcome models; transformations fit on train only."""
import numpy as np
import pandas as pd
from catboost import CatBoostClassifier
from lightgbm import LGBMClassifier
from scipy.optimize import minimize
from xgboost import XGBClassifier
from sklearn.pipeline import make_pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.dummy import DummyClassifier
from sklearn.base import BaseEstimator, TransformerMixin


class QuantileClipper(TransformerMixin, BaseEstimator):
    """Learn finite per-feature limits from the fitting partition only."""

    def __init__(self, lower=.005, upper=.995):
        self.lower = lower
        self.upper = upper

    def fit(self, x, y=None):
        frame = pd.DataFrame(x).replace([np.inf, -np.inf], np.nan)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        self.lower_ = frame.quantile(self.lower)
        self.upper_ = frame.quantile(self.upper)
        return self

    def transform(self, x):
        frame = pd.DataFrame(x, columns=self.feature_names_in_).replace([np.inf, -np.inf], np.nan)
        return frame.clip(self.lower_, self.upper_, axis=1)

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)


class SignedLog(TransformerMixin, BaseEstimator):
    """sign(x)*log1p(|x|): counts, amounts and day spans enter the linear model on a log scale."""

    def fit(self, x, y=None):
        frame = pd.DataFrame(x)
        self.feature_names_in_ = np.asarray(frame.columns, dtype=object)
        self.n_features_in_ = frame.shape[1]
        return self

    def transform(self, x):
        frame = pd.DataFrame(x, columns=self.feature_names_in_).astype(float)
        return np.sign(frame) * np.log1p(frame.abs())

    def get_feature_names_out(self, input_features=None):
        return self.feature_names_in_ if input_features is None else np.asarray(input_features, dtype=object)


def make_model(name, params=None, seed=42):
    params = params or {}
    imputer = SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True)
    if name == "constant":
        return make_pipeline(QuantileClipper(), imputer, DummyClassifier(strategy="prior"))
    if name == "recency":
        return make_pipeline(QuantileClipper(), imputer, StandardScaler(), LogisticRegression(max_iter=500, random_state=seed))
    if name == "linear":
        # Additive log-scale effects; the trees then only have to add interactions.
        return make_pipeline(QuantileClipper(), SignedLog(), imputer, StandardScaler(),
                             LogisticRegression(C=params.get("C", .03), max_iter=3000, random_state=seed))
    if name == "lightgbm":
        learner = LGBMClassifier(n_estimators=params.get("iterations", 120), learning_rate=params.get("learning_rate", .05),
            num_leaves=params.get("num_leaves", 15), min_child_samples=params.get("min_child_samples", 30),
            colsample_bytree=params.get("colsample", 1.), reg_lambda=params.get("l2", 1.),
            class_weight="balanced", random_state=seed, n_jobs=2, verbosity=-1,
            deterministic=True, force_col_wise=True)
    elif name == "catboost":
        learner = CatBoostClassifier(iterations=params.get("iterations", 120), learning_rate=params.get("learning_rate", .05),
            depth=params.get("depth", 5), l2_leaf_reg=params.get("l2", 3.), rsm=params.get("colsample", 1.),
            auto_class_weights="Balanced", random_seed=seed,
            thread_count=2, verbose=False, allow_writing_files=False)
    elif name == "xgboost":
        # Sample weights are supplied by fit_model using THIS training subset only.
        learner = XGBClassifier(n_estimators=params.get("iterations", 120), learning_rate=params.get("learning_rate", .05),
            max_depth=params.get("depth", 4), min_child_weight=params.get("min_child_weight", 2.),
            colsample_bytree=params.get("colsample", 1.), reg_lambda=params.get("l2", 1.),
            objective="binary:logistic", eval_metric="logloss", tree_method="hist", random_state=seed, n_jobs=2)
    else:
        raise ValueError(name)
    return make_pipeline(QuantileClipper(), imputer, learner)


def fit_model(model, x, y, name):
    if name == "xgboost":
        y = np.asarray(y)
        n0, n1 = int((y == 0).sum()), int((y == 1).sum())
        if min(n0, n1) == 0:
            raise ValueError("XGBoost requires both classes")
        weights = np.where(y == 1, len(y) / (2 * n1), len(y) / (2 * n0))
        model.fit(x, y, xgbclassifier__sample_weight=weights)
    else:
        model.fit(x, y)
    return model


def input_columns(name, columns):
    if name != "recency":
        return columns
    # Weekly public data names the same recency in weeks.
    return ["visit_recency_weeks" if "visit_recency_weeks" in columns else "visit_recency_days"]


def predict(model, x):
    return np.clip(model.predict_proba(x)[:, 1], 1e-7, 1 - 1e-7)


def probability_input(p):
    """Finite log odds for sigmoid calibration."""
    p = np.clip(np.asarray(p, dtype=float), 1e-7, 1-1e-7)
    return np.log(p / (1-p)).reshape(-1, 1)


def calibrated(p, calibrator):
    return np.asarray(p) if calibrator is None else calibrator.predict_proba(probability_input(p))[:, 1]


def fit_stack(predictions, y, l2=1e-3):
    """Blend member log odds with nonnegative weights fitted on held-out customers.

    Members are scored on customers that none of them was fitted on, so the blend
    is also the probability calibration of the combined score.
    """
    names = list(predictions)
    z = np.column_stack([probability_input(predictions[name])[:, 0] for name in names])
    y = np.asarray(y, dtype=float)

    def loss(theta):
        margin = z @ theta[:-1] + theta[-1]
        p = 1 / (1 + np.exp(-margin))
        value = np.mean(np.logaddexp(0, margin) - y * margin) + l2 * np.sum((theta[:-1] - 1 / len(names)) ** 2)
        gradient = np.append(z.T @ (p - y) / len(y) + 2 * l2 * (theta[:-1] - 1 / len(names)), np.mean(p - y))
        return value, gradient

    start = np.append(np.full(len(names), 1 / len(names)), 0.)
    result = minimize(loss, start, jac=True, method="L-BFGS-B", bounds=[(0, None)] * len(names) + [(None, None)])
    return {"members": names, "weights": [float(w) for w in result.x[:-1]], "intercept": float(result.x[-1])}


def predict_stack(stack, predictions):
    margin = np.full(len(next(iter(predictions.values()))), stack["intercept"], dtype=float)
    for name, weight in zip(stack["members"], stack["weights"]):
        if weight > 0:
            margin += weight * probability_input(predictions[name])[:, 0]
    return np.clip(1 / (1 + np.exp(-margin)), 1e-7, 1 - 1e-7)
