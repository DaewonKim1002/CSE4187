"""Pre-cutoff Feature expansion for the archived V2 cost study."""
from dataclasses import asdict
from decimal import Decimal
from fractions import Fraction
from importlib.metadata import version
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from clv.bundle import file_sha256

from .budget import _clock
from .customer_coupon_costs import (
    CONFIG, FrozenCustomerCosts, _counts, _require, _validate_labels, load_archived_cost_cohort, request_metrics,
)
from .coupon_cost_estimation import _ceil, _estimate_group
from .policy_search import _fingerprint

VERSION = "weekly-extended-coupon-cost-v2"
KEYS = ["customer_id", "dataset_id", "as_of_at", "snapshot_id"]
PUBLIC_FEATURES = [
    "session_count_4w", "purchase_recency_weeks", "visit_recency_weeks", "observed_tenure_weeks",
    "mean_net_order_value_4w", "net_spend_4w", "last_session_max_viewed_price", "cart_gross_value_current",
    "mean_basket_qty_4w",
]
USAGE = ["purchase_count_4w", "purchase_count_13w", "session_count_4w", "purchase_recency_weeks"]
DISCOUNT = ["mean_net_order_value_4w", "mean_net_order_value_13w", "last_session_max_viewed_price"]
DESIGNS = [
    (USAGE, DISCOUNT),
    (USAGE + ["purchase_count_8w", "visit_recency_weeks", "observed_tenure_weeks"],
     DISCOUNT + ["net_spend_13w", "cart_gross_value_current", "mean_basket_qty_4w"]),
]


def _history_features(data, history):
    """Reduce only complete, strictly pre-cutoff weeks from the published CLV projection."""
    window = (history.as_of_at-history.reference_week).dt.total_seconds() / 604800
    _require(window.isin(range(1, 14)).all() and not history.duplicated(KEYS + ["reference_week"]).any(),
             "CLV projection must contain distinct pre-cutoff weeks 1 through 13")
    series = ["sessions", "purchases", "net_revenue_minor"]
    for col in series:
        x = history[col].to_numpy(dtype=float)
        _require(np.isfinite(x).all() and (x >= 0).all() and (x == np.floor(x)).all(),
                 "invalid historical weekly " + col)
    totals = history.groupby(KEYS, sort=False, dropna=False)
    _require(totals.size().eq(13).all() and len(totals) == len(data), "incomplete prior weekly grid")
    joined = data.set_index(KEYS, verify_integrity=True)
    for weeks in (4, 8, 13):
        subset = history.loc[window.le(weeks)].groupby(KEYS, sort=False)[series].sum()
        subset = subset.reindex(joined.index)
        _require(subset.notna().all().all(), "weekly projection key differs from snapshot")
        if weeks == 4:
            for raw, official in zip(series, ("session_count_4w", "purchase_count_4w", "net_spend_4w")):
                _require(subset[raw].eq(joined[official]).all(), "weekly totals differ from official " + official)
        else:
            joined[f"purchase_count_{weeks}w"] = subset.purchases
        if weeks == 13:
            joined["net_spend_13w"] = subset.net_revenue_minor
            joined["mean_net_order_value_13w"] = subset.net_revenue_minor / subset.purchases.where(subset.purchases > 0)
    return joined.reset_index()


def load_extended_cost_cohort(directory, *, verified_files, feature_sha256=None):
    data, origin = load_archived_cost_cohort(directory, verified_files=verified_files, feature_sha256=feature_sha256)
    root = Path(directory) / "features"
    manifest = json.loads((root / "manifest.json").read_bytes())
    feature_path = root / "feature_store.parquet"
    history_path = root / "clv_weekly_inputs.parquet"
    _require(file_sha256(feature_path) == verified_files["features/feature_store.parquet"]
             and file_sha256(history_path) == manifest["file_sha256"]["clv_weekly_inputs.parquet"],
             "extended Feature source checksum mismatch")
    extra = pd.read_parquet(feature_path, columns=[*KEYS, *PUBLIC_FEATURES])
    data = data.merge(extra, on=KEYS, validate="one_to_one")
    _require(len(data) == len(extra), "extended Feature roster mismatch")
    history = pd.read_parquet(history_path, columns=[*KEYS, "reference_week", "sessions", "purchases", "net_revenue_minor"])
    data = _history_features(data, history)
    origin["files"]["features/clv_weekly_inputs.parquet"] = manifest["file_sha256"]["clv_weekly_inputs.parquet"]
    origin["feature_scope"] = "pinned KIT39 and complete CLV prior-13-week projection; 4-week parity verified"
    return data, origin


def _matrix(data, features, fills=None):
    raw = data[features].to_numpy(dtype=float)
    _require(not np.isinf(raw).any() and not (raw < 0).any(), "invalid unsigned pre-cutoff Feature")
    values = np.log1p(raw)
    missing = np.isnan(values)
    if fills is None:
        fills = [float(np.median(col[ok])) if ok.any() else 0.0
                 for col, ok in zip(values.T, (~missing).T)]
    return np.column_stack([np.where(missing, fills, values), missing.astype(float)]), fills


def _fit_component(data, y, columns, algorithm, probability):
    from sklearn.linear_model import LogisticRegression, Ridge
    x, fills = _matrix(data, columns)
    state = dict(features=columns, fill=fills)
    if algorithm == "extended_linear":
        from sklearn.preprocessing import StandardScaler
        scaler = StandardScaler().fit(x)
        if probability:
            model = LogisticRegression(C=0.1, max_iter=300).fit(scaler.transform(x), y)
            intercept, weights = float(model.intercept_[0]), model.coef_[0]
        else:
            model = Ridge(alpha=100).fit(scaler.transform(x), y)
            intercept, weights = float(model.intercept_), model.coef_
        return dict(state, mean=scaler.mean_.tolist(), scale=scaler.scale_.tolist(),
                    intercept=intercept, weights=weights.tolist())
    import xgboost as xgb
    cls = xgb.XGBClassifier if probability else xgb.XGBRegressor
    model = cls(max_depth=2, n_estimators=48, learning_rate=.05, min_child_weight=15,
                reg_lambda=10, subsample=1.0, colsample_bytree=1.0, n_jobs=1, random_state=27101,
                tree_method="hist", objective="binary:logistic" if probability else "reg:squarederror")
    model.fit(x, y)
    return dict(state, booster=model.get_booster().save_raw(raw_format="json").decode())


def _component(data, algorithm, state, probability):
    x, _ = _matrix(data, state["features"], state["fill"])
    if algorithm == "extended_linear":
        score = ((x-state["mean"])/state["scale"]) @ state["weights"] + state["intercept"]
        return expit(score) if probability else score
    import xgboost as xgb
    model = xgb.Booster(params={"nthread": 1})
    model.load_model(bytearray(state["booster"].encode()))
    return model.inplace_predict(x)


def _fit(requests, algorithm, design):
    used = requests.redeemed_in_outcome.astype(bool)
    counts = _counts(requests)
    pool, _ = _estimate_group("population", counts, counts, CONFIG)
    _require(all(x is not None for x in pool), "insufficient audited request or use support")
    return dict(send_cost=str(pool[0]), usage=_fit_component(requests, used, design[0], algorithm, True),
                discount=_fit_component(requests.loc[used], requests.loc[used, "outcome_redemption_discount_cost_minor"],
                                        design[1], algorithm, False))


def _predict(data, algorithm, state):
    probability = _component(data, algorithm, state["usage"], True)
    discount = np.maximum(0, _component(data, algorithm, state["discount"], False))
    _require(np.isfinite(probability).all() and np.isfinite(discount).all()
             and ((probability >= 0) & (probability <= 1)).all(), "invalid expanded prediction")
    send = Decimal(state["send_cost"])
    return [(send, _ceil(Fraction(Decimal(str(float(p)))), CONFIG.probability_places),
             _ceil(Fraction(Decimal(str(float(d)))), CONFIG.discount_places)) for p, d in zip(probability, discount)]


class FrozenExpandedCosts(FrozenCustomerCosts):
    def _components(self, target, doc):
        return _predict(target, doc["family"], doc["state"])


def load_frozen_extended_costs(record, *, expected_sha256):
    """Load a pinned expanded coefficient/Booster document."""
    _require(isinstance(record, dict) and set(record) == {"document", "sha256"}
             and isinstance(record["document"], dict), "invalid expanded cost model envelope")
    doc = record["document"]
    _require(record["sha256"] == expected_sha256 == _fingerprint(doc)
             and doc.get("schema_version") == 3 and doc.get("version") == VERSION
             and doc.get("config") == asdict(CONFIG)
             and doc.get("family") in ("extended_linear", "extended_xgboost"),
             "expanded cost model seal or schema mismatch")
    return FrozenExpandedCosts(json.dumps(doc, sort_keys=True, allow_nan=False))


def fit_extended_costs(data, origin, *, frozen_at, seed=27101):
    """Use only COST-FIT folds and a pre-cutoff activity proxy for costly selections."""
    from sklearn.model_selection import StratifiedKFold

    freeze = _clock(frozen_at, "freeze")
    _require(data.customer_id.is_unique and len(data) > 0
             and data.dataset_id.eq(origin["dataset_id"]).all()
             and data.raw_database_sha256.eq(origin["raw_sha256"]).all()
             and data.as_of_at.eq(_clock(origin["cutoff"], "training cutoff")).all()
             and data.outcome_observed.eq(True).all() and data.is_censored.eq(False).all()
             and freeze >= _clock(origin["observation_end"], "training observation end"),
             "invalid expanded training cohort")
    _validate_labels(data)
    requests = data.loc[data.coupon_action.eq(1)].sort_values("customer_id")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(requests, requests.redeemed_in_outcome))
    output = {}
    summaries = {}
    for family in ("extended_linear", "extended_xgboost"):
        candidates = []
        for design in DESIGNS:
            scores = []
            for train, test in folds:
                tr, va = requests.iloc[train], requests.iloc[test]
                state = _fit(tr, family, design)
                components = _predict(va, family, state)
                overall = request_metrics(va, components)
                proxy = va.purchase_count_4w.gt(0).to_numpy()
                subgroup = request_metrics(va.loc[proxy], [row for row, include in zip(components, proxy) if include])
                scores.append(dict(overall=overall, activity_proxy=subgroup))
            # Penalize underprediction without choosing a systematically high estimate.
            loss = np.mean([abs(s["activity_proxy"]["bias"]) + abs(s["overall"]["bias"]) for s in scores])
            severity = np.mean([s["overall"]["conditional_discount_mae"] for s in scores])
            candidates.append(dict(design=design, mean_bias_loss=float(loss), mean_conditional_mae=float(severity),
                                   folds=scores))
        chosen = min(candidates, key=lambda c: (c["mean_bias_loss"], c["mean_conditional_mae"]))
        state = _fit(requests, family, chosen["design"])
        document = dict(schema_version=3, version=VERSION, family=family, state=state,
                        features={"usage": chosen["design"][0], "discount": chosen["design"][1]},
                        config=asdict(CONFIG), cv_seed=seed, cv_selection=chosen,
                        libraries={name: version(name) for name in ("scikit-learn", "xgboost", "numpy")},
                        frozen_at=freeze.isoformat(), training=dict(origin, roster=sorted(data.customer_id)))
        output[family] = FrozenExpandedCosts(json.dumps(document, sort_keys=True, allow_nan=False))
        summaries[family] = candidates
    return output, summaries
