"""Development-only customer costs from the audited weekly Simulator request log."""
from dataclasses import asdict, dataclass
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import expit

from clv.bundle import file_sha256

from .budget import CostMetadata, _clock, _decimal
from .coupon_cost_estimation import EstimationConfig, _ceil, _Counts, _estimate_group, _group
from .inputs import load_feature_store
from .policy_search import _fingerprint
from .retention_strategy import COST_INPUT_COLUMNS
from .simulator_cost_inputs import COST_PURCHASE_COUNT, _cost_feature_sha256
from .validation import CONTEXT_COLUMNS, InputValidationError

VERSION = "weekly-customer-coupon-cost-v2"
CONFIG = EstimationConfig(VERSION, 100, 20, 0, 4, 2, 6)
LABELS = ["coupon_action", "actual_sent", "treatment", "assignment_probability", "outcome_observed",
          "is_censored", "send_cost_minor", "redeemed_in_outcome", "outcome_redemption_discount_cost_minor"]


def _require(condition, message):
    if not condition:
        raise InputValidationError("customer coupon cost: " + message)


def load_archived_cost_cohort(directory, *, verified_files, feature_sha256=None):
    """Reuse a previously raw-audited publication by checking its archived file pins."""
    root = Path(directory)
    required = {"raw.sqlite", "dataset/manifest.json", "dataset/raw.manifest.json",
                "features/manifest.json", "features/feature_store.parquet", "features/experiment_log.parquet",
                "dataset/labels.parquet", "dataset/treatments.parquet"}
    _require(required <= set(verified_files), "incomplete prior source audit")
    for rel in sorted(required):
        path = root / ("dataset/raw.sqlite" if rel == "raw.sqlite" else rel)
        _require(path.is_file() and file_sha256(path) == verified_files[rel], "source checksum mismatch: " + rel)
    manifest = json.loads((root / "dataset/manifest.json").read_bytes())
    feature_manifest = json.loads((root / "features/manifest.json").read_bytes())
    _require(manifest["dataset_id"] == feature_manifest["dataset_id"]
             and feature_manifest["raw_database_sha256"] == verified_files["raw.sqlite"],
             "manifest provenance mismatch")
    design = manifest["coupon_assignment"]
    _require(design["design"] == "fixed_1to1_randomized" and design["mode"] == "auto"
             and design["randomized"] is True and design["customers"] == 2 * design["treated_count"]
             and manifest["raw_schema_version"] == 6 and manifest["time_spec"] == "weekly_104w_v1",
             "balanced weekly auto assignment required")
    features = load_feature_store(root / "features")
    if feature_sha256 is not None:
        _require(_cost_feature_sha256(features) == feature_sha256, "audited purchase feature mismatch")
    keys = ["customer_id", "dataset_id", "as_of_at", "snapshot_id"]
    log = pd.read_parquet(root / "features/experiment_log.parquet", columns=[*keys, *LABELS])
    data = features[[*CONTEXT_COLUMNS, COST_PURCHASE_COUNT]].merge(log, on=keys, validate="one_to_one")
    _require(len(data) == len(features) == len(log) == design["customers"]
             and data.customer_id.is_unique and data.coupon_action.eq(data.treatment).all()
             and data.actual_sent.eq(data.coupon_action.eq(1)).all() and data.assignment_probability.eq(.5).all()
             and data.coupon_action.value_counts().to_dict() == {0: design["treated_count"], 1: design["treated_count"]}
             and data.is_censored.eq(False).all() and data.outcome_observed.eq(True).all()
             and data.as_of_at.eq(_clock(manifest["as_of_at"], "cohort cutoff")).all(),
             "unsupported cohort, roster, outcomes or assignment")
    _validate_labels(data)
    return data, {"dataset_id": manifest["dataset_id"], "raw_sha256": verified_files["raw.sqlite"],
                  "cutoff": manifest["as_of_at"], "observation_end": manifest["observation_end_at"],
                  "files": {key: verified_files[key] for key in sorted(required)}}


def _validate_labels(data):
    requested = data.coupon_action.eq(1)
    fee = data.send_cost_minor
    discount = data.outcome_redemption_discount_cost_minor
    redeemed = data.redeemed_in_outcome
    _require(redeemed.isin((True, False)).all() and fee.notna().all() and discount.notna().all()
             and fee.ge(0).all() and discount.ge(0).all() and fee.mod(1).eq(0).all()
             and discount.mod(1).eq(0).all() and fee[~requested].eq(0).all()
             and not redeemed[~requested].any() and discount[~redeemed.astype(bool)].eq(0).all(),
             "invalid charge or redemption facts")


def _counts(data):
    return _Counts(len(data), int(data.actual_sent.sum()), int(data.redeemed_in_outcome.sum()),
                   sum(map(int, data.send_cost_minor)), sum(map(int, data.outcome_redemption_discount_cost_minor)))


def _feature(data):
    counts = data[COST_PURCHASE_COUNT].to_numpy(dtype=float)
    _require(np.isfinite(counts).all() and (counts >= 0).all() and (counts == np.floor(counts)).all(),
             "invalid pre-cutoff purchase count")
    return np.log1p(counts)


def _fit(requests, family, parameters):
    population = _counts(requests)
    pool, _ = _estimate_group("population", population, population, CONFIG)
    _require(all(value is not None for value in pool), "minimum request or redemption support unavailable")
    if family == "population":
        return {"pool": list(map(str, pool))}
    if family == "group":
        groups = requests[COST_PURCHASE_COUNT].map(lambda n: _group(n, parameters["threshold"]))
        values = {}
        for label in ("below", "at_or_above"):
            fitted, _ = _estimate_group(label, _counts(requests.loc[groups.eq(label)]), population, CONFIG)
            values[label] = list(map(str, fitted))
        return {"pool": list(map(str, pool)), "groups": values}
    from sklearn.linear_model import LogisticRegression, Ridge
    x = _feature(requests).reshape(-1, 1)
    used = requests.redeemed_in_outcome.to_numpy(dtype=bool)
    _require((~used).any(), "both redemption classes required")
    classifier = LogisticRegression(C=parameters["C"], solver="lbfgs", max_iter=300).fit(x, used)
    regressor = Ridge(alpha=parameters["alpha"]).fit(
        x[used], requests.loc[used, "outcome_redemption_discount_cost_minor"].to_numpy(dtype=float))
    return {"pool": list(map(str, pool)),
            "logistic": [float(classifier.intercept_[0]), float(classifier.coef_[0, 0])],
            "ridge": [float(regressor.intercept_), float(regressor.coef_[0])]}


def _predict(data, family, parameters, state):
    x = _feature(data)
    if family == "population":
        return [tuple(map(Decimal, state["pool"]))] * len(data)
    if family == "group":
        groups = {name: tuple(map(Decimal, values)) for name, values in state["groups"].items()}
        return [groups[_group(n, parameters["threshold"])] for n in data[COST_PURCHASE_COUNT]]
    intercept, slope = state["logistic"]
    probability = expit(intercept + slope * x)
    intercept, slope = state["ridge"]
    discount = np.maximum(0, intercept + slope * x)
    _require(np.isfinite(probability).all() and np.isfinite(discount).all(), "invalid fitted components")
    send = Decimal(state["pool"][0])
    return [(send, _ceil(Fraction(Decimal(str(p))), CONFIG.probability_places),
             _ceil(Fraction(Decimal(str(d))), CONFIG.discount_places)) for p, d in zip(probability, discount)]


def _total(component):
    s, p, d = map(Fraction, component)
    scaled = (s + p*d) * 10**CONFIG.decimal_places
    _require(s >= 0 and 0 <= p <= 1 and d >= 0 and scaled.denominator == 1, "invalid component or precision")
    return Decimal(f"{scaled.numerator}e-{CONFIG.decimal_places}")


def request_metrics(requests, components):
    """Use only matured requests; conditional discount error uses redeemers."""
    _require(len(requests) > 0 and len(requests) == len(components) and requests.coupon_action.eq(1).all(),
             "metrics require an aligned nonempty request sample")
    _validate_labels(requests)
    y = requests.redeemed_in_outcome.to_numpy(dtype=bool)
    discount = requests.outcome_redemption_discount_cost_minor.to_numpy(dtype=float)
    actual = requests.send_cost_minor.to_numpy(dtype=float) + discount
    total = np.asarray([float(_total(c)) for c in components])
    probability = np.asarray([float(c[1]) for c in components])
    conditional = np.asarray([float(c[2]) for c in components])
    bins = np.minimum((probability * 10).astype(int), 9)
    calibration = [{"bin": int(i), "n": int(where.sum()), "predicted": float(probability[where].mean()),
                    "observed": float(y[where].mean())}
                   for i in np.unique(bins) for where in (bins == i,)]
    return dict(requests=len(y), used=int(y.sum()), brier=float(np.square(probability-y).mean()),
                conditional_discount_mae=float(np.abs(conditional[y]-discount[y]).mean()) if y.any() else None,
                conditional_discount_rmse=float(np.sqrt(np.square(conditional[y]-discount[y]).mean())) if y.any() else None,
                cost_mae=float(np.abs(total-actual).mean()), bias=float((total-actual).mean()),
                total_bias=float((total-actual).sum()), calibration=calibration)


@dataclass(frozen=True)
class FrozenCustomerCosts:
    """Immutable, versioned coefficient artifact, separate from the V1 cost freeze."""
    _json: str

    @property
    def document(self):
        return json.loads(self._json)

    @property
    def fingerprint(self):
        return _fingerprint(self.document)

    def _components(self, target, doc):
        return _predict(target, doc["family"], doc["parameters"], doc["state"])

    def predict(self, target, origin):
        doc = self.document
        freeze = _clock(doc["frozen_at"], "cost freeze")
        training = doc["training"]
        _require(origin["dataset_id"] != training["dataset_id"] and origin["raw_sha256"] != training["raw_sha256"],
                 "training source reused at evaluation")
        context = target[list(CONTEXT_COLUMNS)].copy()
        _require(len(context) and context.customer_id.is_unique
                 and context.dataset_id.eq(origin["dataset_id"]).all()
                 and context.raw_database_sha256.eq(origin["raw_sha256"]).all()
                 and context.as_of_at.eq(_clock(origin["cutoff"], "cutoff")).all()
                 and not set(context.customer_id).intersection(training["roster"])
                 and context.as_of_at.ge(freeze).all(), "invalid target or overlapping training roster")
        components = self._components(target, doc)
        names = ["send_cost", "redemption_probability", "expected_discount_if_redeemed"]
        context[names] = pd.DataFrame(components, index=context.index, columns=names)
        context = context.assign(source_id=self.fingerprint, source_version=doc["version"],
                                 source_as_of_at=freeze, expected_cost=list(map(_total, components)))
        return (context[[*COST_INPUT_COLUMNS, "expected_cost"]],
                CostMetadata(doc["version"], doc["version"], CONFIG.decimal_places, freeze))

    def to_dict(self):
        return {"document": self.document, "sha256": self.fingerprint}


def load_frozen_customer_costs(record, *, expected_sha256):
    """Restore a pinned V2 artifact without fitting or deserializing estimator objects."""
    _require(isinstance(record, dict) and set(record) == {"document", "sha256"}
             and isinstance(record["document"], dict), "invalid cost model envelope")
    document = record["document"]
    _require(record["sha256"] == expected_sha256 == _fingerprint(document)
             and document.get("schema_version") == 2 and document.get("version") == VERSION
             and document.get("config") == asdict(CONFIG) and document.get("features") == [COST_PURCHASE_COUNT]
             and document.get("family") in {"population", "group", "two_part"}, "cost model seal or schema mismatch")
    return FrozenCustomerCosts(json.dumps(document, sort_keys=True, allow_nan=False))


def fit_customer_costs(data, origin, *, frozen_at, seed=27101):
    """Choose each family by held-out aggregate cost bias; tune only on COST-FIT."""
    from sklearn.model_selection import StratifiedKFold

    freeze = _clock(frozen_at, "freeze")
    _require(len(data) and data.customer_id.is_unique and data.dataset_id.eq(origin["dataset_id"]).all()
             and data.raw_database_sha256.eq(origin["raw_sha256"]).all()
             and data.as_of_at.eq(_clock(origin["cutoff"], "cutoff")).all()
             and freeze >= _clock(origin["observation_end"], "training observation end"),
             "invalid training context or immature training ledger")
    _validate_labels(data)
    requests = data.loc[data.coupon_action.eq(1)].sort_values("customer_id")
    _require(requests.redeemed_in_outcome.value_counts().min() >= 5 and requests.redeemed_in_outcome.nunique() == 2,
             "five-fold validation requires both redemption classes")
    splits = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(requests, requests.redeemed_in_outcome))
    grids = {
        "population": [{}],
        "group": [{"threshold": n} for n in (1, 2, 3)],
        "two_part": [{"C": c, "alpha": a} for c in (.1, 1.0, 10.0) for a in (1., 10., 100.)],
    }
    artifacts, diagnostics = {}, []
    for family, grid in grids.items():
        options = []
        for parameters in grid:
            metrics = []
            for train, validation in splits:
                a, b = requests.iloc[train], requests.iloc[validation]
                state = _fit(a, family, parameters)
                metrics.append(request_metrics(b, _predict(b, family, parameters, state)))
            record = {"family": family, "parameters": parameters,
                      "mean_fold_absolute_bias": float(np.mean([abs(row["bias"]) for row in metrics])),
                      "mean_brier": float(np.mean([row["brier"] for row in metrics])),
                      "mean_cost_mae": float(np.mean([row["cost_mae"] for row in metrics])), "folds": metrics}
            diagnostics.append(record)
            options.append(record)
        winner = min(options, key=lambda x: (x["mean_fold_absolute_bias"], x["mean_brier"], x["mean_cost_mae"]))
        parameters = winner["parameters"]
        document = dict(schema_version=2, version=VERSION, family=family, parameters=parameters,
                        state=_fit(requests, family, parameters), features=[COST_PURCHASE_COUNT],
                        config=asdict(CONFIG), cv_seed=seed, cv_selection=winner,
                        frozen_at=freeze.isoformat(), training=dict(origin, roster=sorted(data.customer_id)))
        artifacts[family] = FrozenCustomerCosts(json.dumps(document, sort_keys=True, allow_nan=False))
    return artifacts, diagnostics


def selected_cost_evidence(data, selected_ids, official_budget):
    """Estimate one fixed policy's cost from 1:1 randomized actions; withhold tail risk."""
    _require(data.customer_id.is_unique and data.assignment_probability.eq(.5).all()
             and data.outcome_observed.eq(True).all() and data.is_censored.eq(False).all()
             and data.coupon_action.isin((0, 1)).all() and data.coupon_action.sum() * 2 == len(data)
             and len(data) > 0, "balanced and fully observed ITT log required")
    _require(set(selected_ids) <= set(data.customer_id), "selection outside ITT roster")
    _validate_labels(data)
    selected = data.customer_id.isin(selected_ids)
    requested = data.coupon_action.eq(1)
    matched = selected & requested
    cost = data.loc[matched, ["send_cost_minor", "outcome_redemption_discount_cost_minor"]]
    estimate = 2 * (sum(map(int, cost.send_cost_minor)) + sum(map(int, cost.outcome_redemption_discount_cost_minor)))
    observed = bool(matched.any()) or not selected.any()
    return dict(selected=int(selected.sum()), matched_requests=int(matched.sum()),
                cost_ess=int(matched.sum()), action_matches=int(selected.eq(requested).sum()),
                action_ess=int(selected.eq(requested).sum()), estimated_cost_minor=estimate if observed else None,
                estimated_overrun_minor=str(max(0, Fraction(estimate)-Fraction(_decimal(official_budget, "official budget"))))
                if observed else None, exceedance_probability=None,
                risk_status="withheld_no_independent_policy_budget_replicates")
