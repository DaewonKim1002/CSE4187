"""Sealed calibration of expected discounts using only cost-training OOF predictions."""
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
import json

import pandas as pd

from .coupon_cost_estimation import _ceil
from .customer_coupon_costs import CONFIG, _require, _total, _validate_labels
from .extended_coupon_costs import FrozenExpandedCosts, _fit, _predict
from .policy_search import _fingerprint

VERSION = "expected-discount-calibration-v2"
EDGES = (125, 150, 200)
PRIOR_REQUESTS = 100


def _band(component):
    total = _total(component)
    return sum(total >= edge for edge in EDGES)


def _fit_factors(components, redeemed, discounts):
    rows = list(zip(components, redeemed, discounts, strict=True))

    def stats(scope):
        expected = sum((Fraction(p) * Fraction(d) for (_, p, d), _, _ in scope), Fraction())
        observed = sum(int(d) for _, _, d in scope)
        used = sum(int(use) for _, use, _ in scope)
        return len(scope), used, expected, observed

    n, used, expected, observed = stats(rows)
    _require(n >= CONFIG.min_requests and used >= CONFIG.min_redemptions and expected > 0,
             "insufficient pooled OOF discount support")
    pooled = Fraction(observed)/expected
    result = []
    for band in range(len(EDGES)+1):
        n, u, predicted, actual = stats([r for r in rows if _band(r[0]) == band])
        supported = n >= CONFIG.min_requests and u >= CONFIG.min_redemptions and predicted > 0
        weight = Fraction(n,n+PRIOR_REQUESTS) if supported else Fraction()
        factor = weight*Fraction(actual)/predicted+(1-weight)*pooled if supported else pooled
        result.append(dict(band=band, requests=n, redemptions=u, expected_discount=str(predicted),
                           observed_discount=actual, factor=str(factor), fallback=not supported))
    return result


def fit_discount_calibration(model, training, origin):
    """Replay the selected model's held-out folds. The frozen inference model is unchanged."""
    from sklearn.model_selection import StratifiedKFold

    _require(isinstance(model, FrozenExpandedCosts), "expected frozen expanded model")
    base = model.document
    source = base["training"]
    _require(training.customer_id.is_unique and sorted(training.customer_id) == source["roster"]
             and all(source[key] == origin[key] for key in ("dataset_id", "raw_sha256", "cutoff", "files"))
             and training.dataset_id.eq(origin["dataset_id"]).all()
             and training.raw_database_sha256.eq(origin["raw_sha256"]).all()
             and training.outcome_observed.eq(True).all() and training.is_censored.eq(False).all(),
             "calibration training source differs from the frozen model")
    _validate_labels(training)
    requests = training.loc[training.coupon_action.eq(1)].sort_values("customer_id")
    folds = StratifiedKFold(5, shuffle=True, random_state=base["cv_seed"])
    components = [None] * len(requests)
    memberships = {}
    design = base["cv_selection"]["design"]
    for fold, (train, validation) in enumerate(folds.split(requests, requests.redeemed_in_outcome)):
        state = _fit(requests.iloc[train], base["family"], design)
        held = requests.iloc[validation]
        for index, uid, component in zip(validation, held.customer_id, _predict(held, base["family"], state), strict=True):
            _require(components[index] is None, "duplicated OOF prediction")
            components[index] = component
            memberships[uid] = fold
    _require(all(x is not None for x in components), "incomplete OOF prediction coverage")
    bands = _fit_factors(components, requests.redeemed_in_outcome, requests.outcome_redemption_discount_cost_minor)
    document = dict(schema_version=1, version=VERSION, base_model_sha256=model.fingerprint,
                    training_origin=origin, cv_seed=base["cv_seed"], folds_sha256=_fingerprint(memberships),
                    oof_components_sha256=_fingerprint([[str(v) for v in row] for row in components]),
                    edges=list(EDGES), prior_requests=PRIOR_REQUESTS, bands=bands,
                    evaluation_scope="cost_fit_oof_fit_not_independent_evaluation")
    return {"document": document, "sha256": _fingerprint(document)}


def apply_discount_calibration(prices, metadata, artifact, *, expected_sha256):
    """Return a new declaration with the original send fee and use probability."""
    doc = artifact["document"]
    _require(artifact["sha256"] == expected_sha256 == _fingerprint(doc) and doc["version"] == VERSION
             and doc["schema_version"] == 1 and doc["edges"] == list(EDGES)
             and metadata.decimal_places == CONFIG.decimal_places
             and len(prices) and prices.source_id.eq(doc["base_model_sha256"]).all(),
             "calibration artifact or cost source mismatch")
    factors = [Fraction(b["factor"]) for b in doc["bands"]]
    _require(len(factors) == len(EDGES)+1 and all(x >= 0 for x in factors), "invalid calibration factors")
    cols = ["send_cost", "redemption_probability", "expected_discount_if_redeemed"]
    original = list(prices[cols].itertuples(index=False, name=None))
    _require(all(_total(x) == v for x,v in zip(original, prices.expected_cost, strict=True)),
             "pre-calibration cost table does not reconcile")
    revised = [(s,p,_ceil(Fraction(d)*factors[_band((s,p,d))],CONFIG.discount_places)) for s,p,d in original]
    result = prices.copy()
    result["expected_discount_if_redeemed"] = [row[2] for row in revised]
    result["expected_cost"] = [_total(row) for row in revised]
    result["source_id"] = expected_sha256
    version = f"{VERSION}:{expected_sha256}"
    result["source_version"] = version
    return result, replace(metadata, definition_id=VERSION, version=version)
