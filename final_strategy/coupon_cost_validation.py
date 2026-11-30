"""Evaluate a frozen request-cost estimate on an audited held-out Simulator cohort."""
from dataclasses import dataclass
from decimal import Decimal
from fractions import Fraction
import json

from .budget import Budget, _clock, _decimal, _decimal_sum, _ticks
from .coupon_cost_estimation import CostEstimate, EstimationConfig
from .policy_search import _fingerprint
from .retention_strategy import _price_cost_inputs
from .simulator_cost_inputs import _estimate_verified, _require, _verified_inputs
from .validation import CONTEXT_COLUMNS, JOIN_KEYS


def _mean(values):
    return float(sum(values) / len(values)) if len(values) else None


def _metrics(rows, calibration=False):
    requests = len(rows)
    used = rows.loc[rows.redeemed_in_outcome]
    fees = sum(map(int, rows.charged_minor))
    discounts = sum(map(int, rows.outcome_redemption_discount_cost_minor))
    observed = dict(requests=requests, redeemed=len(used), redemption_rate=len(used) / requests,
                    observed_send_cost_minor=fees, observed_discount_minor=discounts,
                    observed_total_minor=fees+discounts, observed_per_request_minor=(fees+discounts)/requests,
                    observed_discount_if_redeemed_minor=_mean(used.outcome_redemption_discount_cost_minor.tolist()))
    if "expected_cost" not in rows:
        return observed
    expected = _decimal_sum(rows.expected_cost)
    send = _decimal_sum(rows.send_cost)
    errors = [Fraction(prediction) - int(fee) - int(discount)
              for prediction, fee, discount in zip(rows.expected_cost, rows.charged_minor,
                                                  rows.outcome_redemption_discount_cost_minor, strict=True)]
    discount_errors = [Fraction(prediction) - int(discount) for prediction, discount in
                       zip(used.expected_discount_if_redeemed, used.outcome_redemption_discount_cost_minor, strict=True)]
    probabilities = [Fraction(value) for value in rows.redemption_probability]
    result = dict(observed, expected_redemption_rate=_mean(probabilities),
                  brier_score=_mean([(p-int(y))**2 for p,y in zip(probabilities, rows.redeemed_in_outcome, strict=True)]),
                  expected_discount_if_redeemed_minor=_mean([Fraction(v) for v in used.expected_discount_if_redeemed]),
                  conditional_discount_mae_minor=_mean([abs(v) for v in discount_errors]),
                  conditional_discount_bias_minor=_mean(discount_errors),
                  conditional_discount_status="available" if len(used) else "no_observed_redemptions",
                  expected_total_minor=str(expected), expected_send_cost_minor=str(send),
                  expected_discount_minor=str(_decimal_sum([expected, send.copy_negate()])),
                  expected_per_request_minor=float(Fraction(expected)/requests),
                  total_cost_mae_minor=_mean([abs(v) for v in errors]), total_cost_bias_minor=_mean(errors),
                  total_cost_difference_minor=str(_decimal_sum([expected, Decimal(-(fees+discounts))])),
                  fallback_rates={name: float(rows[name].mean()) for name in ("send_fallback", "use_fallback", "discount_fallback", "any_fallback")})
    if calibration:
        result["calibration"] = [
            dict(predicted_probability=str(p), requests=len(frame),
                 redeemed=int(frame.redeemed_in_outcome.sum()),
                 observed_redemption_rate=float(frame.redeemed_in_outcome.mean()))
            for p, frame in rows.groupby("redemption_probability", sort=True)
        ]
    return result


def _budget_result(budget, metadata, point, report):
    if budget is None:
        return {"status": "budget_not_declared", "overrun_frequency": None}
    _require(isinstance(budget, Budget) and budget.currency == point.currency
             and _decimal(budget.amount_unit, "budget unit") == _decimal(point.amount_unit, "unit"),
             "validation budget money mismatch")
    limit = _decimal(budget.amount, "budget")
    places = metadata.decimal_places
    limit_ticks = _ticks(limit, places, "validation budget")
    observed = _ticks(_decimal(report["observed_total_minor"], "observed total"), places, "observed total")
    expected = (_ticks(_decimal(report["expected_total_minor"], "expected total"), places, "expected total")
                if "expected_total_minor" in report else None)
    return dict(status="single_cohort", budget_minor=str(limit), decimal_places=places,
                expected_over_budget=None if expected is None else expected > limit_ticks,
                observed_over_budget=observed > limit_ticks,
                expected_overrun_ticks=None if expected is None else max(0, expected-limit_ticks),
                observed_overrun_ticks=max(0, observed-limit_ticks),
                overrun_frequency=None, frequency_reason="requires independent repeated campaigns")


@dataclass(frozen=True)
class FrozenSimulatorCosts:
    """Serializable content seal; the local seal does not attest when it was made."""

    document: str
    sha256: str

    def to_dict(self):
        return {"document": json.loads(self.document), "sha256": self.sha256}


def freeze_coupon_costs(estimate):
    """Bind the generated estimate, settings, source and target before opening outcomes."""
    _require(isinstance(estimate, CostEstimate), "CostEstimate required")
    audit = estimate.audit
    _require(audit.get("cost_origin", {}).get("kind") == "simulator", "Simulator cost estimate required")
    rows = (estimate.cost_inputs.sort_values(list(JOIN_KEYS)).to_dict("records")
            if estimate.status == "complete" else [])
    document = {
        "schema_version": 1,
        "estimate_status": estimate.status,
        "definition_id": estimate.cost_metadata.definition_id,
        "version": estimate.cost_metadata.version,
        "decimal_places": estimate.cost_metadata.decimal_places,
        "frozen_at": _clock(estimate.cost_metadata.as_of_at, "frozen_at").isoformat(),
        "audit": audit,
        "cost_inputs_sha256": _fingerprint(rows) if rows else None,
    }
    return FrozenSimulatorCosts(json.dumps(document, allow_nan=False, sort_keys=True), _fingerprint(document))


def evaluate_coupon_costs(estimate, training, validation, *, budget=None, development_features=None,
                          frozen_costs=None):
    """Return a JSON-ready report with the original roster and holdout diagnostics.

    Reproduce the estimate only from the verified training publication and the
    validation snapshot. Read validation outcomes only after checking the estimate.
    Exact expected totals are decimal strings, realized totals are integers, and
    rates, means and errors are numeric diagnostics. Bias is prediction minus fact.
    """
    _require(isinstance(estimate, CostEstimate), "CostEstimate required")
    if frozen_costs is not None:
        _require(isinstance(frozen_costs, FrozenSimulatorCosts) and frozen_costs == freeze_coupon_costs(estimate),
                 "frozen cost artifact differs from the estimate")
    training = _verified_inputs(training)
    validation = _verified_inputs(validation)
    _require(validation.audit["purpose"] == "balanced_cost_cohort", "diagnostic publication cannot validate costs")
    features = validation.historical_features
    point = features.iloc[0]
    frozen = _clock(estimate.cost_metadata.as_of_at, "estimate frozen_at")
    audit = estimate.audit
    _require(frozen <= point.as_of_at and _clock(audit["frozen_at"], "frozen_at") == frozen,
             "cost estimate was not frozen by validation t0")
    _require(audit["target"]["dataset_id"] == validation.cohort.dataset_id
             and audit["target"]["raw_database_sha256"] == validation.cohort.raw_database_sha256,
             "estimate target differs from validation source")
    target_verified = audit.get("cost_origin", {}).get("target_verification") == "audited_raw"
    reproduced = _estimate_verified(training, features, config=EstimationConfig(**audit["config"]),
                                    frozen_at=frozen, development_features=development_features,
                                    target_source=validation if target_verified else None)
    _require(reproduced.status == estimate.status and reproduced.cost_metadata == estimate.cost_metadata
             and reproduced.audit == audit, "cost estimate provenance or audit differs from training inputs")
    estimate_sha = None
    if estimate.status == "complete":
        expected = reproduced.cost_inputs.sort_values(list(JOIN_KEYS)).reset_index(drop=True)
        actual = estimate.cost_inputs.sort_values(list(JOIN_KEYS)).reset_index(drop=True)
        _require(expected.equals(actual), "cost estimate rows differ from frozen inputs")
        estimate_sha = _fingerprint(actual.to_dict("records"))
        priced = _price_cost_inputs(actual, estimate.cost_metadata, point.as_of_at)
        for cost in priced.expected_cost:
            _ticks(cost, estimate.cost_metadata.decimal_places, "expected cost")
    rows = validation.exposures.merge(
        features[list(CONTEXT_COLUMNS)], on=list(CONTEXT_COLUMNS), validate="one_to_one")
    _require(len(rows) == len(features), "validation outcome roster differs from snapshot")
    roster = rows[["customer_id", "snapshot_id", "request_id", "treatment", "coupon_action", "actual_sent",
                   "execution_status", "outcome_observed", "is_censored", "redeemed_in_outcome",
                   "charged_minor", "outcome_redemption_discount_cost_minor"]]
    roster = roster.sort_values("customer_id")
    groups = audit["customers"]
    group_by_id = {row["customer_id"]: row["group"] for row in groups}
    requested = rows.loc[rows.coupon_action.eq(1)].copy()
    requested["group"] = requested.customer_id.map(group_by_id)
    _require(requested.group.notna().all() and len(requested), "incomplete requested validation population")
    if estimate_sha is not None:
        requested = requested.merge(priced, on=list(CONTEXT_COLUMNS), validate="one_to_one")
        _require(len(requested) == int(rows.coupon_action.sum()), "missing prediction for requested customer")
        for field, component in (("send_fallback", "send_cost"), ("use_fallback", "redemption_probability"),
                                 ("discount_fallback", "expected_discount_if_redeemed")):
            requested[field] = requested.group.map(lambda group: audit["applied"][group][component]["level"] != group)
        requested["any_fallback"] = requested[["send_fallback", "use_fallback", "discount_fallback"]].any(axis=1)
    metrics = _metrics(requested, calibration=True)
    return dict(status="evaluated" if estimate_sha else "withheld", estimate_status=estimate.status,
                withheld_reason=None if estimate_sha else "incomplete frozen cost table; inspect estimator audit",
                evaluation_scope="technical_only", confirmatory_approved=False,
                pre_outcome_freeze="unverified", declared_freeze_time_status="validated",
                freeze_artifact_status="content_verified" if frozen_costs is not None else "not_supplied",
                freeze_artifact_sha256=None if frozen_costs is None else frozen_costs.sha256,
                currency=point.currency, amount_unit=point.amount_unit, frozen_at=frozen.isoformat(),
                training=training.audit, validation=validation.audit, cost_estimate_audit=audit,
                cost_inputs_sha256=estimate_sha, cost_estimate_audit_sha256=_fingerprint(audit),
                roster=roster.astype(object).where(roster.notna(), None).to_dict("records"),
                metrics=metrics, by_group={name: _metrics(group) for name, group in requested.groupby("group")},
                budget=_budget_result(budget, estimate.cost_metadata, point, metrics), independence_verified=False)
