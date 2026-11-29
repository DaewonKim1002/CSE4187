"""Hand-checked holdout diagnostics using the maintained request-cost estimator."""
from dataclasses import replace
import json

import pandas as pd
import pytest

from final_strategy.budget import Budget
from final_strategy.coupon_cost_estimation import EstimationConfig
from final_strategy.coupon_cost_validation import evaluate_coupon_costs, freeze_coupon_costs
from final_strategy.tests.test_simulator_cost_inputs import (
    CONFIG, T0, VALIDATION_T0, estimate, load, publish_facts, publication, training,
)


@pytest.fixture
def holdout(tmp_path):
    return load(publish_facts(tmp_path / "holdout", "holdout", VALIDATION_T0, fee=100, discount=35))


def test_holdout_request_metrics_and_exact_totals(training, holdout):
    estimate_result = estimate(training, holdout.historical_features, target_source=holdout)
    budget = Budget(200, "SOURCE_UNSPECIFIED", ".01")
    frozen = freeze_coupon_costs(estimate_result)
    report = evaluate_coupon_costs(estimate_result, training, holdout, budget=budget, frozen_costs=frozen)
    metrics = report["metrics"]
    assert report["status"] == "evaluated" and len(report["roster"]) == 4
    assert report["independence_verified"] is False
    assert report["freeze_artifact_status"] == "content_verified"
    assert report["freeze_artifact_sha256"] == frozen.sha256
    assert report["pre_outcome_freeze"] == "unverified" and not report["confirmatory_approved"]
    assert metrics["requests"] == 2 and metrics["redeemed"] == 1
    assert metrics["expected_redemption_rate"] == metrics["redemption_rate"] == .5
    assert metrics["brier_score"] == .25
    assert metrics["calibration"] == [{"predicted_probability": "0.500", "requests": 2,
                                       "redeemed": 1, "observed_redemption_rate": .5}]
    assert metrics["expected_discount_if_redeemed_minor"] == 25
    assert metrics["observed_discount_if_redeemed_minor"] == 35
    assert metrics["conditional_discount_mae_minor"] == 10
    assert metrics["conditional_discount_bias_minor"] == -10
    assert metrics["expected_total_minor"] == "185.000" and metrics["observed_total_minor"] == 235
    assert metrics["expected_send_cost_minor"] == "160" and metrics["observed_send_cost_minor"] == 200
    assert metrics["expected_discount_minor"] == "25.000" and metrics["observed_discount_minor"] == 35
    assert metrics["expected_per_request_minor"] == 92.5 and metrics["observed_per_request_minor"] == 117.5
    assert metrics["total_cost_mae_minor"] == 25 and metrics["total_cost_bias_minor"] == -25
    assert report["by_group"]["population"]["fallback_rates"]["any_fallback"] == 0.0
    assert report["budget"]["observed_over_budget"] and not report["budget"]["expected_over_budget"]
    assert report["budget"]["observed_overrun_ticks"] == 35_000
    assert report["budget"]["overrun_frequency"] is None
    assert len(report["cost_inputs_sha256"]) == 64
    assert len(report["validation"]["files"]["features/experiment_log.parquet"]) == 64
    assert json.loads(json.dumps(report, allow_nan=False))["metrics"] == metrics


def test_no_observed_use_withholds_only_conditional_metrics(training, tmp_path):
    holdout = load(publish_facts(tmp_path / "holdout", "unused", VALIDATION_T0, used=False, fee=100))
    report = evaluate_coupon_costs(estimate(training, holdout.historical_features), training, holdout)
    metrics = report["metrics"]
    assert metrics["redeemed"] == 0 and metrics["redemption_rate"] == 0
    assert metrics["brier_score"] == .25 and metrics["observed_total_minor"] == 200
    for name in ("conditional_discount_mae_minor", "conditional_discount_bias_minor",
                 "expected_discount_if_redeemed_minor", "observed_discount_if_redeemed_minor"):
        assert metrics[name] is None
    assert metrics["conditional_discount_status"] == "no_observed_redemptions"


def test_withheld_estimate_keeps_observed_cost_and_roster(training, holdout):
    held = estimate(training, holdout.historical_features, replace(CONFIG, min_redemptions=2))
    report = evaluate_coupon_costs(held, training, holdout)
    assert report["status"] == "withheld" and report["cost_inputs_sha256"] is None
    assert report["withheld_reason"] and report["metrics"]["observed_total_minor"] == 235
    assert "brier_score" not in report["metrics"] and len(report["roster"]) == 4


@pytest.mark.parametrize("change", ["snapshot", "cost", "future", "training", "wrong_holdout", "withheld"])
def test_inconsistent_frozen_estimate_cannot_score(training, holdout, tmp_path, change):
    result = estimate(training, holdout.historical_features)
    if change in ("snapshot", "cost"):
        rows = result.cost_inputs
        field, value = ("snapshot_id", "wrong") if change == "snapshot" else ("send_cost", 0)
        rows.loc[0, field] = value
        result = replace(result, _rows=tuple(rows.itertuples(index=False, name=None)))
        expected = "rows differ"
    elif change == "future":
        result = replace(result, cost_metadata=replace(result.cost_metadata,
                         as_of_at=VALIDATION_T0+pd.Timedelta(days=1)))
        expected = "frozen by validation t0"
    elif change == "training":
        training = load(publish_facts(tmp_path / "other", "other-training", T0))
        expected = "differs from training"
    elif change == "wrong_holdout":
        holdout = load(publish_facts(tmp_path / "other", "other-target", VALIDATION_T0))
        expected = "differs from validation source"
    else:
        result = replace(result, status="withheld")
        expected = "differs from training"
    with pytest.raises(ValueError, match=expected):
        evaluate_coupon_costs(result, training, holdout)


def test_holdout_customer_overlap_rejected(training, holdout):
    result = estimate(training, holdout.historical_features)
    with pytest.raises(ValueError, match="dataset overlap"):
        evaluate_coupon_costs(result, holdout, holdout)


def test_budget_requires_units_and_exact_ticks(training, holdout):
    result = estimate(training, holdout.historical_features)
    with pytest.raises(ValueError, match="budget money"):
        evaluate_coupon_costs(result, training, holdout, budget=Budget(200, "KRW", ".01"))
    with pytest.raises(ValueError, match="represent exactly"):
        evaluate_coupon_costs(result, training, holdout,
                              budget=Budget("200.0001", "SOURCE_UNSPECIFIED", ".01"))


@pytest.mark.parametrize(("field", "value"), [
    ("charged_minor", 1000), ("redeemed_in_outcome", False),
    ("outcome_redemption_discount_cost_minor", 1000),
])
def test_holdout_rejects_changed_facts_with_original_provenance(training, holdout, field, value):
    estimate_result = estimate(training, holdout.historical_features)
    exposures = holdout.exposures
    exposures.loc[0, field] = value
    modified = replace(holdout, _exposures=exposures)
    with pytest.raises(ValueError, match="exposures differs from audited source.*" + field):
        evaluate_coupon_costs(estimate_result, training, modified)


@pytest.mark.parametrize("change", ["config", "estimate_rows", "source_sha", "target_feature"])
def test_freeze_artifact_refuses_a_different_estimate(training, holdout, change):
    result = estimate(training, holdout.historical_features)
    frozen = freeze_coupon_costs(result)
    if change == "config":
        result = estimate(training, holdout.historical_features, replace(CONFIG, version="after-freeze"))
    elif change == "target_feature":
        features = holdout.historical_features
        features.loc[0, "purchase_count_30d"] = 99
        result = estimate(training, features)
    elif change == "source_sha":
        audit = result.audit
        audit["training"]["raw_database_sha256"] = "0" * 64
        result = replace(result, _audit_json=json.dumps(audit))
    else:
        rows = result.cost_inputs
        rows.loc[0, "send_cost"] = 0
        result = replace(result, _rows=tuple(rows.itertuples(index=False, name=None)))
    with pytest.raises(ValueError, match="frozen cost artifact"):
        evaluate_coupon_costs(result, training, holdout, frozen_costs=frozen)


def test_post_hoc_declaration_and_local_seal_do_not_certify_timing(training, holdout):
    assert holdout.exposures.redeemed_in_outcome.any()
    result = estimate(training, holdout.historical_features, replace(CONFIG, version="chosen-after-outcomes"))
    for frozen in (None, freeze_coupon_costs(result)):
        report = evaluate_coupon_costs(result, training, holdout, frozen_costs=frozen)
        assert report["status"] == "evaluated" and report["evaluation_scope"] == "technical_only"
        assert report["declared_freeze_time_status"] == "validated"
        assert report["pre_outcome_freeze"] == "unverified" and not report["confirmatory_approved"]
