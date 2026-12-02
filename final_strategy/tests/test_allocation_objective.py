"""Integration checks for the four-week allocation declaration."""
from dataclasses import replace
from decimal import Decimal, localcontext

import pandas as pd
import pytest

from final_strategy.allocation_objective import GROSS, NET_VALUE
from final_strategy.policy_execution import _frozen_plan
from final_strategy.policy_search import run_policy_search
from final_strategy.tests.test_weekly_planning import options, weekly
from final_strategy.tests.test_weekly_prediction_adapter import cases, features, published
from final_strategy.validation import InputValidationError
from final_strategy.weekly_planning import build_strategy_decisions
from final_strategy.weekly_prediction_adapter import WeeklyStrategyInputs, adapt_weekly_predictions


def _with_gross(handoff, values):
    snapshot = handoff.snapshot()
    snapshot.roster[GROSS] = values
    return WeeklyStrategyInputs(snapshot)


@pytest.mark.parametrize("algorithm", ["greedy", "milp", "hybrid"])
def test_net_value_reuses_solver_and_audit(weekly, algorithm):
    handoff = _with_gross(weekly, [10, 40, 10])
    args = options(handoff, algorithm)
    legacy = build_strategy_decisions(handoff, **args)
    with localcontext() as context:
        context.prec = 1
        plan = build_strategy_decisions(handoff, **args, objective=NET_VALUE)
    rows = plan.decision_audit.set_index("customer_id")
    assert legacy.decision_audit.set_index("customer_id").send.to_dict() == {"001": 1, "002": 0, "003": 0}
    assert rows.send.to_dict() == {"001": 0, "002": 1, "003": 0}
    assert rows.loc["001", "expected_net_value"] == Decimal("-1.5")
    assert rows.loc["002", "expected_net_value"] == Decimal("2.5")
    assert plan.budget_summary["objective_value"] == 2.5
    assert plan.budget_summary["expected_net_value"] == rows.loc["002", "expected_net_value"]
    assert plan.budget_summary["objective_evidence"]["gross_model"]["model_version"] == "gross"
    assert plan.budget_summary["configuration_fingerprint"] == legacy.budget_summary["configuration_fingerprint"]
    assert plan.what_if.expected_net_value.tolist() == [0, Decimal("2.5"), Decimal("2.5")]
    if algorithm == "hybrid":
        assert not plan.budget_summary["accepted_for_planning"]
        assert plan.budget_summary["allocation_metadata"]["hybrid"]["quality"]["certificate"]["score_semantics"] == "exact_binary64_expected_net_value"
    else:
        assert _frozen_plan(plan, plan.identity, args | {"objective": NET_VALUE}) == ["002"]
        with pytest.raises(InputValidationError, match="unexpected plan allocation objective"):
            _frozen_plan(plan, plan.identity, args)


def test_zero_net_and_positive_free_customer(weekly):
    handoff = _with_gross(weekly, [0, 40, 10])
    args = options(handoff)
    args["budget"] = replace(args["budget"], amount="0")
    args["cost_inputs"] = args["cost_inputs"].assign(send_cost=0, redemption_probability=0)
    plan = build_strategy_decisions(handoff, **args, objective=NET_VALUE)
    assert plan.decision_audit.send.tolist() == [0, 1, 0]
    assert plan.budget_summary["objective_value"] == 8
    assert plan.budget_summary["total_expected_cost"] == 0


def test_positive_score_that_underflows_is_rejected(weekly):
    handoff = _with_gross(weekly, [5e-324, 40, 10])
    args = options(handoff)
    args["cost_inputs"] = args["cost_inputs"].assign(send_cost=0, redemption_probability=0)
    with pytest.raises(InputValidationError, match="unsupported binary64 score"):
        build_strategy_decisions(handoff, **args, objective=NET_VALUE)


@pytest.mark.parametrize("problem", ["missing", "unit"])
def test_net_value_preserves_cost_validation(weekly, problem):
    args = options(weekly)
    if problem == "missing":
        args["cost_inputs"] = args["cost_inputs"].iloc[1:]
    else:
        args["cost_inputs"] = args["cost_inputs"].assign(amount_unit="2")
    with pytest.raises(InputValidationError, match="missing candidate|amount_unit mismatch"):
        build_strategy_decisions(weekly, **args, objective=NET_VALUE)


def test_phase_a_and_missing_gross(weekly):
    handoff = _with_gross(weekly, [10, 40, 10])
    args = options(handoff)
    result = run_policy_search(
        handoff.integrated, [args["profile"]], args["eligibility"].iloc[:2], args["coupons"],
        args["redemptions"], args["cost_inputs"].iloc[:2], args["cost_metadata"], args["budget"],
        dataset_id="dummy", as_of_at=handoff.roster.as_of_at.iloc[0],
        history_context=args["history_context"], history_policy=args["history_policy"],
        objective=NET_VALUE, weekly_handoff=handoff)
    assert result.runs["H0"].summary["objective_value"] == 2.5
    snapshot = handoff.snapshot()
    snapshot.prediction_metadata.pop("gross_4w")
    with pytest.raises(InputValidationError, match="official four-week"):
        build_strategy_decisions(WeeklyStrategyInputs(snapshot), **args, objective=NET_VALUE)


def test_delayed_candidate_is_withheld(weekly):
    args = options(weekly)
    args["profile"] = replace(args["profile"], policies=tuple(
        replace(rule, send_delay=pd.Timedelta(days=1)) for rule in args["profile"].policies))
    plan = build_strategy_decisions(weekly, **args, objective=NET_VALUE)
    assert plan.budget_summary["status"] == "unsupported_delayed_send"
    assert plan.decision_audit.send.isna().tolist() == [True, True, False]
    delayed = replace(args["profile"], policy_id="delayed")
    immediate = options(weekly)["profile"]
    result = run_policy_search(
        weekly.integrated, [delayed, immediate], args["eligibility"].iloc[:2], args["coupons"],
        args["redemptions"], args["cost_inputs"].iloc[:2], args["cost_metadata"], args["budget"],
        dataset_id="dummy", as_of_at=weekly.roster.as_of_at.iloc[0],
        history_context=args["history_context"], history_policy=args["history_policy"],
        objective=NET_VALUE, weekly_handoff=weekly)
    assert result.runs["delayed"].summary["status"] == "unsupported_delayed_send"
    assert result.runs["delayed"].decisions.selected.isna().all()
    assert result.runs["H0"].summary["has_valid_solution"]


@pytest.mark.parametrize("split", ["training_customers", "selection_customers"])
def test_uplift_overlap_with_reidentified_training_ledger(cases, split):
    source, batches = cases
    training = batches["uplift"].producer_metadata["training"]
    training.update(dataset_id="another-dataset-id", raw_database_sha256=source.raw_database_sha256.iloc[0])
    training[split] = [source.customer_id.iloc[0]]
    with pytest.raises(InputValidationError, match="Uplift training/selection customer overlap"):
        adapt_weekly_predictions(source, **batches)


@pytest.mark.parametrize("seed", [42, 43])
def test_uplift_precomputed_handoff_checks_generation_seed(cases, seed):
    source, batches = cases
    dataset_id = f"cosmetics-source-v15-six-event-checkout-104w-seed{seed}-n3-aaaaaaaaaaaaaaaa"
    source["dataset_id"] = dataset_id
    for batch in batches.values():
        batch.frame["dataset_id"] = dataset_id
    clv = batches["clv"]
    clv.audit["dataset_id"] = dataset_id
    clv.producer_metadata["inputs"]["dataset_id"] = dataset_id
    training = batches["uplift"].producer_metadata["training"]
    training.update(dataset_id="cosmetics-source-v15-six-event-checkout-104w-seed42-n20000-bbbbbbbbbbbbbbbb",
                    raw_database_sha256="c" * 64, training_customers=["OLD-0000001"], selection_customers=[])
    if seed == 42:
        with pytest.raises(InputValidationError, match="training Simulator seed"):
            adapt_weekly_predictions(source, **batches)
    else:
        assert len(adapt_weekly_predictions(source, **batches).roster) == len(source)
