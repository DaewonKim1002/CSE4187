"""Publisher-backed IPS contracts. Predictions and prices are declared test fixtures."""
from copy import deepcopy
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
import json

import pandas as pd
import pytest

from clv.bundle import file_sha256
from simulate.v4.configuration import POPULATION_CONFIG
from simulate.v4.simulator.engine import EcommerceSimulator
from simulate.v4.storage import materialize_features

from final_strategy.coupon_cost_estimation import EstimationConfig
from final_strategy.inputs import load_feature_store
from final_strategy.policy_candidates import CandidateSet, generate_candidates
from final_strategy.policy_model import ResidualConfig, SplitEvidence, analyze_uplift
from final_strategy.policy_comparison import ScopedPolicyFixation
from final_strategy.pipeline import CUSTOMER_COLUMNS
from final_strategy.policy_search import _decision_fingerprint, run_policy_search
from final_strategy.policy_value import PolicyFixation, compare_policy_values, evaluate_policy_value
from final_strategy.simulator_cost_inputs import (
    _is_balanced_auto, estimate_simulator_coupon_costs, load_simulator_cost_inputs,
)
from final_strategy.simulator_policy_value_inputs import (
    WeeklyITTFixation, analyze_simulator_uplift, compare_simulator_policy_values,
    evaluate_simulator_policy_value, load_simulator_policy_value_inputs,
    _seal, project_weekly_itt_policy, search_simulator_fixed_log, search_simulator_weekly_fixed_log,
)
from final_strategy.allocation_objective import NET_VALUE
from final_strategy.tests.test_policy_execution import fixture_inputs
from final_strategy.tests.test_policy_model import case as phase_c_case
from final_strategy.tests.test_simulator_cost_inputs import T0, publish_facts as _publish_facts
from final_strategy.weekly_planning import _finance, build_strategy_decisions
from final_strategy.weekly_prediction_adapter import adapt_weekly_predictions


def publish_facts(root, namespace, point, **options):
    return _publish_facts(root, namespace, point, experiment_id="coupon_once_highest_unit_28d", **options)


def _load(root):
    return load_simulator_policy_value_inputs(root / "dataset", root / "features")


def _handoff(root, excluded=0, *, gross=None):
    features = load_feature_store(root / "features")
    history = pd.read_parquet(root / "features/clv_weekly_inputs.parquet")
    predictions, options = fixture_inputs(features, history, gross=gross)
    retention = predictions["retention"]
    count = len(features)
    statuses = ["scored"] * (count - excluded) + ["no_recent_session"] * excluded
    retention.frame["status"] = statuses
    retention.frame["churn_prob"] = [.6] * (count - excluded) + [None] * excluded
    retention.producer_metadata.update(status_counts=pd.Series(statuses).value_counts().to_dict(),
                                       excluded_rows=excluded)
    options["budget"] = replace(options["budget"], amount=str(2 * count))
    return adapt_weekly_predictions(features, **predictions), options


def _project(inputs, plan, handoff, options):
    return project_weekly_itt_policy(inputs, plan, handoff, planning_inputs=options)


def _policy(inputs, handoff, options, *, send=True):
    opts = dict(options)
    rules = tuple(replace(rule, allow_candidate=send) for rule in opts["profile"].policies)
    opts["profile"] = replace(opts["profile"], policy_id="P0" if send else "none", policies=rules)
    plan = build_strategy_decisions(handoff, **opts)
    return _project(inputs, plan, handoff, opts), opts


@pytest.fixture
def publication(tmp_path):
    return publish_facts(tmp_path / "publication", "ips", T0)


def test_paired_values_and_money(publication):
    inputs = _load(publication)
    handoff, options = _handoff(publication)
    send, _ = _policy(inputs, handoff, options)
    control, _ = _policy(inputs, handoff, options, send=False)
    result = evaluate_simulator_policy_value(inputs, send, warn_ess_below=3)
    assert result.summary["population_count"] == 4
    assert result.summary["effective_sample_size"] == 2
    assert result.summary["log_checksum_status"] == "verified_against_supplied_manifest"
    assert result.summary["causal_interpretation"] == "unverified"
    assert result.summary["dispatch_authorized"] is False
    assert result.summary["exploratory"] is True
    assert result.summary["warnings"] == ["effective_sample_size_below_requested_threshold", "policy_fixation_unverified"]
    expected = (Fraction(1, 2), Fraction(1, 2), Fraction(485, 2), 80, Fraction(25, 2), Fraction(185, 2))
    assert tuple(metric["estimate"] for metric in result.metrics.values()) == expected
    difference = compare_simulator_policy_values(inputs, send, control)
    assert difference.metrics["purchase_rate_28d"]["difference"] == Fraction(1, 2)
    assert difference.metrics["no_session_rate_28d"]["difference"] == Fraction(-1, 2)
    assert difference.metrics["paid_minor_per_customer"]["difference"] == Fraction(485, 2)
    json.dumps(result.to_dict(), allow_nan=False)
    json.dumps(difference.to_dict(), allow_nan=False)


def test_model_exclusion_projection_and_seal(publication):
    inputs = _load(publication)
    handoff, options = _handoff(publication, excluded=1)
    plan = build_strategy_decisions(handoff, **options)
    projected = _project(inputs, plan, handoff, options)
    assert len(projected.decisions) == 4
    ix = plan.decision_audit.status.ne("scored")
    excluded = projected.decisions.loc[ix].iloc[0]
    assert excluded.selected == 0 and not excluded.budget_candidate
    assert pd.isna(excluded.planned_sent_at) and pd.isna(excluded.expected_cost)
    assert plan.decision_audit.loc[ix, "selected"].isna().all()
    assert plan.decision_audit.loc[ix, "churn_prob"].isna().all()
    assert projected.audit["official_decision_fingerprint"] == plan.budget_summary["decision_fingerprint"]
    assert projected.audit["itt_decision_fingerprint"] != projected.audit["official_decision_fingerprint"]
    assert projected.audit["model_exclusions"][0]["model_exclusion_reason"] == "no_recent_session"
    assert evaluate_simulator_policy_value(inputs, projected).summary["effective_sample_size"] == 3
    altered = projected.decisions
    altered.loc[ix, "selected"] = 1
    assert projected.decisions.loc[ix, "selected"].iat[0] == 0
    projected._run.decisions.loc[ix, "selected"] = 1
    with pytest.raises(ValueError, match="ITT policy content changed"):
        evaluate_simulator_policy_value(inputs, projected)


@pytest.mark.parametrize("problem", ["missing", "unapproved", "all_excluded"])
def test_plan_cannot_promote_missing_or_invalid_rows(publication, problem):
    inputs = _load(publication)
    handoff, opts = _handoff(publication, excluded=4 if problem == "all_excluded" else 1)
    plan = build_strategy_decisions(handoff, **opts)
    if problem == "missing":
        plan.decision_audit.drop(index=0, inplace=True)
    if problem == "unapproved":
        plan.budget_summary["accepted_for_planning"] = False
    with pytest.raises(ValueError):
        _project(inputs, plan, handoff, opts)


def test_zero_overlap_is_held_and_not_zero_value(publication):
    inputs = _load(publication)
    handoff, options = _handoff(publication)
    options["budget"] = replace(options["budget"], amount="4")
    policy, _ = _policy(inputs, handoff, options)
    assert set(policy.decisions.loc[policy.decisions.selected.eq(1), "customer_id"]) == {"ips-2", "ips-3"}
    result = evaluate_simulator_policy_value(inputs, policy)
    assert result.summary["matched_count"] == 0
    assert result.metrics["purchase_rate_28d"]["hold_reason"] == "no_action_matches"
    assert result.metrics["purchase_rate_28d"]["estimate"] is None


def _rewrite_plan_decision(plan, deselect, select=None):
    audit = plan.decision_audit
    audit.loc[deselect, ["selected", "send", "row_state"]] = [0, 0, "not_selected"]
    audit.loc[deselect, "planned_sent_at"] = pd.NaT
    if select is not None:
        audit.loc[select, ["selected", "send", "row_state"]] = [1, 1, "selected"]
        audit.loc[select, "planned_sent_at"] = audit.loc[select, "as_of_at"]
    audit["decision_fingerprint"] = _decision_fingerprint(audit)
    summary = plan.budget_summary
    chosen = audit.loc[audit.send.eq(1)]
    total = sum(chosen.expected_cost, Decimal(0))
    summary.update(decision_fingerprint=audit.decision_fingerprint.iloc[0], selected_customer_count=len(chosen),
                   total_expected_cost=total, remaining_budget=summary["budget"] - total)
    summary.update(_finance(audit, summary))
    plan.metadata["scenarios"]["budget_100"].update(summary)
    return replace(plan, customers=audit[CUSTOMER_COLUMNS].copy(),
                   availability=audit[list(plan.availability)].copy())


@pytest.mark.parametrize("swap", [False, True])
def test_forged_official_selection_rejected_by_solver_replay(publication, swap):
    inputs = _load(publication)
    handoff, options = _handoff(publication)
    if swap:
        options["budget"] = replace(options["budget"], amount="4")
    official = build_strategy_decisions(handoff, **options)
    audit = official.decision_audit
    assert len(audit.loc[audit.send.eq(1)]) == (2 if swap else 4)
    chosen = audit.index[audit.send.eq(1)][0]
    replacement = audit.index[audit.send.eq(0)][0] if swap else None
    tampered = _rewrite_plan_decision(deepcopy(official), chosen, replacement)
    if swap:
        assert tampered.budget_summary["total_expected_cost"] == official.budget_summary["total_expected_cost"]
        assert tampered.budget_summary["selected_customer_count"] == official.budget_summary["selected_customer_count"]
    with pytest.raises(ValueError, match="budget_100 versus Solver replay"):
        _project(inputs, tampered, handoff, options)


@pytest.mark.parametrize("rewrite_audit", [False, True])
def test_resealed_itt_actions_rejected_by_evaluate_and_compare(publication, rewrite_audit):
    inputs = _load(publication)
    policy, _ = _policy(inputs, *_handoff(publication))
    original, _ = _policy(inputs, *_handoff(publication))
    run = policy._run
    index = run.decisions.index[run.decisions.selected.eq(1)][0]
    run.decisions.at[index, "selected"] = 0
    run.decisions.at[index, "planned_sent_at"] = pd.NaT
    summary = run.summary
    summary["selected_customer_count"] -= 1
    summary["total_expected_cost"] -= run.decisions.at[index, "expected_cost"]
    summary["remaining_budget"] = summary["budget"] - summary["total_expected_cost"]
    summary["decision_fingerprint"] = _decision_fingerprint(run.decisions)
    if rewrite_audit:
        audit = policy.audit
        audit["itt_decision_fingerprint"] = summary["decision_fingerprint"]
        object.__setattr__(policy, "_audit_json", json.dumps(audit, sort_keys=True, allow_nan=False))
    object.__setattr__(policy, "_seal", _seal(run, policy._audit_json))
    expected_error = "ITT policy versus Solver replay" if rewrite_audit else "ITT decision fingerprints differ"
    with pytest.raises(ValueError, match=expected_error):
        evaluate_simulator_policy_value(inputs, policy)
    for left, right in ((original, policy), (policy, original)):
        with pytest.raises(ValueError, match=expected_error):
            compare_simulator_policy_values(inputs, left, right)
    with pytest.raises(ValueError, match="independent planning snapshot"):
        evaluate_simulator_policy_value(inputs, replace(original))


@pytest.mark.parametrize(("column", "value", "error"), [
    ("budget_candidate", "False", "requires a boolean"), ("budget_candidate", "True", "requires a boolean"),
    ("budget_candidate", 1, "requires a boolean"), ("budget_candidate", 0, "requires a boolean"),
    ("budget_candidate", "0", "requires a boolean"), ("budget_candidate", "1", "requires a boolean"),
    ("selected", "0", "nonnegative integer"), ("selected", "1", "nonnegative integer"),
    ("selected", 1.0, "nonnegative integer"), ("selected", True, "nonnegative integer"),
    ("selected", pd.NA, "nonnegative integer"),
])
def test_scored_actions_reject_coercion(publication, column, value, error):
    inputs = _load(publication)
    handoff, options = _handoff(publication)
    plan = build_strategy_decisions(handoff, **options)
    ix = plan.decision_audit.index[plan.decision_audit.send.eq(1)][0]
    plan.decision_audit[column] = plan.decision_audit[column].astype(object)
    plan.decision_audit.at[ix, column] = value
    with pytest.raises(ValueError, match=error):
        _project(inputs, plan, handoff, options)


def _search_inputs(handoff, options, inputs, supplied=None):
    opts = {key: value for key, value in options.items() if key not in ("profile", "reporting")}
    return search_simulator_fixed_log(inputs, CandidateSet((options["profile"],), {}), handoff=handoff,
                                      method="exhaustive", seed=1, max_evaluations=1,
                                      search_inputs=dict(opts, inputs=handoff.integrated if supplied is None else supplied))


@pytest.mark.parametrize(("role", "field", "error"), [
    ("churn", "input_cutoff_at", "future inputs"),
    ("churn", "prediction_end_at", "prediction_end_at"),
    ("churn", "model_version", "producer model declarations differ"),
    ("uplift", "model_version", "producer model declarations differ"),
    ("clv", "model_version", "producer model declarations differ"),
    ("clv", "as_of_at", "snapshot key"),
])
def test_b_and_d_validate_consumed_prediction_context(publication, role, field, error):
    inputs = _load(publication)
    handoff, options = _handoff(publication)
    plan = build_strategy_decisions(handoff, **options)
    contents = handoff.snapshot()
    if field == "model_version":
        metadata = contents.integrated.prediction_metadata
        metadata[role] = replace(metadata[role], model_version="replaced-version")
    else:
        contents.integrated.prediction_context[role][field] += pd.Timedelta(days=1)
    changed = replace(handoff, _contents=contents)
    with pytest.raises(ValueError, match=error):
        _project(inputs, plan, changed, options)
    with pytest.raises(ValueError, match=error):
        _search_inputs(changed, options, inputs)


def test_d_rejects_replaced_integrated_inputs(publication):
    inputs = _load(publication)
    handoff, options = _handoff(publication)
    supplied = handoff.integrated
    supplied.data.loc[0, "churn_probability"] = .9
    with pytest.raises(ValueError, match="fixed-log search versus handoff"):
        _search_inputs(handoff, options, inputs, supplied)
    supplied = handoff.integrated
    supplied.prediction_context["churn"]["input_cutoff_at"] += pd.Timedelta(days=1)
    with pytest.raises(ValueError, match="future inputs"):
        _search_inputs(handoff, options, inputs, supplied)


def test_bad_fixation_scope_and_declaration(publication):
    inputs = _load(publication)
    policy, _ = _policy(inputs, *_handoff(publication))
    audit = policy.audit
    scope = ScopedPolicyFixation(audit["policy_id"], audit["policy_version"], audit["configuration_fingerprint"],
                                 audit["evaluation_fingerprint"], PolicyFixation(T0, False))
    declaration = WeeklyITTFixation(scope, policy.content_sha256)
    result = evaluate_simulator_policy_value(inputs, policy, fixation=declaration)
    assert result.summary["policy_fixation"] == "caller_declared_pre_outcome"
    assert result.summary["pre_outcome_freeze"] == "unverified"
    comparison = compare_simulator_policy_values(inputs, policy, policy, left_fixation=declaration)
    assert comparison.summary["left"]["exploratory"] is True
    assert comparison.summary["left"]["pre_outcome_freeze"] == "unverified"
    for bad in (replace(scope, policy_id="other"), replace(scope, evaluation_fingerprint="a" * 64)):
        with pytest.raises(ValueError, match="fixation scope mismatch"):
            evaluate_simulator_policy_value(inputs, policy, fixation=replace(declaration, scope=bad))
    handoff, options = _handoff(publication)
    options["budget"] = replace(options["budget"], amount="4")
    another, _ = _policy(inputs, handoff, options)
    assert another.audit["configuration_fingerprint"] == audit["configuration_fingerprint"]
    with pytest.raises(ValueError, match="fixation policy artifact mismatch"):
        evaluate_simulator_policy_value(inputs, another, fixation=declaration)


@pytest.mark.parametrize("design", [dict(mode="none"), dict(mode="assign", count=2),
                                    dict(mode="assign", customer_ids=["ips-0", "ips-1"])])
def test_non_auto_rejected(tmp_path, design):
    root = publish_facts(tmp_path / "case", "ips", T0, used=False, design=design)
    with pytest.raises(ValueError, match="official balanced 1:1 auto"):
        _load(root)


def test_outer_auto_declaration_cannot_override_assign_spec():
    log = pd.DataFrame({"treatment": [0, 1], "assignment_probability": [.5, .5]})
    design = dict(mode="auto", design="fixed_1to1_randomized", randomized=True, customers=2, treated_count=1)
    assert _is_balanced_auto(dict(design, spec={"mode": "auto"}), log)
    assert not _is_balanced_auto(dict(design, spec={"mode": "assign", "count": 1}), log)


def _rewrite(root, name, edit):
    path = root / "features" / name
    frame = pd.read_parquet(path)
    edit(frame)
    frame.to_parquet(path, index=False)
    manifest_path = path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text())
    manifest["file_sha256"][name] = file_sha256(path)
    manifest_path.write_text(json.dumps(manifest))


@pytest.mark.parametrize(("name", "column", "value", "message"), [
    ("experiment_log.parquet", "assignment_probability", 1., "experiment_log versus audited source"),
    ("experiment_log.parquet", "factual_no_order", True, "experiment_log versus audited source"),
    ("feature_store.parquet", "observed_tenure_weeks", 19., "KIT39 Feature versus audited raw"),
    ("feature_store.parquet", "observed_tenure_weeks", None, "KIT39 Feature versus audited raw"),
    ("experiment_log.parquet", "factual_outcome_net_revenue_minor", 486, "experiment_log versus audited source"),
    ("experiment_log.parquet", "send_cost_minor", 81, "experiment_log versus audited source"),
    ("experiment_log.parquet", "outcome_redemption_discount_cost_minor", 26, "experiment_log versus audited source"),
])
def test_rehashed_publication_is_reconciled(publication, name, column, value, message):
    def edit(frame):
        frame.loc[0, column] = value
    _rewrite(publication, name, edit)
    with pytest.raises(ValueError, match=message):
        _load(publication)


def test_rehashed_feature_copied_between_customers(tmp_path):
    publication = publish_facts(tmp_path / "varied", "ips", T0, varied_tenure=True)
    _load(publication)
    def edit(frame):
        feature = "observed_tenure_weeks"
        assert frame.loc[0, feature] != frame.loc[1, feature]
        frame.loc[[0, 1], feature] = frame.loc[[1, 0], feature].to_numpy()
    _rewrite(publication, "feature_store.parquet", edit)
    with pytest.raises(ValueError, match="KIT39 Feature versus audited raw"):
        _load(publication)


def test_replacement_after_loading_and_mixed_sources(publication, tmp_path):
    original = _load(publication)
    policy, _ = _policy(original, *_handoff(publication))
    other = publish_facts(tmp_path / "other", "replacement", T0)
    with pytest.raises(ValueError):
        load_simulator_policy_value_inputs(publication / "dataset", other / "features")
    replacement = replace(original, dataset_directory=other / "dataset", feature_directory=other / "features")
    with pytest.raises(ValueError, match="differs from loaded source"):
        evaluate_simulator_policy_value(replacement, policy)
    manifest = publication / "features/manifest.json"
    manifest.write_bytes(manifest.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="differs from loaded source"):
        evaluate_simulator_policy_value(original, policy)


def _search(root, inputs, *, excluded=0):
    handoff, opts = _handoff(root, excluded)
    template = opts["profile"]
    p0 = replace(template, policy_id="P0", policies=tuple(replace(rule, allow_candidate=True)
                                                          for rule in template.policies))
    other = replace(template, policy_id="none", policies=tuple(replace(rule, allow_candidate=False)
                                                              for rule in template.policies))
    search_opts = {name: value for name, value in opts.items() if name not in ("profile", "reporting")}
    return search_simulator_fixed_log(inputs, CandidateSet((p0, other), {}), handoff=handoff,
                                      method="exhaustive", seed=1, max_evaluations=2,
                                      search_inputs=dict(search_opts, inputs=handoff.integrated))


def test_zero_purchase_is_estimable_when_cost_estimate_is_withheld(publication, tmp_path):
    target = publish_facts(tmp_path / "target", "target", T0 + pd.Timedelta(weeks=53), used=False)
    training, evaluation = (load_simulator_cost_inputs(root / "dataset", root / "features")
                            for root in (publication, target))
    estimate = estimate_simulator_coupon_costs(
        training, evaluation.historical_features, target_source=evaluation,
        config=EstimationConfig("sparse", 1, 2, 0, 3, 0, 3), frozen_at=training.cohort.observation_end_at,
    )
    assert estimate.status == "withheld"
    handoff, options = _handoff(target)
    held_options = {key: value for key, value in options.items() if key not in ("cost_inputs", "cost_metadata")}
    held = build_strategy_decisions(handoff, **held_options, cost_estimate=estimate)
    assert held.budget_summary["status"] == "cost_evidence_unavailable"
    inputs = _load(target)
    report = _weekly_search(inputs, handoff, dict(held_options, cost_estimate=estimate))
    assert report["p0_hold_reason"] == "cost_evidence_unavailable"
    assert report["policy_run_calls"] == 2 and report["value_calls"] == 0
    policy, _ = _policy(inputs, handoff, options)
    metric = evaluate_simulator_policy_value(inputs, policy).metrics["purchase_rate_28d"]
    assert metric["estimable"] and metric["estimate"] == 0


def test_fixed_log_search_and_mixed_scope(publication):
    inputs = _load(publication)
    result = _search(publication, inputs)
    assert result.report["independent_observations"] == 0
    assert result.report["p0_evaluated"] is True
    assert result.report["results"]["none"]["status"] == "observed_ips"
    assert result.report["comparisons_to_p0"]["P0"]["metrics"]["purchase_rate_28d"]["difference"] == {
        "numerator": 0, "denominator": 1,
    }
    with pytest.raises(ValueError, match="all-scored ITT roster"):
        _search(publication, inputs, excluded=1)


def _weekly_candidates(options):
    template = options["profile"]
    p0 = replace(template, policy_id="P0", policies=tuple(replace(rule, allow_candidate=True)
                                                          for rule in template.policies))
    none = replace(p0, policy_id="none", policies=tuple(replace(rule, allow_candidate=False)
                                                       for rule in p0.policies))
    return CandidateSet((none, p0, replace(p0, policy_id="baseline_alias")), {})


def _weekly_search(inputs, handoff, options, *, candidates=None, limit=2, method="exhaustive", seed=7):
    return search_simulator_weekly_fixed_log(
        inputs, _weekly_candidates(options) if candidates is None else candidates,
        handoff=handoff, method=method, seed=seed, max_evaluations=limit, planning_inputs=options,
    ).report


@pytest.mark.parametrize("excluded", [0, 1])
@pytest.mark.parametrize("objective", [None, NET_VALUE], ids=["legacy", "net-value"])
def test_weekly_fixed_log_matches_official_itt_and_paired_ips(publication, excluded, objective):
    inputs = _load(publication)
    handoff, options = _handoff(publication, excluded, gross=100 if objective else None)
    if objective:
        options["objective"] = objective
    original = deepcopy(options)
    report = _weekly_search(inputs, handoff, options)
    assert report["order"] == ["P0", "none"]
    assert {alias["policy_id"] for alias in report["arms"][0]["aliases"]} == {"P0", "baseline_alias"}
    assert report["policy_run_calls"] == report["value_calls"] == report["comparison_calls"] == 2
    assert report["independent_observations"] == 0 and report["dispatch_authorized"] is False
    assert report["p0_hold_reason"] is None
    direct = {}
    for profile in _weekly_candidates(options).policies[:2]:
        kwargs = dict(options, profile=profile)
        official = build_strategy_decisions(handoff, **kwargs)
        policy = _project(inputs, official, handoff, kwargs)
        direct[profile.policy_id] = policy
        result = report["results"][profile.policy_id]["result"]
        assert result == evaluate_simulator_policy_value(inputs, policy).to_dict()
        assert result["summary"]["population_count"] == 4
        assert result["summary"]["send_requested_count"] == official.budget_summary["selected_customer_count"]
        assert result["summary"]["planned_expected_cost"] == str(official.budget_summary["total_expected_cost"])
        projection = result["summary"]["itt_projection"]
        assert projection["official_decision_fingerprint"] == official.budget_summary["decision_fingerprint"]
        assert (projection["itt_decision_fingerprint"] != projection["official_decision_fingerprint"]) == bool(excluded)
        if objective:
            assert projection["objective_evidence"]["id"] == objective
            assert projection["itt_execution_fingerprint"] == result["summary"]["execution_fingerprint"]
    assert report["comparisons_to_p0"]["none"] == compare_simulator_policy_values(
        inputs, direct["none"], direct["P0"]
    ).to_dict()
    for key, value in original.items():
        if isinstance(value, pd.DataFrame):
            pd.testing.assert_frame_equal(options[key], value)
        else:
            assert options[key] == value
    json.dumps(report, allow_nan=False)


@pytest.mark.parametrize("algorithm", ["greedy", "milp"])
def test_all_scored_weekly_budget_matches_phase_a(publication, algorithm):
    handoff, options = _handoff(publication)
    options = dict(options, algorithm=algorithm, budget=replace(options["budget"], amount="4"))
    profile = _weekly_candidates(options).policies[1]
    official = build_strategy_decisions(handoff, **dict(options, profile=profile))
    assert official.budget_summary["accepted_for_planning"] is True
    first = handoff.roster.iloc[0]
    phase_a = run_policy_search(
        handoff.integrated, (profile,), dataset_id=first.dataset_id, as_of_at=first.as_of_at,
        **{k: v for k, v in options.items() if k not in ("profile", "reporting")},
    ).runs[profile.policy_id]
    columns = ["customer_id", "budget_candidate", "selected", "expected_cost", "planned_sent_at"]
    pd.testing.assert_frame_equal(
        official.decision_audit[columns].sort_values("customer_id").reset_index(drop=True),
        phase_a.decisions[columns].sort_values("customer_id").reset_index(drop=True),
        check_dtype=False,
    )
    for field in ("budget", "total_expected_cost", "configuration_fingerprint", "decision_fingerprint"):
        assert official.budget_summary[field] == phase_a.summary[field]


def test_weekly_p0_not_attempted_and_purchase_metric_held(publication):
    inputs = _load(publication)
    handoff, options = _handoff(publication)
    skipped = _weekly_search(inputs, handoff, options, limit=0)
    assert skipped["p0_hold_reason"] == "p0_not_attempted" and not skipped["comparisons_to_p0"]
    options["budget"] = replace(options["budget"], amount="4")
    report = _weekly_search(inputs, handoff, options)
    assert report["p0_evaluated"] and report["p0_hold_reason"] == "no_action_matches"
    purchase = report["comparisons_to_p0"]["none"]["metrics"]["purchase_rate_28d"]
    assert not purchase["estimable"] and purchase["right_hold_reason"] == "no_action_matches"
    assert report["results"]["none"]["result"]["summary"]["send_requested_count"] == 0


def test_weekly_zero_budget_still_selects_free_candidates(publication):
    inputs = _load(publication)
    handoff, options = _handoff(publication, excluded=1)
    options["budget"] = replace(options["budget"], amount="0")
    options["cost_inputs"] = options["cost_inputs"].assign(send_cost="0", expected_discount_if_redeemed="0")
    report = _weekly_search(inputs, handoff, options, limit=1)
    summary = report["results"]["P0"]["result"]["summary"]
    assert summary["send_requested_count"] > 0 and Decimal(summary["planned_expected_cost"]) == 0


@pytest.mark.parametrize("problem", ["all_excluded", "segmentation_eligibility", "future", "model_version", "feature"])
def test_weekly_common_input_error_is_not_a_candidate_hold(publication, problem):
    inputs = _load(publication)
    handoff, options = _handoff(publication, excluded=4 if problem == "all_excluded" else 1)
    expected = {"all_excluded": "scored roster", "segmentation_eligibility": "unsupported for Weekly",
                "future": "future inputs", "model_version": "producer model declarations differ",
                "feature": "policy Feature versus audited raw"}
    if problem == "segmentation_eligibility":
        options["segmentation_eligibility"] = None
    elif problem in ("future", "model_version", "feature"):
        contents = handoff.snapshot()
        if problem == "future":
            contents.integrated.prediction_context["churn"]["input_cutoff_at"] += pd.Timedelta(days=1)
        elif problem == "model_version":
            metadata = contents.integrated.prediction_metadata
            metadata["churn"] = replace(metadata["churn"], model_version="different-model")
        else:
            contents.integrated.data.loc[0, "purchase_count_4w"] += 1
        handoff = replace(handoff, _contents=contents)
    with pytest.raises(ValueError, match=expected[problem]):
        _weekly_search(inputs, handoff, options)


@pytest.mark.parametrize(("status", "valid"), [("solver_error", False), ("limit_feasible", True)])
def test_weekly_p0_plan_hold_does_not_replace_policy(publication, monkeypatch, status, valid):
    from final_strategy import simulator_policy_value_inputs as adapter

    inputs = _load(publication)
    handoff, options = _handoff(publication, excluded=1)

    def build(handoff, **kwargs):
        plan = build_strategy_decisions(handoff, **kwargs)
        if kwargs["profile"].policy_id == "P0":
            plan.budget_summary.update(status=status, has_valid_solution=valid, accepted_for_planning=False)
        return plan

    monkeypatch.setattr(adapter, "build_strategy_decisions", build)
    report = _weekly_search(inputs, handoff, options)
    assert report["results"]["P0"] == dict(status="held", reason=status, hold_stage="planning")
    assert report["p0_hold_reason"] == status and not report["p0_evaluated"]
    assert not report["comparisons_to_p0"]
    assert report["value_calls"] == 1 and report["results"]["none"]["status"] == "observed_ips"


def test_weekly_candidate_replay_mismatch_is_held(publication, monkeypatch):
    from final_strategy import simulator_policy_value_inputs as adapter

    inputs = _load(publication)
    handoff, options = _handoff(publication)
    monkeypatch.setattr(adapter, "_replay", lambda h, opts, features: build_strategy_decisions(
        h, **dict(opts, budget=replace(opts["budget"], amount="0"))
    ))
    report = _weekly_search(inputs, handoff, options, limit=1)
    assert report["results"]["P0"]["hold_stage"] == "planning"
    assert "budget_100 versus Solver replay" in report["p0_hold_reason"]
    assert report["value_calls"] == 0


def test_weekly_comparison_replay_mismatch_is_counted_and_reported(publication, monkeypatch):
    from final_strategy import simulator_policy_value_inputs as adapter

    inputs = _load(publication)
    handoff, options = _handoff(publication)
    replay = adapter._replay
    calls = 0

    def recompute(handoff, options, features):
        nonlocal calls
        calls += 1
        if calls == 3:
            options = dict(options, budget=replace(options["budget"], amount="0"))
        return replay(handoff, options, features)

    monkeypatch.setattr(adapter, "_replay", recompute)
    report = _weekly_search(inputs, handoff, options, limit=1)
    assert report["p0_evaluated"] and report["p0_hold_reason"] is None
    assert not report["comparisons_to_p0"]
    assert "ITT policy versus Solver replay" in report["comparison_holds"]["P0"]
    assert report["comparison_calls"] == 1 and report["comparison_seconds"] > 0


@pytest.mark.parametrize("stage", ["evaluation", "comparison"])
def test_weekly_delayed_solver_replay_holds_only_affected_candidate_or_pair(publication, monkeypatch, stage):
    from final_strategy import budget as engine
    from final_strategy import simulator_policy_value_inputs as adapter
    from final_strategy.segmentation import segment_customers
    from final_strategy.tests.test_budget import fake_solver

    inputs = _load(publication)
    handoff, options = _handoff(publication)
    options = dict(options, algorithm="milp", budget=replace(options["budget"], amount="2"),
                   solver_config=engine.SolverConfig(allow_unproven=True))
    none, p0, _ = _weekly_candidates(options).policies
    customers = segment_customers(handoff.integrated, p0.segmentation).customers.sort_values("predicted_clv_12m")
    immediate, delayed = customers.iloc[0], customers.iloc[-1]
    assert immediate.segment_id != delayed.segment_id
    p0 = replace(p0, policies=tuple(
        replace(rule, send_delay="1d") if rule.segment_id == delayed.segment_id else rule
        for rule in p0.policies
    ))
    candidates = CandidateSet((p0, none), {})
    actual_solver = engine._solve_milp
    p0_plans = []
    # P0 builds once, replays for projection and evaluation, then replays for self-comparison.
    delay_on_call = 3 if stage == "evaluation" else 4

    def build(handoff, **kwargs):
        if kwargs["profile"].policy_id != "P0":
            return build_strategy_decisions(handoff, **kwargs)
        choice = delayed if len(p0_plans) + 1 == delay_on_call else immediate

        def solve(prepared, config):
            if prepared["budget"] != Decimal("2"):
                return actual_solver(prepared, config)
            vector = [int(prepared["customer_ids"][i] == choice.customer_id) for i in prepared["active"]]
            return fake_solver(prepared, config, status=1, success=False, x=vector)

        with monkeypatch.context() as scoped:
            scoped.setattr(engine, "_solve_milp", solve)
            plan = build_strategy_decisions(handoff, **kwargs)
        assert plan.budget_summary["has_valid_solution"] and plan.budget_summary["accepted_for_planning"]
        assert plan.budget_summary["configuration_fingerprint"] == p0.configuration_fingerprint()
        assert plan.budget_summary["total_expected_cost"] == Decimal("2")
        selected = plan.decision_audit.loc[plan.decision_audit.send.eq(1)]
        assert selected.customer_id.tolist() == [choice.customer_id]
        assert (selected.planned_sent_at - selected.as_of_at).item() == pd.Timedelta(
            days=int(choice.customer_id == delayed.customer_id)
        )
        p0_plans.append(choice.customer_id)
        return plan

    monkeypatch.setattr(adapter, "build_strategy_decisions", build)
    report = _weekly_search(inputs, handoff, options, candidates=candidates)
    assert report["order"] == ["P0", "none"]
    assert report["attempted_count"] == report["policy_run_calls"] == report["value_calls"] == 2
    assert report["results"]["none"]["status"] == "observed_ips"
    if stage == "evaluation":
        assert p0_plans == [immediate.customer_id, immediate.customer_id, delayed.customer_id]
        assert report["results"]["P0"] == dict(status="held", reason="unsupported_delayed_send", hold_stage="planning")
        assert report["p0_hold_reason"] == "unsupported_delayed_send" and not report["p0_evaluated"]
        assert report["evaluated_count"] == 1 and report["comparison_calls"] == 0
        assert not report["comparisons_to_p0"]
    else:
        assert p0_plans[delay_on_call - 1] == delayed.customer_id
        assert report["results"]["P0"]["status"] == "observed_ips"
        assert report["p0_evaluated"] and report["p0_hold_reason"] is None
        assert report["evaluated_count"] == report["comparison_calls"] == 2
        assert report["comparison_holds"] == {"P0": "unsupported_delayed_send"}
        assert list(report["comparisons_to_p0"]) == ["none"]


def _phase_c_options(inputs):
    log = pd.read_parquet(inputs.experiment_log).sort_values("customer_id")
    training = log.groupby("treatment").customer_id.first().tolist()
    remaining = log.loc[~log.customer_id.isin(training), "customer_id"].tolist()
    roles = pd.DataFrame(
        [(c, "train") for c in training] + [(remaining[0], "discovery"), (remaining[1], "confirmation")],
        columns=["customer_id", "role"],
    )
    split = SplitEvidence("fixture", "fixed role fixture", 43, "synthetic upstream", ())
    return dict(roles=roles, split=split, cuts=(.2,), min_arm=1, min_events=1)


@pytest.mark.parametrize("use_model", [False, True], ids=["bins", "xgboost"])
def test_phase_c_weekly_publication_uses_verified_log_and_handoff(publication, monkeypatch, use_model):
    from final_strategy import simulator_policy_value_inputs as adapter

    if use_model:
        pytest.importorskip("xgboost")
    inputs = _load(publication)
    handoff, _ = _handoff(publication)
    options = _phase_c_options(inputs)
    options.update(extra_features=("purchase_count_4w",),
                   model_config=ResidualConfig(n_estimators=2) if use_model else None)
    original = adapter.analyze_uplift
    calls = []

    def analyze(integrated, log, **kwargs):
        assert log == inputs.experiment_log and log.is_file()
        assert kwargs["evidence"] == inputs.evidence
        assert kwargs["allow_unverified_log"] is False
        assert kwargs["roles"] is options["roles"] and kwargs["split"] is options["split"]
        pd.testing.assert_frame_equal(integrated.data, handoff.integrated.data)
        calls.append(log)
        return original(integrated, log, **kwargs)

    monkeypatch.setattr(adapter, "analyze_uplift", analyze)
    result = analyze_simulator_uplift(inputs, handoff, **options)
    assert calls == [inputs.experiment_log]
    assert (~pd.read_parquet(inputs.experiment_log).factual_no_order).sum() == 1
    assert result["features"][-1] == "purchase_count_4w"
    assert result["provenance"]["log_checksum_status"] == "verified_against_supplied_manifest"
    assert result["split"]["counts"] == dict(train=2, discovery=1, confirmation=1, selection=0, final=0)
    assert (result["residual_model"] is not None) == use_model
    candidates = generate_candidates(result, version="weekly", max_candidates=4,
                                     max_splits_per_feature=2, max_rule_groups=2)
    assert [p.policy_id for p in candidates.policies] == ["P0"]
    assert candidates.report["omitted"]["insufficient_support"] >= 1


@pytest.mark.parametrize(("problem", "error"), [
    ("excluded", "all-scored"), ("customer", "roster"), ("snapshot", "snapshot"),
    ("feature", "policy Feature versus audited raw"), ("future", "future inputs"),
    ("version", "producer model declarations differ"), ("checksum", "checksum"),
])
def test_phase_c_rejects_invalid_source_or_handoff(publication, problem, error):
    inputs = _load(publication)
    handoff, _ = _handoff(publication, excluded=int(problem == "excluded"))
    options = _phase_c_options(inputs)
    if problem == "checksum":
        with inputs.experiment_log.open("ab") as log:
            log.write(b"tampered")
    elif problem != "excluded":
        contents = handoff.snapshot()
        if problem in ("customer", "snapshot"):
            contents.roster.loc[0, problem + "_id"] = "different"
        elif problem == "feature":
            contents.integrated.data.loc[0, "purchase_count_4w"] += 1
        elif problem == "future":
            contents.integrated.prediction_context["churn"]["input_cutoff_at"] += pd.Timedelta(days=1)
        else:
            metadata = contents.integrated.prediction_metadata
            metadata["churn"] = replace(metadata["churn"], model_version="different-model")
        handoff = replace(handoff, _contents=contents)
    with pytest.raises(ValueError, match=error):
        analyze_simulator_uplift(inputs, handoff, **options)


@pytest.mark.parametrize(("problem", "error"), [
    ("duplicate", "split roster"), ("invalid", "split roster"), ("overlap", "OOF"),
])
def test_phase_c_keeps_existing_split_checks(publication, problem, error):
    inputs = _load(publication)
    handoff, _ = _handoff(publication)
    options = _phase_c_options(inputs)
    roles = options["roles"]
    if problem == "duplicate":
        options["roles"] = pd.concat([roles, roles.iloc[:1]], ignore_index=True)
    elif problem == "invalid":
        roles.loc[0, "role"] = "unknown"
    else:
        options["split"] = replace(options["split"], upstream_customer_ids=(roles.customer_id.iloc[0],))
    with pytest.raises(ValueError, match=error):
        analyze_simulator_uplift(inputs, handoff, **options)


def test_phase_c_supported_candidate_feeds_a_b_and_mixed_weekly_d(publication, phase_c_case):
    development, log, config = phase_c_case
    log = log.copy(deep=True)
    # Give both treatment cells a positive event on each side of the cut.
    added_buyers = log.customer_id.str.rsplit("-", n=1).str[-1].astype(int).mod(8).isin([1, 2])
    log.loc[added_buyers, ["factual_no_order", "factual_no_session"]] = False
    log.loc[added_buyers, "factual_outcome_net_revenue_minor"] = 1
    analysis = analyze_uplift(development, log, **dict(config, min_events=1))
    candidates = generate_candidates(analysis, version="supported-fixture", max_candidates=2,
                                     max_splits_per_feature=2, max_rule_groups=2)
    p0, candidate = candidates.policies
    assert p0.policy_id == "P0" and candidate.policy_id.startswith("P1-")

    inputs = _load(publication)
    handoff, options = _handoff(publication)
    first = handoff.roster.iloc[0]
    runs = run_policy_search(
        handoff.integrated, candidates.policies, dataset_id=first.dataset_id, as_of_at=first.as_of_at,
        **{key: value for key, value in options.items() if key not in ("profile", "reporting")},
    ).runs
    assert all(run.summary["accepted_for_planning"] for run in runs.values())
    p0_value, candidate_value = [
        evaluate_policy_value(runs[p.policy_id], inputs.experiment_log, evidence=inputs.evidence)
        for p in (p0, candidate)
    ]
    paired = compare_policy_values(runs[candidate.policy_id], runs["P0"], inputs.experiment_log,
                                   evidence=inputs.evidence)
    assert paired.metrics["purchase_rate_28d"]["difference"] == (
        candidate_value.metrics["purchase_rate_28d"]["estimate"] -
        p0_value.metrics["purchase_rate_28d"]["estimate"]
    )

    mixed, options = _handoff(publication, excluded=1)
    result = _weekly_search(inputs, mixed, options, candidates=candidates)
    assert result["order"] == ["P0", candidate.policy_id]
    assert result["evaluated_count"] == result["comparison_calls"] == 2
    for policy in candidates.policies:
        summary = result["results"][policy.policy_id]["result"]["summary"]
        assert summary["population_count"] == 4
        assert summary["itt_projection"]["configuration_fingerprint"] == policy.configuration_fingerprint()
        assert len(summary["itt_projection"]["model_exclusions"]) == 1
    assert result["independent_observations"] == 0 and result["dispatch_authorized"] is False


def test_small_real_auto_publication(tmp_path):
    root = tmp_path / "weekly_auto_seed17"
    EcommerceSimulator(POPULATION_CONFIG).generate(
        n_customers=8, weeks=104, seed=17, coupon_assignment={"mode": "auto"},
    ).save(root / "dataset")
    materialize_features(root / "dataset", root / "features")
    check_real_publication(root)


def check_real_publication(root):
    inputs = _load(root)
    handoff, options = _handoff(root)
    send, _ = _policy(inputs, handoff, options)
    control, _ = _policy(inputs, handoff, options, send=False)
    result = evaluate_simulator_policy_value(inputs, send)
    paired = compare_simulator_policy_values(inputs, send, control)
    search = _search(root, inputs)
    log = pd.read_parquet(inputs.experiment_log)
    assert inputs.audit["sent"] == result.summary["matched_count"] == 4
    assert inputs.audit["customers"] == result.summary["population_count"] == 8
    assert result.summary["outcome_observed_count"] == 8
    assert paired.metrics["purchase_rate_28d"]["estimable"]
    assert search.report["evaluated_count"] == 2 and search.report["independent_observations"] == 0
    assert result.metrics["purchase_rate_28d"]["estimate"] == Fraction(int((log.treatment.eq(1) & ~log.factual_no_order).sum()), 4)
