"""Round-trip selected policy rules through the production planning and IPS APIs."""
from dataclasses import replace
from decimal import Decimal
import json
import math

import numpy as np
import pandas as pd
import pytest

from final_strategy.experiment_runner import _assign, _plan_arms, _prepare_common
from final_strategy.inputs import load_feature_store
from final_strategy.policy_candidates import CandidateSet
from final_strategy.policy_persistence import load_policy_candidate, save_policy_candidate
from final_strategy.policy_search import PolicyCandidate, run_policy_search
from final_strategy.policy_value import evaluate_policy_value
from final_strategy.segmentation import SegmentationConfig
from final_strategy.simulator_policy_value_inputs import search_simulator_weekly_fixed_log
from final_strategy.tests.test_experiment_runner import SPEC
from final_strategy.tests.test_policy_candidates import generate
from final_strategy.tests.test_policy_execution import fixture_inputs
from final_strategy.tests.test_policy_model import analyze, case
from final_strategy.tests.test_policy_search import _inputs
from final_strategy.tests.test_simulator_policy_value_inputs import _handoff, _load, publish_facts, T0
from final_strategy.tests.test_strategy_profiles import profiles
from final_strategy.validation import InputValidationError
from final_strategy.weekly_planning import build_strategy_decisions, validate_planning_output
from final_strategy.weekly_prediction_adapter import adapt_weekly_predictions


P0 = PolicyCandidate("P0", "fixture-v1", "Baseline", "synthetic")


def _round_trip(candidate, path):
    assert save_policy_candidate(candidate, path) == path
    restored = load_policy_candidate(path)
    canonical_rules = tuple(replace(rule, min_uplift=Decimal(str(rule.min_uplift)),
                                    send_delay=pd.Timedelta(rule.send_delay))
                            for rule in candidate.policies)
    assert restored == replace(candidate, policies=canonical_rules)
    assert restored.configuration_fingerprint() == candidate.configuration_fingerprint()
    assert len(restored.policies) == 12
    return restored


def test_baseline_and_strict_json(tmp_path):
    path = tmp_path / "policy.json"
    _round_trip(P0, path)
    document = json.loads(path.read_bytes())
    assert set(document) == {"format_version", "configuration", "configuration_fingerprint"}
    assert set(document["configuration"]) == {"policy_id", "version", "description", "source", "segmentation", "policies"}
    with pytest.raises(FileExistsError):
        save_policy_candidate(replace(P0, version="other"), path)
    assert load_policy_candidate(path) == P0


def test_phase_c_candidates(case, tmp_path):
    candidates = generate(analyze(case, cuts=(.1, .15, .2), churn_cuts=(.8,)))
    for number in range(1, 5):
        candidate = next(policy for policy in candidates.policies if policy.policy_id.startswith(f"P{number}-"))
        _round_trip(candidate, tmp_path / f"{candidate.policy_id}.json")


def test_human_profiles(profiles, tmp_path):
    for policy in profiles.policies:
        _round_trip(policy, tmp_path / f"{policy.policy_id}.json")


def test_precise_custom_threshold_and_delay(tmp_path):
    threshold = Decimal("0.12345678901234567890123456789012345678900")
    rule = replace(P0.policies[0], policy_id="custom-rule", version="v3", min_uplift=threshold,
                   allow_candidate=False, exclusion_reason="reviewed", send_delay=pd.Timedelta(weeks=1, nanoseconds=13))
    segmentation = SegmentationConfig(churn_threshold=np.float32(.6), uplift_threshold=np.float16(.2),
                                      high_clv_fraction=np.float32(.3))
    policy = replace(P0, policy_id="custom", source="정책 인계", segmentation=segmentation,
                     policies=(rule, *P0.policies[1:]))
    path = tmp_path / "policy.json"
    restored = _round_trip(policy, path)
    assert restored.policies[0].min_uplift.as_tuple() == threshold.as_tuple()
    assert restored.policies[0].send_delay.value == rule.send_delay.value
    assert type(restored.segmentation.high_clv_fraction) is np.float32
    stored_rule = json.loads(path.read_bytes())["configuration"]["policies"][0]
    assert stored_rule["min_uplift"] == str(threshold)



@pytest.mark.parametrize("scalar", [np.float32, np.float64, np.longdouble])
def test_numpy_threshold_equivalent_decimal_notation(tmp_path, scalar):
    policy = replace(P0, segmentation=SegmentationConfig(churn_threshold=scalar(".5")))
    path = save_policy_candidate(policy, tmp_path / "policy.json")
    document = json.loads(path.read_bytes())
    document["configuration"]["segmentation"]["churn_threshold"]["value"] = "5.000e-1"
    path.write_text(json.dumps(document), encoding="utf-8")

    restored = load_policy_candidate(path)
    assert restored == policy
    assert type(restored.segmentation.churn_threshold) is scalar
    assert restored.configuration_fingerprint() == policy.configuration_fingerprint()


def test_extended_threshold_requires_sufficient_local_precision(tmp_path):
    stored = "0.50000000000000000005"
    local = np.longdouble(stored)
    policy = replace(P0, segmentation=SegmentationConfig(churn_threshold=local))
    path = save_policy_candidate(policy, tmp_path / "policy.json")
    document = json.loads(path.read_bytes())
    document["configuration"]["segmentation"]["churn_threshold"]["value"] = stored
    path.write_text(json.dumps(document), encoding="utf-8")

    if Decimal(str(local)) != Decimal(stored):
        with pytest.raises(InputValidationError, match="precision loss"):
            load_policy_candidate(path)
    else:
        restored = load_policy_candidate(path)
        assert Decimal(str(restored.segmentation.churn_threshold)) == Decimal(stored)
        assert restored.configuration_fingerprint() == policy.configuration_fingerprint()


@pytest.mark.parametrize("threshold", [.1, Decimal(".1"), np.float32(".1"), np.float64(".1"), np.longdouble(".1")])
def test_restored_policy_preserves_churn_and_uplift_boundaries(tmp_path, threshold):
    policy = replace(
        P0,
        segmentation=SegmentationConfig(churn_threshold=np.longdouble(".5")),
        policies=tuple(replace(rule, min_uplift=threshold, allow_candidate=rule.segment_id.startswith("high__"))
                       for rule in P0.policies),
    )
    restored = _round_trip(policy, tmp_path / "policy.json")
    cases = [
        ("churn-below", math.nextafter(.5, 0), .2, 100),
        ("churn-equal", .5, .2, 100),
        ("churn-above", math.nextafter(.5, 1), .2, 100),
        ("uplift-below", .8, math.nextafter(.1, 0), 100),
        ("uplift-equal", .8, .1, 100),
        ("uplift-above", .8, math.nextafter(.1, 1), 100),
    ]
    original_run, restored_run = [
        run_policy_search(candidates=[profile], algorithm="greedy", **_inputs(cases)).runs["P0"]
        for profile in (policy, restored)
    ]
    pd.testing.assert_frame_equal(original_run.decisions, restored_run.decisions)
    for key in ("configuration_fingerprint", "decision_fingerprint", "total_expected_cost"):
        assert original_run.summary[key] == restored_run.summary[key]
    decisions = restored_run.decisions
    assert set(decisions.loc[decisions.budget_candidate, "customer_id"]) == {
        "churn-equal", "churn-above", "uplift-above",
    }
    assert len(decisions.loc[decisions.selected.eq(1)]) == 2


@pytest.mark.parametrize(("field", "value", "error"), [
    (("format_version",), True, "format_version"),
    (("format_version",), 2, "format_version"),
    (("configuration",), [], "policy configuration"),
    (("configuration", "version"), " ", "version"),
    (("configuration", "description"), None, "description"),
    (("configuration", "segmentation", "churn_threshold"), float("nan"), "churn_threshold"),
    (("configuration", "segmentation", "high_clv_fraction"), {"dtype": "float32", "value": []}, "NumPy threshold"),
    (("configuration", "policies", 0, "segment_id"), "unknown", "twelve segments"),
    (("configuration", "policies", 0, "allow_candidate"), 1, "candidate flag"),
    (("configuration", "policies", 0, "min_uplift"), "1.01", "uplift threshold"),
    (("configuration", "policies", 0, "min_uplift"), True, "min_uplift"),
    (("configuration", "policies", 0, "send_delay"), "-1d", "send_delay"),
    (("configuration", "policies", 0, "send_delay"), 3, "send_delay"),
    (("configuration", "policies", 0, "min_uplift"), ".1", "fingerprint mismatch"),
    (("configuration_fingerprint",), "a" * 64, "fingerprint mismatch"),
])
def test_invalid_policy_document(tmp_path, field, value, error):
    path = save_policy_candidate(P0, tmp_path / "policy.json")
    document = json.loads(path.read_bytes())
    parent = document
    for key in field[:-1]:
        parent = parent[key]
    parent[field[-1]] = value
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(InputValidationError, match=error):
        load_policy_candidate(path)


def test_missing_or_duplicate_fields_and_malformed_json(tmp_path):
    path = save_policy_candidate(P0, tmp_path / "policy.json")
    document = json.loads(path.read_bytes())
    del document["configuration"]["policies"][0]["send_delay"]
    path.write_text(json.dumps(document), encoding="utf-8")
    with pytest.raises(InputValidationError, match="segment policy fields"):
        load_policy_candidate(path)
    path.write_text('{"format_version": 1, "format_version": 1}', encoding="utf-8")
    with pytest.raises(InputValidationError, match="duplicate JSON field"):
        load_policy_candidate(path)
    path.write_text("{broken", encoding="utf-8")
    with pytest.raises(InputValidationError, match="invalid UTF-8 JSON"):
        load_policy_candidate(path)


def test_official_planning_new_population_and_ips(tmp_path):
    restored = _round_trip(P0, tmp_path / "policy.json")
    development = publish_facts(tmp_path / "dev", "development", T0)
    evaluation = publish_facts(tmp_path / "heldout", "evaluation", T0 + pd.Timedelta(weeks=1))
    handoff, options = _handoff(development)
    initial = build_strategy_decisions(handoff, **dict(options, profile=P0))
    replayed = build_strategy_decisions(handoff, **dict(options, profile=restored))
    validate_planning_output(initial)
    validate_planning_output(replayed)
    pd.testing.assert_frame_equal(initial.decision_audit, replayed.decision_audit)
    for key in ("configuration_fingerprint", "decision_fingerprint", "total_expected_cost", "selected_customer_count"):
        assert initial.budget_summary[key] == replayed.budget_summary[key]

    heldout, options = _handoff(evaluation, excluded=1)
    new = build_strategy_decisions(heldout, **dict(options, profile=restored))
    validate_planning_output(new)
    selected = new.decision_audit.loc[new.decision_audit.send.eq(1), "customer_id"]
    assert len(selected) and set(selected).isdisjoint(initial.identity.customer_id)
    assert new.budget_summary["configuration_fingerprint"] == initial.budget_summary["configuration_fingerprint"]
    assert new.budget_summary["decision_fingerprint"] != initial.budget_summary["decision_fingerprint"]
    assert new.budget_summary["dispatch_authorized"] is False

    source = _load(development)
    point = handoff.roster.iloc[0]
    _, options = _handoff(development)
    phase_a = {key: value for key, value in options.items() if key not in ("profile", "reporting")}
    run = run_policy_search(handoff.integrated, [restored], dataset_id=point.dataset_id,
                            as_of_at=point.as_of_at, **phase_a).runs["P0"]
    assert run.summary["decision_fingerprint"] == initial.budget_summary["decision_fingerprint"]
    assert run.summary["total_expected_cost"] == initial.budget_summary["total_expected_cost"]
    ips = evaluate_policy_value(run, source.experiment_log, evidence=source.evidence)
    report = search_simulator_weekly_fixed_log(
        source, CandidateSet((restored,), {}), handoff=handoff, method="exhaustive",
        seed=7, max_evaluations=1, planning_inputs=options,
    ).report
    value = report["results"]["P0"]["result"]
    assert value["metrics"] == ips.to_dict()["metrics"]
    assert value["summary"]["population_count"] == 4
    assert report["independent_observations"] == 0 and report["dispatch_authorized"] is False


@pytest.mark.parametrize("reserve_percentage", [None, 45])
def test_runner_consumes_restored_profile(tmp_path, reserve_percentage):
    profile = _round_trip(P0, tmp_path / "policy.json")
    publication = publish_facts(tmp_path / "fixture", "runner", T0)
    features = load_feature_store(publication / "features")
    history = pd.read_parquet(publication / "features/clv_weekly_inputs.parquet")
    # Extend the synthetic roster before scoring so all five arms are nonempty.
    extra = features.assign(customer_id="extra-" + features.customer_id, snapshot_id="extra-" + features.snapshot_id)
    extra_history = history.assign(customer_id="extra-" + history.customer_id)
    features = pd.concat([features, extra], ignore_index=True)
    history = pd.concat([history, extra_history], ignore_index=True)
    batches, options = fixture_inputs(features, history)
    handoff = adapt_weekly_predictions(features, **batches)
    options["profile"] = profile
    common = _prepare_common(handoff, options)
    assignments = _assign(handoff.roster.customer_id, SPEC, seed=7)
    _, arms, _, _ = _plan_arms(tmp_path, SPEC, handoff, features, assignments, options, common, Decimal("2"), 7,
                               reserve_percentage)
    for arm, summary in arms.items():
        official = Decimal(0) if arm == "A" else Decimal(2) * sum(value[0] == arm for value in assignments.values())
        assert Decimal(summary["budget"]) == official
        if reserve_percentage is not None:
            assert Decimal(summary["planning_budget"]) <= official * Decimal(".55")
            assert Decimal(summary["expected_cost"]) <= Decimal(summary["planning_budget"])
    for arm in ("D1", "D2"):
        assert arms[arm]["configuration_fingerprint"] == P0.configuration_fingerprint()
        assert arms[arm]["strategy_version"] == P0.version
        assert arms[arm]["accepted_for_planning"] is True
