"""Frozen paper calibration contracts on small fixtures; no holdout or full bank."""
from collections import Counter
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulate.v4.simulator import canonical_response, population_response
from simulate.v4.simulator.persona_effect_calibration import q_payload_bytes
from test_persona_effect_calibration import paper_bank


ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_SHA256 = "39b6e9bee6be3a63a1666f8306adfceecd2a73807fdc12948886dd0ba560c665"


@pytest.fixture
def cli():
    path = ROOT / "scripts/calibrate_coupon_effect_v5.py"
    spec = importlib.util.spec_from_file_location("coupon_effect_v5_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def world(paper_bank, cli):
    canonical = paper_bank["context"]["canonical_model"]
    original = deepcopy(canonical["coupon_effects"])
    # The frozen pre-install paper baseline, wherever it currently lives.
    canonical["coupon_effects"] = json.loads(cli.baseline_path().read_text())["coupon_effects"]
    try:
        yield paper_bank
    finally:
        canonical["coupon_effects"] = original


def test_frozen_protocol_sha_and_refusal_before_reading_inputs(cli, tmp_path):
    path = ROOT / "artifacts/coupon_effect_v5_paper_20261201/protocol.json"
    assert hashlib.sha256(path.read_bytes()).hexdigest() == PROTOCOL_SHA256 == cli.PROTOCOL_SHA256
    assert cli.load_protocol(path.parent)["status"] == "frozen_before_calibration"
    (tmp_path / "protocol.json").write_text("{}\n")
    with pytest.raises(ValueError, match="(?i)protocol.*sha"):
        cli.load_protocol(tmp_path)


def test_m4_reproduces_baseline_offsets_and_runtime_for_every_type(cli, world, tmp_path):
    baseline = deepcopy(world["context"]["canonical_model"])
    candidate = cli.candidate_asset(baseline, [4., 4., 4.], world["shopping"], world["gmm"])
    assert q_payload_bytes(candidate) == q_payload_bytes(baseline)
    assert candidate["coupon_effects"]["default_strength"] == 1.
    assert candidate["coupon_effects"]["strength_status"] == "coupon_effect_v5_paper_calibrated_candidate"
    assert set(candidate["coupon_effects"]) == set(baseline["coupon_effects"]) | {"calibration_protocol_sha256"}
    np.testing.assert_allclose(candidate["coupon_effects"]["component_logit_offsets"],
                               4 * np.asarray(baseline["coupon_effects"]["component_logit_offsets"]),
                               rtol=0, atol=1e-12)
    for role, row in baseline["coupon_effects"]["persona_logit_offsets"].items():
        np.testing.assert_array_equal(candidate["coupon_effects"]["persona_logit_offsets"][role], 4 * np.asarray(row))
    for actor in range(len(baseline["persona_transport"]["soft_customer_counts"])):
        for kind in population_response.TYPES:
            for ages in ([], [0], [7], [14, 28], [35]):
                before = canonical_response.response_offsets(population_response.effect_response(baseline, kind, actor), ages)
                after = canonical_response.response_offsets(population_response.effect_response(candidate, kind, actor), ages)
                assert before == after
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(candidate))
    assert population_response.load_response(path, world["shopping"], world["gmm"]) == candidate


@pytest.mark.parametrize("change", ["unshared", "negative", "above_bracket", "not_proportional", "component"])
def test_runtime_validator_rejects_invalid_v5_rows(cli, world, tmp_path, change):
    candidate = cli.candidate_asset(world["context"]["canonical_model"], [2., 3., 4.], world["shopping"], world["gmm"])
    rows = candidate["coupon_effects"]["persona_logit_offsets"]
    if change == "unshared":
        rows["P2"] = (np.asarray(rows["P2"]) * .5).tolist()
    elif change == "negative":
        rows["P1"] = (-np.asarray(rows["P1"])).tolist()
    elif change == "above_bracket":
        rows["P1"] = (np.asarray(rows["P1"]) * 5).tolist()
    elif change == "not_proportional":
        rows["P1"][1] += .01
    roles = candidate["persona_transport"]["cluster_personas"]
    counts = np.asarray(candidate["persona_transport"]["soft_customer_counts"])
    candidate["coupon_effects"]["component_logit_offsets"] = (
        counts / counts.sum(axis=1, keepdims=True) @ np.asarray([rows[role] for role in roles])).tolist()
    if change == "component":
        candidate["coupon_effects"]["component_logit_offsets"][0][0] += .01
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="paper formula"):
        population_response.load_response(path, world["shopping"], world["gmm"])


def test_candidate_rejects_changed_q_and_invalid_multipliers(cli, world, tmp_path):
    baseline = deepcopy(world["context"]["canonical_model"])
    baseline["weights"][0][0] += .001
    baseline["weights"][0][1] -= .001
    with pytest.raises((ValueError, AssertionError), match="(?i)(frozen|q|baseline)"):
        cli.candidate_asset(baseline, [4., 4., 4.], world["shopping"], world["gmm"])
    candidate = cli.candidate_asset(world["context"]["canonical_model"], [4., 4., 4.], world["shopping"], world["gmm"])
    candidate["weights"] = baseline["weights"]
    path = tmp_path / "changed-q.json"
    path.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="(?i)(frozen|q|baseline)"):
        population_response.load_response(path, world["shopping"], world["gmm"])
    candidate["weights"] = deepcopy(world["context"]["canonical_model"]["weights"])
    del candidate["personas"]["P1"]
    path.write_text(json.dumps(candidate))
    with pytest.raises(ValueError, match="(?i)(frozen|q|baseline)"):
        population_response.load_response(path, world["shopping"], world["gmm"])
    for values in ([-1, 0, 0], [0, 8.01, 0], [0, np.nan, 0], [1, 2], [[1, 2, 3]]):
        with pytest.raises(ValueError):
            cli.candidate_asset(world["context"]["canonical_model"], values, world["shopping"], world["gmm"])


def test_group_target_estimate_and_weighted_paired_se(cli):
    roles = ["P1", "P0", "P3", "P2"]
    weights = np.asarray([[.5, .2, .2, .1], [.1, .3, .2, .4], [.2, .1, .6, .1]])
    differences = np.asarray([1., -1., 0.])
    targets = {"P1": .06, "P0": .10, "P3": .12, "P2": .08}
    result = cli.group_statistics(weights, roles, differences, targets)
    grouped = np.column_stack((weights[:, 0], weights[:, 2], weights[:, 1] + weights[:, 3]))
    mass = grouped.sum(axis=0)
    delta = grouped.T @ differences / mass
    se = np.sqrt(((grouped * (differences[:, None] - delta)) ** 2).sum(axis=0)) / mass
    persona_mass = weights.sum(axis=0)
    target = [.06, .12, (persona_mass[1] * .10 + persona_mass[3] * .08) / (persona_mass[1] + persona_mass[3])]
    np.testing.assert_allclose(result["delta"], delta, rtol=0, atol=1e-15)
    np.testing.assert_allclose(result["se"], se, rtol=0, atol=1e-15)
    np.testing.assert_allclose(result["target"], target, rtol=0, atol=1e-15)
    np.testing.assert_allclose(result["group_mass"], mass, rtol=0, atol=1e-15)


def test_solver_converges_starts_at_four_and_freezes_first_se(cli):
    calls = []

    def evaluate(m):
        calls.append(tuple(m))
        return {"delta": (m / 40).tolist(), "se": ([.004] * 3 if len(calls) == 1 else [4.] * 3), "seconds": .001}

    result = cli.solve(evaluate, [.025, .075, .125])
    assert calls[0] == (4., 4., 4.)
    assert result["status"] == "converged"
    np.testing.assert_array_equal(result["m"], [1., 3., 5.])
    np.testing.assert_array_equal(result["se"], [.004] * 3)
    np.testing.assert_array_equal(result["tolerance"], [.001] * 3)
    assert result["sweeps_used"] <= 3
    assert all(row["new_evaluations"] <= 12 for row in result["coordinates"])
    assert len(calls) == len(set(calls)) == len(result["evaluations"])


def test_solver_bound_hits_continue_and_finish_not_converged(cli):
    def evaluate(m):
        return {"delta": (m / 40).tolist(), "se": [.004] * 3, "seconds": .001}

    result = cli.solve(evaluate, [.30, .05, -.1])
    assert result["status"] == "not_converged"
    np.testing.assert_array_equal(result["m"], [8., 2., 0.])
    assert result["sweeps_used"] == 3
    assert all(0 <= value <= 8 for row in result["evaluations"] for value in row["m"])


def test_solver_ties_choose_lower_and_cached_points_are_free(cli):
    calls = []

    def evaluate(m):
        calls.append(tuple(m))
        return {"delta": (m >= 3).astype(float).tolist(), "se": [.001] * 3, "seconds": .001}

    result = cli.solve(evaluate, [.5] * 3)
    assert result["status"] == "not_converged"
    assert result["m"] == [0., 0., 0.]
    assert len(calls) == len(set(calls)) <= 1 + 3 * 3 * 12
    assert all(row["new_evaluations"] <= 12 for row in result["coordinates"])
    # Revisited slices pass all cached bisection points before spending 12 new calls.
    assert all(row["new_evaluations"] == 12 for row in result["coordinates"])


@pytest.mark.parametrize("offset,expected", [
    (-pd.Timedelta(nanoseconds=1), 0), (pd.Timedelta(0), 1),
    (pd.Timedelta(days=14) - pd.Timedelta(nanoseconds=1), 1),
    (pd.Timedelta(days=14), 0),
])
def test_purchase_window_includes_receipt_session_and_excludes_14d(cli, offset, expected):
    at = pd.Timestamp("2024-01-01", tz="UTC")
    result = {"as_of_at": at, "received_session_id": "receipt",
              "local": {"sessions": [{"session_id": "receipt", "started_at": at, "ended_at": at + pd.Timedelta(hours=1)}],
                        "events": [{"session_id": "receipt", "event_at": at + offset, "event_type": "purchase"}]}}
    outcome = object.__new__(cli.PairedEvaluator)._outcomes(result)
    np.testing.assert_array_equal(outcome[:2], [expected, expected])


@pytest.mark.parametrize("offset,expected", [
    (pd.Timedelta(minutes=30), 0), (pd.Timedelta(hours=1), 0),
    (pd.Timedelta(hours=1, nanoseconds=1), 1),
    (pd.Timedelta(days=14), 0),
])
def test_return_requires_new_session_start_strictly_after_receipt_ends(cli, offset, expected):
    at = pd.Timestamp("2024-01-01", tz="UTC")
    result = {"as_of_at": at, "received_session_id": "receipt",
              "local": {"sessions": [{"session_id": "receipt", "started_at": at, "ended_at": at + pd.Timedelta(hours=1)},
                                     {"session_id": "next", "started_at": at + offset, "ended_at": at + offset}],
                        "events": []}}
    assert object.__new__(cli.PairedEvaluator)._outcomes(result)[2] == expected


@pytest.mark.parametrize("days", [14, 28])
@pytest.mark.parametrize("boundary,expected", [
    ("receipt_end", 0), ("receipt_end_plus_ns", 1),
    ("horizon_minus_ns", 1), ("horizon", 0),
])
def test_cached_return_record_preserves_nanosecond_boundaries(cli, days, boundary, expected):
    cutoff = pd.Timedelta(hours=1).value
    horizon = pd.Timedelta(days=days).value
    elapsed = {"receipt_end": cutoff, "receipt_end_plus_ns": cutoff + 1,
               "horizon_minus_ns": horizon - 1, "horizon": horizon}[boundary]
    assert cli.PairedEvaluator._return_record(
        {"session_start_ns": [elapsed]}, {"receipt_end_ns": cutoff}, days) == expected


def test_st_lc_receipts_reused_and_controls_run_once(cli, world):
    canonical = world["context"]["canonical_model"]
    at = pd.Timestamp("2024-01-01", tz="UTC")
    entries = []
    for index, kind in enumerate(("P", "SD", "ST", "ST", "LC", "LC")):
        entry = deepcopy(world["bank"][index % len(world["bank"])])
        entry["customer_id"] = str(index)
        entry["as_of_at"] = at
        entry["state"]["canonical_type_response"]["canonical_type"] = kind
        entries.append(entry)
    calls = []

    def continuation(entry, parameters, arm, days):
        calls.append((entry["customer_id"], arm, days))
        kind = entry["state"]["canonical_type_response"]["canonical_type"]
        response = population_response.effect_response(canonical, kind, entry["actor"])
        offsets = canonical_response.response_offsets(response, [0] if arm == "receipt" else [])
        purchased = arm == "receipt" and (kind in ("ST", "LC") or offsets["purchase"] > 1)
        sessions = [{"session_id": "next", "started_at": at + pd.Timedelta(days=2), "ended_at": at + pd.Timedelta(days=2, hours=1)}]
        if arm == "receipt":
            sessions.insert(0, {"session_id": "receipt", "started_at": at, "ended_at": at + pd.Timedelta(hours=1)})
        return {"as_of_at": at, "outcome_end_at": at + pd.Timedelta(days=days),
                "received_session_id": "receipt" if arm == "receipt" else None,
                "local": {"sessions": sessions, "events": [{"event_at": at, "event_type": "purchase", "session_id": "receipt"}] if purchased else [],
                          "orders": [], "order_items": []}, "session_diagnostics": [],
                "source_rng_state": {"draw": entry["customer_id"]}, "review_rng_state": {"draw": entry["customer_id"]}}

    evaluator = cli.PairedEvaluator(canonical, entries, continuation, world["shopping"], world["gmm"])
    reports = [evaluator.evaluate(m) for m in ([4., 4., 4.], [0., 0., 0.], [2., 2., 2.])]
    counts = Counter((uid, arm) for uid, arm, days in calls)
    assert all(days == 15 for uid, arm, days in calls)
    assert len({row["control_sha256"] for row in reports}) == 1
    for index, entry in enumerate(entries):
        assert counts[(entry["customer_id"], "control")] == 1
        expected = 2 if index >= 2 else 3
        assert counts[(entry["customer_id"], "receipt")] == expected
    for m, report in zip(([4., 4., 4.], [0., 0., 0.], [2., 2., 2.]), reports):
        canonical["coupon_effects"] = cli.candidate_asset(canonical, m, world["shopping"], world["gmm"])["coupon_effects"]
        differences = []
        for entry in entries:
            control = continuation(entry, None, "control", days=15)
            receipt = continuation(entry, None, "receipt", days=15)
            differences.append(evaluator._outcomes(receipt)[0] - evaluator._outcomes(control)[0])
        targets = {role: canonical["personas"][role]["target_probabilities"][1] - canonical["personas"][role]["target_probabilities"][2]
                   for role in evaluator.roles}
        expected = cli.group_statistics(evaluator.weights, evaluator.roles, np.asarray(differences), targets)
        np.testing.assert_array_equal(report["delta"], expected["delta"])
        assert report["session_caps"] == {"control": 0, "receipt": 0}


@pytest.mark.parametrize("name", [
    "calibration_started.json", "evaluations.jsonl", "calibration_report.json",
    "candidate_canonical.json", "calibration_frozen.json",
])
def test_calibration_never_overwrites_any_existing_output(cli, tmp_path, name):
    existing = tmp_path / name
    existing.write_text("preserve this WIP\n")
    with pytest.raises(FileExistsError, match="overwrite/rerun"):
        cli.run_calibrate(tmp_path, {})
    assert existing.read_text() == "preserve this WIP\n"
    assert list(tmp_path.iterdir()) == [existing]


@pytest.mark.parametrize("failure", ["timeout", "code_changed", "setup"])
def test_failed_calibration_records_failure_and_never_writes_candidate(cli, tmp_path, monkeypatch, failure):
    protocol = json.loads((ROOT / "artifacts/coupon_effect_v5_paper_20261201/protocol.json").read_text())
    monkeypatch.setattr(cli, "versions", lambda: {"synthetic": "1"})
    hash_calls = []

    def hashes(output, actual_protocol):
        hash_calls.append(True)
        return {"code.py": "changed" if failure == "code_changed" and len(hash_calls) > 1 else "original"}

    monkeypatch.setattr(cli, "input_hashes", hashes)

    class FakeEvaluator:
        weights = np.asarray([[.25, .25, .25, .25]])
        roles = ["P1", "P0", "P3", "P2"]
        bank = [{}]

        @classmethod
        def from_protocol(cls, actual_protocol):
            if failure == "setup":
                raise ValueError("synthetic setup failure")
            return cls()

        def evaluate(self, m):
            return {"delta": [0.] * 3, "se": [.01] * 3,
                    "seconds": 601. if failure == "timeout" else .001}

    monkeypatch.setattr(cli, "PairedEvaluator", FakeEvaluator)
    result = cli.run_calibrate(tmp_path, protocol)
    assert result["status"] == "failed"
    report = json.loads((tmp_path / "calibration_report.json").read_text())
    assert report["status"] == "failed"
    assert not report["gates"]["completed_without_error"]
    assert not (tmp_path / "candidate_canonical.json").exists()
    assert not (tmp_path / "calibration_frozen.json").exists()
    rows = [json.loads(line) for line in (tmp_path / "evaluations.jsonl").read_text().splitlines()]
    if failure == "setup":
        assert "setup failure" in report["error"] and not rows
    else:
        assert rows[-1]["status"] == "failed"
        assert ("600 seconds" if failure == "timeout" else "changed during calibration") in report["error"]


def test_evaluation_deadline_always_restores_signal_handler(cli, monkeypatch):
    calls = []
    sentinel = object()

    def handler(sig, fn):
        calls.append(("handler", sig, fn))
        return sentinel

    monkeypatch.setattr(cli.signal, "signal", handler)
    monkeypatch.setattr(cli.signal, "setitimer", lambda timer, seconds: calls.append(("timer", seconds)))
    with pytest.raises(ValueError, match="synthetic"):
        cli.timed_evaluation(lambda: (_ for _ in ()).throw(ValueError("synthetic")))
    assert ("timer", 600) in calls and ("timer", 0) in calls
    assert calls[-1] == ("handler", cli.signal.SIGALRM, sentinel)


def test_actual_final_29d_diagnostics_preserve_15d_purchase_prefix(cli, world):
    calls = []

    def continuation(entry, parameters, arm, days):
        calls.append((arm, days))
        return world["continuation"](entry, parameters, arm, days)

    evaluator = cli.PairedEvaluator(world["context"]["canonical_model"], world["bank"], continuation,
                                    world["shopping"], world["gmm"])
    m = [4., 4., 4.]
    primary = evaluator.evaluate(m)
    assert all(days == 15 for arm, days in calls)
    calls.clear()
    final = evaluator.final_diagnostics(m, primary)
    assert Counter(calls) == {("control", 29): len(world["bank"]), ("receipt", 29): len(world["bank"])}
    assert final["purchase_difference_sha256"] == primary["purchase_difference_sha256"]
    assert final["control_purchase_sha256"] == primary["control_purchase_sha256"]
    np.testing.assert_array_equal(final["delta"], primary["delta"])
    assert final["return_any_28d"]["control"] >= final["return_any_14d"]["control"]
    assert final["return_any_28d"]["receipt"] >= final["return_any_14d"]["receipt"]
