"""Frozen v4 gates on small deterministic fixtures; no sealed source is opened."""
from collections import Counter
from copy import deepcopy
import csv
import hashlib
import importlib.util
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import pytest

from analysis.uplift import retention_decomposition, tianchi_events
from simulate.v4.simulator import canonical_response, population_response
from simulate.v4.simulator import initial_bank, population_calibration
from simulate.v4.simulator.persona_effect_calibration import q_payload_bytes
from test_persona_effect_calibration import paper_bank
from test_retention_decomposition import _bridge
from test_v4_population_initial_bank import capture


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts/calibrate_coupon_effect_v4.py"
    spec = importlib.util.spec_from_file_location("coupon_effect_v4_test", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def cli():
    return _module()


@pytest.fixture
def world(paper_bank):
    canonical = paper_bank["context"]["canonical_model"]
    original = deepcopy(canonical["coupon_effects"])
    yield paper_bank
    canonical["coupon_effects"] = original


def test_candidate_changes_only_offsets_and_keeps_frozen_q(cli, world, tmp_path):
    canonical = world["context"]["canonical_model"]
    candidate = cli.candidate_asset(canonical, [.75, 1.5], world["shopping"], world["gmm"])
    assert q_payload_bytes(candidate) == q_payload_bytes(canonical)
    assert candidate["coupon_effects"]["default_strength"] == 1.
    assert all(row == [.75, 1.5] for row in candidate["coupon_effects"]["persona_logit_offsets"].values())
    np.testing.assert_allclose(candidate["coupon_effects"]["component_logit_offsets"],
                              np.tile([.75, 1.5], (len(candidate["coupon_effects"]["component_logit_offsets"]), 1)),
                              atol=1e-12, rtol=0)
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(candidate))
    assert population_response.load_response(path, world["shopping"], world["gmm"]) == candidate
    varied = deepcopy(candidate)
    roles = varied["persona_transport"]["cluster_personas"]
    varied["coupon_effects"]["persona_logit_offsets"][roles[0]][0] += .1
    counts = np.asarray(varied["persona_transport"]["soft_customer_counts"])
    offsets = np.asarray([varied["coupon_effects"]["persona_logit_offsets"][role] for role in roles])
    varied["coupon_effects"]["component_logit_offsets"] = (counts / counts.sum(axis=1, keepdims=True) @ offsets).tolist()
    path.write_text(json.dumps(varied))
    with pytest.raises(ValueError, match="paper formula"):
        population_response.load_response(path, world["shopping"], world["gmm"])
    for strengths in ([-1, 1], [np.nan, 1], [[1, 1]]):
        with pytest.raises(ValueError):
            cli.candidate_asset(canonical, strengths, world["shopping"], world["gmm"])


def test_visit_cache_and_st_lc_shortcut_equal_real_brute_force(cli, world):
    entries = deepcopy(world["bank"])
    for entry, kind in zip(entries, ("P", "SD", "ST", "LC")):
        entry["state"]["canonical_type_response"]["canonical_type"] = kind
    calls = []

    def continuation(entry, parameters, arm, days):
        calls.append((entry["customer_id"], arm, days))
        return world["continuation"](entry, parameters, arm, days)

    evaluator = cli.PairedEvaluator(world["context"]["canonical_model"], entries, continuation,
                                    world["shopping"], world["gmm"])
    for strengths in ([0., 0.], [.6, .7]):
        result = evaluator.evaluate(strengths)
        differences, caps = [], Counter()
        for entry in entries:
            visit = world["continuation"](entry, None, "visit_only", days=29)
            receipt = world["continuation"](entry, None, "receipt", days=29)
            differences.append(evaluator._outcomes(receipt) - evaluator._outcomes(visit))
            for arm, value in (("visit_only", visit), ("receipt", receipt)):
                caps[arm] += sum(row["termination_reason"] == "max_events"
                                 for row in value["session_diagnostics"])
        differences = np.asarray(differences)
        np.testing.assert_array_equal(result["delta"], differences.mean(axis=0))
        np.testing.assert_allclose([result["persona_delta"][role] for role in evaluator.roles],
                                   evaluator.weights.T @ differences / evaluator.mass[:, None],
                                   atol=1e-15, rtol=0)
        for index, kind in enumerate(("P", "SD", "ST", "LC")):
            row = result["canonical_type_delta"][kind]
            values = row["delta"] if isinstance(row, dict) else row
            np.testing.assert_array_equal(values, differences[index])
        assert not differences[2:].any()
        assert result["session_caps"] == dict(caps)
    counts = Counter((uid, arm) for uid, arm, days in calls)
    assert all(days == 29 for uid, arm, days in calls)
    for entry in entries:
        assert counts[(entry["customer_id"], "visit_only")] == 1
        if entry["state"]["canonical_type_response"]["canonical_type"] in ("ST", "LC"):
            assert counts[(entry["customer_id"], "receipt")] == 1


@pytest.mark.parametrize("offset,expected", [
    (pd.Timedelta(0), 0), (pd.Timedelta(hours=23, minutes=59), 0),
    (pd.Timedelta(days=1), 1), (pd.Timedelta(days=28, hours=23, minutes=59), 1),
    (pd.Timedelta(days=29), 0),
])
def test_full_outcome_days_one_through_28(cli, offset, expected):
    at = pd.Timestamp("2024-01-01", tz="UTC")
    result = {"as_of_at": at, "outcome_end_at": at + pd.Timedelta(days=29),
              "local": {"sessions": [{"session_id": "ordinary", "started_at": at + offset}],
                        "events": [{"session_id": "ordinary", "event_at": at + offset,
                                    "event_type": "purchase"}]}}
    evaluator = object.__new__(cli.PairedEvaluator)
    np.testing.assert_array_equal(evaluator._outcomes(result), [expected, expected])


@pytest.mark.parametrize("arm", ["visit_only", "receipt"])
def test_receipt_visit_session_is_excluded_even_if_purchase_spills_to_day_one(cli, arm):
    at = pd.Timestamp("2024-01-01", tz="UTC")
    result = {"as_of_at": at, "outcome_end_at": at + pd.Timedelta(days=29),
              "received_session_id": "forced" if arm == "receipt" else None,
              "local": {"sessions": [{"session_id": "forced", "started_at": at}],
                        "events": [{"session_id": "forced", "event_at": at + pd.Timedelta(days=1),
                                    "event_type": "purchase"}]}}
    evaluator = object.__new__(cli.PairedEvaluator)
    np.testing.assert_array_equal(evaluator._outcomes(result), [0, 0])


def test_toy_paired_contrasts_are_monotone_in_each_strength(cli, world):
    canonical = world["context"]["canonical_model"]
    at = pd.Timestamp("2024-01-01", tz="UTC")
    entries = [{"actor": 0, "state": {"canonical_type_response": {"canonical_type": "P"}},
                "as_of_at": at, "threshold": threshold} for threshold in (.1, .3, .5, .7, .9)]

    def continuation(entry, parameters, arm, days):
        private = population_response.effect_response(canonical, "P", 0)
        offsets = canonical_response.response_offsets(private, [1] if arm == "receipt" else [])
        outcomes = [1 / (1 + np.exp(-offsets[key])) > entry["threshold"]
                    for key in ("purchase", "return")]
        local = {"events": [{"event_at": at + pd.Timedelta(days=1), "event_type": "purchase",
                             "event_id": "purchase", "session_id": "future"}] if outcomes[0] else [],
                 "sessions": [{"started_at": at + pd.Timedelta(days=1), "session_id": "future"}]
                 if outcomes[1] else [], "orders": [], "order_items": []}
        return {"local": local, "as_of_at": at, "outcome_end_at": at + pd.Timedelta(days=days),
                "session_diagnostics": []}

    evaluator = cli.PairedEvaluator(canonical, entries, continuation, world["shopping"], world["gmm"])
    values = [0., .2, 1., 2., 4.]
    deltas = np.asarray([evaluator.evaluate([value, value])["delta"] for value in values])
    assert (np.diff(deltas, axis=0) >= 0).all()
    assert (deltas[-1] > deltas[0]).all()


def test_solver_expands_bracket_and_stops_at_frozen_tolerance(cli):
    calls = []

    def evaluate(strengths):
        calls.append(np.asarray(strengths).copy())
        return {"delta": (np.asarray(strengths) / 40).tolist(), "seconds": .001}

    report = cli.solve(evaluate, [.1, .2], [.004, .004])
    assert report["status"] == "converged"
    assert report["sweeps_used"] <= 3
    np.testing.assert_array_less(np.abs(np.asarray(report["delta"]) - [.1, .2]), [.00100001, .00100001])
    assert {1., 2., 4.} <= {row[0] for row in calls}
    assert {1., 2., 4., 8.} <= {row[1] for row in calls}
    assert len(calls) <= 1 + 3 * 2 * 12
    initial = cli.solve(evaluate, [0., 0.], [.01, .01])
    assert initial["status"] == "converged" and len(initial["evaluations"]) == 1


def test_solver_stops_without_candidate_when_target_unreachable_at_32(cli):
    calls = []

    def evaluate(strengths):
        calls.append(np.asarray(strengths).copy())
        return {"delta": (np.asarray(strengths) / 40).tolist(), "seconds": .001}

    report = cli.solve(evaluate, [.9, .1], [.004, .004])
    assert report["status"] == "unreachable"
    assert calls[-1][0] == 32
    assert max(max(row) for row in calls) == 32
    assert len(calls) <= 12


def test_holdout_refuses_before_freeze_and_after_open_or_report(cli, tmp_path, monkeypatch):
    output = tmp_path / "run"
    output.mkdir()
    monkeypatch.setattr(cli, "load_protocol", lambda output: {})
    with pytest.raises((ValueError, FileNotFoundError)):
        cli.run_holdout(output, {})
    assert not (output / "holdout_opened.json").exists()
    for name in ("holdout_opened.json", "holdout_report.json"):
        path = output / name
        path.write_text("{}")
        with pytest.raises((ValueError, FileExistsError), match="(?i)(overwrite|rerun|already|preserve)"):
            cli.run_holdout(output, {})
        path.unlink()


def test_holdout_refuses_changed_frozen_inputs_before_open(cli, tmp_path, monkeypatch):
    output = tmp_path / "run"
    output.mkdir()
    monkeypatch.setattr(cli, "load_protocol", lambda output: {})
    monkeypatch.setattr(cli, "versions", lambda: {"synthetic": "1"})
    monkeypatch.setattr(cli, "freeze_files", lambda output, protocol: {"code.py": "changed"})
    candidate = output / "candidate_canonical.json"
    candidate.write_text("{}")
    cli.write_new(output / "calibration_frozen.json", {
        "protocol_sha256": cli.PROTOCOL_SHA256, "candidate_sha256": cli.sha(candidate),
        "bank_sha256": cli.BANK_SHA256, "versions": {"synthetic": "1"},
        "file_sha256": {"code.py": "original"}})
    with pytest.raises(ValueError, match="changed"):
        cli.run_holdout(output, {})
    assert not (output / "holdout_opened.json").exists()


def test_user_range_guard_filters_before_outcome_parsing_and_never_escapes(tmp_path, monkeypatch):
    def user_for(byte):
        return str(next(uid for uid in range(100000)
                        if hashlib.sha256(f"193:{uid}".encode()).digest()[0] == byte))

    selected = {user_for(153), user_for(204)}
    rejected = {user_for(byte) for byte in (0, 152, 205, 255)}
    path = tmp_path / "synthetic.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["User_id", "Action", "Coupon_id", "Date_received", "Date"])
        writer.writeheader()
        for uid in selected | rejected:
            writer.writerow({"User_id": uid, "Action": 1, "Coupon_id": "12",
                             "Date_received": "20160207", "Date": "20160208" if uid in selected else "BAD_DATE"})
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    for interval in ((0, 153), (153, 206), (0, 256), (153, 205)):
        with pytest.raises(ValueError):
            tianchi_events.read_tianchi_events(path, digest, user_byte_range=interval)
    token = tianchi_events._COUPON_EFFECT_V4_HOLDOUT
    monkeypatch.setattr(tianchi_events, "_require_holdout_authorization", lambda actual: None)
    behavior, receipts, report = tianchi_events.read_tianchi_events(
        path, digest, chunksize=1, user_byte_range=(153, 205), _holdout_token=token)
    assert set(behavior.user_id) == selected == set(receipts.user_id)
    assert all(153 <= hashlib.sha256(f"193:{uid}".encode()).digest()[0] < 205 for uid in behavior.user_id)
    rows = retention_decomposition.build_rows(behavior, receipts, _bridge(),
        unit="amended", _holdout_token=token)
    assert set(rows.user_id) == selected
    escaped = behavior.copy()
    escaped.loc[escaped.index[0], "user_id"] = next(iter(rejected))
    with pytest.raises(ValueError):
        retention_decomposition.build_rows(escaped, receipts, _bridge(), unit="amended", _holdout_token=token)


@pytest.mark.parametrize("name,blocked", [
    *((name, False) for name in sorted(initial_bank.POST_RECEIPT_OUTPUT_MODULES)),
    ("simulator/item_choice.py", True), ("simulator/population_profiles.py", True), ("irl/fit_visit_timing.py", True),
])
def test_bank_allows_only_post_receipt_output_modules_to_change(capture, monkeypatch, name, blocked):
    """Output/validation modules run after the captured no-coupon prefix; prefix physics stays bound."""
    descriptor, kwargs, world = capture
    path = Path(descriptor["path"])
    payload = pickle.loads(path.read_bytes())
    payload["context"]["calibration_world"]["runtime_sha256"][name] = "captured"
    path.write_bytes(pickle.dumps(payload, protocol=5))
    descriptor = {**descriptor, "sha256": initial_bank.file_sha(path)}
    current = deepcopy(world)
    current["runtime_sha256"][name] = "edited-current"
    monkeypatch.setattr(population_calibration, "calibration_world", lambda config: deepcopy(current))
    if blocked:
        with pytest.raises(ValueError, match="upstream/past"):
            initial_bank.load_initial_bank(descriptor, **kwargs)
    else:
        assert len(initial_bank.load_initial_bank(descriptor, **kwargs)[0]) == 1


@pytest.mark.parametrize("before,after", [
    ('action = actions[int(rng.choice(len(actions), p=p / p.sum()))]',
     'action = actions[int(rng.choice(len(actions), p=np.roll(p, 1) / p.sum()))]'),
    ('return values[int(rng.integers(len(values)))]', 'return values[0]'),
    ('run_session(uid, profile, state, local, when, upper, treatment,',
     'run_session(uid, profile, state, local, when, upper, False,'),
])
def test_reviewed_receipt_session_extraction_pins_helper_rng_and_natural_call(tmp_path, before, after):
    root = Path(__file__).resolve().parents[1]
    original = root / "artifacts/population_coupon_calibration_20261130/bank_capture_v1/execution_source/engine.py"
    current = root / "src/simulate/v4/simulator/engine.py"
    assert initial_bank.past_kernel_sha(original) != initial_bank.past_kernel_sha(current)
    assert initial_bank.past_compatible(original, current)
    code = current.read_text()
    assert code.count(before) == 1
    changed = tmp_path / "engine.py"
    changed.write_text(code.replace(before, after))
    assert initial_bank.past_kernel_sha(changed) != initial_bank.past_kernel_sha(current)
    assert not initial_bank.past_compatible(original, changed)
    assert not initial_bank.past_compatible(current, changed)
