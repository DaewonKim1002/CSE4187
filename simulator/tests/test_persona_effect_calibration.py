"""Small fixed-seed fixtures cover receipt visits and the frozen calibration caller."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulate.v4.configuration import POPULATION_CONFIG, load_config
from simulate.v4.simulator import canonical_response, population_response
from simulate.v4.simulator.engine import EcommerceSimulator
from simulate.v4.simulator.persona_effect_calibration import (
    PairedEvaluator, _BankCaptured, candidate_asset, q_payload_bytes,
)
from test_v4_population_initial_bank import capture


@pytest.fixture(scope="module")
def paper_bank():
    config = load_config(POPULATION_CONFIG)
    config["source_simulation"].pop("coupon_effect_model_path", None)
    settings = config["source_simulation"]
    shopping, gmm = [json.loads(Path(settings[key]).read_text())
                     for key in ("model_path", "reward_gmm_model_path")]
    captured = {}

    def capture(entries, continuation, context):
        captured.update(bank=entries, continuation=continuation, context=context)
        raise _BankCaptured

    with pytest.raises(_BankCaptured):
        EcommerceSimulator(config).generate(n_customers=4, weeks=104, seed=42,
            coupon_assignment={"mode": "none"}, _initial_bank_callback=capture)
    captured.update(shopping=shopping, gmm=gmm)
    return captured


def test_candidate_keeps_q_bytes_and_runtime_accepts_exact_transport(paper_bank, tmp_path):
    original = deepcopy(paper_bank["context"]["canonical_model"])
    strength = np.arange(8, dtype=float).reshape(4, 2) / 5
    candidate = candidate_asset(original, strength, paper_bank["shopping"], paper_bank["gmm"])
    assert q_payload_bytes(original) == q_payload_bytes(candidate)
    assert original["coupon_effects"] != candidate["coupon_effects"]
    path = tmp_path / "candidate.json"
    path.write_text(json.dumps(candidate))
    assert population_response.load_response(path, paper_bank["shopping"], paper_bank["gmm"]) == candidate
    counts = np.asarray(original["persona_transport"]["soft_customer_counts"])
    for actor in range(len(counts)):
        expected = counts[actor] @ strength / counts[actor].sum()
        for kind, sign in (("P", 1), ("SD", -1), ("ST", 0), ("LC", 0)):
            private = population_response.effect_response(candidate, kind, actor)
            assert private["strength"] == 1.
            for age in (0, 7, 14, 21, 28, 35):
                actual = canonical_response.response_offsets(private, [age])
                np.testing.assert_allclose([actual["purchase"], actual["return"]],
                                          sign * expected * max(0, 1 - age // 7 / 5), atol=1e-12, rtol=0)
    broken = deepcopy(candidate)
    broken["coupon_effects"]["component_logit_offsets"][0][0] += .01
    path.write_text(json.dumps(broken))
    with pytest.raises(ValueError, match="paper formula"):
        population_response.load_response(path, paper_bank["shopping"], paper_bank["gmm"])
    for invalid in (np.full((4, 2), -1.), np.full((4, 2), np.nan), np.ones((2, 4))):
        with pytest.raises(ValueError, match="strengths"):
            candidate_asset(original, invalid, paper_bank["shopping"], paper_bank["gmm"])


def test_zero_strength_matches_visit_only_and_records_legacy_control_contrast(paper_bank):
    canonical = paper_bank["context"]["canonical_model"]
    evaluator = PairedEvaluator(canonical, paper_bank["bank"], paper_bank["continuation"],
                                paper_bank["shopping"], paper_bank["gmm"])
    before = q_payload_bytes(canonical)
    report = evaluator.evaluate(np.zeros((4, 2)))
    assert q_payload_bytes(canonical) == before
    baseline, visits = [], []
    for entry in evaluator.bank:
        untreated = evaluator.continuation(entry, None, "control", days=28)
        control = evaluator.continuation(entry, None, "visit_only", days=28)
        receipt = evaluator.continuation(entry, None, "receipt", days=28)
        baseline.append(evaluator._outcomes(untreated))
        visits.append(evaluator._outcomes(control))
        assert evaluator.pairs._sha(evaluator.pairs._gross_path(control["local"])) == evaluator.pairs._sha(
            evaluator.pairs._gross_path(receipt["local"]))
        assert control["source_rng_state"] == receipt["source_rng_state"]
        assert control["review_rng_state"] == receipt["review_rng_state"]
    # The frozen calibration producer still measures receipt-control; R1-R3
    # add visits even when the coupon behavioral strength is zero.
    expected = evaluator.weights.T @ (np.asarray(visits)-np.asarray(baseline)) / evaluator.mass[:, None]
    np.testing.assert_array_equal(report["delta"], expected)
    assert (expected[:, 1] > 0).all()


def test_st_lc_actual_paths_are_identical_with_nonzero_persona_strengths(paper_bank):
    canonical = paper_bank["context"]["canonical_model"]
    candidate = candidate_asset(canonical, np.full((4, 2), 2.), paper_bank["shopping"], paper_bank["gmm"])
    canonical["coupon_effects"] = candidate["coupon_effects"]
    pairs = PairedEvaluator(canonical, paper_bank["bank"], paper_bank["continuation"],
                             paper_bank["shopping"], paper_bank["gmm"]).pairs
    for kind in ("ST", "LC"):
        entry = deepcopy(paper_bank["bank"][0])
        entry["state"]["canonical_type_response"]["canonical_type"] = kind
        control = paper_bank["continuation"](entry, None, "visit_only", days=28)
        receipt = paper_bank["continuation"](entry, None, 1, days=28)
        assert pairs._sha(pairs._gross_path(control["local"])) == pairs._sha(pairs._gross_path(receipt["local"]))
        for name in ("source_rng_state", "review_rng_state"):
            assert control[name] == receipt[name]


def test_actual_continuation_refreshes_offsets_from_candidate_model(paper_bank):
    canonical = paper_bank["context"]["canonical_model"]
    strength = np.arange(8, dtype=float).reshape(4, 2) / 10
    candidate = candidate_asset(canonical, strength, paper_bank["shopping"], paper_bank["gmm"])
    canonical["coupon_effects"] = candidate["coupon_effects"]
    entry = deepcopy(paper_bank["bank"][0])
    entry["state"]["canonical_type_response"]["canonical_type"] = "P"
    result = paper_bank["continuation"](entry, None, 1, days=28)
    expected = population_response.effect_response(candidate, "P", entry["actor"])
    assert all(result["state"]["canonical_type_response"][key] == value for key, value in expected.items())
    for key in ("canonical_type", "canonical_probabilities", "latent_coefficients"):
        assert result["state"]["canonical_type_response"][key] == entry["state"]["canonical_type_response"][key]


def test_toy_paired_contrasts_are_monotone(paper_bank):
    canonical = deepcopy(paper_bank["context"]["canonical_model"])
    at = pd.Timestamp("2024-01-01T00:00:00Z")
    actor = 0
    bank = [{"actor": actor, "state": {"canonical_type_response": {"canonical_type": "P"}},
             "as_of_at": at, "threshold": threshold} for threshold in (.1, .3, .5, .7, .9)]

    def continuation(entry, parameters, treatment, days):
        private = population_response.effect_response(canonical, "P", actor)
        offsets = canonical_response.response_offsets(private, [0] if treatment else [])
        outcomes = [1 / (1 + np.exp(-offsets[key])) > entry["threshold"] for key in ("purchase", "return")]
        local = {"events": ([{"event_at": at, "event_type": "purchase", "event_id": "purchase"}] if outcomes[0] else []),
                 "sessions": ([{"started_at": at}] if outcomes[1] else []), "orders": [], "order_items": []}
        return {"local": local, "as_of_at": at, "outcome_end_at": at + pd.Timedelta(days=days),
                "session_diagnostics": []}

    evaluator = PairedEvaluator(canonical, bank, continuation, paper_bank["shopping"], paper_bank["gmm"])
    deltas = np.asarray([evaluator.evaluate(np.full((4, 2), value))["delta"] for value in (0., .2, 1., 2., 4.)])
    assert (np.diff(deltas, axis=0) >= 0).all()
    assert (deltas[-1] > deltas[0]).all()


def test_bank_allows_new_calibration_orchestration_but_still_rejects_new_past_code(capture, monkeypatch):
    from simulate.v4.simulator import initial_bank, population_calibration
    descriptor, kwargs, world = capture
    current = deepcopy(world)
    current["runtime_sha256"]["simulator/persona_effect_calibration.py"] = "new-orchestration"
    monkeypatch.setattr(population_calibration, "calibration_world", lambda config: current)
    assert len(initial_bank.load_initial_bank(descriptor, **kwargs)[0]) == 1
    current["runtime_sha256"]["irl/new_past_model.py"] = "new-past-law"
    with pytest.raises(ValueError, match="upstream/past"):
        initial_bank.load_initial_bank(descriptor, **kwargs)


def test_capped_final_paths_cannot_be_reported_as_converged():
    path = Path(__file__).resolve().parents[1] / "scripts/calibrate_persona_effect.py"
    spec = importlib.util.spec_from_file_location("persona_effect_cap_solver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    def evaluate(strengths):
        return {"delta": np.zeros((4, 2)).tolist(), "seconds": 0.,
                "session_caps": {"control": 0, "receipt": 1}}

    report = module.solve(evaluate, np.zeros((4, 2)), np.ones((4, 2)))
    assert report["status"] == "unscorable_session_caps"
    assert report["final_paired_evaluation"]["session_caps"]["receipt"] == 1
    assert report["evaluations"][0]["session_caps"]["receipt"] == 1
