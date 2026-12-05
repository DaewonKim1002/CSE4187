"""Test the pre-assignment gate without using any final evaluation publication."""

import json
import sqlite3

import pandas as pd
import pytest

from final_strategy import experiment_runner
from final_strategy.experiment_spec import ExperimentSpec
from final_strategy.final_runner_preparation import _prepare_final_planning
from final_strategy.tests.test_policy_execution import fixture_inputs
from final_strategy.validation import InputValidationError


def test_planning_uses_only_strictly_prior_facts(tmp_path):
    point = pd.Timestamp("2028-01-09T15:00:00Z")
    cutoff = point.isoformat(timespec="nanoseconds")
    prior = (point - pd.Timedelta(days=1)).isoformat(timespec="nanoseconds")
    history = (point - pd.Timedelta(days=91)).isoformat(timespec="nanoseconds")
    future = (point + pd.Timedelta(days=1)).isoformat(timespec="nanoseconds")
    sha = "a" * 64
    (tmp_path / "raw.manifest.json").write_text(json.dumps({
        "raw_schema_version": 6, "database_sha256": sha, "metadata": {
            "dataset_id": "fixture", "as_of_at": cutoff, "time_spec": "weekly_104w_v1",
            "coupon_assignment": {"spec": {"mode": "none"}}, "eligibility_window_days": 28,
            "min_customer_history_days": 91, "observation_start_at": "2027-01-10T15:00:00Z",
        }}), encoding="utf-8")
    with sqlite3.connect(tmp_path / "raw.sqlite") as db:
        # This database has no labels, experiment log, treatment, or outcome tables.
        db.executescript("""
            CREATE TABLE sessions(customer_id, started_at);
            CREATE TABLE events(event_id, customer_id, event_at, event_type);
            CREATE TABLE coupons(coupon_id, customer_id, sent_at, expires_at,
                                 discount_rate, policy_id, send_cost_minor);
            CREATE TABLE orders(coupon_id, purchase_event_id);
        """)
        db.executemany("INSERT INTO sessions VALUES (?, ?)",
                       [("a", prior), ("b", cutoff), ("c", future), ("d", prior)])
        db.executemany("INSERT INTO events VALUES (?, ?, ?, ?)",
                       [(1, "a", history, "view"), (2, "b", history, "view"),
                        (3, "c", history, "view"), (4, "d", history, "review"),
                        (5, "a", cutoff, "purchase"), (6, "a", prior, "purchase")])
        db.executemany("INSERT INTO coupons VALUES (?, ?, ?, ?, ?, ?, ?)",
                       [("old", "a", history, future, .1, "fixture", 1),
                        ("later", "a", cutoff, future, .1, "fixture", 1)])
        db.executemany("INSERT INTO orders VALUES (?, ?)", [("old", 5), ("old", 6)])
    features = pd.DataFrame(dict(customer_id=list("abcd"), dataset_id="fixture", as_of_at=point,
                                 reference_week=point, snapshot_id=["s" + uid for uid in "abcd"],
                                 currency="FIXTURE", amount_unit="0.01", raw_database_sha256=sha))
    result = _prepare_final_planning(features, tmp_path, 1)
    assert result["eligibility"].business_eligible.tolist() == [True, False, False, False]
    assert result["eligibility"].business_reason.tolist() == [None, "source_not_eligible",
                                                               "source_not_eligible", "source_not_eligible"]
    assert result["coupons"].coupon_id.tolist() == ["old"]
    assert result["redemptions"].purchased_at.tolist() == [prior]
    assert result["history_context"].observed_until_at == point


@pytest.mark.parametrize("minimum_eligible", [10, 11], ids=["meets-minimum", "shortfall"])
def test_runner_preassignment_gate(minimum_eligible, tmp_path, monkeypatch):
    root = tmp_path / "experiment"
    modes = []
    generate = experiment_runner._generate

    def observe_generation(path, config, count, seed, assignment, **options):
        modes.append(assignment["mode"])
        return generate(path, config, count, seed, assignment, **options)

    monkeypatch.setattr(experiment_runner, "_generate", observe_generation)

    def prepare_inputs(features, history):
        declarations = _prepare_final_planning(features, root / "baseline/dataset", minimum_eligible)
        batches, options = fixture_inputs(features, history)
        return batches, options | declarations

    options = dict(spec=ExperimentSpec("gate-fixture", "1", (1, 1, 1, 1, 1)),
                   prepare_inputs=prepare_inputs, n_customers=10, simulator_seed=17, assignment_seed=21,
                   random_seed=29, budget_per_customer="1.5", mode="simulation_verification")
    if minimum_eligible == 10:
        receipt = experiment_runner.run_experiment(root, **options)
        assert modes == ["none", "assign"]
        assert sum(arm["itt"] for arm in receipt["by_arm"].values()) == 10
        assert experiment_runner.verify_experiment_receipt(root) == receipt
    else:
        def unexpected_assignment(*args):
            pytest.fail("assignment ran before the sample-size check")

        monkeypatch.setattr(experiment_runner, "_assign", unexpected_assignment)
        with pytest.raises(InputValidationError, match="eligible customers 10 below required 11"):
            experiment_runner.run_experiment(root, **options)
        assert (root / "baseline/dataset/raw.sqlite").is_file()
        assert (root / "baseline/features/feature_store.parquet").is_file()
        failure = json.loads((root / "failure.json").read_text())
        assert failure["status"] == "failed" and failure["stage"] == "planning"
        assert modes == ["none"]
        assert not any((root / name).exists() for name in ("replay", "receipt.json", "ledgers/assignments.parquet"))
