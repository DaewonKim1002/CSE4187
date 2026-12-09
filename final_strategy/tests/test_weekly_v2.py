"""Exercise the opt-in V2 path using the existing Weekly producer fixtures."""
from dataclasses import asdict, replace
from decimal import Decimal
from hashlib import sha256
import json
import sys

import numpy as np
import pandas as pd
import pytest

from final_strategy import budget as engine, weekly_v2 as v2
from final_strategy.__main__ import main
from final_strategy.budget import Budget
from final_strategy.policy_persistence import save_policy_candidate
from final_strategy.retention_strategy import COST_INPUT_COLUMNS
from final_strategy.tests.test_weekly_planning import options, weekly
from final_strategy.tests.test_weekly_prediction_adapter import cases, features, published
from final_strategy.validation import CONTEXT_COLUMNS, InputValidationError
from final_strategy.weekly_prediction_adapter import WeeklyStrategyInputs
from final_strategy.what_if import _reserved_budget_scenarios


@pytest.fixture
def operands(weekly, monkeypatch):
    contents = weekly.snapshot()
    contents.roster["predicted_gross_4w_if_purchase"] = 100
    handoff = WeeklyStrategyInputs(contents)
    args = options(handoff)
    args["profile"] = replace(args["profile"], policy_id="P0")
    args["budget"] = Budget("10.001", args["budget"].currency, args["budget"].amount_unit)
    args["amounts"] = pd.Series({"001": Decimal("4.50"), "002": Decimal("5.50"), "003": Decimal("3.50")})
    monkeypatch.setattr(v2, "MODEL_VERSIONS", {role: m.model_version for role, m in contents.prediction_metadata.items()})
    return handoff, args


def plan(operands):
    handoff, args = operands
    tables = {k: args[k] for k in ("eligibility", "coupons", "redemptions")}
    return v2._plan(handoff, args["profile"], args["cost_inputs"], args["amounts"], args["cost_metadata"],
                    tables, args["history_context"], args["budget"], {})


def test_fixed_v2_budget_objective_and_model_exclusion(operands, monkeypatch):
    from final_strategy import weekly_planning

    what_if = weekly_planning.run_what_if
    budgets = engine.optimize_budget
    configs = []

    def compare(*args, **kwargs):
        assert kwargs["algorithm"] == "milp"
        assert kwargs["config"] == engine.SolverConfig(time_limit=120)
        return what_if(*args, **kwargs)

    def allocate(*args, **kwargs):
        configs.append(kwargs["config"])
        return budgets(*args, **kwargs)

    monkeypatch.setattr(weekly_planning, "run_what_if", compare)
    monkeypatch.setattr(engine, "optimize_budget", allocate)
    result, segments = plan(operands)
    assert configs == [engine.SolverConfig(time_limit=120)] * 3
    base = result.budget_summary
    audit = result.decision_audit.set_index("customer_id")
    what_if = result.what_if.set_index("scenario_id")
    assert result.metadata["allocation_objective"] == "expected_net_value_4w_v1"
    assert result.metadata["solver_config"] == asdict(engine.SolverConfig(time_limit=120))
    assert engine.SolverConfig().time_limit == 10
    assert result.metadata["model_excluded_count"] == 1
    assert len(segments) == 12 and segments.customer_count.sum() == 2
    assert base["algorithm"] == "milp" and base["policy_id"] == "P0"
    assert base["official_budget"] == Decimal("10.001")
    assert base["planning_budget"] == Decimal("5.500")
    assert base["expected_cost"] == Decimal("4.50")
    assert base["expected_net_value"] == audit.loc["001", "expected_net_value"] > 0
    assert float(base["expected_roi"]) == pytest.approx(float(base["expected_net_value"] / base["expected_cost"]))
    assert audit.send.to_list() == [1, 0, 0]
    assert audit.loc["003", "row_state"] == "model_unavailable"
    assert not audit.dispatch_authorized.any()
    assert list(what_if.index) == ["budget_050", "budget_100", "budget_200"]
    assert what_if.loc["budget_050", "official_budget"] == Decimal("5.0005")
    assert what_if.loc["budget_050", "planning_budget"] == Decimal("2.750")
    assert what_if.loc["budget_050", "send_count"] == 0
    assert what_if.loc["budget_050", "accepted_for_planning"]
    for key in ("official_budget", "planning_budget", "expected_cost", "decision_fingerprint"):
        assert base[key] == what_if.loc["budget_100", key]
    assert what_if.loc["budget_200", "marginal_net_value_per_additional_expected_cost"] is not None


def test_reserve_floors_only_after_official_scale(operands):
    _, args = operands
    official, plan_budget = _reserved_budget_scenarios(
        replace(args["budget"], amount="0.011"), args["cost_metadata"], 45)["budget_050"]
    assert official == Decimal("0.0055") and plan_budget.amount == Decimal("0.003")


@pytest.mark.parametrize("fault, match", [
    ("customer", "customers/snapshots"), ("snapshot", "snapshot_id"),
    ("model", "model version"), ("cost", "published cost differs"),
])
def test_input_differences_rejected(operands, monkeypatch, fault, match):
    handoff, args = operands
    if fault == "customer":
        args["eligibility"].loc[0, "customer_id"] = "unexpected"
    elif fault == "snapshot":
        args["eligibility"].loc[0, "snapshot_id"] = "unexpected"
    elif fault == "model":
        monkeypatch.setitem(v2.MODEL_VERSIONS, "uplift", "unexpected")
    else:
        args["amounts"].loc["001"] = Decimal("1")
    with pytest.raises(InputValidationError, match=match):
        plan((handoff, args))


def test_missing_gross_holds_with_segmentation(operands):
    handoff, args = operands
    contents = handoff.snapshot()
    contents.prediction_metadata.pop("gross_4w")
    contents.roster["predicted_gross_4w_if_purchase"] = None
    result, segments = plan((WeeklyStrategyInputs(contents), args))
    assert result.budget_summary["status"] == "objective_unavailable"
    assert result.decision_audit.priority_score.notna().sum() == 2
    assert result.decision_audit.send.isna().sum() == 2
    assert segments.customer_count.sum() == 2


@pytest.mark.parametrize("violation", [False, True])
def test_unapproved_and_invalid_solver_results_are_withheld(operands, monkeypatch, violation):
    original = engine.optimize.milp
    calls = 0

    def diagnostic(*args, **kwargs):
        nonlocal calls
        calls += 1
        raw = original(*args, **kwargs)
        if calls == 1:
            if violation:
                raw.x = np.ones_like(raw.x)
            else:
                raw.status, raw.success, raw.mip_gap = 1, False, .01
        return raw

    monkeypatch.setattr(engine.optimize, "milp", diagnostic)
    result, _ = plan(operands)
    base = result.budget_summary
    assert calls == 2 and not base["accepted_for_planning"]
    assert base["expected_cost"] is None and base["send_count"] is None
    assert base["remaining_budget"] is None
    assert result.decision_audit.send.isna().sum() == 2
    assert not result.decision_audit.selection_reason.eq("selected_milp").any()
    assert result.what_if.accepted_for_planning.to_list() == [True, False, True]
    assert result.what_if.iloc[1].expected_net_value is None
    assert result.what_if.iloc[2].marginal_net_value_per_additional_expected_cost is None
    if violation:
        assert base["status"] == "invalid_budget_solution" and not base["solver_has_valid_solution"]
    else:
        assert base["optimality_gap"] == .01 and base["solver_has_valid_solution"]


@pytest.fixture
def published_config(tmp_path, operands, monkeypatch):
    handoff, args = operands
    raw = tmp_path / "dataset"
    features_dir = tmp_path / "weekly-source-features"
    raw.mkdir()
    features_dir.mkdir()
    first = handoff.roster.iloc[0]
    # Use small checksummed Parquet fixtures and stub only source/ML readers.
    features = handoff.roster[list(CONTEXT_COLUMNS)].copy()

    def put(path, payload):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(payload)
        return sha256(payload).hexdigest()

    raw_sha = put(raw / "raw.sqlite", b"source fixture")
    features["raw_database_sha256"] = raw_sha
    put(raw / "raw.manifest.json", json.dumps({
        "raw_schema_version": 6, "database_sha256": raw_sha,
        "metadata": {"time_spec": "weekly_104w_v1", "dataset_id": first.dataset_id, "as_of_at": first.as_of_at.isoformat()},
    }).encode())
    history = features_dir / "clv_weekly_inputs.parquet"
    features.to_parquet(history)
    put(features_dir / "manifest.json", json.dumps({"file_sha256": {history.name: v2.file_sha256(history)}}).encode())
    config = {"features": features_dir.name, "raw_dataset": "dataset", "policy": "p0.json",
              "history_context": asdict(args["history_context"]) | {"raw_database_sha256": raw_sha},
              "models": {}, "calibrated_cost": {"family": "extended_linear", "version": v2.CALIBRATED_COST},
              "budget": {k: str(v) for k, v in asdict(args["budget"]).items()}}
    model_files = {}
    for key in v2.MODEL_FILES:
        config["models"][key] = key
        model_files[key] = {"": put(tmp_path / key, key.encode())}
    monkeypatch.setattr(v2, "MODEL_FILES", model_files)
    policy = args["profile"]
    save_policy_candidate(policy, tmp_path / config["policy"])
    monkeypatch.setattr(v2, "POLICY_SHA256", v2.file_sha256(tmp_path / config["policy"]))
    monkeypatch.setattr(v2, "POLICY_FINGERPRINT", policy.configuration_fingerprint())
    for name in ("model", "calibration"):
        cost = config["calibrated_cost"]
        cost[f"{name}_path"] = f"{name}.json"
        cost[f"{name}_file_sha256"] = put(tmp_path / cost[f"{name}_path"], name.encode())
        cost[f"{name}_sha256"] = "a" * 64
    monkeypatch.setattr(v2, "COST_PINS", {k: v for k, v in config["calibrated_cost"].items() if not k.endswith("_path")})
    for key in ("eligibility", "coupons", "redemptions"):
        table = args[key].copy()
        if key == "eligibility":
            table["raw_database_sha256"] = raw_sha
        path = tmp_path / f"{key}.parquet"
        table.to_parquet(path)
        config[key] = {"path": path.name, "sha256": v2.file_sha256(path)}

    def reproduce(ref, rows, prior, origin, snapshot):
        assert ref["family"] == "extended_linear" and prior.equals(features)
        assert origin["raw_database_sha256"] == raw_sha and snapshot["as_of_at"] == first.as_of_at
        prices = args["cost_inputs"].assign(raw_database_sha256=raw_sha, expected_cost=list(args["amounts"]))
        assert set(COST_INPUT_COLUMNS) < set(prices)
        return prices, args["cost_metadata"]

    monkeypatch.setattr(v2, "load_feature_store", lambda path: features)
    monkeypatch.setattr(v2, "reproduce_costs", reproduce)
    path = tmp_path / "config.json"
    path.write_text(json.dumps(config, default=str))
    return path, config


@pytest.mark.parametrize("fault,match", [
    ("model_file", "retention_bundle.*SHA-256"), ("cost_missing", "cost model.*missing"),
    ("calibration_missing", "cost calibration.*missing"), ("policy", "P0 policy fingerprint"),
    ("ledger", "source ledger.*SHA-256"),
])
def test_frozen_source_validation(published_config, tmp_path, monkeypatch, fault, match):
    path, config = published_config
    if fault == "model_file":
        (tmp_path / config["models"]["retention_bundle"]).write_bytes(b"changed")
    elif fault == "cost_missing":
        (tmp_path / config["calibrated_cost"]["model_path"]).unlink()
    elif fault == "calibration_missing":
        (tmp_path / config["calibrated_cost"]["calibration_path"]).unlink()
    elif fault == "policy":
        monkeypatch.setattr(v2, "POLICY_FINGERPRINT", "unexpected")
    else:
        (tmp_path / "dataset" / "raw.sqlite").write_bytes(b"changed")
    with pytest.raises(InputValidationError, match=match):
        v2._load_inputs(config, path.parent, tmp_path / "out")


def test_normal_source_load(published_config, tmp_path):
    path, config = published_config
    data = v2._load_inputs(config, path.parent, tmp_path / "out")
    assert data[4].policy_id == "P0" and data[9].source_id == "history"
    assert len(data[5]) == 3 and data[-1]["cost"]["family"] == "extended_linear"


def test_cli_exports_existing_and_v2_outputs(operands, tmp_path, monkeypatch, capsys):
    handoff, args = operands
    path = tmp_path / "v2.json"
    path.write_text(json.dumps({**dict.fromkeys(("features", "raw_dataset", "models", "policy", "calibrated_cost",
                                               "eligibility", "coupons", "redemptions", "history_context")),
                                "budget": {k: str(v) for k, v in asdict(args["budget"]).items()}}))
    out = tmp_path / "out"
    tables = {k: args[k] for k in ("eligibility", "coupons", "redemptions")}
    monkeypatch.setattr(v2, "_load_inputs", lambda *a: (None, None, None, {}, args["profile"], args["cost_inputs"],
        args["amounts"], args["cost_metadata"], tables, args["history_context"], {}))
    monkeypatch.setattr(v2, "_predict_weekly_batches", lambda *a, **kw: {})
    monkeypatch.setattr(v2, "adapt_weekly_predictions", lambda *a, **kw: handoff)
    monkeypatch.setattr(sys, "argv", ["final_strategy", "weekly-v2", "--config", str(path), "--output", str(out)])
    main()
    assert json.loads(capsys.readouterr().out)["accepted_for_planning"]
    manifest = json.loads((out / "manifest.json").read_text())
    for file in ("customers.csv", "decision_audit.csv", "segment_summary.csv", "policy_segment_summary.csv",
                 "budget_summary.json", "budget_what_if.csv"):
        assert manifest["file_sha256"][file] == v2.file_sha256(out / file)
    with pytest.raises(SystemExit) as exc:
        main()
    assert exc.value.code == 1
