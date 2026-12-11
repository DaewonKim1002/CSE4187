"""Fixture-ledger tests for the trusted weekly planning CLI and shared V2 engine."""
import json
from contextlib import closing
from dataclasses import replace
from decimal import Decimal
from pathlib import Path
import sqlite3
import sys
from types import SimpleNamespace

import pandas as pd
import pytest

from clv.bundle import GROSS_TARGET, TARGET
from uplift.common.schema import features_for_contract
from uplift.Hlearner.model import HLearner
from final_strategy import weekly_plan as plan, weekly_v2
from final_strategy.__main__ import main
from final_strategy.budget import CostMetadata
from final_strategy.experiment_sources import load_calibrated_cost
from final_strategy.policy_persistence import save_policy_candidate
from final_strategy.retention_strategy import COUPON_COLUMNS
from final_strategy.tests.test_weekly_planning import options
from final_strategy.tests.test_weekly_prediction_adapter import cases, features, published
from final_strategy.validation import CONTEXT_COLUMNS, InputValidationError
from final_strategy.weekly_prediction_adapter import adapt_weekly_predictions
from simulate.v4.time_spec import weekly_calendar, weekly_metadata


def test_repository_artifacts_match_official_weekly_pins():
    repository = Path(__file__).resolve().parents[2]
    artifacts = "final_strategy/artifacts"
    policy, cost = weekly_v2._load_frozen_inputs({
        "policy": f"{artifacts}/policy/00-P0.json",
        "calibrated_cost": {
            **weekly_v2.COST_PINS,
            "model_path": f"{artifacts}/cost/frozen-cost-models.json",
            "calibration_path": f"{artifacts}/cost/calibrators.json",
        },
    }, repository, lambda value: repository / value)
    model, calibration = load_calibrated_cost(cost)
    assert policy.configuration_fingerprint() == weekly_v2.POLICY_FINGERPRINT
    assert model.fingerprint == weekly_v2.COST_PINS["model_sha256"]
    assert calibration["sha256"] == weekly_v2.COST_PINS["calibration_sha256"]


def json_file(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload), encoding="utf-8")
    return plan.file_sha256(path)


@pytest.fixture
def planning_run(tmp_path, monkeypatch, cases, request):
    source, batches = cases
    two_candidates = getattr(request, "param", False)
    start, cutoff, end = weekly_calendar("2027-01-11T00:00:00+09:00")
    ids = {f"00{i}": f"PLAN-DEMO-{i:07}" for i in range(1, 4)}
    identity = "weekly-seed90701-n3-fixture"
    source = source.assign(customer_id=source.customer_id.map(ids), dataset_id=identity,
                           as_of_at=cutoff, reference_week="2028-01-10")
    ledger = tmp_path / "dataset"
    ledger.mkdir()
    db = ledger / "raw.sqlite"
    stamp = lambda point: point.isoformat(timespec="nanoseconds")
    with closing(sqlite3.connect(db)) as conn:
        conn.execute("CREATE TABLE customers (customer_id TEXT)")
        conn.executemany("INSERT INTO customers VALUES (?)", [(uid,) for uid in ids.values()])
        conn.execute("CREATE TABLE sessions (customer_id TEXT, started_at TEXT)")
        conn.executemany("INSERT INTO sessions VALUES (?, ?)", [
            (ids["001"], stamp(cutoff - pd.Timedelta(days=1))),
            (ids["002"], stamp(cutoff - pd.Timedelta(days=int(two_candidates))))])
        conn.execute("CREATE TABLE events (event_id TEXT, customer_id TEXT, event_at TEXT, event_type TEXT)")
        conn.executemany("INSERT INTO events VALUES (?, ?, ?, ?)", [
            ("e1", uid, stamp(cutoff - pd.Timedelta(weeks=14)), "view") for uid in ids.values()])
        conn.execute("CREATE TABLE coupons (" + ", ".join(f"{name} TEXT" for name in COUPON_COLUMNS) + ")")
        conn.execute("CREATE TABLE orders (purchase_event_id TEXT, coupon_id TEXT)")
        conn.commit()
    raw_sha = plan.file_sha256(db)
    source["raw_database_sha256"] = raw_sha
    meta = dict(dataset_id=identity, seed=90701, customer_id_prefix="PLAN-DEMO", as_of_at=cutoff.isoformat(),
                observation_start_at=start.isoformat(), observation_end_at=end.isoformat(),
                table_rows={"customers": 3}, eligibility_window_days=28, min_customer_history_days=91,
                coupon_assignment={"spec": {"mode": "none"}}, **weekly_metadata())
    raw = dict(raw_schema_version=6, metadata=meta, database_sha256=raw_sha)
    raw_path = ledger / "raw.manifest.json"
    json_file(raw_path, raw)
    fd = tmp_path / "plan-features"
    fd.mkdir()
    history = fd / "clv_weekly_inputs.parquet"
    source.to_parquet(history, index=False)
    json_file(fd / "manifest.json", {"file_sha256": {history.name: plan.file_sha256(history)}})

    other = tmp_path / "training"
    other.mkdir()
    fit_id, fit_sha, fit_seed = "weekly-seed90700-n1-fixture", "c" * 64, 90700
    fit_end = (cutoff - pd.Timedelta(weeks=2)).isoformat()
    fit = dict(dataset_id=fit_id, raw_database_sha256=fit_sha, seed=fit_seed, observation_end_at=fit_end)
    fitted_roster = other / "feature_store.parquet"
    pd.DataFrame([dict(customer_id="FIT-0000001", dataset_id=fit_id, raw_database_sha256=fit_sha)]).to_parquet(fitted_roster)
    fitted_manifest = other / "raw.manifest.json"
    json_file(fitted_manifest, dict(database_sha256=fit_sha, metadata={
        **fit, "as_of_at": (cutoff - pd.Timedelta(weeks=54)).isoformat(), "table_rows": {"customers": 1}}))

    def aligned(frame, horizon=None):
        result = frame.assign(customer_id=frame.customer_id.map(ids), dataset_id=identity, as_of_at=cutoff)
        if horizon is not None:
            result = result.assign(raw_database_sha256=raw_sha, reference_week="2028-01-10",
                                   input_cutoff_at=cutoff, prediction_end_at=cutoff + pd.Timedelta(weeks=horizon))
        return result

    ret, up, clv = (batches[key] for key in ("retention", "uplift", "clv"))
    for obj, horizon in ((ret, 4), (up, 4), (clv, 52)):
        obj.frame = aligned(obj.frame, horizon)
    clv.audit = aligned(clv.audit)
    if two_candidates:
        second = ret.frame.customer_id.eq(ids["002"])
        ret.frame.loc[second, ["status", "churn_prob"]] = ["scored", .75]
        ret.producer_metadata.update(status_counts={"scored": 2, "no_recent_session": 1}, excluded_rows=1)
        up.frame.loc[up.frame.customer_id.eq(ids["002"]), ["p0", "p1", "uplift_score"]] = [.2, .5, .3]
    contract = {**weekly_metadata(), "uplift_feature_set": "shopping-funnel-v2"}
    up.metadata["model_version"] = "shopping-funnel-v2-purchase28d:fixture"
    up.producer_metadata.update(model="H-learner", source_ledger_verified=True,
                                fitted_input_contract=contract,
                                training={**fit, "training_customers": ["FIT-0000001"], "selection_customers": []})
    clv.gross_4w = clv.frame.drop(columns="predicted_clv_12m").assign(
        predicted_gross_4w_if_purchase=100., prediction_end_at=cutoff + pd.Timedelta(weeks=4))
    clv.gross_4w_metadata = {**clv.metadata, "target_definition_id": GROSS_TARGET["definition_id"],
                            "model_version": "gross-fixture", "horizon_value": 4}
    clv.gross_4w_status = "trained"
    clv.producer_metadata.update(inputs=dict(dataset_id=identity, raw_database_sha256=raw_sha,
                                              raw_database_sha256_verified_by=["ledger_manifest"]),
                                 training={**fit, "label_window_end": fit_end},
                                 gross_4w={"status": "trained", "model_version": "gross-fixture"})
    clv.producer_metadata["training_overlap"]["regenerated_training_data"] = False
    handoff = adapt_weekly_predictions(source, **batches)
    args = options(handoff)
    policy = replace(args["profile"], policy_id="P0")
    save_policy_candidate(policy, tmp_path / "p0.json")
    monkeypatch.setattr(weekly_v2, "POLICY_SHA256", plan.file_sha256(tmp_path / "p0.json"))
    monkeypatch.setattr(weekly_v2, "POLICY_FINGERPRINT", policy.configuration_fingerprint())
    cost = dict(weekly_v2.COST_PINS, model_path="cost.json", calibration_path="calibration.json")
    for name in ("model", "calibration"):
        cost[name + "_file_sha256"] = json_file(tmp_path / cost[name + "_path"], {})
    monkeypatch.setattr(weekly_v2, "COST_PINS", {k: v for k, v in cost.items() if not k.endswith("_path")})

    def prices(ref, frame, prior, origin, point):
        assert frame.equals(source) and prior.equals(source)
        assert origin["raw_database_sha256"] == raw_sha and point["as_of_at"] == cutoff
        table = args["cost_inputs"].assign(expected_cost=list(map(Decimal, ("4.50", "5.50", "3.50"))))
        return table, CostMetadata("fixture", "1", 3, cutoff)

    monkeypatch.setattr(weekly_v2, "load_feature_store", lambda path: source)
    monkeypatch.setattr(weekly_v2, "reproduce_costs", prices)

    clv_dir = tmp_path / "clv"
    train = {**fit, "reference_week": "2026-12-28", "currency": "SOURCE_UNSPECIFIED", "amount_unit": "0.01",
             "simulator": {"seed": fit_seed}}
    card_files = {"registry.json": json_file(clv_dir / "registry.json", dict(
        provenance=train, reference_week=train["reference_week"], population={"policy": "control_no_coupon"},
        final_model="baseline", trained_models=["baseline"],
        gross_4w={"status": "trained", "model": "mean_gross_4w", "trained_models": ["mean_gross_4w"]}))}
    for name in ("models/baseline.json", "models/mean_gross_4w.json", "splits.csv"):
        card_files[name] = json_file(clv_dir / name, {})
    card = dict(bundle_schema_version=3, files_sha256=card_files, final_model="baseline", target=TARGET,
                policy_condition="control_no_coupon", training_data=train,
                model_versions={"baseline": "v1", "mean_gross_4w": "gross-fixture"},
                gross_4w={"status": "trained", "model": "mean_gross_4w", "model_version": "gross-fixture",
                          "target": GROSS_TARGET})
    clv_files = {**card_files, "model_card.json": json_file(clv_dir / "model_card.json", card)}

    import joblib

    bundle = tmp_path / "retention.joblib"
    joblib.dump(dict(training_provenance=fit, model_version="v1",
                     config=dict(input_mode="simulator", target="visit", horizon_weeks=4)), bundle)
    h = tmp_path / "hlearner.pkl"
    model = HLearner()
    model.uplift_input_contract_ = dict(contract)
    model.uplift_input_features_ = features_for_contract(contract)
    model.uplift_training_ = dict(up.producer_metadata["training"])
    tree = SimpleNamespace(n_features_in_=len(model.uplift_input_features_))
    model.booster_ = SimpleNamespace(trees_=[(tree, tree)])
    model.save(h)
    doc = dict(schema_version=1, models={
        "retention": dict(path=bundle.name, sha256=plan.file_sha256(bundle), version="v1", sources=["fit"],
                          policy_condition="observed_experiment_mix"),
        "uplift": dict(path=h.name, sha256=plan.file_sha256(h), version=up.metadata["model_version"],
                       sources=["fit"], learner="H-learner", feature_set="shopping-funnel-v2"),
        "clv": dict(path=clv_dir.name, files=clv_files, version="v1", gross_4w_version="gross-fixture", sources=["fit"]),
    }, protected_cohorts={"fit": {
        "raw_manifest": {"path": fitted_manifest.relative_to(tmp_path).as_posix(),
                         "sha256": plan.file_sha256(fitted_manifest)},
        "feature_store": {"path": fitted_roster.relative_to(tmp_path).as_posix(),
                          "sha256": plan.file_sha256(fitted_roster)},
    }})
    calls = []
    def predict_retention(bundle_path, raw_dataset, as_of):
        assert (bundle_path, raw_dataset, as_of) == (bundle, ledger, cutoff)
        calls.append("retention")
        return ret
    def predict_uplift(model, features, *, ledger, allow_training_customers, model_file_sha256):
        assert type(model) is HLearner and features == fd and ledger == db.parent and not allow_training_customers
        # The producer version comes from the declared, already verified model file.
        assert model_file_sha256 == doc["models"]["uplift"]["sha256"]
        calls.append("uplift")
        return up
    def predict_clv(features, *, model_dir, ledger, allow_training_customers, require_control_only, require_gross_4w):
        assert (features, model_dir, ledger) == (fd, clv_dir, db.parent)
        assert not allow_training_customers and require_control_only and require_gross_4w
        calls.append("clv")
        return clv
    for name, predictor in (("retention.api", predict_retention), ("uplift.api", predict_uplift),
                            ("clv.api", predict_clv)):
        monkeypatch.setitem(sys.modules, name, SimpleNamespace(predict_for_strategy=predictor))
    cfg = dict(schema_version=1, features="plan-features", raw_dataset="dataset", policy="p0.json",
               calibrated_cost=cost, model_declaration="models.json",
               cohort=dict(seed=90701, customer_id_prefix="PLAN-DEMO", start_at=start.isoformat(), as_of_at=cutoff.isoformat()),
               budget=dict(amount="100", input_unit="minor", amount_unit="0.01", currency="SOURCE_UNSPECIFIED"))
    cfg_path = tmp_path / "planning.json"
    doc_path = tmp_path / "models.json"
    output = tmp_path / "output"
    def run(*, through_cli=False, sha=None):
        json_file(cfg_path, cfg)
        declaration_sha = json_file(doc_path, doc) if sha is None else sha
        if through_cli:
            monkeypatch.setattr(sys, "argv", ["final_strategy", "weekly-plan", "--config", str(cfg_path),
                                "--output", str(output), "--model-declaration-sha256", declaration_sha])
            return main()
        return plan.run_weekly_plan(cfg_path, output, model_declaration_sha256=declaration_sha)
    return SimpleNamespace(run=run, cfg=cfg, doc=doc, output=output, source=source, raw=raw, raw_path=raw_path,
                           fitted_manifest=fitted_manifest, fitted_roster=fitted_roster, calls=calls, ledger=ledger,
                           batches=batches, clv_dir=clv_dir, card=card, uplift=h, uplift_model=model)


def test_weekly_plan_selects_and_publishes_original_export(planning_run, capsys):
    fixture = planning_run
    fixture.run(through_cli=True)
    assert fixture.calls == ["retention", "uplift", "clv"]
    assert json.loads(capsys.readouterr().out)["accepted_for_planning"] is True
    out = fixture.output
    metadata = json.loads((out / "metadata.json").read_text())
    summary = json.loads((out / "budget_summary.json").read_text())
    manifest = json.loads((out / "manifest.json").read_text())
    assert summary["planning_budget"] == "55.000" and summary["send_count"] == 1
    assert metadata["eligibility_counts"] == dict(roster=3, eligible=1, prior_coupons=0, prior_redemptions=0)
    assert metadata["planning_mode"] == "weekly-plan" and not metadata.get("weekly_v2")
    assert metadata["dispatch_authorized"] is False and "training_customers" not in (out / "metadata.json").read_text()
    rows = pd.read_csv(out / "segments_6plus.csv")
    assert rows.customer_id.tolist() == ["PLAN-DEMO-0000001"]
    assert rows.priority_rank.tolist() == [1] and rows.priority_score.tolist() == [36.0]
    assert pd.read_csv(out / "segment_summary.csv").shape[0] == 6
    assert pd.read_csv(out / "policy_segment_summary.csv").shape[0] == 12
    what_if = pd.read_csv(out / "budget_what_if.csv").set_index("scenario_id")
    assert list(what_if.index) == ["budget_050", "budget_100", "budget_200"]
    assert what_if.loc["budget_100", "decision_fingerprint"] == summary["decision_fingerprint"]
    assert manifest["file_sha256"]["segments_6plus.csv"] == plan.file_sha256(out / "segments_6plus.csv")
    with pytest.raises(InputValidationError, match="already exists"):
        fixture.run()


def _use_kit36(f):
    model = f.uplift_model
    model.uplift_input_contract_ = weekly_metadata()
    model.uplift_input_features_ = features_for_contract(model.uplift_input_contract_)
    pair = model.booster_.trees_[0]
    for tree in pair:
        tree.n_features_in_ = 36
    model.save(f.uplift)
    version = "kit36-purchase28d:fixture"
    f.batches["uplift"].metadata["model_version"] = version
    f.batches["uplift"].producer_metadata["fitted_input_contract"] = weekly_metadata()
    f.doc["models"]["uplift"].update(feature_set="kit36", version=version,
                                     sha256=plan.file_sha256(f.uplift))


def test_weekly_plan_accepts_fitted_kit36_without_a_feature_set_key(planning_run):
    f = planning_run
    _use_kit36(f)
    f.run()
    metadata = json.loads((f.output / "metadata.json").read_bytes())
    assert metadata["models"]["uplift"]["feature_set"] == "kit36"
    assert "uplift_feature_set" not in metadata["producer_metadata"]["uplift"]["fitted_input_contract"]


@pytest.mark.parametrize(("fault", "message"), [
    ("wrong_model", "fitted H-learner"),
    ("wrong_set", "fitted Feature contract"),
    ("wrong_clock", "fitted Feature contract"),
    ("wrong_order", "fitted Feature order or count"),
    ("missing_name", "fitted Feature order or count"),
    ("wrong_tree_width", "fitted Feature order or count"),
    ("wrong_origin", "fitted training origin"),
    ("wrong_customer", "fitted training or selection customers"),
    ("wrong_sha", "Uplift model SHA-256"),
    ("producer_contract", "Uplift producer"),
    ("producer_training", "Uplift producer"),
])
def test_weekly_plan_rejects_inconsistent_kit36(planning_run, fault, message):
    f = planning_run
    _use_kit36(f)
    entry = f.doc["models"]["uplift"]
    model = f.uplift_model
    if fault == "wrong_model":
        from uplift.Tlearner.model import TLearner
        model = TLearner()
        model.name = "H-learner"
    elif fault == "wrong_set":
        model.uplift_input_contract_["uplift_feature_set"] = "shopping-funnel-v2"
    elif fault == "wrong_clock":
        model.uplift_input_contract_["feature_version"] = "unknown"
    elif fault == "wrong_order":
        model.uplift_input_features_.reverse()
    elif fault == "missing_name":
        model.uplift_input_features_.pop()
    elif fault == "wrong_tree_width":
        model.booster_.trees_[0][0].n_features_in_ = 35
    elif fault == "wrong_origin":
        model.uplift_training_["raw_database_sha256"] = "a" * 64
    elif fault == "wrong_customer":
        model.uplift_training_["selection_customers"] = ["unapproved"]
    elif fault == "producer_contract":
        f.batches["uplift"].producer_metadata["fitted_input_contract"] = {"time_spec": "other"}
    elif fault == "producer_training":
        f.batches["uplift"].producer_metadata["training"] = {"dataset_id": "other"}
    model.save(f.uplift)
    entry["sha256"] = "a" * 64 if fault == "wrong_sha" else plan.file_sha256(f.uplift)
    with pytest.raises(InputValidationError, match=message):
        f.run()
    assert not f.output.exists()
    assert f.calls == (["retention", "uplift", "clv"] if fault.startswith("producer_") else [])


@pytest.mark.parametrize(("fault", "message"), [
    ("declaration", "trusted model declaration SHA-256"), ("retention_hash", "retention.*SHA-256"),
    ("seed", "origin overlaps"), ("same_ledger", "origin overlaps"), ("customer", "customers overlap"),
    ("cutoff", "precedes.*observation end"), ("gross", "trained 4-week"), ("clv_policy", "policy condition"),
    ("uplift_version", "producer version"), ("snapshot", "snapshot_id"), ("cost_missing", "missing artifact"),
    ("p0_hash", "P0 policy.*SHA-256"),
])
def test_weekly_plan_rejects_bad_inputs(planning_run, tmp_path, fault, message):
    f = planning_run
    entry = f.doc["protected_cohorts"]["fit"]
    manifest = json.loads(f.fitted_manifest.read_bytes())
    sha = None
    if fault == "declaration":
        json_file(tmp_path / "models.json", f.doc)
        sha = "a" * 64
    elif fault == "retention_hash":
        f.doc["models"]["retention"]["sha256"] = "a" * 64
    elif fault == "seed":
        manifest["metadata"]["seed"] = 90701
    elif fault == "same_ledger":
        manifest["database_sha256"] = f.raw["database_sha256"]
    elif fault == "customer":
        roster = pd.read_parquet(f.fitted_roster)
        roster.assign(customer_id=f.source.customer_id.iloc[0]).to_parquet(f.fitted_roster)
        entry["feature_store"]["sha256"] = plan.file_sha256(f.fitted_roster)
    elif fault == "cutoff":
        manifest["metadata"]["observation_end_at"] = "2029-01-01T00:00:00+09:00"
    elif fault in ("gross", "clv_policy"):
        if fault == "gross":
            f.card["gross_4w"]["status"] = "not_trained"
        else:
            f.card["policy_condition"] = "observed_experiment_mix"
        f.doc["models"]["clv"]["files"]["model_card.json"] = json_file(f.clv_dir / "model_card.json", f.card)
    elif fault == "uplift_version":
        f.batches["uplift"].metadata["model_version"] = "other"
    elif fault == "snapshot":
        f.batches["retention"].frame["snapshot_id"] = "changed"
    elif fault == "cost_missing":
        (tmp_path / f.cfg["calibrated_cost"]["model_path"]).unlink()
    else:
        (tmp_path / "p0.json").write_text("{}")
    entry["raw_manifest"]["sha256"] = json_file(f.fitted_manifest, manifest)
    with pytest.raises(InputValidationError, match=message):
        f.run(sha=sha)
    assert not f.output.exists()
    if fault not in ("uplift_version", "snapshot"):
        assert f.calls == []

@pytest.mark.parametrize(("failure", "planning_run"), [("time_limit", False), ("budget", True)],
                         indirect=["planning_run"])
def test_weekly_plan_reports_solver_hold(planning_run, monkeypatch, capsys, failure):
    import numpy as np
    from final_strategy import budget as engine

    original = engine.optimize.milp
    def solve(*args, **kwargs):
        result = original(*args, **kwargs)
        if failure == "time_limit":
            result.status, result.success, result.mip_gap = 1, False, 0.1
        else:
            # Both customers are individually affordable but exceed the joint budget.
            result.x = np.ones_like(result.x)
        return result

    if failure == "budget":
        planning_run.cfg["budget"]["amount"] = "15"
    monkeypatch.setattr(engine.optimize, "milp", solve)
    with pytest.raises(SystemExit) as exc:
        planning_run.run(through_cli=True)
    assert exc.value.code == 2
    summary = json.loads((planning_run.output / "budget_summary.json").read_text())
    assert summary["accepted_for_planning"] is False and summary["send_count"] is None
    assert json.loads(capsys.readouterr().out)["accepted_for_planning"] is False
    assert (planning_run.output / "manifest.json").is_file()


def test_weekly_plan_zero_is_accepted(planning_run, capsys):
    planning_run.cfg["budget"]["amount"] = "0"
    planning_run.run(through_cli=True)
    summary = json.loads((planning_run.output / "budget_summary.json").read_text())
    assert summary["accepted_for_planning"] is True and summary["send_count"] == 0
    assert summary["expected_roi"] is None
    assert json.loads(capsys.readouterr().out)["status"] != "input_error"


def test_weekly_plan_bad_digest_cli_is_input_error(planning_run, tmp_path, capsys):
    json_file(tmp_path / "models.json", planning_run.doc)
    with pytest.raises(SystemExit) as exc:
        planning_run.run(through_cli=True, sha="a" * 64)
    assert exc.value.code == 1
    assert json.loads(capsys.readouterr().out)["status"] == "input_error"
    assert not planning_run.output.exists()

def test_cost_freeze_strictly_precedes_plan(planning_run, monkeypatch):
    from final_strategy.customer_coupon_costs import FrozenCustomerCosts

    point = planning_run.source.as_of_at.iloc[0]
    cost = FrozenCustomerCosts(json.dumps({
        "frozen_at": (point + pd.Timedelta(days=7)).isoformat(),
        "training": {"dataset_id": "cost-fit", "raw_sha256": "b" * 64, "roster": ["FIT-0000001"]},
    }))

    def predict(ref, features, history, origin, snapshot):
        return cost.predict(features, {"dataset_id": origin["dataset_id"], "raw_sha256": origin["raw_database_sha256"],
                                       "cutoff": snapshot["as_of_at"]})

    monkeypatch.setattr(weekly_v2, "reproduce_costs", predict)
    with pytest.raises(InputValidationError, match="invalid target or overlapping training roster"):
        planning_run.run()
    assert not planning_run.calls and not planning_run.output.exists()
