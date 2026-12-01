"""Run declarations compose existing inputs without executing the experiment."""
from dataclasses import asdict
import inspect
import json
from pathlib import Path
from shutil import copytree

import pandas as pd
import pytest

from final_strategy import run_spec
from final_strategy.coupon_cost_validation import evaluate_coupon_costs, freeze_coupon_costs
from final_strategy.experiment_runner import run_experiment
from final_strategy.policy_comparison import compare_policies
from final_strategy.policy_persistence import save_policy_candidate
from final_strategy.policy_search import PolicyCandidate
from final_strategy.run_spec import load_run_spec, resolve_stage_inputs, save_run_spec
from final_strategy.simulator_cost_inputs import estimate_simulator_coupon_costs
from final_strategy.simulator_policy_value_inputs import (
    analyze_simulator_uplift, search_simulator_weekly_fixed_log,
)
from final_strategy.tests.test_simulator_cost_inputs import CONFIG, T0, VALIDATION_T0, publish_facts
from final_strategy.tests.test_simulator_policy_value_inputs import _handoff, publish_facts as publish_ips
from final_strategy.tests.test_weekly_planning import REPORT
from final_strategy.validation import InputValidationError


def _document():
    return {"schema_version": 1, "run_id": "fixture", "output_directory": "outputs",
            "models": {}, "cohorts": {}, "stages": {}}


def _write(tmp_path, document):
    path = tmp_path / "run.json"
    path.write_text(json.dumps(document), encoding="utf-8")
    return path


def _ref(root, **extra):
    return dict(dataset_directory=str(root / "dataset"), feature_directory=str(root / "features"), **extra)


def _models(tmp_path):
    # The run spec checks local references. It never deserializes these files.
    (tmp_path / "r.joblib").touch()
    (tmp_path / "u.pkl").touch()
    (tmp_path / "clv").mkdir()
    return {"retention": {"path": "r.joblib", "version": "fixture-r"},
            "uplift": {"path": "u.pkl", "version": "fixture-u"}, "clv": {"path": "clv"}}


def test_json_round_trip_is_independent_of_working_directory(tmp_path, monkeypatch):
    doc = _document()
    doc["models"]["retention"] = {"path": "future/retention.joblib"}
    doc["models"]["clv"] = {"path": str(tmp_path / "absolute-clv")}
    spec_path = _write(tmp_path, doc)
    other = tmp_path / "other"
    other.mkdir()
    monkeypatch.chdir(other)
    spec = load_run_spec(spec_path)
    export = spec.to_dict()
    assert export["models"]["retention"]["path"] == str(tmp_path / "future/retention.joblib")
    assert export["models"]["clv"]["path"] == str(tmp_path / "absolute-clv")
    assert load_run_spec(save_run_spec(spec, other / "saved.json")) == spec
    export["models"].clear()
    assert set(spec.to_dict()["models"]) == {"retention", "clv"}
    assert not (tmp_path / "outputs").exists()


@pytest.mark.parametrize(("value", "message"), [
    ('{"schema_version":1,"schema_version":1}', "duplicate JSON key"),
    ('{"schema_version":2,"run_id":"run","output_directory":"out"}', "schema_version"),
    ('{"schema_version":true,"run_id":"run","output_directory":"out"}', "schema_version"),
    ('{"schema_version":1,"output_directory":"out"}', "missing"),
    ('{"schema_version":1,"run_id":[],"output_directory":"out"}', "nonempty string"),
    ('{"schema_version":1,"run_id":"run","output_directory":"out","cohorts":{"unknown":{}}}', "unknown"),
    ('{"schema_version":1,"run_id":"run","output_directory":"out","extra":1e999}', "nonfinite"),
    ('{"schema_version":1,"run_id":"run","output_directory":"out","extra":NaN}', "invalid JSON number"),
])
def test_invalid_manifest(tmp_path, value, message):
    path = tmp_path / "run.json"
    path.write_text(value, encoding="utf-8")
    with pytest.raises(InputValidationError, match=message):
        load_run_spec(path)


def _pinned_ref(root):
    manifest = json.loads((root / "features/manifest.json").read_bytes())
    return _ref(root, dataset_id=manifest["dataset_id"], raw_database_sha256=manifest["raw_database_sha256"])


def _watch_final_publication(monkeypatch, root):
    opened = []
    open_path, read_parquet = Path.open, pd.read_parquet

    def checked_open(path, *args, **kwargs):
        if path.is_relative_to(root):
            assert path.name == "manifest.json"
            opened.append(path)
        return open_path(path, *args, **kwargs)

    def checked_parquet(path, *args, **kwargs):
        if isinstance(path, (str, Path)):
            assert not Path(path).is_relative_to(root), f"read final Parquet: {path}"
        return read_parquet(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", checked_open)
    monkeypatch.setattr(pd, "read_parquet", checked_parquet)
    return opened


def test_cost_without_models_uses_existing_cost_pipeline(tmp_path, monkeypatch):
    history = publish_facts(tmp_path / "history", "history", T0)
    target = publish_facts(tmp_path / "holdout", "holdout", VALIDATION_T0)
    final = publish_ips(tmp_path / "sealed", "sealed", T0)
    doc = _document()
    doc["cohorts"] = {"cost_training": _ref(history), "cost_validation": _ref(target),
                      "final_evaluation": _pinned_ref(final)}
    opened = _watch_final_publication(monkeypatch, final)
    doc["stages"]["cost"] = {"config": asdict(CONFIG), "frozen_at": VALIDATION_T0.isoformat()}
    spec = load_run_spec(_write(tmp_path, doc))
    assert not opened
    handles = resolve_stage_inputs(spec, "cost")
    assert set(opened) == {final / "dataset/manifest.json", final / "features/manifest.json"}

    estimate = estimate_simulator_coupon_costs(**handles["estimate"])
    report = evaluate_coupon_costs(estimate, **handles["evaluate"], frozen_costs=freeze_coupon_costs(estimate))
    assert report["status"] == "evaluated"
    assert report["pre_outcome_freeze"] == "unverified"

    doc["cohorts"]["cost_validation"] = _ref(history)
    handles = resolve_stage_inputs(load_run_spec(_write(tmp_path, doc)), "cost")
    with pytest.raises(InputValidationError, match="training/evaluation dataset overlap"):
        estimate_simulator_coupon_costs(**handles["estimate"])

    doc["cohorts"]["cost_validation"] = _ref(target)
    doc["stages"]["cost"]["frozen_at"] = T0.isoformat()
    handles = resolve_stage_inputs(load_run_spec(_write(tmp_path, doc)), "cost")
    with pytest.raises(InputValidationError, match="historical observation boundary after freeze"):
        estimate_simulator_coupon_costs(**handles["estimate"])


def _planning(tmp_path, options):
    paths = {}
    for name in ("eligibility", "coupons", "redemptions", "cost_inputs"):
        path = tmp_path / f"{name}.parquet"
        options[name].to_parquet(path, index=False)
        paths[name] = path.name
    return paths | {
        "budget": asdict(options["budget"]), "reporting": asdict(REPORT),
        "history_context": json.loads(json.dumps(asdict(options["history_context"]), default=str)),
        "history_policy": asdict(options["history_policy"]), "cost_metadata": {
            **asdict(options["cost_metadata"]), "as_of_at": T0.isoformat()},
        "algorithm": "greedy", "solver_config": {"time_limit": 5},
    }


def _phase_options():
    return {"roles": "roles.parquet", "split": {"namespace": "fixture", "source": "test", "seed": 7,
            "upstream_population_source": "model fixture", "upstream_customer_ids": ["legacy"]},
            "min_arm": 1, "min_events": 0, "cuts": [.2],
            "candidates": {"version": "v1", "max_candidates": 3,
                           "max_splits_per_feature": 2, "max_rule_groups": 2}}


@pytest.mark.parametrize("final_exists", [False, True])
def test_search_shares_development_and_only_opens_requested_publications(tmp_path, monkeypatch, final_exists):
    root = publish_ips(tmp_path / "development", "development", T0)
    handoff, plan = _handoff(root)
    feature = handoff.roster
    pd.DataFrame({"customer_id": feature.customer_id,
                  "role": ["train", "discovery", "confirmation", "confirmation"]}).to_parquet(tmp_path / "roles.parquet")
    final = tmp_path / "sealed"
    final_ref = (_pinned_ref(publish_ips(final, "sealed", T0)) if final_exists
                 else _ref(final, dataset_id="sealed", raw_database_sha256="b" * 64))
    opened = _watch_final_publication(monkeypatch, final)
    doc = _document()
    doc["cohorts"] = {"phase_c_development": _ref(root), "policy_search": _ref(root),
                      "final_evaluation": final_ref}
    doc["stages"]["phase_c"] = _phase_options()
    doc["stages"]["policy_search"] = {"planning": _planning(tmp_path, plan), "method": "exhaustive",
                                     "seed": 13, "max_evaluations": 2, "comparison": {
                                         "scenario_id": "fixed", "pareto_directions": {"purchase_rate_28d": "max"}}}
    spec = load_run_spec(_write(tmp_path, doc))
    assert not opened
    with pytest.raises(InputValidationError, match="missing retention model"):
        resolve_stage_inputs(spec, "phase_c")
    opened.clear()

    official = run_spec.load_simulator_policy_value_inputs
    publications = []

    def load(dataset_directory, feature_directory):
        assert "sealed" not in dataset_directory.parts
        publications.append(dataset_directory)
        return official(dataset_directory, feature_directory)

    monkeypatch.setattr(run_spec, "load_simulator_policy_value_inputs", load)
    doc["models"] = _models(tmp_path)
    spec = load_run_spec(_write(tmp_path, doc))
    assert not publications and not opened
    analysis = resolve_stage_inputs(spec, "phase_c")
    search = resolve_stage_inputs(spec, "policy_search")
    assert publications == [root / "dataset", root / "dataset"]
    assert set(opened) == ({final / "dataset/manifest.json", final / "features/manifest.json"} if final_exists else set())
    assert analysis["analysis"]["split"].upstream_customer_ids == ("legacy",)
    assert analysis["analysis"]["split"].seed == 7
    assert analysis["candidates"]["max_candidates"] == 3
    inspect.signature(analyze_simulator_uplift).bind(handoff=handoff, **analysis["analysis"])
    assert search["search"]["planning_inputs"]["solver_config"].time_limit == 5
    assert search["comparison"]["pareto_directions"] == {"purchase_rate_28d": "max"}
    assert search["comparison"]["experiment_log"] == root / "features/experiment_log.parquet"
    inspect.signature(search_simulator_weekly_fixed_log).bind(
        candidate_set=None, handoff=handoff, **search["search"])
    comparison = search["comparison"]
    comparison["search_inputs"]["inputs"] = handoff.integrated
    inspect.signature(compare_policies).bind(candidate_set=None, **comparison)
    assert "inputs" not in resolve_stage_inputs(spec, "policy_search")["comparison"]["search_inputs"]


def test_final_publication_aliases_rejected_without_loading_outcomes(tmp_path, monkeypatch):
    root = publish_ips(tmp_path / "development", "development", T0)
    manifest = json.loads((root / "features/manifest.json").read_bytes())
    final_ref = _ref(tmp_path / "sealed", dataset_id=manifest["dataset_id"],
                     raw_database_sha256=manifest["raw_database_sha256"])
    doc = _document()
    doc["models"] = _models(tmp_path)
    doc["cohorts"].update(phase_c_development=_ref(root), final_evaluation=final_ref)
    doc["stages"]["phase_c"] = _phase_options()
    monkeypatch.setattr(run_spec, "load_simulator_policy_value_inputs",
                        lambda **_: pytest.fail("opened outcomes before separating final publication"))
    with pytest.raises(InputValidationError, match="cannot read the final"):
        resolve_stage_inputs(load_run_spec(_write(tmp_path, doc)), "phase_c")

    doc["stages"]["phase_c"]["roles"] = "sealed/features/experiment_log.parquet"
    with pytest.raises(InputValidationError, match="development input cannot read"):
        load_run_spec(_write(tmp_path, doc))


def test_final_feature_manifest_is_rejected_before_opening_development_outcomes(tmp_path, monkeypatch):
    root = publish_ips(tmp_path / "development", "development", T0)
    unrelated = publish_ips(tmp_path / "other", "other", T0)
    manifest = json.loads((unrelated / "features/manifest.json").read_bytes())
    doc = _document()
    doc["models"] = _models(tmp_path)
    doc["cohorts"] = {
        "phase_c_development": _ref(root) | {"feature_directory": str(unrelated / "features")},
        "final_evaluation": _ref(tmp_path / "sealed", dataset_id=manifest["dataset_id"],
                                 raw_database_sha256=manifest["raw_database_sha256"]),
    }
    doc["stages"]["phase_c"] = _phase_options()
    monkeypatch.setattr(run_spec, "load_simulator_policy_value_inputs",
                        lambda **_: pytest.fail("opened outcomes before separating final publication"))
    with pytest.raises(InputValidationError, match="cannot read the final"):
        resolve_stage_inputs(load_run_spec(_write(tmp_path, doc)), "phase_c")


@pytest.mark.parametrize(("stage", "problem", "error"), [
    ("phase_c", "dataset_id", "manifest dataset_id differs"),
    ("policy_search", "raw_database_sha256", "manifest raw_database_sha256 differs"),
    ("phase_c", "copy", "cannot read the final"),
    ("cost", "copy", "cannot read the final"),
    ("phase_c", "missing_manifest", "cannot read UTF-8 JSON"),
    ("phase_c", "invalid_manifest", "cannot read UTF-8 JSON"),
    ("phase_c", "partial_publication", "missing final_evaluation"),
])
def test_existing_final_publication_blocks_resolution_before_official_loaders(tmp_path, monkeypatch, stage, problem, error):
    root = publish_ips(tmp_path / "development", "development", T0)
    final = tmp_path / "sealed"
    if problem in ("dataset_id", "raw_database_sha256", "copy"):
        copytree(root, final)
    else:
        publish_ips(final, "sealed", T0)
    final_ref = _pinned_ref(final)
    if problem == "dataset_id":
        final_ref[problem] = "stale"
    elif problem == "raw_database_sha256":
        final_ref[problem] = "b" * 64
    elif problem == "missing_manifest":
        (final / "features/manifest.json").unlink()
    elif problem == "invalid_manifest":
        (final / "features/manifest.json").write_text("{", encoding="utf-8")
    elif problem == "partial_publication":
        final_ref["feature_directory"] = str(final / "missing")

    doc = _document()
    doc["models"] = _models(tmp_path) if stage != "cost" else {}
    doc["cohorts"]["final_evaluation"] = final_ref
    if stage == "cost":
        history = publish_facts(tmp_path / "history", "history", T0)
        doc["cohorts"].update(cost_training=_ref(history), cost_validation=_ref(root))
        doc["stages"][stage] = {"config": asdict(CONFIG), "frozen_at": VALIDATION_T0.isoformat()}
    elif stage == "policy_search":
        _, plan = _handoff(root)
        doc["cohorts"][stage] = _ref(root)
        doc["stages"][stage] = {"planning": _planning(tmp_path, plan), "method": "exhaustive",
                                "seed": 13, "max_evaluations": 2}
    else:
        doc["cohorts"]["phase_c_development"] = _ref(root)
        doc["stages"][stage] = _phase_options()

    def unexpected_load(**_):
        pytest.fail("official loader called before rejecting final publication")

    monkeypatch.setattr(run_spec, "load_simulator_cost_inputs", unexpected_load)
    monkeypatch.setattr(run_spec, "load_simulator_policy_value_inputs", unexpected_load)
    opened = _watch_final_publication(monkeypatch, final)
    spec = load_run_spec(_write(tmp_path, doc))
    assert not opened
    with pytest.raises(InputValidationError, match=error):
        resolve_stage_inputs(spec, stage)


def _select_policy(tmp_path, doc):
    policy = PolicyCandidate("P0", "v1", "Fixture", "test")
    path = save_policy_candidate(policy, tmp_path / "selected.json")
    doc["selected_policy"] = {"path": path.name, "configuration_fingerprint": policy.configuration_fingerprint()}
    return policy


def test_runner_uses_explicit_selection_and_needs_no_existing_target(tmp_path, monkeypatch):
    doc = _document()
    doc["models"] = _models(tmp_path)
    doc["stages"]["final_runner"] = {
        "n_customers": 20, "budget_per_customer": "1.500", "simulator_seed": 1,
        "assignment_seed": 2, "random_seed": 3, "experiment": {
            "experiment_id": "fixture", "version": "v1", "allocation_weights": [1, 2, 1, 1, 1]},
        "power_scenarios": [{"comparison": pair, "baseline_rate": .1, "mde_absolute": .02,
                             "direction": "increase", "censoring_rate": .1,
                             "assumption_source": "fixture"} for pair in (["B", "D2"], ["C", "D2"])],
        "planning": {"reporting": asdict(REPORT), "history_policy": {
            "block_active_unused": False, "block_previously_redeemed": False, "minimum_send_interval": "0d"}},
    }
    monkeypatch.setattr(run_spec, "load_simulator_policy_value_inputs",
                        lambda **_: pytest.fail("Runner must not open a future publication"))
    with pytest.raises(InputValidationError, match="selected policy JSON"):
        resolve_stage_inputs(load_run_spec(_write(tmp_path, doc)), "final_runner")

    policy = _select_policy(tmp_path, doc)
    result = resolve_stage_inputs(load_run_spec(_write(tmp_path, doc)), "final_runner")
    run = result["runner"]
    assert run["spec"].allocation_weights == (1, 2, 1, 1, 1)
    assert run["budget_per_customer"] == "1.500"
    assert run["power_plan"].experiment_id == "fixture"
    assert result["planning"]["profile"].configuration_fingerprint() == policy.configuration_fingerprint()
    assert not run["output"].exists()

    def prepare_inputs(features, clv_history):
        return {"retention": None, "uplift": None, "clv": None}, result["planning"]

    inspect.signature(run_experiment).bind(prepare_inputs=prepare_inputs, **run)


def test_existing_final_publication_is_opened_only_for_explicit_final_stage(tmp_path):
    root = publish_ips(tmp_path / "heldout", "heldout", T0)
    _, options = _handoff(root)
    doc = _document()
    doc["models"] = _models(tmp_path)
    manifest = json.loads((root / "features/manifest.json").read_bytes())
    doc["cohorts"]["final_evaluation"] = _ref(
        root, dataset_id=manifest["dataset_id"], raw_database_sha256=manifest["raw_database_sha256"])
    doc["stages"]["final_evaluation"] = {"planning": _planning(tmp_path, options)}
    with pytest.raises(InputValidationError, match="selected policy JSON"):
        resolve_stage_inputs(load_run_spec(_write(tmp_path, doc)), "final_evaluation")
    policy = _select_policy(tmp_path, doc)
    result = resolve_stage_inputs(load_run_spec(_write(tmp_path, doc)), "final_evaluation")
    assert result["source"].experiment_log == root / "features/experiment_log.parquet"
    assert result["planning"]["profile"] == policy
    assert "runner" not in result
