"""Exercise stage boundaries with explicit fixture predictions and official ledgers."""

from dataclasses import asdict, replace
import json
import os
from pathlib import Path
from shutil import copytree
import sys

import numpy as np
import pandas as pd
import pytest

from clv.bundle import file_sha256

from final_strategy import run_workflow as workflow
from final_strategy.allocation_objective import GROSS, NET_VALUE
from final_strategy.__main__ import main
from final_strategy.experiment_runner import verify_experiment_receipt
from final_strategy.policy_persistence import load_policy_candidate, save_policy_candidate
from final_strategy.policy_search import PolicyCandidate
from final_strategy.run_spec import _runner_stage, load_run_spec
from final_strategy.tests.test_policy_execution import fixture_inputs
from final_strategy.tests.test_run_spec import _document, _models, _phase_options, _pinned_ref, _planning, _ref, _write, _watch_final_publication
from final_strategy.tests.test_simulator_cost_inputs import CONFIG, T0, VALIDATION_T0, _later_config, publish_facts
from final_strategy.tests.test_simulator_policy_value_inputs import _handoff, publish_facts as publish_ips
from final_strategy.tests.test_weekly_planning import REPORT


def _json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _call(monkeypatch, capsys, stage, spec, *args):
    monkeypatch.setattr(sys, "argv", ["final_strategy", "run", stage, "--spec", str(spec), *args])
    main()
    return json.loads(capsys.readouterr().out)


@pytest.mark.parametrize("net_value", [False, True], ids=["legacy", "net-value"])
def test_staged_workflow_with_official_ledgers(tmp_path, monkeypatch, capsys, net_value):
    gross = 1000 if net_value else None
    training = publish_facts(tmp_path / "training", "train", T0)
    validation = publish_facts(tmp_path / "validation", "validate", VALIDATION_T0)
    development = publish_ips(tmp_path / "development", "develop", VALIDATION_T0)
    final = publish_ips(tmp_path / "sealed", "sealed", VALIDATION_T0)
    handoff, planning = _handoff(development, gross=gross)
    plan = _planning(tmp_path, planning)
    plan["history_context"]["known_at"] = VALIDATION_T0.isoformat()
    plan["history_context"]["observed_until_at"] = VALIDATION_T0.isoformat()
    plan["budget"]["amount"] = "200"
    del plan["cost_inputs"], plan["cost_metadata"]
    pd.DataFrame({"customer_id": handoff.roster.customer_id,
                  "role": ["train", "train", "discovery", "confirmation"]}).to_parquet(tmp_path / "roles.parquet")
    (tmp_path / "sim.json").write_text(json.dumps(_later_config()), encoding="utf-8")
    doc = _document()
    doc.update(models=_models(tmp_path), cohorts={
        "cost_training": _ref(training), "cost_validation": _ref(validation),
        "phase_c_development": _ref(development), "policy_search": _ref(development),
        "final_evaluation": _pinned_ref(final),
    })
    for model in doc["models"].values():
        model["version"] = "fixture"
    for key in ("training_roster", "selection_roster"):
        roster = tmp_path / f"{key}.json"
        roster.write_text("[]", encoding="utf-8")
        doc["models"]["uplift"][key] = roster.name
    doc["stages"] = {
        "cost": {"config": asdict(CONFIG), "frozen_at": VALIDATION_T0.isoformat()},
        "phase_c": _phase_options(),
        "policy_search": {"planning": plan, "method": "exhaustive", "seed": 7, "max_evaluations": 1},
        "final_runner": {
            "n_customers": 10, "simulator_config": "sim.json", "simulator_seed": 17, "assignment_seed": 21,
            "random_seed": 29, "budget_per_customer": "92.5", "experiment": {"experiment_id": "fixture", "version": "1", "allocation_weights": [1, 1, 1, 1, 1]},
            "planning": {"reporting": asdict(REPORT), "history_policy": asdict(planning["history_policy"])},
        },
    }
    if net_value:
        doc.update(schema_version=2, objective=NET_VALUE)
        doc["models"]["gross_4w"] = {"version": "fixture-gross"}
        doc["stages"]["final_runner"]["customer_id_prefix"] = "FINAL-FIXTURE"
    spec_path = _write(tmp_path, doc)
    spec = load_run_spec(spec_path)
    root = tmp_path / "outputs"
    calls = []
    opened = _watch_final_publication(monkeypatch, final)

    def fixture_handoff(feature_directory, *, raw_dataset, **kwargs):
        assert raw_dataset == development / "dataset"
        assert feature_directory == development / "features"
        calls.append("development")
        return handoff

    def fixture_batches(features, feature_directory, *, raw_dataset, **kwargs):
        assert feature_directory == root / "experiment/bundle/baseline/features"
        assert raw_dataset == root / "experiment/bundle/baseline/dataset"
        calls.append("runner")
        assert kwargs.get("require_gross_4w", False) == net_value
        return fixture_inputs(features, pd.read_parquet(feature_directory / "clv_weekly_inputs.parquet"), gross=gross)[0]

    def cohort_planning(features, history):
        _, options = fixture_inputs(features, history)
        return {key: options[key] for key in ("eligibility", "coupons", "redemptions", "history_context")}

    monkeypatch.setattr(workflow, "predict_weekly_inputs", fixture_handoff)
    monkeypatch.setattr(workflow, "_predict_weekly_batches", fixture_batches)
    assert _call(monkeypatch, capsys, "validate", spec_path)["status"] == "valid_declaration"
    assert not opened and not root.exists()
    with pytest.raises(ValueError, match="selected policy JSON"):
        workflow.run_workflow(spec, "experiment", output=root / "missing-selection")
    assert _call(monkeypatch, capsys, "cost", spec_path)["status"] == "complete"
    frozen = _json(root / "cost/frozen-costs.json")
    assert frozen["document"]["estimate_status"] == "complete"
    assert _json(root / "cost/cost-evaluation.json")["pre_outcome_freeze"] == "unverified"
    assert not calls
    assert _call(monkeypatch, capsys, "phase-c", spec_path)["status"] == "complete"
    phase_c = _json(root / "phase-c/candidates.json")
    assert "P0" in phase_c["entries"]
    assert _call(monkeypatch, capsys, "search", spec_path)["status"] == "complete"
    assert calls == ["development", "development"]
    fixed = _json(root / "search/fixed-log.json")
    assert fixed["evaluated_count"] == 1 and fixed["independent_observations"] == 0
    assert len(fixed["results"]["P0"]["result"]["metrics"]) == 6
    assert _json(root / "search/phase-a-b.json")["status"] == "complete"
    assert set(opened) == {final / "dataset/manifest.json", final / "features/manifest.json"}

    with pytest.raises(ValueError, match="no evaluated official plan"):
        workflow.run_workflow(spec, "select", candidate_id="wrong")
    assert _json(root / "select/stage-manifest.json")["status"] == "failed"
    with pytest.raises(FileExistsError):
        workflow.run_workflow(spec, "select", candidate_id="P0")

    search_file = root / "search/fixed-log.json"
    before = search_file.read_bytes()
    search_file.write_bytes(before + b" ")
    with pytest.raises(ValueError, match="artifact changed"):
        workflow.run_workflow(spec, "select", candidate_id="P0", output=root / "modified-artifact")
    search_file.write_bytes(before)
    changed_doc = spec.to_dict()
    changed_doc["stages"]["policy_search"]["seed"] += 1
    changed = tmp_path / "changed.json"
    changed.write_text(json.dumps(changed_doc), encoding="utf-8")
    with pytest.raises(ValueError, match="settings differ"):
        workflow.run_workflow(load_run_spec(changed), "select", candidate_id="P0", output=root / "different-input")

    if net_value:
        changed_doc = spec.to_dict()
        changed_doc["objective"] = "uplift_x_clv_52w_v1"
        changed.write_text(json.dumps(changed_doc), encoding="utf-8")
        with pytest.raises(ValueError, match="settings differ"):
            workflow.run_workflow(load_run_spec(changed), "select", candidate_id="P0", output=root / "legacy-objective")

    for change in ("rules", "version", "registration", "summary", "projection", "missing"):
        source = copytree(root / "search", tmp_path / f"search-{change}")
        candidate_index = _json(source / "candidates.json")
        entry = candidate_index["entries"]["P0"]
        policy_path = source / entry["file"]
        policy = load_policy_candidate(policy_path)
        fixed_path = source / "fixed-log.json"
        evaluation = _json(fixed_path)
        summary = evaluation["results"]["P0"]["result"]["summary"]
        if change == "rules":
            policy = replace(policy, policies=tuple(replace(rule, allow_candidate=False) for rule in policy.policies))
        elif change == "version":
            policy = replace(policy, version="unevaluated")
        elif change == "registration":
            evaluation["arms"][0]["configuration_fingerprint"] = "a" * 64
        elif change == "summary":
            summary["policy_id"] = "other"
        elif change == "projection":
            summary["itt_projection"]["policy_version"] = "other"
        else:
            del summary["itt_projection"]
        policy_path.unlink()
        save_policy_candidate(policy, policy_path)
        entry["configuration_fingerprint"] = policy.configuration_fingerprint()
        (source / "candidates.json").write_text(json.dumps(candidate_index), encoding="utf-8")
        fixed_path.write_text(json.dumps(evaluation), encoding="utf-8")
        manifest_path = source / "stage-manifest.json"
        manifest = _json(manifest_path)
        for name in (entry["file"], "candidates.json", "fixed-log.json"):
            manifest["files"][name] = file_sha256(source / name)
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

        output = root / f"reject-{change}"
        with pytest.raises(ValueError, match="evaluated policy identity differs"):
            workflow.run_workflow(spec, "select", source=source, output=output, candidate_id="P0")
        assert _json(output / "stage-manifest.json")["status"] == "failed"
        assert not (output / "selected-policy.json").exists()
        assert not (output / "run-spec.json").exists()

    select = root / "select-retry"
    assert _call(monkeypatch, capsys, "select", spec_path, "--candidate-id", "P0", "--output", str(select))["status"] == "complete"
    selected = load_policy_candidate(select / "selected-policy.json")
    assert selected.configuration_fingerprint() == phase_c["entries"]["P0"]["configuration_fingerprint"]
    final_spec = select / "run-spec.json"
    with pytest.raises(SystemExit) as error:
        _call(monkeypatch, capsys, "experiment", final_spec, "--output", str(root / "without-cohort"))
    assert error.value.code == 1 and "explicit cohort eligibility and history" in capsys.readouterr().err
    assert not (root / "without-cohort/bundle").exists()

    # Upstream steps remain reusable if an experiment-only reference is added after selection.
    training_ids = tmp_path / "combined-training-ids.json"
    training_ids.write_text('["external-training-customer"]', encoding="utf-8")
    final_doc = load_run_spec(final_spec).to_dict()
    final_doc["stages"]["final_runner"]["training_customer_ids"] = str(training_ids)
    augmented_spec = tmp_path / "selected-with-training-evidence.json"
    augmented_spec.write_text(json.dumps(final_doc), encoding="utf-8")
    experiment = workflow.run_workflow(load_run_spec(augmented_spec), "experiment", prepare_planning=cohort_planning)
    bundle = Path(experiment["bundle"])
    receipt = verify_experiment_receipt(bundle)
    assert set(receipt["by_arm"]) == {"A", "B", "C", "D1", "D2"}
    assert sum(row["itt"] for row in receipt["by_arm"].values()) == 10
    assert receipt["selected_ids"]
    run_manifest = _json(bundle / "manifest.json")
    assert run_manifest["evaluation_dataset_id"] != handoff.roster.dataset_id.iloc[0]
    assert run_manifest["cost_provenance"]["evidence"]["cost_origin"]["target_verification"] == "audited_raw"
    with pytest.raises(ValueError, match="Runner bundle differs"):
        workflow.run_workflow(load_run_spec(final_spec), "report", output=root / "wrong-report")
    assert not (root / "wrong-report").exists()
    assert _call(monkeypatch, capsys, "report", augmented_spec)["status"] == "complete"
    assert calls[-1:] == ["runner"] and len(calls) == 3
    assert (root / "report/metrics.png").read_bytes().startswith(b"\x89PNG")
    report = _json(root / "report/summary.json")
    assert report["roi"] is None
    if net_value:
        assert receipt["generation_inputs"]["customer_id_prefix"] == "FINAL-FIXTURE"
        assert receipt["generation_inputs"]["raw_schema_version"] == 6
        assert all(uid.startswith("FINAL-FIXTURE-") for uid in receipt["selected_ids"])
        assert report["no_session_interpretation"] == "producer_definition_confirmation_pending"
        assert report["allocation_objective"] == NET_VALUE
        assert {row["arm_id"]: row["allocation_objective"] for row in report["arms"]} == {
            "A": "none", "B": "random_candidate_order", "C": "uplift_score", "D1": NET_VALUE, "D2": NET_VALUE}
        assert GROSS in pd.read_parquet(bundle / "planning_inputs.parquet")
        assert fixed["results"]["P0"]["result"]["summary"]["objective_evidence"]["id"] == NET_VALUE


@pytest.mark.parametrize(("args", "exit_code"), [
    (["invalid"], 2), (["validate"], 2), (["select", "--spec", "unknown"], 2),
    (["validate", "--spec", "unknown"], 1),
])
def test_cli_argument_and_input_errors(monkeypatch, capsys, args, exit_code):
    monkeypatch.setattr(sys, "argv", ["final_strategy", "run", *args])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == exit_code
    assert capsys.readouterr().err


def test_validate_allows_unavailable_models(tmp_path, monkeypatch, capsys):
    doc = _document()
    doc["models"] = {"uplift": {"path": "missing.pkl"}}
    doc["stages"]["phase_c"] = _phase_options()
    spec_path = _write(tmp_path, doc)
    assert _call(monkeypatch, capsys, "validate", spec_path)["status"] == "valid_declaration"
    assert not (tmp_path / "outputs").exists()

    with pytest.raises(SystemExit) as error:
        _call(monkeypatch, capsys, "phase-c", spec_path)
    assert error.value.code == 1 and "missing retention model" in capsys.readouterr().err
    assert _json(tmp_path / "outputs/phase-c/stage-manifest.json")["status"] == "failed"


def test_net_value_runner_rejects_reused_seed_without_a_prefix(tmp_path):
    (tmp_path / "manifest.json").write_text('{"seed": 17}', encoding="utf-8")
    document = dict(objective=NET_VALUE, output_directory=str(tmp_path / "out"),
                    cohorts={"policy_search": {"dataset_directory": str(tmp_path)}})
    options = dict(n_customers=10, budget_per_customer="5", simulator_seed=17, assignment_seed=21, random_seed=29,
                   experiment=dict(experiment_id="fixture", version="1", allocation_weights=[1, 1, 1, 1, 1]), planning={})
    with pytest.raises(ValueError, match="Simulator seed overlaps policy_search"):
        _runner_stage(document, options, {}, None)


def test_selection_accepts_an_alias_at_its_registered_version():
    representative = PolicyCandidate("P0", "v1", "baseline", "test")
    alias = replace(representative, policy_id="alias", version="v2")
    fingerprint = representative.configuration_fingerprint()
    identity = dict(policy_id="P0", policy_version="v1", configuration_fingerprint=fingerprint)
    fixed = {
        "arms": [dict(policy_id="P0", configuration_fingerprint=fingerprint,
                      aliases=[asdict(representative), asdict(alias)])],
        "results": {"P0": {"status": "withheld", "result": {"summary": identity | {"itt_projection": identity}}}},
    }
    workflow._require_evaluated_policy(alias, fixed, "alias")

    extended = np.longdouble("0.50000000000000000005")
    if str(extended) != "0.5":
        changed = replace(alias, segmentation=replace(alias.segmentation, churn_threshold=extended))
        assert changed.configuration_fingerprint() == fingerprint
        with pytest.raises(ValueError, match="evaluated policy identity differs"):
            workflow._require_evaluated_policy(changed, fixed, "alias")


@pytest.mark.parametrize(("stage", "reference", "kind"), [
    ("phase-c", "training_roster", "relative"),
    ("phase-c", "training_roster", "absolute"),
    ("phase-c", "path", "model"),
    ("search", "selection_roster", "absolute"),
    ("select", "path", "directory"),
    ("phase-c", "path", "symlink"),
    ("phase-c", "training_roster", "hardlink"),
])
def test_development_rejects_final_files_before_producer_or_hash(tmp_path, monkeypatch, stage, reference, kind):
    final = tmp_path / "assets" / "sealed"
    for directory in ("dataset", "features"):
        (final / directory).mkdir(parents=True)
    log = final / "features" / "experiment_log.parquet"
    log.write_bytes(b"sealed")
    doc = _document()
    doc["cohorts"]["final_evaluation"] = _ref(final, dataset_id="sealed", raw_database_sha256="b" * 64)
    if kind == "relative":
        path = log.relative_to(tmp_path)
    elif kind == "directory":
        path = final.parent
    elif kind == "symlink":
        path = tmp_path / "model-directory"
        path.mkdir()
        try:
            (path / "alias.parquet").symlink_to(log)
        except OSError as exc:
            pytest.skip(f"file symlinks unavailable: {exc}")
    elif kind == "hardlink":
        path = tmp_path / "roster-alias.parquet"
        os.link(log, path)
    else:
        path = log
    role = "clv" if kind in ("directory", "symlink") else "uplift"
    doc["models"][role] = {reference: str(path)}
    doc["stages"]["phase_c"] = _phase_options()
    spec = load_run_spec(_write(tmp_path, doc))
    opened = _watch_final_publication(monkeypatch, final)

    def forbidden(*args, **kwargs):
        pytest.fail("read inputs or computed a hash before checking final publication paths")

    monkeypatch.setattr(workflow, "file_sha256", forbidden)
    monkeypatch.setattr(workflow, "resolve_stage_inputs", forbidden)
    with pytest.raises(ValueError, match="development input cannot read the final"):
        workflow.run_workflow(spec, stage)
    assert not opened
