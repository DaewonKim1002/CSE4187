"""Run one declared Final Strategy stage and publish its verified inputs and outputs."""

from decimal import Decimal
from os.path import samestat
from pathlib import Path
from time import perf_counter

from clv.bundle import file_sha256

from .coupon_cost_validation import evaluate_coupon_costs, freeze_coupon_costs
from .experiment_report import export_experiment_report
from .allocation_objective import NET_VALUE
from .experiment_sources import baseline_directory
from .experiment_runner import run_experiment, verify_experiment_receipt
from .pipeline import _jsonable
from .policy_candidates import CandidateSet, generate_candidates
from .policy_comparison import compare_policies
from .policy_execution import _json, _publish
from .policy_persistence import load_policy_candidate, save_policy_candidate
from .policy_search import _fingerprint, run_policy_search
from .policy_value import evaluate_policy_value
from .run_spec import RunSpec, _check_development_paths, load_run_spec, resolve_stage_inputs
from .simulator_cost_inputs import estimate_simulator_coupon_costs, load_simulator_cost_inputs
from .simulator_policy_value_inputs import analyze_simulator_uplift, search_simulator_weekly_fixed_log
from .validation import InputValidationError
from .weekly_prediction_adapter import _predict_weekly_batches, predict_weekly_inputs


STAGES = ("validate", "cost", "phase-c", "search", "select", "experiment", "report")
_MANIFEST = "stage-manifest.json"
_COHORTS = {
    "cost": ("cost_training", "cost_validation"), "phase-c": ("phase_c_development",),
    "search": ("policy_search",),
}
_PLANNING_TABLES = ("eligibility", "coupons", "redemptions", "cost_inputs")


def _require(condition, message):
    if not condition:
        raise InputValidationError(f"workflow: {message}")


def _check_development_file(cohorts, path):
    _check_development_paths(cohorts, (path, path.resolve()))
    final = cohorts.get("final_evaluation")
    if final is None or not path.is_file():
        return
    identity = path.stat()
    if identity.st_nlink <= 1:
        return
    # Hard links have different resolved paths but still expose the same file.
    for key in ("dataset_directory", "feature_directory"):
        for protected in Path(final[key]).rglob("*"):
            _require(not protected.is_file() or not samestat(identity, protected.stat()),
                     "development input cannot read the final evaluation publication")


def _input_files(document, stage):
    cohorts = document.get("cohorts", {})
    inputs = [Path(cohorts[role][key]) / "manifest.json" for role in _COHORTS.get(stage, ())
              if role in cohorts for key in ("dataset_directory", "feature_directory")]
    if stage in ("phase-c", "search", "experiment"):
        inputs.extend(ref[key] for ref in document.get("models", {}).values()
                      for key in ("path", "training_roster", "selection_roster") if key in ref)
        stage_name = {"phase-c": "phase_c", "search": "policy_search", "experiment": "final_runner"}[stage]
        options = document.get("stages", {}).get(stage_name, {})
        inputs.extend(options[key] for key in ("roles", "simulator_config", "training_customer_ids") if key in options)
        planning = options.get("planning", {})
        inputs.extend(planning[key] for key in _PLANNING_TABLES if key in planning)
    if stage == "experiment":
        inputs.append(document["selected_policy"]["path"])

    files = set()
    for path in sorted(set(map(Path, inputs))):
        resolved = path.resolve()
        if stage in _COHORTS:
            _check_development_file(cohorts, path)
        if not resolved.is_dir():
            files.add(resolved)
            continue
        for item in resolved.rglob("*"):
            leaf = item.resolve()
            if stage in _COHORTS:
                _check_development_file(cohorts, item)
            if leaf.is_file():
                files.add(leaf)
    return sorted(files)


def _references(document, stage):
    return {str(path): file_sha256(path) for path in _input_files(document, stage)}


def _settings(document, stage):
    if stage not in _COHORTS:
        return document
    stage_name = {"cost": "cost", "phase-c": "phase_c", "search": "policy_search"}[stage]
    names = (stage_name, "phase_c") if stage == "search" else (stage_name,)
    roles = (*_COHORTS[stage], "final_evaluation")
    if stage == "search":
        roles += _COHORTS["phase-c"]
    cohorts = document.get("cohorts", {})
    stages = document.get("stages", {})
    settings = dict(schema_version=document["schema_version"], run_id=document["run_id"],
                    stages={name: stages[name] for name in names if name in stages},
                    cohorts={role: cohorts[role] for role in roles if role in cohorts})
    if stage == "search" and "objective" in document:
        settings["objective"] = document["objective"]
    if stage != "cost":
        settings["models"] = document.get("models", {})
    return settings


def _artifact(directory, document, stage):
    cohorts = document.get("cohorts", {})
    _check_development_paths(cohorts, (directory,))
    _check_development_file(cohorts, directory / _MANIFEST)
    manifest = _json(directory / _MANIFEST)
    _require(isinstance(manifest, dict) and manifest.get("schema_version") == 1
             and manifest.get("stage") == stage and manifest.get("run_id") == document["run_id"]
             and manifest.get("status") == "complete", f"invalid or incomplete {stage} artifact: {directory}")
    _require(manifest["settings_sha256"] == _fingerprint(_settings(document, stage)),
             f"{stage} settings differ from this Run Spec")
    _require(manifest["input_files"] == _references(document, stage), f"{stage} source references changed")
    files = manifest.get("files")
    _require(isinstance(files, dict) and files, f"missing {stage} artifact files")
    for name, digest in files.items():
        path = (directory / name).resolve()
        _check_development_file(cohorts, path)
        _require(path.is_relative_to(directory) and path.is_file() and file_sha256(path) == digest,
                 f"{stage} artifact changed: {name}")
    return manifest


def _tracked_json(directory, manifest, name):
    _require(name in manifest["files"], f"missing artifact {name}")
    return _json(directory / name)


def _save_candidates(directory, candidates):
    entries = {}
    (directory / "policies").mkdir()
    for index, policy in enumerate(candidates.policies):
        _require(policy.policy_id not in entries, f"duplicate policy ID {policy.policy_id}")
        name = f"policies/{index:04}.json"
        save_policy_candidate(policy, directory / name)
        entries[policy.policy_id] = dict(file=name, configuration_fingerprint=policy.configuration_fingerprint())
    _publish(directory / "candidates.json", dict(entries=entries, report=candidates.to_dict()))
    return ["candidates.json", *(entry["file"] for entry in entries.values())]


def _load_candidates(directory, manifest):
    index = _tracked_json(directory, manifest, "candidates.json")
    policies = []
    for policy_id, entry in index["entries"].items():
        _require(entry["file"] in manifest["files"], f"missing candidate file for {policy_id}")
        policy = load_policy_candidate(directory / entry["file"])
        _require(policy.policy_id == policy_id
                 and policy.configuration_fingerprint() == entry["configuration_fingerprint"],
                 f"candidate identity changed: {policy_id}")
        policies.append(policy)
    return CandidateSet(tuple(policies), index["report"])


def _cost(spec, output):
    data = resolve_stage_inputs(spec, "cost")
    estimate = estimate_simulator_coupon_costs(**data["estimate"])
    frozen = freeze_coupon_costs(estimate)
    evaluation = evaluate_coupon_costs(estimate, **data["evaluate"], frozen_costs=frozen)
    _publish(output / "frozen-costs.json", frozen.to_dict())
    _publish(output / "cost-evaluation.json", evaluation)
    return {
        "status": "complete" if evaluation["status"] == "evaluated" else "withheld",
        "reason": evaluation["withheld_reason"], "files": ["frozen-costs.json", "cost-evaluation.json"],
        "evidence": {"training": data["evaluate"]["training"].audit, "validation": data["evaluate"]["validation"].audit},
    }


def _cost_for_target(spec, directory, target, *, features=None):
    document = spec.to_dict()
    manifest = _artifact(directory, document, "cost")
    original = resolve_stage_inputs(spec, "cost")
    estimate_args = original["estimate"]
    frozen = freeze_coupon_costs(estimate_simulator_coupon_costs(**estimate_args))
    _require(frozen.to_dict() == _tracked_json(directory, manifest, "frozen-costs.json"),
             "cost freeze differs from reverified sources")
    return estimate_simulator_coupon_costs(
        **(estimate_args | {"target_features": target.historical_features if features is None else features,
                            "target_source": target})
    )


def _versions(references, metadata, *, canonical=False):
    for role, ref in references.items():
        if "version" in ref:
            entry = metadata["churn" if canonical and role == "retention" else role]
            version = entry.model_version if canonical else entry["model_version"]
            _require(version == ref["version"], f"{role} model version differs from declaration")


def _predict(inputs):
    handoff = predict_weekly_inputs(**inputs["prediction"])
    references = {key: value for key, value in inputs["model_references"].items()
                  if key != "gross_4w" or inputs["prediction"].get("require_gross_4w")}
    _versions(references, handoff.prediction_metadata, canonical=True)
    return handoff


def _phase_c(spec, output):
    data = resolve_stage_inputs(spec, "phase_c")
    analysis = analyze_simulator_uplift(handoff=_predict(data), **data["analysis"])
    candidates = generate_candidates(analysis, **data["candidates"])
    _publish(output / "analysis.json", _jsonable(analysis))
    files = _save_candidates(output, candidates)
    return {"files": ["analysis.json", *files], "evidence": data["analysis"]["inputs"].audit}


def _search(spec, output, source, cost_source):
    document = spec.to_dict()
    candidate_manifest = _artifact(source, document, "phase-c")
    phase_c = resolve_stage_inputs(spec, "phase_c")
    _require(phase_c["analysis"]["inputs"].audit == candidate_manifest["evidence"],
             "Phase C publication differs from candidate evidence")
    candidates = _load_candidates(source, candidate_manifest)
    data = resolve_stage_inputs(spec, "policy_search")
    handoff = _predict(data)
    search = data["search"]
    publication = search["inputs"]
    planning = search["planning_inputs"]
    estimate = None
    if "cost_inputs" not in planning:
        target = load_simulator_cost_inputs(publication.dataset_directory, publication.feature_directory)
        estimate = _cost_for_target(spec, cost_source, target)
        planning["cost_estimate"] = estimate
    fixed = search_simulator_weekly_fixed_log(candidate_set=candidates, handoff=handoff, **search).to_dict()
    _publish(output / "fixed-log.json", _jsonable(fixed))
    files = ["fixed-log.json", *_save_candidates(output, candidates)]

    if len(handoff.excluded):
        phase_ab = {"status": "withheld", "reason": "Phase A/B requires an all-scored roster; Phase D retains full ITT"}
    elif estimate is not None and estimate.status != "complete":
        phase_ab = {"status": "withheld", "reason": "cost_evidence_unavailable"}
    else:
        options = data["phase_a"] | {"inputs": handoff.integrated}
        if data["prediction"].get("require_gross_4w"):
            options["weekly_handoff"] = handoff
        if estimate is not None:
            options.update(cost_inputs=estimate.cost_inputs, cost_metadata=estimate.cost_metadata)
        if "comparison" in data:
            comparison = data["comparison"] | {"search_inputs": options}
            phase_ab = {"status": "complete", "comparison": compare_policies(candidates, **comparison).to_dict()}
        else:
            result = run_policy_search(candidates=candidates.policies, **options)
            values = {
                key: evaluate_policy_value(run, publication.experiment_log, evidence=publication.evidence).to_dict()
                for key, run in result.runs.items()
            }
            phase_ab = {"status": "complete", "plans": result.to_dict(), "ips": values}
    _publish(output / "phase-a-b.json", _jsonable(phase_ab))
    return {"files": [*files, "phase-a-b.json"], "evidence": publication.audit,
            "status": "complete" if fixed["evaluated_count"] else "withheld",
            "reason": None if fixed["evaluated_count"] else "no evaluated official plan",
            "candidate_source_manifest_sha256": file_sha256(source / _MANIFEST)}


def _require_evaluated_policy(policy, fixed, candidate_id, objective=None):
    registrations = [(arm, alias) for arm in fixed.get("arms", ()) for alias in arm.get("aliases", ())
                     if alias.get("policy_id") == candidate_id]
    missing = f"no evaluated official plan for candidate {candidate_id!r}"
    _require(policy is not None and len(registrations) == 1, missing)
    arm, alias = registrations[0]
    representative = arm.get("policy_id")
    evaluation = fixed.get("results", {}).get(representative, {})
    _require("result" in evaluation, missing)
    summary = evaluation["result"].get("summary", {})
    projection = summary.get("itt_projection", {})
    versions = [entry.get("version") for entry in arm["aliases"] if entry.get("policy_id") == representative]
    fingerprint = policy.configuration_fingerprint()
    # The existing behavior fingerprint rounds these two fields to Python float.
    # Registered Phase C aliases contain their original JSON numeric thresholds.
    segmentation = alias.get("segmentation", {})
    thresholds_match = all(type(segmentation.get(key)) in (int, float)
                           and Decimal(str(segmentation[key])) == Decimal(str(getattr(policy.segmentation, key)))
                           for key in ("churn_threshold", "uplift_threshold"))
    _require(alias.get("version") == policy.version and representative and len(versions) == 1 and versions[0]
             and arm.get("configuration_fingerprint") == fingerprint and thresholds_match
             and all(record.get("policy_id") == representative and record.get("policy_version") == versions[0]
                     and record.get("configuration_fingerprint") == fingerprint for record in (summary, projection)),
             f"evaluated policy identity differs for candidate {candidate_id!r}")
    if objective == NET_VALUE:
        _require(summary.get("objective_evidence", {}).get("id") == objective
                 and projection.get("objective_evidence") == summary["objective_evidence"]
                 and summary.get("execution_fingerprint") is not None
                 and projection.get("itt_execution_fingerprint") == summary["execution_fingerprint"],
                 f"evaluated allocation objective differs for candidate {candidate_id!r}")
    else:
        _require("objective_evidence" not in summary, "unexpected evaluated allocation objective")


def _select(spec, output, source, candidate_id):
    _require(isinstance(candidate_id, str) and bool(candidate_id.strip()), "select requires a candidate ID")
    document = spec.to_dict()
    manifest = _artifact(source, document, "search")
    search = resolve_stage_inputs(spec, "policy_search")["search"]
    _require(search["inputs"].audit == manifest["evidence"], "search publication differs from selection evidence")
    candidates = _load_candidates(source, manifest)
    policy = next((item for item in candidates.policies if item.policy_id == candidate_id), None)
    fixed = _tracked_json(source, manifest, "fixed-log.json")
    _require_evaluated_policy(policy, fixed, candidate_id, document.get("objective"))
    chosen = save_policy_candidate(policy, output / "selected-policy.json")
    selected = {"path": str(chosen), "configuration_fingerprint": policy.configuration_fingerprint()}
    _publish(output / "run-spec.json", document | {"selected_policy": selected})
    load_run_spec(output / "run-spec.json")
    _publish(output / "selection.json", dict(
        selected_policy=selected, policy_id=policy.policy_id, policy_version=policy.version,
        search_directory=str(source), search_manifest_sha256=file_sha256(source / _MANIFEST),
        dispatch_authorized=False, pre_outcome_freeze="unverified",
    ))
    return {"files": ["selected-policy.json", "selection.json", "run-spec.json"], "evidence": manifest["evidence"]}


def _experiment(spec, output, cost_source, prepare_planning):
    data = resolve_stage_inputs(spec, "final_runner")
    # These tables need to match the newly generated baseline's exact roster and snapshot.
    planning = data["planning"]
    required = {"eligibility", "coupons", "redemptions", "history_context"}
    if prepare_planning is None:
        _require(required <= planning.keys(), "final_runner requires explicit cohort eligibility and history")
    elif required & planning.keys():
        raise InputValidationError("workflow: supply cohort tables or a planning callback")
    calibrated = data["runner"].get("calibrated_cost")
    if calibrated is None:
        _artifact(cost_source, spec.to_dict(), "cost")
    bundle = output / "bundle"
    baseline = baseline_directory(bundle, data["runner"].get("baseline_source"))

    def prepare(features, clv_history):
        options = dict(planning)
        if prepare_planning is not None:
            supplied = prepare_planning(features.copy(deep=True), clv_history.copy(deep=True))
            _require(isinstance(supplied, dict) and supplied.keys() == required,
                     "planning callback must supply only eligibility, coupons, redemptions and history_context")
            options.update(supplied)
        if calibrated is None:
            verified = load_simulator_cost_inputs(baseline / "dataset", baseline / "features", diagnostic=True)
            options["cost_estimate"] = _cost_for_target(spec, cost_source, verified, features=features)
        batches = _predict_weekly_batches(features, baseline / "features", raw_dataset=baseline / "dataset",
                                          **data["models"])
        metadata = {role: batch.metadata for role, batch in batches.items()}
        references = dict(data["model_references"])
        if data["models"].get("require_gross_4w"):
            metadata["gross_4w"] = batches["clv"].gross_4w_metadata
        else:
            references.pop("gross_4w", None)
        _versions(references, metadata)
        return batches, options

    receipt = run_experiment(**(data["runner"] | {"output": bundle}), prepare_inputs=prepare)
    _require(verify_experiment_receipt(bundle) == receipt, "Runner receipt changed before consumption")
    result = {"files": ["bundle/receipt.json"], "evidence": receipt["baseline"], "bundle": str(bundle)}
    if calibrated is None:
        result["cost_source_manifest_sha256"] = file_sha256(cost_source / _MANIFEST)
    else:
        result["calibrated_cost"] = calibrated
    return result


def run_workflow(spec: RunSpec, stage: str, *, output=None, source=None, cost_source=None,
                 candidate_id=None, prepare_planning=None) -> dict:
    """Execute exactly one stage. A retry uses an explicit new output directory."""
    _require(stage in STAGES, f"unknown stage {stage!r}")
    document = spec.to_dict()
    if stage == "validate":
        return {"run_id": document["run_id"], "stage": stage, "status": "valid_declaration",
                "configured_stages": sorted(document.get("stages", {}))}
    root = Path(document["output_directory"])
    output = Path(output or root / stage).resolve()
    source = Path(source or root / {"search": "phase-c", "select": "search"}.get(stage, "experiment/bundle")).resolve()
    cost_source = Path(cost_source or root / "cost").resolve()
    inputs = [source] if stage in ("search", "select", "report") else []
    if stage in ("search", "experiment"):
        inputs.append(cost_source)
    inputs.extend(Path(ref[key]) for ref in document.get("cohorts", {}).values()
                  for key in ("dataset_directory", "feature_directory"))
    inputs.extend(Path(ref["path"]) for ref in document.get("models", {}).values() if "path" in ref)
    _require(not any(output.is_relative_to(path) for path in inputs), "output must be outside input artifacts")
    if output.exists():
        raise FileExistsError(f"workflow output already exists: {output}")
    time = perf_counter()
    settings = _settings(document, stage)
    manifest = dict(schema_version=1, run_id=document["run_id"], stage=stage, settings=settings,
                    settings_sha256=_fingerprint(settings), output=str(output))
    try:
        if stage == "report":
            producer = source.parent / _MANIFEST
            if producer.is_file():
                completed = _json(producer)
                _require(completed.get("stage") == "experiment" and completed.get("status") == "complete"
                         and completed.get("bundle") == str(source)
                         and completed.get("settings_sha256") == _fingerprint(document),
                         "Runner bundle differs from this Run Spec or has an incomplete stage")
                _require(completed["files"]["bundle/receipt.json"] == file_sha256(source / "receipt.json"),
                         "Runner receipt changed since the experiment stage")
            export_experiment_report(source, output)
            result = {"files": ["arms.csv", "comparisons.csv", "summary.json", "metrics.png"],
                      "bundle": str(source), "receipt_sha256": file_sha256(source / "receipt.json"),
                      "binding": "workflow_experiment" if producer.is_file() else "standalone_verified_bundle"}
        else:
            output.mkdir(parents=True, exist_ok=False)
            reference_stage = "search" if stage == "select" else stage
            if reference_stage in _COHORTS and "final_evaluation" in document.get("cohorts", {}):
                # Check model and input files before any producer can open them.
                _input_files(document, reference_stage)
            if stage == "cost":
                result = _cost(spec, output)
            elif stage == "phase-c":
                result = _phase_c(spec, output)
            elif stage == "search":
                result = _search(spec, output, source, cost_source)
            elif stage == "select":
                result = _select(spec, output, source, candidate_id)
            else:
                result = _experiment(spec, output, cost_source, prepare_planning)
        manifest.update(status="complete", **{"input_files": _references(document, stage)})
        manifest.update(result)
        manifest.update(files={name: file_sha256(output / name) for name in result["files"]},
                        elapsed_seconds=perf_counter() - time)
        _publish(output / _MANIFEST, manifest)
        return manifest
    except Exception as exc:
        if output.is_dir() and not (output / _MANIFEST).exists():
            _publish(output / _MANIFEST, manifest | {
                "status": "failed", "reason": str(exc), "elapsed_seconds": perf_counter() - time,
            })
        raise
