
"""Frozen declaration and official-receipt checks for the 50,000-person experiment."""

from dataclasses import asdict
from decimal import Context, Decimal, localcontext
from io import BytesIO
from hashlib import sha256
from importlib.metadata import version
import json
from pathlib import Path
import platform
import re
import sqlite3
from contextlib import closing

import pandas as pd
import yaml

from .allocation_objective import GROSS, NET_VALUE, incremental_revenue, net_after_cost
from .coupon_cost_estimation import EstimationConfig
from .experiment_budget import planning_budget, validate_reserve_percentage
from .experiment_runner import verify_experiment_receipt
from .experiment_sources import (FIXED_BASELINE, INDEPENDENT_COHORT, archived_receipt,
                                 baseline_directory, baseline_reference, cost_reference, load_calibrated_cost)
from .experiment_spec import ARMS
from .experiment_power import approximate_power
from .final_runner_preparation import _prepare_final_planning
from .policy_execution import _fingerprint, _publish, file_sha256, require
from .run_spec import RunSpec, load_run_spec, resolve_stage_inputs, _policy, _read_json
from .run_workflow import _artifact

BLOCK_CUSTOMERS = 10_000
ARM_CUSTOMERS = 2_000
BUDGET = "27.602380"
REQUEST_COST = Decimal("138.011896")
DATES = {
    "observation_start_at": "2027-01-10T15:00:00+00:00",
    "as_of_at": "2028-01-09T15:00:00+00:00",
    "outcome_end_at": "2028-02-06T15:00:00+00:00",
    "observation_end_at": "2029-01-07T15:00:00+00:00",
}
ARM_IDS = tuple(arm for arm, _ in ARMS)
SOURCE = Path(__file__).resolve().parents[1]
SOLVER = dict(time_limit=10.0, mip_rel_gap=0.0, binary_tolerance=1e-7,
              allow_unproven=False, presolve=True)


def _blocks():
    return [dict(block_id=f"B{i:02}", simulator_seed=17103 + i, assignment_seed=27103 + i,
                 random_seed=37103 + i, customer_id_prefix=f"FINAL-EVAL-B{i:02}")
            for i in range(1, 6)]


def _v2_independent_blocks():
    return [dict(block_id=f"B{i:02}", simulator_seed=17203 + i, assignment_seed=27203 + i,
                 random_seed=37203 + i, customer_id_prefix=f"FINAL-V2-B{i:02}") for i in range(1, 6)]


def _check_blocks(blocks, excluded_seeds, expected=None):
    for field in ("block_id", "simulator_seed", "assignment_seed", "random_seed", "customer_id_prefix"):
        require(len({block[field] for block in blocks}) == len(blocks), f"duplicate {field}")
    require(not {b["simulator_seed"] for b in blocks}.intersection(excluded_seeds),
            "Simulator seed overlaps a model or development cohort")
    require(blocks == (expected or _blocks()), "unexpected block schedule")


def _training_seeds(preflight):
    sources = [*preflight["retention_training"], preflight["uplift_training"], preflight["clv_training"]]
    seeds = set()
    for source in sources:
        match = re.search(r"-seed(\d+)-", source["dataset_id"])
        require(match is not None, "missing training seed in model handoff")
        seed = int(match[1])
        require(source.get("seed", seed) == seed, "inconsistent training seed in model handoff")
        seeds.add(seed)
    return sorted(seeds)


def _runtime_pins():
    roots = ("final_strategy", "common", "features", "clv", "retention", "uplift", "simulator/src")
    return {str(path): file_sha256(path) for package in roots
            for path in sorted((SOURCE / package).rglob("*.py"))
            if "tests" not in path.relative_to(SOURCE / package).parts
            and "__pycache__" not in path.parts}


def _check_pins(pins):
    for name, digest in pins.items():
        path = Path(name)
        require(path.is_file() and file_sha256(path) == digest, f"frozen input changed: {path}")


def _environment():
    names = ("numpy", "pandas", "scipy", "pyarrow", "scikit-learn", "joblib", "xgboost", "optuna")
    return {"python": platform.python_version(), "packages": {name: version(name) for name in names}}


def _power_reference(scenarios):
    return [dict(comparison=item["comparison"], baseline_rate=item["baseline_rate"],
                 mde_absolute=item["mde_absolute"], censoring_fraction=loss,
                 approximate_power=approximate_power(
                     item["baseline_rate"], item["baseline_rate"] + item["mde_absolute"],
                     n, n, .025), analyzed_per_arm=n)
            for item in scenarios for loss, n in ((0, 10_000), (.05, 9_500))]


def prepare_declaration(previous, preflight_sha256, destination, output_root):
    """Pin the prepared source and inputs without opening a final cohort or running a model."""
    previous, destination, output_root = (Path(p).resolve() for p in (previous, destination, output_root))
    handoff = previous / "preflight.json"
    _check_pins({str(handoff): preflight_sha256})
    preflight = _read_json(handoff)
    base_path = previous / "run-spec.json"
    changes_path = previous / "worktree-sha256.json"
    pins = {str(handoff): preflight_sha256, str(base_path): preflight["draft_sha256"],
            str(changes_path): preflight["changed_file_manifest_sha256"]}
    _check_pins(pins)
    base = load_run_spec(base_path).to_dict()
    stage = base["stages"]["final_runner"]
    require(base["schema_version"] == 2 and base["objective"] == NET_VALUE
            and "final_evaluation" not in base["cohorts"], "unexpected base Run Spec")
    require(stage["budget_per_customer"] == BUDGET and stage["planning"]["solver_config"] == SOLVER
            and stage["experiment"]["allocation_weights"] == [1] * 5
            and stage["experiment"]["family_alpha"] == .05
            and stage["experiment"]["primary_metric"] == "purchase_conversion_28d"
            and stage["experiment"]["analysis_correction"] == "holm", "unexpected base experiment settings")
    require(set(stage["planning"]) == {"reporting", "history_policy", "solver_config"},
            "planning must derive eligibility and history from the block")
    require(not {"training_customer_ids"} & stage.keys(), "unexpected external Runner training roster")
    models = base["models"]
    require({role: models[role]["version"] for role in ("uplift", "clv", "gross_4w")} |
            {"churn": models["retention"]["version"]} == preflight["model_versions"], "model versions changed")
    cost = Path(preflight["cost_directory"]).resolve()
    config = Path(stage["simulator_config"])
    pins.update({str(config): preflight["simulator_config_sha256"],
                 str(SOURCE / "simulator/src/simulate/v4/simulator/engine.py"): preflight["simulator_engine_sha256"],
                 models["retention"]["path"]: preflight["retention_sha256"],
                 models["uplift"]["path"]: preflight["uplift_sha256"],
                 base["selected_policy"]["path"]: preflight["p0_file_sha256"],
                 str(cost / "stage-manifest.json"): preflight["cost_manifest_sha256"]})
    pins.update(preflight["simulator_asset_sha256"])
    pins.update({str(Path(models["clv"]["path"]) / name): digest
                 for name, digest in preflight["clv_files_sha256"].items()})
    uplift_manifest = Path(models["uplift"]["path"]).parents[1] / "manifest.json"
    if uplift_manifest.is_file():
        pins[str(uplift_manifest)] = file_sha256(uplift_manifest)
    pins.update({str(cost / name): digest for name, digest in preflight["cost_artifact_sha256"].items()})
    for name, entry in _read_json(changes_path).items():
        # This separately verified gate revision is part of the prepared runtime.
        pins[str(SOURCE / name)] = entry["runtime_lf_sha256"]
    for role, cohort in base["cohorts"].items():
        ref = preflight["cohorts"][role]
        for directory in ("dataset_directory", "feature_directory"):
            path = Path(cohort[directory]) / "manifest.json"
            manifest = _read_json(path)
            require(manifest.get("dataset_id") == ref["dataset_id"], f"changed upstream cohort identity: {role}")
            if directory == "dataset_directory":
                require(manifest.get("seed") == ref["seed"] and manifest.get("customer_id_prefix") == ref["prefix"],
                        f"changed upstream cohort seed or prefix: {role}")
                raw = path.with_name("raw.manifest.json")
                require(_read_json(raw)["database_sha256"] == ref["raw_database_sha256"],
                        f"changed upstream raw database declaration: {role}")
                pins[str(raw)] = file_sha256(raw)
            else:
                require(manifest.get("raw_database_sha256") == ref["raw_database_sha256"],
                        f"changed upstream Feature Store raw source: {role}")
            pins[str(path)] = file_sha256(path)
    _check_pins(pins)
    settings = yaml.safe_load(config.read_text(encoding="utf-8"))
    require(pd.Timestamp(settings["simulation"]["start_at"]) == pd.Timestamp(DATES["observation_start_at"])
            and settings["source_simulation"]["retention_mode"] == "source", "unexpected Simulator date or mode")
    environment = _environment()
    require(environment["python"] == "3.12.3", "declaration requires standard Python 3.12.3")
    policy = _policy(base)
    require(policy.policy_id == "P0" and policy.configuration_fingerprint() == preflight["p0_configuration_fingerprint"],
            "unexpected P0 policy")
    _artifact(cost, base, "cost")
    require(_read_json(cost / "frozen-costs.json")["sha256"] == preflight["frozen_cost_seal"],
            "frozen cost seal changed")
    forbidden = sorted(set(_training_seeds(preflight)) | {c["seed"] for c in preflight["cohorts"].values()})
    blocks = _blocks()
    _check_blocks(blocks, forbidden)
    # The reference sample-size calculation was for the entire experiment.
    # A block must not be diagnosed as a deficient 25,165-person experiment.
    power_reference = stage.pop("power_scenarios")
    base["output_directory"] = str(output_root)
    protected = [previous, SOURCE, cost, *[Path(name) for name in pins]]
    protected.extend(Path(path) for ref in base["cohorts"].values() for key, path in ref.items()
                     if key in ("dataset_directory", "feature_directory"))
    require(not output_root.exists() and not any(output_root.is_relative_to(p) for p in protected)
            and not destination.is_relative_to(output_root), "output must be a fresh separate directory")
    runtime = _runtime_pins()
    require(not any(runtime.get(name, digest) != digest for name, digest in pins.items()),
            "source differs from previously verified files")
    declaration = dict(
        schema_version=1, experiment="kit-five-arm-104w-p0-50000", blocks=blocks,
        block_customers=BLOCK_CUSTOMERS, arm_customers=ARM_CUSTOMERS, dates=DATES, weeks=104,
        n_itt=50_000, total_by_arm=dict.fromkeys(ARM_IDS, 10_000), budget_unit="minor",
        request_cost=str(REQUEST_COST), block_budget_by_arm={arm: "0" if arm == "A" else "55204.760000"
                                                           for arm in ARM_IDS},
        total_budget="1104095.200000",
        base=base, output_root=str(output_root), cost_directory=str(cost), pins=pins, runtime=runtime,
        source_revision=preflight["runtime_head"], simulator_tree=preflight["simulator_tree"],
        frozen_cost_seal=preflight["frozen_cost_seal"], excluded_simulator_seeds=forbidden,
        model_versions=preflight["model_versions"], upstream_cohorts=preflight["cohorts"],
        power_reference=dict(assumptions=power_reference, approximation="single_design_reference",
                             results=_power_reference(power_reference)),
        outcome_access="operational_embargo", environment=environment,
        upstream_raw_sha256=sorted({c["raw_database_sha256"] for c in preflight["cohorts"].values()} |
            {s["raw_database_sha256"] for s in
             (*preflight["retention_training"], preflight["uplift_training"], preflight["clv_training"])}),
    )
    for block in blocks:
        resolve_stage_inputs(block_spec(declaration, block, output_root), "final_runner")
    require(not destination.exists(), "declaration already exists")
    _publish(destination, declaration)
    return file_sha256(destination)


def prepare_v2_declaration(template, template_digest, cost, reserve, scope, destination, output_root, *,
                           source_revision, simulator_tree, prior_report=None, prior_report_sha256=None):
    """Pin a new V2 run using the V1 design and, optionally, its verified Baselines."""
    template, destination, output_root = (Path(path).resolve() for path in (template, destination, output_root))
    declaration = load_declaration(template, template_digest, verify_inputs=False)
    require(declaration["schema_version"] == 1, "V2 needs an original V1 design template")
    require(scope in (FIXED_BASELINE, INDEPENDENT_COHORT), "invalid V2 evaluation scope")
    validate_reserve_percentage(reserve)
    require(reserve is not None, "V2 requires an explicit common reserve")
    cost = cost_reference(cost, Path.cwd())
    model, _ = load_calibrated_cost(cost)
    training = declaration["upstream_cohorts"]["cost_training"]
    trained = model.document["training"]
    require(trained["dataset_id"] == training["dataset_id"]
            and trained["raw_sha256"] == training["raw_database_sha256"], "unexpected V2 cost training source")
    require(simulator_tree == declaration["simulator_tree"], "V2 template Simulator Tree differs")
    require(not output_root.exists() and not destination.exists() and not destination.is_relative_to(output_root),
            "V2 declarations and outputs require fresh paths")
    simulator_runtime = {name.split("/simulator/src/", 1)[1]: digest
                         for name, digest in declaration["runtime"].items() if "/simulator/src/" in name}
    runtime = _runtime_pins()
    require(simulator_runtime and simulator_runtime == {
        name.split("/simulator/src/", 1)[1]: digest for name, digest in runtime.items() if "/simulator/src/" in name
    }, "V2 Simulator runtime bytes differ from the V1 execution template")
    pins = declaration["pins"] | {str(template): template_digest, cost["model_path"]: cost["model_file_sha256"],
                                   cost["calibration_path"]: cost["calibration_file_sha256"]}
    sources = {}
    if scope == FIXED_BASELINE:
        report = Path(prior_report).resolve()
        pins[str(report)] = prior_report_sha256
        _check_pins({str(report): prior_report_sha256})
        archived = _read_json(report)
        require(archived["declaration_sha256"] == template_digest and archived["n_itt"] == 50_000
                and [item["block_id"] for item in archived["blocks"]] == [b["block_id"] for b in _blocks()]
                and file_sha256(report) == prior_report_sha256, "V1 report does not match the template")
        for item in archived["blocks"]:
            ref = baseline_reference({key: item[key] for key in ("bundle", "receipt_sha256")}, report.parent)
            old = archived_receipt(output_root, ref)
            require(old["baseline"]["raw_database_sha256"] == item["baseline"]["raw_database_sha256"]
                    and old["seeds"] == item["seeds"], "V1 report and Baseline receipt differ")
            sources[item["block_id"]] = ref
        blocks = _blocks()
    else:
        require(prior_report is None and prior_report_sha256 is None, "independent mode cannot reuse a V1 report")
        blocks = _v2_independent_blocks()
        declaration["excluded_simulator_seeds"] = sorted(set(declaration["excluded_simulator_seeds"]) |
                                                        {block["simulator_seed"] for block in _blocks()})
    protected = [Path(declaration["output_root"]), SOURCE]
    protected.extend(Path(ref[key]) for ref in declaration["base"]["cohorts"].values()
                     for key in ("dataset_directory", "feature_directory"))
    protected.extend(Path(ref["path"]) for ref in declaration["base"]["models"].values() if "path" in ref)
    require(not any(path.is_relative_to(parent) for path in (output_root, destination) for parent in protected),
            "V2 declaration or output overlaps a protected root")
    _check_pins(pins)
    require(declaration["environment"] == _environment(), "V2 standard Python environment differs")
    declaration.update(schema_version=2, evaluation_scope=scope, blocks=blocks, baseline_sources=sources,
                       experiment=f'kit-five-arm-104w-p0-50000-v2-{scope}', output_root=str(output_root),
                       calibrated_cost=cost, reserve_percentage=reserve, pins=pins, runtime=runtime,
                       source_revision=source_revision, frozen_cost_seal=cost["calibration_sha256"])
    declaration["base"]["output_directory"] = str(output_root)
    declaration.pop("request_cost")
    declaration.pop("cost_directory")
    limit = str(planning_budget(Decimal("55204.760000"), model.document["config"]["decimal_places"], reserve))
    declaration["block_planning_budget_by_arm"] = {arm: "0" if arm == "A" else limit for arm in ARM_IDS}
    _check_v2(declaration, verify_inputs=True)
    for block in blocks:
        resolve_stage_inputs(block_spec(declaration, block, output_root), "final_runner")
    _publish(destination, declaration)
    return file_sha256(destination)


def _check_v2(declaration, *, verify_inputs):
    ref = cost_reference(declaration["calibrated_cost"], Path.cwd())
    reserve = declaration["reserve_percentage"]
    validate_reserve_percentage(reserve)
    require(reserve is not None and declaration["frozen_cost_seal"] == ref["calibration_sha256"],
            "invalid V2 reserve or cost seal")
    scope = declaration["evaluation_scope"]
    sources = declaration["baseline_sources"]
    root = Path(declaration["output_root"]).resolve()
    require(scope in (FIXED_BASELINE, INDEPENDENT_COHORT) and isinstance(sources, dict),
            "invalid V2 evaluation scope")
    if scope == FIXED_BASELINE:
        require(sources.keys() == {b["block_id"] for b in _blocks()}, "incomplete V1 Baseline references")
        for block in _blocks():
            source = baseline_reference(sources[block["block_id"]], Path.cwd())
            if verify_inputs:
                old = archived_receipt(root, source)
                require(old["seeds"] == dict(simulator=block["simulator_seed"],
                                             strategy_assignment=block["assignment_seed"],
                                             random_policy=block["random_seed"]), "archived block seeds differ")
    else:
        require(not sources, "independent evaluation cannot reuse a Baseline")
    require(declaration["block_budget_by_arm"] == {
        arm: "0" if arm == "A" else "55204.760000" for arm in ARM_IDS}, "unexpected official budget")
    if verify_inputs:
        model, _ = load_calibrated_cost(ref)
        limit = str(planning_budget(Decimal("55204.760000"), model.document["config"]["decimal_places"], reserve))
        require(declaration["block_planning_budget_by_arm"] ==
                {arm: "0" if arm == "A" else limit for arm in ARM_IDS}, "V2 plan limits differ from declared reserve")
    return _blocks() if scope == FIXED_BASELINE else _v2_independent_blocks()


def load_declaration(path, digest, *, verify_inputs=True):
    """Consume a previously prepared declaration using an independently recorded checksum."""
    path = Path(path).resolve()
    require(file_sha256(path) == digest, "frozen block declaration SHA-256 mismatch")
    declaration = _read_json(path)
    require(file_sha256(path) == digest, "block declaration changed while reading")
    require(declaration["schema_version"] in (1, 2) and declaration["dates"] == DATES
            and declaration["weeks"] == 104 and declaration["block_customers"] == BLOCK_CUSTOMERS
            and declaration["arm_customers"] == ARM_CUSTOMERS, "unsupported block declaration")
    expected = _check_v2(declaration, verify_inputs=verify_inputs) if declaration.get("schema_version", 1) == 2 else None
    _check_blocks(declaration["blocks"], declaration["excluded_simulator_seeds"], expected)
    if verify_inputs:
        _check_pins(declaration["pins"])
        require(_runtime_pins() == declaration["runtime"], "frozen runtime source changed")
        require(_environment() == declaration["environment"], "frozen Python environment changed")
    return declaration


def block_spec(declaration, block, output):
    base = declaration["base"]
    stage = base["stages"]["final_runner"] | {
        key: block[key] for key in ("simulator_seed", "assignment_seed", "random_seed", "customer_id_prefix")
    }
    stage.update(n_customers=BLOCK_CUSTOMERS, experiment=stage["experiment"] |
                 {"experiment_id": f'{declaration["experiment"]}-{block["block_id"]}'})
    if declaration.get("schema_version", 1) == 2:
        stage.update(calibrated_cost=declaration["calibrated_cost"], reserve_percentage=declaration["reserve_percentage"])
        source = declaration["baseline_sources"].get(block["block_id"])
        if source is not None:
            stage["baseline_source"] = source
    return RunSpec(json.dumps(base | {"output_directory": str(output),
                   "stages": base["stages"] | {"final_runner": stage}}, allow_nan=False))


def prepare_block_planning(features, baseline):
    planning = _prepare_final_planning(features, baseline, BLOCK_CUSTOMERS)
    require(len(features) == BLOCK_CUSTOMERS and
            int(planning["eligibility"].business_eligible.sum()) == BLOCK_CUSTOMERS,
            "pre-assignment eligible customer count must equal the block target")
    return planning


def _verified_file(bundle, receipt, name):
    contents = (bundle / name).read_bytes()
    require(sha256(contents).hexdigest() == receipt["files"][name], f"verified block file changed: {name}")
    return contents


def _verify_contract(declaration, block, spec, receipt, manifest, generation):
    require(receipt["experiment_id"] == spec["stages"]["final_runner"]["experiment"]["experiment_id"]
            and receipt["seeds"] == dict(simulator=block["simulator_seed"], strategy_assignment=block["assignment_seed"],
                                        random_policy=block["random_seed"]),
            "block experiment or seed mismatch")
    require(generation["seed"] == block["simulator_seed"]
            and generation["customer_id_prefix"] == block["customer_id_prefix"]
            and generation["weeks"] == 104 and generation["raw_schema_version"] == 6
            and generation["coupon_receipt_contract"] == "next_visit_v1", "unexpected verified Simulator contract")
    require(all(pd.Timestamp(generation[key]) == pd.Timestamp(DATES[key])
                for key in ("observation_start_at", "as_of_at", "observation_end_at"))
            and pd.Timestamp(generation["as_of_at"]) + pd.Timedelta(days=28) == pd.Timestamp(DATES["outcome_end_at"]),
            "block experiment dates differ")
    require(manifest["allocation_objective"] == receipt["allocation_objective"] == NET_VALUE
            and Decimal(manifest["budget_per_customer"]) == Decimal(BUDGET), "block objective or budget mismatch")
    versions = declaration["model_versions"]
    version_hash = _fingerprint({role: versions[role] for role in ("churn", "uplift", "clv", "gross_4w")})
    arms = manifest["arms"]
    for arm in ARM_IDS:
        plan = arms[arm]
        require(Decimal(plan["budget"]) == (0 if arm == "A" else Decimal("55204.760000")),
                f"{arm}: unexpected block budget")
        if arm in ("C", "D1", "D2"):
            require(plan["model_version"] == version_hash, f"{arm}: model version mismatch")
        if arm in ("C", "D2"):
            require(plan["solver_kind"] == "milp" and plan["accepted_for_planning"] is True
                    and plan["solver_summary"]["optimality"] in ("numeric_optimal", "analytic_optimal"),
                    f"{arm}: Solver approval mismatch")
        if arm in ("D1", "D2"):
            require(plan["configuration_fingerprint"] == spec["selected_policy"]["configuration_fingerprint"],
                    f"{arm}: policy configuration mismatch")
            require(plan["solver_summary"]["allocation_metadata"]["solver_config"] == SOLVER,
                    f"{arm}: Solver configuration mismatch")
    require(arms["D1"]["solver_kind"] == "greedy", "D1: unexpected Solver")
    if declaration.get("schema_version", 1) == 2:
        stage = spec["stages"]["final_runner"]
        for key in ("calibrated_cost", "reserve_percentage", "baseline_source"):
            require(receipt.get(key) == stage.get(key) == manifest.get(key), f"block {key} mismatch")
        for arm in ARM_IDS:
            require(Decimal(arms[arm]["planning_budget"]) ==
                    Decimal(declaration["block_planning_budget_by_arm"][arm]), f"{arm}: V2 planning limit mismatch")
        return
    require("calibrated_cost" not in receipt and "baseline_source" not in receipt
            and receipt.get("reserve_percentage") is None, "V1 blocks require their original uniform cost contract")
    cost = manifest["cost_provenance"]
    training = declaration["upstream_cohorts"]["cost_training"]
    evidence = cost["evidence"]
    expected_cost_config = asdict(EstimationConfig(**spec["stages"]["cost"]["config"]))
    require(pd.Timestamp(cost["metadata"]["as_of_at"]) == pd.Timestamp(spec["stages"]["cost"]["frozen_at"])
            and evidence["config"] == expected_cost_config
            and all(evidence["training"][key] == training[key] for key in ("dataset_id", "raw_database_sha256"))
            and evidence["status"] == "complete", "block cost freeze or provenance mismatch")


def verify_block(declaration, block, output):
    """Verify a completed Workflow, its official Runner receipt and its block membership."""
    output = Path(output).resolve()
    bundle = output / "bundle"
    spec = block_spec(declaration, block, output).to_dict()
    workflow = _read_json(output / "stage-manifest.json")
    require(workflow["stage"] == "experiment" and workflow["status"] == "complete"
            and workflow["bundle"] == str(bundle) and workflow["settings_sha256"] == _fingerprint(spec)
            and workflow["files"]["bundle/receipt.json"] == file_sha256(bundle / "receipt.json"),
            "block Workflow receipt or frozen settings mismatch")
    receipt = verify_experiment_receipt(bundle)
    require(workflow["files"]["bundle/receipt.json"] == file_sha256(bundle / "receipt.json"),
            "official receipt changed during verification")
    manifest = json.loads(_verified_file(bundle, receipt, "manifest.json"))
    generation = receipt["generation_inputs"]
    _verify_contract(declaration, block, spec, receipt, manifest, generation)
    calibrated = declaration.get("schema_version", 1) == 2
    if calibrated:
        require(workflow.get("calibrated_cost") == declaration["calibrated_cost"], "Workflow V2 cost source differs")
    publications = {}
    for world in ("baseline", "replay"):
        origin = receipt[world]
        world_root = baseline_directory(bundle, receipt.get("baseline_source")) if world == "baseline" else bundle / world
        path = world_root / "dataset/manifest.json"
        contents = path.read_bytes()
        require(sha256(contents).hexdigest() == origin["dataset_manifest_sha256"],
                f"{world}: verified dataset manifest changed")
        publications[world] = origin | {"generation_fingerprint": json.loads(contents)["generation_fingerprint"]}
    costs = pd.read_parquet(BytesIO(_verified_file(bundle, receipt, "common_costs.parquet")), columns=["expected_cost"])
    require(len(costs) == BLOCK_CUSTOMERS and (calibrated or all(Decimal(str(cost)) == REQUEST_COST for cost in costs.expected_cost)),
            "block expected request cost differs from the frozen declaration")
    assignments = pd.read_parquet(BytesIO(_verified_file(bundle, receipt, "ledgers/assignments.parquet")))
    outcomes = pd.read_parquet(BytesIO(_verified_file(bundle, receipt, "ledgers/outcomes.parquet")))
    require(len(assignments) == BLOCK_CUSTOMERS and assignments.customer_id.is_unique
            and assignments.customer_id.str.startswith(block["customer_id_prefix"] + "-").all()
            and set(assignments.customer_id) == set(outcomes.customer_id)
            and len(outcomes) == BLOCK_CUSTOMERS and outcomes.customer_id.is_unique
            and assignments.arm_id.value_counts().to_dict() == dict.fromkeys(ARM_IDS, ARM_CUSTOMERS),
            "unexpected block ITT or arm enrollment")
    arms = json.loads(_verified_file(bundle, receipt, "analysis.json"))["by_arm"]
    factual = pd.read_parquet(BytesIO(_verified_file(bundle, receipt, "execution_outcomes.parquet")),
                              columns=["customer_id", "redeemed_in_outcome"])
    raw = bundle / "replay/dataset/raw.sqlite"
    with closing(sqlite3.connect(raw.as_uri() + "?mode=ro", uri=True)) as connection:
        received = {uid for (uid,) in connection.execute(
            "SELECT DISTINCT customer_id FROM coupons WHERE received_session_id IS NOT NULL AND sent_at = ?",
            (pd.Timestamp(DATES["as_of_at"]).isoformat(timespec="nanoseconds"),))}
    require(file_sha256(raw) == receipt["replay"]["raw_database_sha256"]
            and received <= set(receipt["selected_ids"]), "coupon receipt ledger mismatch")
    joined = assignments.merge(factual, on="customer_id", validate="one_to_one")
    for arm, row in arms.items():
        arm_rows = joined.loc[joined.arm_id.eq(arm)]
        plan = manifest["arms"][arm]
        solver = plan["solver_summary"]
        row.update(
            n_received=int(arm_rows.customer_id.isin(received).sum()),
            n_redeemed_known=int(arm_rows.redeemed_in_outcome.eq(True).sum()),
            n_redemption_unknown=int(arm_rows.redeemed_in_outcome.isna().sum()),
            planned_expected_net_value=(solver.get("objective_value_exact") or solver.get("expected_net_value"))
            if arm in ("D1", "D2") else None,
            solver=None if solver is None else {key: solver.get(key) for key in (
                "algorithm", "status", "solver_status", "solver_time", "execution_time", "optimality", "objective_value_exact",
            )},
            configuration_fingerprint=plan["configuration_fingerprint"],
            decision_fingerprint=plan["decision_fingerprint"],
            accepted_for_planning=plan["accepted_for_planning"],
        )
    if calibrated:
        planning = pd.read_parquet(BytesIO(_verified_file(bundle, receipt, "planning_inputs.parquet")),
                                   columns=["customer_id", "uplift_score", GROSS]).set_index("customer_id")
        for arm, row in arms.items():
            plan = manifest["arms"][arm]
            decisions = pd.read_parquet(BytesIO(_verified_file(bundle, receipt, plan["decision_artifact_id"])),
                                        columns=["customer_id", "send", "expected_cost"])
            chosen = decisions.loc[decisions.send].join(planning, on="customer_id", validate="one_to_one")
            estimate = None
            if not chosen[["uplift_score", GROSS]].isna().any().any():
                with localcontext(Context(prec=200)):
                    estimate = str(sum((net_after_cost(incremental_revenue(u, g), Decimal(str(cost)))
                                        for u, g, cost in zip(chosen.uplift_score, chosen[GROSS],
                                                              chosen.expected_cost)), Decimal(0)))
            row["planned_expected_net_value"] = estimate
            row["planning_budget_minor"] = plan["planning_budget"]
    return dict(block_id=block["block_id"], n_itt=BLOCK_CUSTOMERS, arms=arms,
                customers=sorted(assignments.customer_id), seeds=receipt["seeds"],
                currency=manifest["currency"], amount_unit=manifest["amount_unit"],
                **publications,
                generation_inputs=generation, model_provenance=manifest["model_provenance"],
                cost_provenance=manifest["cost_provenance"], ledger_sha256=manifest["ledger_sha256"],
                exclusions=manifest["model_exclusions"], bundle=str(bundle),
                receipt_sha256=workflow["files"]["bundle/receipt.json"])


def validate_block_set(declaration, blocks):
    require([row["block_id"] for row in blocks] == [b["block_id"] for b in declaration["blocks"]],
            "missing, duplicate or out of order verified blocks")
    customers = [uid for block in blocks for uid in block["customers"]]
    require(len(customers) == len(set(customers)) == BLOCK_CUSTOMERS * len(_blocks()),
            "duplicate customer or incorrect total ITT")
    for field in ("dataset_id", "raw_database_sha256", "generation_fingerprint"):
        per_block = [{block[world][field] for world in ("baseline", "replay")} for block in blocks]
        require(len(set.union(*per_block)) == sum(map(len, per_block)), f"duplicate block {field}")
    require(not {block[world]["raw_database_sha256"] for block in blocks for world in ("baseline", "replay")}
            .intersection(declaration["upstream_raw_sha256"]), "block ledger overlaps upstream data")
    require(len({(block["currency"], block["amount_unit"]) for block in blocks}) == 1,
            "block currency or amount units differ")
    stable_generation = ("simulator_code_sha256", "runtime_code_sha256", "configuration_sha256", "model_sha256",
                         "retention_mode", "feature_version", "time_spec")
    for field in stable_generation:
        require(all(b["generation_inputs"][field] == blocks[0]["generation_inputs"][field] for b in blocks),
                f"block producer contract differs: {field}")
    for field in ("simulator", "strategy_assignment", "random_policy"):
        require(len({b["seeds"][field] for b in blocks}) == len(blocks), f"duplicate block {field} seed")
    for arm in ARM_IDS:
        require(sum(block["arms"][arm]["n_itt"] for block in blocks) == ARM_CUSTOMERS * len(_blocks()),
                f"{arm}: invalid total ITT")
