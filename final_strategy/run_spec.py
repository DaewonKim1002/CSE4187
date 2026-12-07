"""Resolve experiment inputs without running inference, search or simulation."""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re

import pandas as pd

from simulate.v4.simulator.customer_ids import validate_customer_id_prefix

from .allocation_objective import NET_VALUE, validate_objective
from .budget import Budget, CostMetadata, SolverConfig, _clock, _decimal
from .coupon_cost_estimation import EstimationConfig
from .experiment_power import PowerScenario, plan_sample_size
from .experiment_budget import validate_reserve_percentage
from .experiment_sources import baseline_reference, cost_reference
from .experiment_spec import ExperimentSpec
from .hybrid import HybridConfig
from .policy_model import ResidualConfig, SplitEvidence
from .policy_persistence import load_policy_candidate
from .policy_value import METRICS
from .retention_strategy import HistoryContext, HistoryPolicy
from .simulator_cost_inputs import load_simulator_cost_inputs
from .simulator_policy_value_inputs import load_simulator_policy_value_inputs
from .validation import InputValidationError
from .weekly_planning import ReportingConfig


_MODELS = {"retention": "retention_bundle", "uplift": "uplift_model", "clv": "clv_model_dir"}
_ROLES = {"cost_training", "cost_validation", "phase_c_development", "policy_search", "final_evaluation"}
_ORIGIN = {"dataset_id", "raw_database_sha256", "as_of_at", "observation_end_at"}
_PUBLICATION = {"dataset_directory", "feature_directory"}
_TABLES = {"eligibility", "coupons", "redemptions"}
_PLANNING = {"reporting": ReportingConfig, "history_policy": HistoryPolicy, "solver_config": SolverConfig}
_DECLARATIONS = {"budget": Budget, "history_context": HistoryContext, "cost_metadata": CostMetadata}
_SEEDS = {"simulator_seed", "assignment_seed", "random_seed"}
_STAGE_FIELDS = {
    "cost": ({"config", "frozen_at"}, {"budget"}),
    "phase_c": ({"roles", "split", "min_arm", "min_events", "candidates"},
                {"cuts", "quantiles", "churn_cuts", "extra_features", "model_config"}),
    "policy_search": ({"planning", "method", "seed", "max_evaluations"}, {"comparison"}),
    "final_evaluation": ({"planning"}, set()),
    "final_runner": ({"n_customers", "budget_per_customer", "experiment", "planning"} | _SEEDS,
                     {"simulator_config", "power_scenarios", "training_customer_ids", "customer_id_prefix",
                      "reserve_percentage", "calibrated_cost", "baseline_source"}),
}


def _require(condition, message):
    if not condition:
        raise InputValidationError(f"run spec: {message}")


def _object(value, label, required=(), optional=()):
    _require(isinstance(value, dict), f"{label} must be an object")
    _require(set(required) <= value.keys(), f"{label} missing {sorted(set(required) - value.keys())}")
    _require(value.keys() <= set(required) | set(optional), f"{label} unknown fields {sorted(value.keys() - set(required) - set(optional))}")
    return value


def _text(value, label):
    _require(isinstance(value, str) and bool(value.strip()), f"{label} must be a nonempty string")
    return value


def _number(value):
    result = float(value)
    _require(math.isfinite(result), "nonfinite JSON number")
    return result


def _constant(value):
    raise InputValidationError(f"run spec: invalid JSON number {value}")


def _pairs(pairs):
    result = dict(pairs)
    _require(len(result) == len(pairs), "duplicate JSON key")
    return result


def _read_json(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"), object_pairs_hook=_pairs,
                          parse_float=_number, parse_constant=_constant)
    except (OSError, UnicodeError, json.JSONDecodeError) as exc:
        raise InputValidationError(f"run spec: cannot read UTF-8 JSON at {path}") from exc


def _paths(values, names, directory):
    for name in values.keys() & set(names):
        path = Path(_text(values[name], name))
        values[name] = str((directory / path).resolve())


def _integers(options, fields, minimum=0):
    for name in fields:
        _require(type(options[name]) is int and options[name] >= minimum,
                 f"{name} must be an integer >= {minimum}")


def _construct(kind, value):
    _require(isinstance(value, dict), f"{kind.__name__} must be an object")
    try:
        result = kind(**value)
        if kind is Budget:
            _decimal(result.amount, "amount")
            _decimal(result.amount_unit, "amount_unit", positive=True)
            _text(result.currency, "budget.currency")
        return result
    except TypeError as exc:
        raise InputValidationError(f"run spec: invalid {kind.__name__} fields") from exc


@dataclass(frozen=True)
class RunSpec:
    """Validated declaration. Each export returns independent data and absolute paths."""
    _json: str

    def to_dict(self):
        return json.loads(self._json)


def load_run_spec(path: str | Path) -> RunSpec:
    """Read and normalize a declaration without opening any referenced inputs."""
    path = Path(path).resolve()
    document = _object(_read_json(path), "document", {"schema_version", "run_id", "output_directory"},
                       {"models", "cohorts", "selected_policy", "stages", "objective"})
    _require(type(document["schema_version"]) is int and document["schema_version"] in (1, 2), "unsupported schema_version")
    if document["schema_version"] == 2:
        _require("objective" in document, "schema_version 2 requires an explicit objective")
    if "objective" in document:
        validate_objective(document["objective"])
    _text(document["run_id"], "run_id")
    _paths(document, {"output_directory"}, path.parent)
    models = _object(document.get("models", {}), "models", optional={*_MODELS, "gross_4w"})
    for role, ref in models.items():
        _object(ref, role, optional={"path", "version", "training_roster", "selection_roster", "namespace"})
        _paths(ref, {"path", "training_roster", "selection_roster"}, path.parent)
        for field in ref.keys() & {"version", "namespace"}:
            _text(ref[field], f"{role}.{field}")

    if document.get("objective") == NET_VALUE:
        _object(models.get("gross_4w"), "gross_4w", {"version"})
    cohorts = _object(document.get("cohorts", {}), "cohorts", optional=_ROLES)
    for role, ref in cohorts.items():
        identity = {"dataset_id", "raw_database_sha256"} if role == "final_evaluation" else set()
        _object(ref, role, _PUBLICATION | identity, _ORIGIN)
        _paths(ref, _PUBLICATION, path.parent)
        if "dataset_id" in ref:
            _text(ref["dataset_id"], f"{role}.dataset_id")
        if "raw_database_sha256" in ref:
            _require(re.fullmatch(r"[0-9a-f]{64}", _text(ref["raw_database_sha256"], "raw SHA")),
                     f"{role}: invalid raw_database_sha256")
        for name in ref.keys() & {"as_of_at", "observation_end_at"}:
            ref[name] = _clock(_text(ref[name], name), name).isoformat()
    _check_final_roles(cohorts)

    if "selected_policy" in document:
        selected = _object(document["selected_policy"], "selected_policy", {"path"}, {"configuration_fingerprint"})
        _paths(selected, {"path"}, path.parent)
        if "configuration_fingerprint" in selected:
            _require(re.fullmatch(r"[0-9a-f]{64}", _text(selected["configuration_fingerprint"], "policy fingerprint")),
                     "invalid policy fingerprint")

    stages = _object(document.get("stages", {}), "stages", optional=_STAGE_FIELDS)
    for stage, options in stages.items():
        _object(options, stage, *_STAGE_FIELDS[stage])
        _paths(options, {"roles", "simulator_config", "training_customer_ids"}, path.parent)
        if "planning" in options:
            plan = options["planning"]
            if stage == "final_runner":
                cohort_fields = _TABLES | {"history_context"}
                _object(plan, "planning", {"reporting", "history_policy"}, {"solver_config"} | cohort_fields)
                _require(not (plan.keys() & cohort_fields) or cohort_fields <= plan.keys(),
                         "Runner requires eligibility, coupons, redemptions and history_context together")
                _paths(plan, _TABLES, path.parent)
            else:
                _object(plan, "planning", _TABLES | {"budget", "algorithm", "history_context", "reporting", "history_policy"},
                        {"solver_config", "hybrid_config", "cost_inputs", "cost_metadata"})
                _paths(plan, _TABLES | {"cost_inputs"}, path.parent)
                _require(("cost_inputs" in plan) == ("cost_metadata" in plan), "cost_inputs and cost_metadata must be supplied together")
                _require(plan["algorithm"] in ("greedy", "milp", "hybrid"), "unsupported planning algorithm")
            for name, kind in (_PLANNING | _DECLARATIONS | {"hybrid_config": HybridConfig}).items():
                if name in plan:
                    _construct(kind, plan[name])
        if stage == "final_runner":
            if "calibrated_cost" in options:
                _require(document.get("objective") == NET_VALUE and "reserve_percentage" in options,
                         "calibrated costs require an explicit four-week net value objective and reserve")
                options["calibrated_cost"] = cost_reference(options["calibrated_cost"], path.parent)
            if "baseline_source" in options:
                _require("calibrated_cost" in options, "Baseline reuse requires calibrated costs")
                options["baseline_source"] = baseline_reference(options["baseline_source"], path.parent)
        _validate_options(stage, options)
        if stage in ("phase_c", "policy_search"):
            plan = options.get("planning", {})
            references = [options["roles"]] if "roles" in options else [
                plan[name] for name in plan.keys() & (_TABLES | {"cost_inputs"})]
            _check_development_paths(cohorts, references)
    return RunSpec(json.dumps(document, ensure_ascii=False, allow_nan=False))


def save_run_spec(spec: RunSpec, path: str | Path) -> Path:
    """Save a normalized declaration to a new file."""
    path = Path(path)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(spec._json + "\n")
    return path


def _check_final_roles(cohorts):
    final = cohorts.get("final_evaluation")
    if final is None:
        return
    paths = [Path(final[name]) for name in _PUBLICATION]
    for role, ref in cohorts.items():
        if role != "final_evaluation":
            _require(not any(Path(ref[name]).is_relative_to(path) for name in _PUBLICATION for path in paths)
                     and all(ref.get(key) != final[key] for key in ("dataset_id", "raw_database_sha256")),
                     f"{role} cannot reuse the final evaluation publication")


def _check_development_paths(cohorts, references):
    final = cohorts.get("final_evaluation")
    if final is not None:
        for reference in references:
            _require(not any(Path(reference).is_relative_to(Path(final[name])) for name in _PUBLICATION),
                     "development input cannot read the final evaluation publication")


def _experiment_inputs(options):
    values = dict(options["experiment"])
    for name in ("allocation_weights", "unresolved_policy_items"):
        if name in values:
            _require(isinstance(values[name], list), f"experiment.{name} must be an array")
            values[name] = tuple(values[name])
    for name in ("arms", "primary_comparisons", "secondary_comparisons"):
        if name in values:
            _require(isinstance(values[name], list) and all(isinstance(pair, list) for pair in values[name]),
                     f"experiment.{name} must be an array of arrays")
            values[name] = tuple(map(tuple, values[name]))
    return _construct(ExperimentSpec, values)


def _validate_options(stage, options):
    if stage == "cost":
        _construct(EstimationConfig, options["config"])
        _text(options["config"]["version"], "cost config version")
        _integers(options["config"], {"min_requests", "min_redemptions"}, 1)
        _integers(options["config"], {"send_places", "probability_places", "discount_places", "decimal_places"})
        _clock(_text(options["frozen_at"], "frozen_at"), "frozen_at")
        if "budget" in options:
            _construct(Budget, options["budget"])
    elif stage == "phase_c":
        _construct(SplitEvidence, _split(options["split"]))
        _integers(options, {"min_arm"}, 1)
        _integers(options, {"min_events"})
        candidates = _object(options["candidates"], "candidates",
                             {"version", "max_candidates", "max_splits_per_feature", "max_rule_groups"})
        _text(candidates["version"], "candidate version")
        _integers(candidates, candidates.keys() - {"version"}, 1)
        for name in options.keys() & {"cuts", "quantiles", "churn_cuts", "extra_features"}:
            _require(isinstance(options[name], list), f"{name} must be an array")
        if options.get("model_config") is not None:
            _construct(ResidualConfig, options["model_config"])
    elif stage == "policy_search":
        _require(options["method"] in ("random", "exhaustive"), "unsupported fixed-log method")
        _integers(options, {"seed"})
        _integers(options, {"max_evaluations"}, 1)
        if "comparison" in options:
            comparison = _object(options["comparison"], "comparison", {"scenario_id", "pareto_directions"},
                                 {"pairs", "include_exploratory"})
            _text(comparison["scenario_id"], "scenario_id")
            directions = comparison["pareto_directions"]
            _require(isinstance(directions, dict) and directions
                     and all(key in METRICS and value in ("min", "max") for key, value in directions.items()),
                     "pareto_directions requires explicit IPS metrics and min/max values")
            if "pairs" in comparison:
                pairs = comparison["pairs"]
                _require(isinstance(pairs, list) and all(isinstance(pair, list) and len(pair) == 2 for pair in pairs),
                         "comparison pairs must be arrays of two policy IDs")
                for pair in pairs:
                    for policy_id in pair:
                        _text(policy_id, "comparison policy ID")
            if "include_exploratory" in comparison:
                _require(type(comparison["include_exploratory"]) is bool, "include_exploratory must be Boolean")
    elif stage == "final_runner":
        _require(isinstance(options["experiment"], dict), "experiment must be an object")
        _experiment_inputs(options)
        _integers(options, _SEEDS)
        if "reserve_percentage" in options:
            validate_reserve_percentage(options["reserve_percentage"])
            _require(options["reserve_percentage"] is not None, "explicit reserve_percentage cannot be null")
        if "customer_id_prefix" in options:
            try:
                validate_customer_id_prefix(_text(options["customer_id_prefix"], "customer_id_prefix"))
            except ValueError as exc:
                raise InputValidationError(str(exc)) from exc
        _integers(options, {"n_customers"}, 1)
        _decimal(options["budget_per_customer"], "budget_per_customer")
        if "power_scenarios" in options:
            _power_scenarios(options["power_scenarios"])


def _split(obj):
    _object(obj, "split", {"namespace", "source", "seed", "upstream_population_source"},
            {"upstream_customer_ids", "oof_source"})
    for name in obj.keys() & {"namespace", "source", "upstream_population_source", "oof_source"}:
        _text(obj[name], f"split.{name}")
    _integers(obj, {"seed"})
    result = dict(obj)
    if "upstream_customer_ids" in result:
        result["upstream_customer_ids"] = _customer_ids(result["upstream_customer_ids"], "upstream_customer_ids")
    return result


def _customer_ids(values, label):
    _require(isinstance(values, list), f"{label} must be an array of customer IDs")
    return tuple(_text(value, label) for value in values)


def _power_scenarios(values):
    _require(isinstance(values, list), "power_scenarios must be an array")
    scenarios = []
    for value in values:
        _require(isinstance(value, dict) and isinstance(value.get("comparison"), list),
                 "power scenario requires a comparison array")
        scenarios.append(_construct(PowerScenario, value | {"comparison": tuple(value["comparison"])}))
    return tuple(scenarios)


def _existing(path, label, *, directory=False):
    result = Path(path) if path else None
    _require(result is not None and (result.is_dir() if directory else result.is_file()),
             f"missing {label}: {path or 'undeclared'}")
    return result


def _publication(document, role, final=None, *, allow_missing=False):
    refs = document.get("cohorts", {})
    _require(role in refs, f"missing {role} publication")
    ref = refs[role]
    if allow_missing and not any(Path(ref[name]).exists() for name in _PUBLICATION):
        return None
    dirs = {name: _existing(ref[name], f"{role}.{name}", directory=True) for name in sorted(_PUBLICATION)}
    manifest = _read_json(dirs["dataset_directory"] / "manifest.json")
    features = _read_json(dirs["feature_directory"] / "manifest.json")
    _require(isinstance(manifest, dict) and isinstance(features, dict), f"{role} manifests must be objects")
    # The dataset manifest carries the observation clock; the Feature manifest pins the raw ledger.
    identity = ("dataset_id", "raw_database_sha256")
    if final is not None:
        _require(all(header.get(name) != final[name] for header in (manifest, features) for name in identity),
                 f"{role} cannot read the final evaluation publication")
    _require(manifest.get("dataset_id") == features.get("dataset_id"), f"{role} manifest dataset_id mismatch")
    provenance = manifest | {"raw_database_sha256": features.get("raw_database_sha256")}
    for name in _ORIGIN & ref.keys():
        actual = provenance.get(name)
        if name in ("as_of_at", "observation_end_at"):
            actual = _clock(actual, name).isoformat()
        _require(actual == ref[name], f"{role} manifest {name} differs from declaration")
    return dirs, provenance


def _model_inputs(document):
    refs = document.get("models", {})
    return {argument: _existing(refs.get(role, {}).get("path"), f"{role} model", directory=(role == "clv"))
            for role, argument in _MODELS.items()}


def _prediction_inputs(models, dirs):
    return {**models, "feature_directory": dirs["feature_directory"], "raw_dataset": dirs["dataset_directory"]}


def _policy(document):
    selected = document.get("selected_policy", {})
    policy = load_policy_candidate(_existing(selected.get("path"), "selected policy JSON"))
    if "configuration_fingerprint" in selected:
        _require(policy.configuration_fingerprint() == selected["configuration_fingerprint"],
                 "selected policy fingerprint mismatch")
    return policy


def _plan(options):
    types = _PLANNING | _DECLARATIONS | {"hybrid_config": HybridConfig}
    result = {name: _construct(types[name], value) for name, value in options.items() if name in types}
    if "algorithm" in options:
        result["algorithm"] = options["algorithm"]
    for name in options.keys() & (_TABLES | {"cost_inputs"}):
        result[name] = pd.read_parquet(_existing(options[name], name))
    return result


def _cost_stage(document, options, final):
    history_dirs, _ = _publication(document, "cost_training", final)
    target_dirs, _ = _publication(document, "cost_validation", final)
    history = load_simulator_cost_inputs(**history_dirs)
    target = load_simulator_cost_inputs(**target_dirs)
    estimate = dict(history=history, target_features=target.historical_features, target_source=target,
                    config=_construct(EstimationConfig, options["config"]), frozen_at=options["frozen_at"])
    evaluate = dict(training=history, validation=target)
    if "budget" in options:
        evaluate["budget"] = _construct(Budget, options["budget"])
    return {"estimate": estimate, "evaluate": evaluate}


def _runner_stage(document, options, models, profile):
    spec = _experiment_inputs(options)
    runner = {name: options[name] for name in _SEEDS | {"n_customers", "budget_per_customer"}}
    runner.update(spec=spec, output=Path(document["output_directory"]), mode="simulation_verification")
    runner.update({key: options[key] for key in ("reserve_percentage", "calibrated_cost", "baseline_source") if key in options})
    prefix = options.get("customer_id_prefix")
    if prefix is not None or document.get("objective") == NET_VALUE:
        for role, ref in document.get("cohorts", {}).items():
            if role == "final_evaluation":
                continue
            path = Path(ref["dataset_directory"]) / "manifest.json"
            if path.is_file():
                publication = _read_json(path)
                _require(publication.get("seed") != runner["simulator_seed"],
                         f"final_runner Simulator seed overlaps {role}")
                if prefix is not None:
                    _require(publication.get("customer_id_prefix") != prefix,
                             f"final_runner customer ID prefix overlaps {role}")
    if prefix is not None:
        runner["customer_id_prefix"] = prefix
    if "objective" in document:
        runner["objective"] = document["objective"]
    if "simulator_config" in options:
        runner["config"] = _existing(options["simulator_config"], "Simulator config")
    if "power_scenarios" in options:
        runner["power_plan"] = plan_sample_size(spec, _power_scenarios(options["power_scenarios"]))
    if "training_customer_ids" in options:
        runner["training_customer_ids"] = _customer_ids(
            _read_json(_existing(options["training_customer_ids"], "training_customer_ids")), "training_customer_ids")
    return {"runner": runner, "models": models, "planning": _plan(options["planning"]) | {"profile": profile}}


def resolve_stage_inputs(spec: RunSpec, stage: str) -> dict:
    """Return keyword input groups for one stage; callers supply computed inputs."""
    document = spec.to_dict()
    _require(isinstance(stage, str) and stage in _STAGE_FIELDS, f"unknown stage {stage!r}")
    options = document.get("stages", {}).get(stage)
    _require(options is not None, f"missing options for {stage}")
    output = Path(document["output_directory"])
    final = None
    if stage in ("cost", "phase_c", "policy_search"):
        final = document.get("cohorts", {}).get("final_evaluation")
        if final is not None:
            publication = _publication(document, "final_evaluation", allow_missing=True)
            if publication is not None:
                _, final = publication
    if stage == "cost":
        return _cost_stage(document, options, final) | {"output_directory": output}

    profile = _policy(document) if stage in ("final_runner", "final_evaluation") else None
    models = _model_inputs(document)
    if stage == "final_runner":
        result = _runner_stage(document, options, models, profile)
        if document.get("objective") == NET_VALUE:
            result["models"]["require_gross_4w"] = True
    else:
        role = "phase_c_development" if stage == "phase_c" else stage
        dirs, manifest = _publication(document, role, final)
        source = load_simulator_policy_value_inputs(**dirs)
        result = {"prediction": _prediction_inputs(models, dirs)}
        if stage == "phase_c":
            roles = pd.read_parquet(_existing(options["roles"], "Phase C roles"))
            analysis = {name: value for name, value in options.items()
                        if name not in ("roles", "split", "candidates", "model_config")}
            analysis.update(inputs=source, roles=roles, split=_construct(SplitEvidence, _split(options["split"])))
            if options.get("model_config") is not None:
                analysis["model_config"] = _construct(ResidualConfig, options["model_config"])
            result.update(analysis=analysis, candidates=options["candidates"])
        else:
            plan = _plan(options["planning"])
            if "objective" in document:
                plan["objective"] = document["objective"]
            if document.get("objective") == NET_VALUE:
                result["prediction"]["require_gross_4w"] = True
            if stage == "final_evaluation":
                result.update(source=source, planning=plan | {"profile": profile})
            else:
                result["search"] = dict(inputs=source, planning_inputs=plan,
                                        **{name: options[name] for name in ("method", "seed", "max_evaluations")})
                # Phase A and compare_policies consume a scored handoff and explicit cost table.
                phase_a = {name: value for name, value in plan.items() if name != "reporting"}
                phase_a.update(dataset_id=manifest["dataset_id"], as_of_at=manifest["as_of_at"])
                result["phase_a"] = phase_a
                if "comparison" in options:
                    result["comparison"] = dict(options["comparison"], search_inputs=dict(phase_a),
                                                experiment_log=source.experiment_log, evidence=source.evidence)
    result["model_references"] = document.get("models", {})
    result["output_directory"] = output
    return result
