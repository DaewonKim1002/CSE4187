"""Verified weekly allocation for explicitly approved model releases."""
import argparse
from contextlib import closing
from copy import deepcopy
from dataclasses import asdict
from decimal import Context, Decimal, InvalidOperation, localcontext
from hashlib import sha256
import json
from pathlib import Path
from pickle import UnpicklingError, loads
import re
import sqlite3
import warnings

import pandas as pd
from sklearn.exceptions import InconsistentVersionWarning

from simulate.v4.simulator.customer_ids import internal_customer_id, validate_customer_id_prefix
from simulate.v4.time_spec import weekly_calendar, weekly_metadata

from .budget import Budget
from .final_runner_preparation import _prepare_cutoff_inputs
from .pipeline import write_outputs
from .policy_execution import file_sha256
from .segmentation import DERIVED_COLUMNS, SegmentationResult
from .validation import CONTEXT_COLUMNS, PREDICTION_COLUMNS
from .weekly_prediction_adapter import _predict_weekly_batches, _uplift_bundle_declaration, adapt_weekly_predictions
from .weekly_v2 import (COST_PINS, POLICY_SHA256, _input_path, _load_frozen_inputs, _load_prices,
                        _load_snapshot, _plan_core, _verify)
from .weekly_validation import require


def _fields(value, required, label):
    require(isinstance(value, dict) and value.keys() == set(required.split()), f"invalid {label} fields")
    return value


def _digest(value):
    require(isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value), "expected lowercase SHA-256")
    return value


def _clock(value):
    point = pd.Timestamp(value)
    require(point is not pd.NaT and point.tzinfo is not None, "expected a timezone-aware cohort timestamp")
    return point


def _pinned_bytes(path, digest, label):
    content = path.read_bytes()
    require(sha256(content).hexdigest() == _digest(digest), f"{label} SHA-256 mismatch")
    return content


def _paths(config, output):
    require(output != config and not output.exists(), "weekly-plan output already exists")

    def resolve(directory, value):
        path = _input_path(directory, output, value)
        require(not path.is_relative_to(output), "output overlaps an input location")
        return path

    return resolve


def _file_ref(entry, resolve, label):
    ref = _fields(entry, "path sha256", label)
    path = resolve(ref["path"])
    _verify(path, _digest(ref["sha256"]), label)
    return path


def _cohort_sources(entries, resolve, plan, plan_ids):
    """Check trusted publication identities and complete, separately pinned rosters."""
    require(isinstance(entries, dict) and entries, "missing protected cohort inventory")
    seen = {}
    for name, raw in entries.items():
        ref = _fields(raw, "raw_manifest feature_store", f"cohort {name}")
        manifest_path = _file_ref(ref["raw_manifest"], resolve, f"{name} raw manifest")
        roster_path = _file_ref(ref["feature_store"], resolve, f"{name} feature store")
        manifest = json.loads(manifest_path.read_bytes())
        meta = manifest["metadata"]
        identity = meta["dataset_id"]
        raw_sha = _digest(manifest["database_sha256"])
        end = _clock(meta["observation_end_at"])
        require(isinstance(identity, str) and identity and type(meta["seed"]) is int
                and end > _clock(meta["as_of_at"]), f"invalid protected origin: {name}")
        require(identity != plan["dataset_id"] and raw_sha != plan["raw_database_sha256"]
                and meta["seed"] != plan["seed"], f"planning origin overlaps protected cohort: {name}")
        roster = pd.read_parquet(roster_path, columns=["customer_id", "dataset_id", "raw_database_sha256"])
        require(len(roster) > 0 and len(roster) == meta["table_rows"]["customers"]
                and roster.customer_id.is_unique and all(isinstance(uid, str) and uid for uid in roster.customer_id)
                and roster.dataset_id.eq(identity).all() and roster.raw_database_sha256.eq(raw_sha).all(),
                f"protected cohort roster differs from origin: {name}")
        ids = set(roster.customer_id)
        require(not plan_ids.intersection(ids), f"planning customers overlap protected cohort: {name}")
        seen[name] = dict(dataset_id=identity, raw_database_sha256=raw_sha, seed=meta["seed"],
                          observation_end_at=end.isoformat(), raw_manifest_sha256=ref["raw_manifest"]["sha256"],
                          feature_store_sha256=ref["feature_store"]["sha256"], ids=ids)
    return seen


def _plan_origin(config, raw_dir, raw, features):
    declared = _fields(config, "seed customer_id_prefix start_at as_of_at", "planning cohort")
    meta = raw["metadata"]
    prefix = declared["customer_id_prefix"]
    seed = declared["seed"]
    require(isinstance(prefix, str) and prefix, "planning cohort requires an explicit customer ID prefix")
    validate_customer_id_prefix(prefix)
    start, cutoff, end = weekly_calendar(_clock(declared["start_at"]))
    require(type(seed) is int and seed >= 0 and seed == meta["seed"]
            and prefix == meta.get("customer_id_prefix") and cutoff == _clock(declared["as_of_at"])
            and (start, cutoff, end) == tuple(_clock(meta[key]) for key in
                ("observation_start_at", "as_of_at", "observation_end_at"))
            and meta["coupon_assignment"]["spec"] == {"mode": "none"}
            and all(meta[key] == value for key, value in weekly_metadata().items()),
            "planning cohort differs from declared seed, prefix, dates or Weekly none contract")
    require(not any((raw_dir / name).exists() for name in ("raw.sqlite-wal", "raw.sqlite-journal")),
            "planning ledger must be a closed publication")
    ids = set(features.customer_id)
    require(features.customer_id.is_unique and len(ids) == meta["table_rows"]["customers"],
            "planning roster count or duplicate customer mismatch")
    for uid in ids:
        internal_customer_id(uid, prefix)
    # The published feature roster must cover the entire SQLite customer table.
    with closing(sqlite3.connect((raw_dir / "raw.sqlite").as_uri() + "?mode=ro", uri=True)) as conn:
        require(ids == {uid for uid, in conn.execute("SELECT customer_id FROM customers")},
                "planning Feature roster differs from SQLite roster")
    return dict(dataset_id=meta["dataset_id"], raw_database_sha256=raw["database_sha256"],
                seed=seed, customer_id_prefix=prefix, start_at=start.isoformat(),
                as_of_at=cutoff, observation_end_at=end.isoformat(), customers=len(ids))


def _clv_card(entry, root, resolve):
    from clv.bundle import MODEL_FILES, SHARED_FILES, GROSS_TARGET, TARGET, gross_final, gross_models, read_model_card

    require(isinstance(entry["files"], dict) and "model_card.json" in entry["files"], "missing CLV card pin")
    for name, digest in entry["files"].items():
        path = resolve(str(root / name))
        require(not Path(name).is_absolute() and path.is_relative_to(root)
                and path.relative_to(root).as_posix() == name, "invalid CLV artifact path")
        _verify(path, _digest(digest), "CLV bundle")
    card = read_model_card(root, verify=False)
    checksums = card["files_sha256"]
    require(entry["files"].keys() == checksums.keys() | {"model_card.json"}
            and all(entry["files"][name] == digest for name, digest in checksums.items()),
            "trusted CLV files differ from model card")
    registry = json.loads((root / "registry.json").read_bytes())
    gross = gross_final(registry)
    require(gross is not None and card["gross_4w"]["status"] == "trained"
            and card["gross_4w"]["model"] == gross and card["gross_4w"]["target"] == GROSS_TARGET,
            "CLV requires a trained 4-week gross amount model")
    final = registry["final_model"]
    models = set(registry["trained_models"]) | set(gross_models(registry))
    require(final in registry["trained_models"] and gross in gross_models(registry)
            and set(checksums) == set(SHARED_FILES) | {name for model in models for name in MODEL_FILES[model]},
            "CLV registry artifacts are incomplete")
    require(card["final_model"] == final and card["target"] == TARGET
            and card["policy_condition"] == registry["population"]["policy"] == "control_no_coupon",
            "invalid CLV target or policy condition")
    require(card["model_versions"][final] == entry["version"]
            and card["model_versions"][gross] == card["gross_4w"]["model_version"] == entry["gross_4w_version"],
            "CLV or gross 4-week model version mismatch")
    require(all(card["training_data"][key] == registry["provenance"][key]
                for key in ("dataset_id", "currency", "amount_unit"))
            and card["training_data"]["reference_week"] == registry["reference_week"],
            "CLV registry and model card training origin differ")
    return card


def _model_inputs(document, directory, resolve, cohorts):
    models = _fields(document, "retention uplift clv", "model declarations")
    paths = {}
    for role, value in models.items():
        extra = {"retention": " sha256 policy_condition", "uplift": " sha256 feature_set learner",
                 "clv": " files gross_4w_version"}[role]
        entry = _fields(value, "path version sources" + extra, role)
        require(isinstance(entry["version"], str) and entry["version"]
                and isinstance(entry["sources"], list) and entry["sources"]
                and all(isinstance(name, str) and name in cohorts for name in entry["sources"])
                and len(set(entry["sources"])) == len(entry["sources"])
                and (role == "retention" or len(entry["sources"]) == 1),
                f"invalid {role} version or model source references")
        path = resolve(directory, entry["path"])
        if role == "retention":
            _verify(path, _digest(entry["sha256"]), role)
        paths[role] = path
    up = models["uplift"]
    require(up["learner"] == "H-learner" and up["feature_set"] in ("kit36", "shopping-funnel-v2")
            and up["version"].startswith(up["feature_set"] + "-purchase28d:"),
            "expected explicitly selected H-learner with a supported fitted Feature set")
    retention = models["retention"]
    require(retention["policy_condition"] in ("observed_experiment_mix", "no_new_coupon"),
            "unsupported Retention policy condition")
    card = _clv_card(models["clv"], paths["clv"], lambda value: resolve(directory, value))
    return paths, card


def _origin_tuple(source):
    return source.get("dataset_id"), source.get("raw_database_sha256")


def _check_retention_bundle(path, declared, sources):
    # The public prediction metadata omits training origin. Inspect the already pinned bundle.
    import joblib
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        bundle = joblib.load(path)
    training = bundle["training_provenance"]
    observed = [(run["dataset_id"], run["raw_database_sha256"], run["seed"], _clock(run["observation_end_at"]))
                for run in [training, *training.get("additional_training_runs", [])]]
    expected = [(*_origin_tuple(source), source["seed"], _clock(source["observation_end_at"]))
                for source in sources]
    require(sorted(observed) == sorted(expected) and bundle["model_version"] == declared["version"],
            "Retention bundle version or training provenance differs from declaration")
    config = bundle["config"]
    require(config["input_mode"] == "simulator" and config["target"] == "visit"
            and config["horizon_weeks"] == 4
            and config.get("policy_condition", "observed_experiment_mix") == declared["policy_condition"],
            "Retention bundle target or policy differs from declaration")


def _check_uplift_bundle(path, declared, source):
    from uplift.common.schema import features_for_contract
    from uplift.Hlearner.model import HLearner

    content = _pinned_bytes(path, declared["sha256"], "Uplift model")
    with warnings.catch_warnings():
        warnings.simplefilter("error", InconsistentVersionWarning)
        model = loads(content)
    require(type(model) is HLearner, "Uplift model must be a fitted H-learner")

    expected = weekly_metadata()
    # The maintained KIT36 producer represents its 36 inputs with the unextended Weekly contract.
    if declared["feature_set"] != "kit36":
        expected["uplift_feature_set"] = declared["feature_set"]
    fitted = getattr(model, "uplift_input_contract_", None)
    require(fitted == expected, "Uplift fitted Feature contract differs from declaration")
    names = features_for_contract(expected)
    rounds = getattr(getattr(model, "booster_", None), "trees_", ())
    require(getattr(model, "uplift_input_features_", None) == names and bool(rounds)
            and all(len(pair) == 2 and all(getattr(tree, "n_features_in_", None) == len(names)
                                           for tree in pair) for pair in rounds),
            "Uplift fitted Feature order or count differs from declaration")

    training = getattr(model, "uplift_training_", None)
    require(isinstance(training, dict) and _origin_tuple(training) == _origin_tuple(source),
            "Uplift fitted training origin differs from declaration")
    trained = training.get("training_customers")
    selected = training.get("selection_customers")
    require(isinstance(trained, list) and bool(trained) and isinstance(selected, list)
            and set(trained).union(selected) <= source["ids"],
            "Uplift fitted training or selection customers differ from the approved roster")
    return model, expected, deepcopy(training)


def _verify_predictions(batches, models, cohorts, card, uplift_contract, uplift_training):
    for role, batch in (("retention", batches["retention"]), ("uplift", batches["uplift"]), ("clv", batches["clv"])):
        require(batch.metadata["model_version"] == models[role]["version"],
                f"{role} producer version differs from declaration")
    up = batches["uplift"].producer_metadata
    require(up["model"] == "H-learner" and up.get("source_ledger_verified") is True
            and up["training"] == uplift_training
            and up["fitted_input_contract"] == uplift_contract,
            "Uplift producer learner, Feature set or training origin differs from declaration")
    clv = batches["clv"]
    clv_producer = clv.producer_metadata
    declared = models["clv"]
    fit = cohorts[declared["sources"][0]]
    training = card["training_data"]
    require(_origin_tuple(training) == _origin_tuple(clv_producer["training"]) == _origin_tuple(fit)
            and (training.get("simulator") or {}).get("seed") == fit["seed"]
            and _clock(clv_producer["training"]["label_window_end"]) <= _clock(fit["observation_end_at"])
            and clv_producer["inputs"]["raw_database_sha256_verified_by"]
            and clv_producer["training_overlap"]["regenerated_training_data"] is False,
            "CLV producer training or ledger provenance differs from declaration")
    require(clv.gross_4w_status == "trained" and clv.gross_4w is not None
            and clv.gross_4w_metadata["model_version"] == declared["gross_4w_version"],
            "CLV producer did not return the declared trained 4-week gross model")


def run_weekly_plan(config_path, output, *, model_declaration_sha256):
    """Run approved operational inputs and write the plan to a fresh directory."""
    path, output = Path(config_path).resolve(), Path(output).resolve()
    resolve = _paths(path, output)
    config_content = path.read_bytes()
    config = _fields(json.loads(config_content),
                     "schema_version features raw_dataset cohort model_declaration policy calibrated_cost budget",
                     "weekly-plan configuration")
    require(type(config["schema_version"]) is int and config["schema_version"] == 1, "unsupported weekly-plan schema")
    budget_args = _fields(config["budget"], "amount currency amount_unit input_unit", "budget")
    require(budget_args["input_unit"] == "minor" and budget_args["currency"] == "SOURCE_UNSPECIFIED"
            and budget_args["amount_unit"] == "0.01" and isinstance(budget_args["amount"], str),
            "budget requires a Decimal string in SOURCE_UNSPECIFIED minor units (amount_unit 0.01)")
    amount = Decimal(budget_args["amount"])
    require(amount.is_finite() and amount >= 0, "invalid official budget")
    budget = Budget(amount, budget_args["currency"], budget_args["amount_unit"])
    declaration = resolve(path.parent, config["model_declaration"])
    doc = _fields(json.loads(_pinned_bytes(declaration, model_declaration_sha256, "trusted model declaration")),
                  "schema_version models protected_cohorts", "trusted model declaration")
    require(type(doc["schema_version"]) is int and doc["schema_version"] == 1, "unsupported model declaration schema")

    def config_path_for(value):
        return resolve(path.parent, value)

    features_dir, raw_dir = (config_path_for(config[key]) for key in ("features", "raw_dataset"))
    features, raw, history, history_sha = _load_snapshot(features_dir, raw_dir)
    origin = _plan_origin(config["cohort"], raw_dir, raw, features)
    cohorts = _cohort_sources(doc["protected_cohorts"], lambda value: resolve(declaration.parent, value),
                              origin, set(features.customer_id))
    paths, card = _model_inputs(doc["models"], declaration.parent, resolve, cohorts)
    for entry in doc["models"].values():
        for name in entry["sources"]:
            require(_clock(cohorts[name]["observation_end_at"]) <= origin["as_of_at"],
                    f"planning cutoff precedes model source observation end: {name}")
    clv_source = cohorts[doc["models"]["clv"]["sources"][0]]
    require(_origin_tuple(card["training_data"]) == _origin_tuple(clv_source)
            and (card["training_data"].get("simulator") or {}).get("seed") == clv_source["seed"],
            "CLV training origin differs from declaration")
    policy, cost = _load_frozen_inputs(config, path.parent, config_path_for)
    with localcontext(Context(prec=200)):
        prices, amounts, cost_metadata = _load_prices(cost, features, history)
        tables = _prepare_cutoff_inputs(features, raw_dir)
        context = tables.pop("history_context")
        retention = doc["models"]["retention"]
        _check_retention_bundle(paths["retention"], retention, [cohorts[name] for name in retention["sources"]])
        uplift = doc["models"]["uplift"]
        model, uplift_contract, uplift_training = _check_uplift_bundle(
            paths["uplift"], uplift, cohorts[uplift["sources"][0]])
        batches = _predict_weekly_batches(features, features_dir, retention_bundle=paths["retention"],
                                           raw_dataset=raw_dir, uplift_model=model,
                                           clv_model_dir=paths["clv"], require_gross_4w=True,
                                           uplift_origin=_uplift_bundle_declaration(paths["uplift"]),
                                           uplift_model_sha256=uplift["sha256"])
        _verify_predictions(batches, doc["models"], cohorts, card, uplift_contract, uplift_training)
        handoff = adapt_weekly_predictions(features, **batches, expected_retention_policy=retention["policy_condition"])
        result, summary, segmentation = _plan_core(handoff, policy, prices, amounts, cost_metadata,
                                                    tables, context, budget)
        _publish(result, summary, segmentation, output, origin, tables, context, history_sha, raw_dir, features_dir,
                 doc["models"], cohorts, model_declaration_sha256, sha256(config_content).hexdigest())
    return result


def _publish(result, summary, segmentation, output, origin, tables, context, history_sha, raw_dir, features_dir,
             models, cohorts, declaration_sha256, configuration_sha256):
    table_hashes = {name: sha256(table.to_csv(index=False, lineterminator="\n").encode()).hexdigest()
                    for name, table in tables.items()}
    # Keep the fitted provenance without publishing upstream customer rosters or local paths.
    producers = result.metadata.pop("producer_metadata")
    for role, fields in {"churn": ("component", "policy_condition", "status_counts", "fitted_feature_version"),
                         "uplift": ("component", "model", "fitted_input_contract", "source_ledger_verified"),
                         "clv": ("producer", "model_name", "model_version", "policy_condition", "training_overlap",
                                 "gross_4w")}.items():
        producers[role] = {key: producers[role][key] for key in fields if key in producers[role]}
    result.metadata.update(
        producer_metadata=producers, planning_mode="weekly-plan", model_declaration_sha256=declaration_sha256,
        configuration_file_sha256=configuration_sha256, budget_input_unit="minor",
        planning_cohort=origin, source_manifests={
            "raw_sha256": file_sha256(raw_dir / "raw.manifest.json"),
            "features_sha256": file_sha256(features_dir / "manifest.json"),
        },
        frozen_artifacts={"policy_file_sha256": POLICY_SHA256, "cost": COST_PINS, "cost_history_sha256": history_sha},
        models={role: {k: v for k, v in model.items() if k != "path"} for role, model in models.items()},
        protected_cohorts={name: {k: v for k, v in row.items() if k != "ids"} for name, row in cohorts.items()},
        history_context=asdict(context), history_table_sha256=table_hashes,
        history_table_digest_format="UTF-8 CSV, no index, LF", eligibility_counts={
            "roster": len(tables["eligibility"]), "eligible": int(tables["eligibility"].business_eligible.sum()),
            "prior_coupons": len(tables["coupons"]), "prior_redemptions": len(tables["redemptions"]),
        },
    )
    if segmentation is None:
        columns = [*CONTEXT_COLUMNS, *PREDICTION_COLUMNS.values()]
        segmentation = SegmentationResult(pd.DataFrame(columns=[*columns, *DERIVED_COLUMNS]),
                                          pd.DataFrame(columns=[*columns, "exclusion_reason"]), summary,
                                          {"status": "no_scored_customers"})
    write_outputs(result, output, policy_segments=summary, policy_segmentation=segmentation)


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m final_strategy weekly-plan", description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-declaration-sha256", required=True)
    args = parser.parse_args(argv)
    try:
        result = run_weekly_plan(args.config, args.output, model_declaration_sha256=args.model_declaration_sha256)
    except (OSError, ValueError, TypeError, KeyError, ImportError, InvalidOperation, sqlite3.Error,
            UnpicklingError, EOFError, InconsistentVersionWarning) as exc:
        print(json.dumps(dict(status="input_error", accepted_for_planning=False, dispatch_authorized=False)))
        parser.exit(1, f"weekly-plan input or artifact error: {exc}\n")
    summary = result.budget_summary
    approved = summary["accepted_for_planning"]
    print(json.dumps(dict(status=summary["status"], accepted_for_planning=approved,
                          dispatch_authorized=False, output=str(args.output))))
    if not approved:
        parser.exit(2)
