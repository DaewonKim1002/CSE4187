"""Opt-in Weekly planning using the frozen Final Strategy V2 artifacts."""
import argparse
from dataclasses import asdict
from decimal import Context, localcontext
from itertools import product
import json
from pathlib import Path

import pandas as pd

from .allocation_objective import NET_VALUE
from .budget import Budget, SolverConfig
from .experiment_sources import CALIBRATED_COST, cost_reference, reproduce_costs
from .inputs import load_feature_store
from .pipeline import write_outputs
from .policy_execution import file_sha256
from .policy_persistence import load_policy_candidate
from .retention_strategy import (COST_INPUT_COLUMNS, ELIGIBILITY_COLUMNS, HistoryContext,
                                 HistoryPolicy, _aligned)
from .segmentation import (CHURN_BANDS, CLV_BANDS, SUMMARY_COLUMNS, UPLIFT_BANDS,
                           segment_customers)
from .validation import CONTEXT_COLUMNS
from .weekly_planning import ReportingConfig, _build_strategy_decisions
from .weekly_prediction_adapter import _predict_weekly_batches, adapt_weekly_predictions
from .weekly_validation import require


# File identities and versions from the official fixed-baseline V2 declaration.
DECLARATION_SHA256 = "6ef65644fc3ad02d24fad1ca82533a799cda2f499da8064b8a93566cfd1a79a7"
POLICY_SHA256 = "21d3b94487c01ca7641d96fefc08d0c0f966dcfbfcc15ccd5b05c6d3f9cc296b"
POLICY_FINGERPRINT = "302e051dffcb1811c2f0917429a515029d4d342ead908864050966fcec8436db"
MODEL_VERSIONS = {
    "churn": "232e2575bcac49e9baf29a909c243f66",
    "uplift": "kit36-purchase28d:7286181ac7c430b5",
    "clv": "clv-0.5.0+xgboost_two_part.36a485dcac94",
    "gross_4w": "clv-0.5.0+xgboost_gross_4w.12edf7230749",
}
MODEL_FILES = {
    "retention_bundle": {"": "f6b5075bd49f14d4dd653a1b0b2c202b144681099958e0c5c847646180fd5128"},
    "uplift_model": {"": "df9b083f0099bb9bbddb130fee2a1cda74901bf7b0c5b6d0b318b766172a45d1"},
    "clv_model_dir": {
        "registry.json": "45462d17c5cefa57a143bdb0d9c4fde1abec983cfb5d0576c1914b8effb883c7",
        "splits.csv": "709c14c50cc9e43f97fac3d4eae5c2fe19b86af7b533b6891de2cdb6375ee58f",
        "models/xgboost_two_part/classifier.json": "94fdba395b29a53ee661bfdd934ab25e1005e0166aa32202c81b0a4f4b05ca2b",
        "models/xgboost_two_part/regressor.json": "f645748404d0a1598649a711c5db9c37a40f7fe9aca3e4cbf0df93ec0edc883f",
        "models/xgboost_two_part/two_part_meta.json": "2c7eb7d18dbcc4f91b0ee3660e751e614a8692bc8325b8010ac6463a3e8f13a2",
        "models/xgboost_gross_4w/regressor.json": "0096a16aa1bf7cb00b6e4946f2b3e766b0bd85fb765f9c4afa2e51c2ffc23771",
        "models/xgboost_gross_4w/gross_4w_meta.json": "a987ab44cdfaefa0176fbe676c751774fceca4e8087457e7bd6f7b8d5ff3fd16",
    },
}
COST_PINS = {
    "version": CALIBRATED_COST,
    "family": "extended_linear",
    "model_file_sha256": "6be579ef5c3bf8cf9bcf1a5172039e66b8776e537153545900d410ee4c752552",
    "calibration_file_sha256": "d981575abb49fae2a31b12fa33034ddba514751f676bbf0a3687a10b142443ba",
    "model_sha256": "75a3ed6e148743ba3e7720927dd7b0b064961a5d76405df1fde671a8206baa27",
    "calibration_sha256": "fdab55982115656ccad20075d1e491ac76d4368f64c379105f114dd92d203160",
}
RESERVE = 45
HISTORY_POLICY = HistoryPolicy(True, False, "0d", "error")
SOLVER = SolverConfig(time_limit=120)
REPORTING = ReportingConfig(100, .5, .01, 1, .5)


def _verify(path, expected, label):
    require(path.is_file(), f"{label}: missing artifact {path}")
    require(file_sha256(path) == expected, f"{label}: SHA-256 mismatch for {path}")


def _config(path):
    document = json.loads(path.read_text(encoding="utf-8"))
    fields = {"features", "raw_dataset", "models", "policy", "calibrated_cost", "budget",
              "eligibility", "coupons", "redemptions", "history_context"}
    require(isinstance(document, dict) and document.keys() == fields, "invalid weekly-v2 configuration fields")
    return document


def _load_frozen_inputs(config, directory, path_for):
    policy_path = path_for(config["policy"])
    _verify(policy_path, POLICY_SHA256, "P0 policy")
    policy = load_policy_candidate(policy_path)
    require(policy.policy_id == "P0" and policy.configuration_fingerprint() == POLICY_FINGERPRINT,
            "P0 policy fingerprint differs from official V2")
    cost = config["calibrated_cost"]
    require(isinstance(cost, dict) and all(cost.get(k) == v for k, v in COST_PINS.items()),
            "cost model or calibration fingerprint differs from official V2")
    cost = cost_reference(cost, directory)
    for name in ("model", "calibration"):
        _verify(path_for(cost[f"{name}_path"]), cost[f"{name}_file_sha256"], f"cost {name}")

    return policy, cost


def _load_snapshot(features_dir, raw_dir):
    require(features_dir.is_dir(), "features must be a published Weekly directory")
    features = load_feature_store(features_dir)
    require(not features.empty and features.as_of_at.nunique() == 1, "expected one nonempty Weekly snapshot")
    first = features.iloc[0]
    raw_manifest = json.loads((raw_dir / "raw.manifest.json").read_bytes())
    raw_metadata = raw_manifest["metadata"]
    require(raw_manifest["raw_schema_version"] == 6 and raw_metadata["time_spec"] == "weekly_104w_v1"
            and raw_metadata["dataset_id"] == first.dataset_id
            and pd.Timestamp(raw_metadata["as_of_at"]) == first.as_of_at
            and raw_manifest["database_sha256"] == first.raw_database_sha256,
            "raw ledger and Weekly Feature snapshot differ")
    _verify(raw_dir / "raw.sqlite", first.raw_database_sha256, "source ledger")

    history_path = features_dir / "clv_weekly_inputs.parquet"
    feature_manifest = json.loads((features_dir / "manifest.json").read_bytes())
    history_sha = feature_manifest["file_sha256"][history_path.name]
    _verify(history_path, history_sha, "pre-cutoff cost history")
    history = pd.read_parquet(history_path)
    return features, raw_manifest, history, history_sha


def _load_prices(cost, features, history):
    first = features.iloc[0]
    origin = dict(dataset_id=first.dataset_id, raw_database_sha256=first.raw_database_sha256)
    prices, cost_metadata = reproduce_costs(cost, features, history, origin, {"as_of_at": first.as_of_at})
    require("expected_cost" in prices, "reproduced calibrated cost table has no expected cost")
    amounts = prices.set_index("customer_id", verify_integrity=True).expected_cost
    prices = _aligned(prices.loc[:, list(COST_INPUT_COLUMNS)], COST_INPUT_COLUMNS,
                      features[list(CONTEXT_COLUMNS)], "weekly-v2 calibrated cost table")
    return prices, amounts, cost_metadata


def _input_path(directory, output, value):
    require(isinstance(value, str) and bool(value.strip()), "Weekly planning requires explicit paths")
    path = (directory / value).resolve()
    require(not output.is_relative_to(path), "output overlaps an input location")
    return path


def _load_inputs(config, directory, output):
    def path_for(value):
        return _input_path(directory, output, value)

    features_dir, raw_dir = (path_for(config[field]) for field in ("features", "raw_dataset"))
    require(isinstance(config["models"], dict) and config["models"].keys() == MODEL_FILES.keys(),
            "weekly-v2 requires Retention, Uplift and CLV model paths")
    models = {name: path_for(config["models"][name]) for name in MODEL_FILES}
    for name, files in MODEL_FILES.items():
        for relative, digest in files.items():
            artifact = models[name] / relative if relative else models[name]
            _verify(artifact, digest, name)

    policy, cost = _load_frozen_inputs(config, directory, path_for)

    features, _, history, history_sha = _load_snapshot(features_dir, raw_dir)
    first = features.iloc[0]

    tables, table_hashes = {}, {}
    for name in ("eligibility", "coupons", "redemptions"):
        ref = config[name]
        require(isinstance(ref, dict) and ref.keys() == {"path", "sha256"}, f"invalid {name} reference")
        path = path_for(ref["path"])
        _verify(path, ref["sha256"], name)
        tables[name] = pd.read_parquet(path)
        table_hashes[name] = ref["sha256"]
    tables["eligibility"] = _aligned(tables["eligibility"], ELIGIBILITY_COLUMNS,
                                     features[list(CONTEXT_COLUMNS)], "weekly-v2 eligibility")
    context = HistoryContext(**config["history_context"])
    require(context.dataset_id == first.dataset_id and context.raw_database_sha256 == first.raw_database_sha256
            and pd.Timestamp(context.observed_until_at) == first.as_of_at
            and pd.Timestamp(context.known_at) == first.as_of_at,
            "coupon history context differs from Weekly snapshot")

    prices, amounts, cost_metadata = _load_prices(cost, features, history)
    hashes = dict(raw_database_sha256=first.raw_database_sha256, cost_history_sha256=history_sha,
                  eligibility_history_sha256=table_hashes, policy_file_sha256=POLICY_SHA256,
                  models=MODEL_FILES, cost=COST_PINS)
    return features, features_dir, raw_dir, models, policy, prices, amounts, cost_metadata, tables, context, hashes


def _plan(handoff, policy, prices, amounts, cost_metadata, tables, context, budget, hashes):
    for role, version in MODEL_VERSIONS.items():
        meta = handoff.prediction_metadata.get(role)
        if role == "gross_4w" and meta is None:
            continue  # The planner publishes an objective-unavailable hold.
        require(meta is not None and meta.model_version == version,
                f"{role} model version differs from official V2")
    result, summary, _ = _plan_core(handoff, policy, prices, amounts, cost_metadata, tables, context, budget)
    result.metadata.update(weekly_v2=True, declaration_sha256=DECLARATION_SHA256, frozen_artifacts=hashes)
    return result, summary


def _plan_core(handoff, policy, prices, amounts, cost_metadata, tables, context, budget):
    integrated = handoff.integrated
    segmentation = None if integrated is None else segment_customers(integrated, policy.segmentation)
    result = _build_strategy_decisions(
        handoff, policy, REPORTING, budget, algorithm="milp", solver_config=SOLVER,
        history_context=context, history_policy=HISTORY_POLICY, segmentation=segmentation,
        cost_inputs=prices, cost_metadata=cost_metadata, objective=NET_VALUE,
        official_reserve_percentage=RESERVE, **tables,
    )
    audit = result.decision_audit
    recorded = audit.expected_cost.notna()
    require(audit.loc[recorded, "customer_id"].map(amounts).eq(audit.loc[recorded, "expected_cost"]).all(),
            "published cost differs from reproduced calibrated cost")
    result.metadata.update(
        allocation_objective=NET_VALUE, reserve_percentage=RESERVE, solver_config=asdict(SOLVER),
        budget_risk="planned expected cost and reserve do not bound realized cost",
        expected_roi_definition="expected_net_value / expected_cost", realized_roi=None,
        realized_roi_reason="product_cost_and_roi_definition_unavailable",
        model_excluded_count=int(audit.status.ne("scored").sum()),
    )
    result.budget_summary.update(realized_roi=None, realized_roi_reason=result.metadata["realized_roi_reason"],
                                 budget_risk=result.metadata["budget_risk"])
    if segmentation is not None:
        summary = segmentation.summary
    else:
        first = audit.iloc[0]
        summary = pd.DataFrame([
            dict(dataset_id=first.dataset_id, as_of_at=first.as_of_at,
                 churn_band=churn, uplift_band=uplift, clv_band=clv,
                 segment_id=f"{churn}__{uplift}__{clv}", population_count=0,
                 customer_count=0, customer_ratio=0., priority_score_sum=0.,
                 currency=first.currency, amount_unit=first.amount_unit)
            for churn, uplift, clv in product(CHURN_BANDS, UPLIFT_BANDS, CLV_BANDS)
        ]).reindex(columns=SUMMARY_COLUMNS)
    return result, summary, segmentation


def run_weekly_v2(config_path, output):
    """Read the frozen official artifacts and save a write-once Weekly plan."""
    path, output = Path(config_path).resolve(), Path(output).resolve()
    require(not output.exists(), "weekly-v2 output already exists")
    config = _config(path)
    with localcontext(Context(prec=200)):
        budget = Budget(**config["budget"])
        data = _load_inputs(config, path.parent, output)
        features, features_dir, raw_dir, models, policy, prices, amounts, metadata, tables, context, hashes = data
        batches = _predict_weekly_batches(features, features_dir, raw_dataset=raw_dir,
                                           require_gross_4w=True, **models)
        handoff = adapt_weekly_predictions(features, **batches)
        result, segments = _plan(handoff, policy, prices, amounts, metadata, tables, context, budget, hashes)
        write_outputs(result, output, policy_segments=segments)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m final_strategy weekly-v2", description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        result = run_weekly_v2(args.config, args.output)
    except (OSError, ValueError, TypeError, KeyError, ImportError) as exc:
        parser.exit(1, f"weekly-v2 input or artifact error: {exc}\n")
    summary = result.budget_summary
    print(json.dumps(dict(status=summary["status"], accepted_for_planning=summary["accepted_for_planning"],
                          dispatch_authorized=False, output=str(args.output))))
    if not summary["accepted_for_planning"]:
        parser.exit(2)


if __name__ == "__main__":
    main()
