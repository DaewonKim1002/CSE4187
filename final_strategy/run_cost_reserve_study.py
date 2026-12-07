"""Run the V2 archived-cohort study without inference or a final experiment."""
import argparse
from dataclasses import replace
from decimal import Decimal
from fractions import Fraction
import json
from pathlib import Path
from random import Random

import pandas as pd

from clv.bundle import file_sha256
from clv.inference import StrategyPredictions as CLV
from retention.api import StrategyPredictions as Retention
from uplift.api import StrategyPredictions as Uplift

from .allocation_objective import NET_VALUE, prepare_net_value
from .budget import SolverConfig
from .customer_coupon_costs import (fit_customer_costs, load_archived_cost_cohort, request_metrics,
                                    selected_cost_evidence, load_frozen_customer_costs)
from .inputs import load_feature_store
from .pipeline import _jsonable
from .policy_execution import _publish
from .policy_persistence import load_policy_candidate
from .policy_search import _fingerprint
from .retention_strategy import COST_INPUT_COLUMNS, _build_retention_strategy
from .run_spec import _plan, load_run_spec
from .segmentation import segment_customers
from .validation import InputValidationError
from .weekly_prediction_adapter import adapt_weekly_predictions
from .what_if import RESERVE_PERCENTAGES, run_what_if


def _read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _check(path, expected):
    if file_sha256(path) != expected:
        raise InputValidationError(f"study source checksum mismatch: {path}")


def _save(directory, name, value):
    _publish(directory / (name + ".json"), _jsonable(value))


def _prediction_batches(original, replacement):
    def load(name, path, cls):
        meta = _read(path / f"{name}.json")
        frame = pd.read_parquet(path / f"{name}.parquet")
        frame.attrs = meta["frame_attrs"]
        return cls(frame, meta["metadata"], meta["producer_metadata"])

    for directory in (original, replacement):
        for name, digest in _read(directory / "sha256.json").items():
            _check(directory / name, digest)
    meta = _read(original / "clv.json")
    frame = pd.read_parquet(original / "clv.parquet")
    frame.attrs = meta["frame_attrs"]
    return dict(retention=load("retention", replacement, Retention), uplift=load("uplift", original, Uplift),
                clv=CLV(frame, meta["metadata"], pd.read_parquet(original / "clv-audit.parquet"),
                        meta["producer_metadata"], pd.read_parquet(original / "gross-4w.parquet"),
                        meta["gross_4w_metadata"], meta["gross_4w_status"]))


def _selected_metrics(data, prices, ids, budget):
    metrics = selected_cost_evidence(data, ids, budget)
    total = sum((Fraction(v) for v in prices.loc[prices.customer_id.isin(ids), "expected_cost"]), Fraction())
    actual = metrics["estimated_cost_minor"]
    metrics["predicted_cost_minor"] = float(total)
    metrics["estimated_bias_minor"] = None if actual is None else float(total-actual)
    metrics["estimated_bias_per_selected_minor"] = (
        None if not ids or actual is None else float((total-actual)/len(ids)))
    matched = data.loc[data.customer_id.isin(ids) & data.coupon_action.eq(1)]
    if len(matched):
        columns = ["send_cost", "redemption_probability", "expected_discount_if_redeemed"]
        comp = prices.set_index("customer_id").loc[matched.customer_id, columns]
        metrics["matched_request_metrics"] = request_metrics(matched, list(comp.itertuples(index=False, name=None)))
    return metrics


def run_study(args):
    _check(args.evidence, args.evidence_sha256)
    evidence = _read(args.evidence)
    args.output.mkdir(parents=True, exist_ok=False)
    cost_ref = evidence["cost"]["evaluation_artifact"]
    cost_path = args.archive_home / cost_ref["archive_path"]
    _check(cost_path, cost_ref["sha256"])
    previous_evaluation = _read(cost_path)
    p0_source = evidence["policy_development"]["sources"]["policies/00-P0.json"]
    dev = args.archive_home / p0_source["archive_path"]
    _check(dev, p0_source["sha256"])
    fit_dir, eval_dir, dev_dir = (args.cohorts / name for name in ("COST-FIT", "COST-EVAL", "POLICY-DEV"))
    load_cohort = load_archived_cost_cohort
    if args.baseline_models is not None:
        from .extended_coupon_costs import fit_extended_costs, load_extended_cost_cohort
        load_cohort = load_extended_cost_cohort
        _check(args.baseline_models, args.baseline_models_sha256)
    fit, origin = load_cohort(fit_dir, verified_files=previous_evaluation["training"]["files"])
    if args.baseline_models is None:
        artifacts, cross_validation = fit_customer_costs(fit, origin, frozen_at=evidence["cost"]["frozen_at"])
        provisional = min(("group", "two_part"), key=lambda key: tuple(
            artifacts[key].document["cv_selection"][m]
            for m in ("mean_fold_absolute_bias", "mean_brier", "mean_cost_mae")))
    else:
        previous = _read(args.baseline_models)
        if set(previous) != {"population", "group", "two_part"}:
            raise InputValidationError("expected all three archived baseline families")
        baseline = {name: load_frozen_customer_costs(record, expected_sha256=record["sha256"])
                    for name, record in previous.items()}
        for model in baseline.values():
            training = model.document["training"]
            if training["raw_sha256"] != origin["raw_sha256"] or training["roster"] != sorted(fit.customer_id):
                raise InputValidationError("baseline cost model differs from COST-FIT source")
        expanded, cross_validation = fit_extended_costs(fit, origin, frozen_at=evidence["cost"]["frozen_at"])
        provisional = min(expanded, key=lambda name: (expanded[name].document["cv_selection"]["mean_bias_loss"],
                                                     expanded[name].document["cv_selection"]["mean_conditional_mae"]))
        artifacts = baseline | expanded
    # Publish all model specifications before consuming the validation publication.
    _save(args.output, "frozen-cost-models", {k: v.to_dict() for k, v in artifacts.items()})
    _save(args.output, "fit-cross-validation", {"research_candidate": provisional, "results": cross_validation})
    print("FROZEN", provisional, flush=True)

    validation, validation_origin = load_cohort(
        eval_dir, verified_files=previous_evaluation["validation"]["files"])
    eval_metrics = {}
    for family, model in artifacts.items():
        target = validation.loc[validation.coupon_action.eq(1)]
        estimates, _ = model.predict(target, validation_origin)
        components = list(estimates[["send_cost", "redemption_probability", "expected_discount_if_redeemed"]]
                          .itertuples(index=False, name=None))
        eval_metrics[family] = request_metrics(target, components)
    _save(args.output, "cost-eval", {"scope": "previously_used_technical_holdout", "metrics": eval_metrics})
    print("PASS COST-EVAL", flush=True)

    audit = _read(args.development_cost_audit)
    pinned = evidence["cohorts"][2]
    files = audit["cost_origin"]["target_files"]
    if (audit["cost_origin"]["target_verification"] != "audited_raw"
            or files["raw.sqlite"] != pinned["raw_sha256"]
            or files["features/manifest.json"] != pinned["feature_manifest"]["sha256"]
            or files["features/experiment_log.parquet"] != pinned["experiment_log"]["sha256"]):
        raise InputValidationError("unexpected archived development cost audit")
    development, dev_origin = load_cohort(
        dev_dir, verified_files=files, feature_sha256=audit["cost_origin"]["target_cost_feature_sha256"])
    if set(development.customer_id) & set(validation.customer_id) or dev_origin["raw_sha256"] == validation_origin["raw_sha256"]:
        raise InputValidationError("development and validation cohorts overlap")
    prices = {k: v.predict(development, dev_origin) for k, v in artifacts.items()}
    features = load_feature_store(dev_dir / "features")
    handoff = adapt_weekly_predictions(features, **_prediction_batches(args.predictions, args.replacement_predictions))
    versions = {name: meta.model_version for name, meta in handoff.prediction_metadata.items()}
    if versions != evidence["models"]["versions"] or not handoff.roster.status.eq("scored").all():
        raise InputValidationError("archived producer handoff changed")
    saved_summary = _read(dev.parent.parent / "summary.json")
    saved_path = dev.parent.parent / "p0-decisions.parquet"
    _check(saved_path, saved_summary["files"][saved_path.name])
    saved = pd.read_parquet(saved_path)
    if (not saved.customer_id.is_unique or set(saved.customer_id) != set(development.customer_id)
            or saved.configuration_fingerprint.nunique() != 1
            or saved.configuration_fingerprint.iat[0] != evidence["policy_development"]["p0_configuration_fingerprint"]):
        raise InputValidationError("archived P0 planning evidence changed")
    profile = load_policy_candidate(dev)
    spec = load_run_spec(args.development_spec).to_dict()
    planning = _plan(spec["stages"]["policy_search"]["planning"])
    aud = args.predictions.parent / "planning"
    for key in ("eligibility", "coupons", "redemptions"):
        expected = (_read(aud / "eligibility-retry.json")["new_sha256"] if key == "eligibility"
                    else _read(aud / "provenance.json")["sha256"][key])
        _check(Path(spec["stages"]["policy_search"]["planning"][key]), expected)
    official = planning.pop("budget")
    point = development.as_of_at.iat[0]
    source = dev_origin["dataset_id"]
    fixed = set(saved.loc[saved.send.eq(1), "customer_id"])
    pop_cost = set(prices["population"][0].expected_cost)
    if len(pop_cost) != 1 or pop_cost != {Decimal("138.011896")}:
        raise InputValidationError("V1 pooled cost did not reproduce")
    capacity = int(Fraction(Decimal(str(official.amount))) // Fraction(next(iter(pop_cost))))
    # The uniform-cost Uplift-only optimum is the highest eligible positive uplift top-k.
    uplift = saved.loc[saved.eligibility_reason.isna() & saved.uplift_score.gt(0)]
    uplift = set(uplift.sort_values(["uplift_score", "customer_id"], ascending=[False, True]).head(capacity).customer_id)
    fixed_metrics = {k: {label: _selected_metrics(development, price, ids, official.amount)
                         for label, ids in (("P0", fixed), ("uplift_only", uplift))}
                     for k, (price, _) in prices.items()}
    def distribution(frame):
        amounts = frame.expected_cost.map(float)
        return {"n": len(amounts), "unique": frame.expected_cost.nunique(), "mean": amounts.mean(),
                "quantiles": {str(q): amounts.quantile(q) for q in (0, .05, .5, .95, 1)}}
    _save(args.output, "policy-dev-fixed", {"research_candidate": provisional, "policy_cost": fixed_metrics,
                                          "cost_distributions": {key: distribution(price) for key, (price, _) in prices.items()}})
    table, metadata = prices[provisional]
    print("PASS POLICY-DEV source and fixed policy metrics", flush=True)
    context = dict(dataset_id=source, as_of_at=point, currency=official.currency, amount_unit=official.amount_unit)
    strategy = _build_retention_strategy(
        segment_customers(handoff.integrated, profile.segmentation), planning["eligibility"],
        planning["coupons"], planning["redemptions"], table[list(COST_INPUT_COLUMNS)], metadata,
        policies=profile.policies, common_cost_inputs=True, history_context=planning["history_context"],
        history_policy=planning["history_policy"], **context)
    net_value = prepare_net_value(handoff, strategy)
    candidate_ids = set(strategy.evaluation.loc[strategy.evaluation.budget_candidate, "customer_id"])
    # The archived decision table has already removed nonpositive V1 net scores.
    # Keep that screen cost-dependent, and compare the pre-score policy eligibility.
    archived_eligibility = saved.budget_candidate | saved.selection_reason.eq("non_positive_score")
    if candidate_ids != set(saved.loc[archived_eligibility, "customer_id"]):
        raise InputValidationError("P0 pre-score policy eligibility changed")
    _save(args.output, "study-declaration", {
        "v1_evidence_sha256": args.evidence_sha256, "cost_model": artifacts[provisional].fingerprint,
        "cost_table_sha256": _fingerprint(table.sort_values("customer_id").to_dict("records")),
        "policy": evidence["policy_development"]["p0_configuration_fingerprint"],
        "objective": NET_VALUE, "official_budget": official.amount, "solver": vars(SolverConfig()),
        "models": versions, "development_source": dev_origin, "reserve_percentages": RESERVE_PERCENTAGES,
        "baseline_models_sha256": args.baseline_models_sha256,
        "analysis_scope": "exploratory_development_no_final_eval", "dispatch_authorized": False})
    inputs = strategy.budget_inputs
    scopes = [("full", inputs, strategy.costs, official, development, ("both", "hybrid"))]
    if args.baseline_models is not None:
        ids = sorted(development.customer_id)
        Random(27103).shuffle(ids)
        probe_ids = set(ids[:2000])
        probe_roster = development.loc[development.customer_id.isin(probe_ids)]
        probe_inputs = replace(inputs, customers=inputs.customers.loc[inputs.customers.customer_id.isin(probe_ids)],
                               excluded=inputs.excluded.loc[inputs.excluded.customer_id.isin(probe_ids)])
        probe_costs = strategy.costs.loc[strategy.costs.customer_id.isin(probe_ids)]
        amount = Fraction(Decimal(str(official.amount))) * Fraction(len(probe_ids), len(ids))
        ticks = (amount * 10**metadata.decimal_places).__floor__()
        probe_budget = replace(official, amount=Decimal(f"{ticks}e-{metadata.decimal_places}"))
        scopes = [("full", inputs, strategy.costs, official, development, ("greedy",)),
                  ("probe", probe_inputs, probe_costs, probe_budget, probe_roster, ("both", "hybrid"))]
        _save(args.output, "solver-probe-scope", {"seed": 27103, "roster": len(probe_roster),
                                               "roster_sha256": _fingerprint(sorted(probe_ids)),
                                               "official_budget": probe_budget.amount,
                                               "cost_artifact": artifacts[provisional].fingerprint})
    for scope, seg, costs, budget, log, algorithms in scopes:
        _scenarios(args.output, scope, seg, costs, budget, metadata, source, point, net_value, log, table, algorithms)


def _scenarios(output, scope, inputs, costs, official, metadata, source, point, net_value, log, table, algorithms):
    rows, selections = [], {}
    for algorithm in algorithms:
        for percentage in RESERVE_PERCENTAGES:
            run = run_what_if(inputs, costs, official, metadata, dataset_id=source,
                             as_of_at=point, algorithm=algorithm, net_value=net_value,
                             reserve_percentages=[percentage])
            scenario = run.results[f"reserve_{percentage:03}"]
            for name, allocation in scenario.results.items():
                s = allocation.summary
                entry = {"algorithm": name, "reserve_percentage": percentage,
                         "planning_budget": str(s["budget"]), "official_budget": str(official.amount),
                         **{field: s.get(field) for field in ("status", "accepted_for_planning", "has_valid_solution",
                             "selected_customer_count", "objective_value_exact", "total_expected_cost", "solver_time",
                             "execution_time", "optimality", "budget_compliant", "solver_coefficient_evidence")}}
                entry["constraint_evidence"] = {key: scenario.metadata.get(key) for key in
                                                ("tick_scale", "integer_gcd", "constraint_cost_gcd", "constraint_reduction")}
                if name == "hybrid":
                    entry["quality"] = scenario.metadata["hybrid"]["quality"]
                if s["has_valid_solution"]:
                    ids = set(allocation.decisions.loc[allocation.decisions.selected.eq(1), "customer_id"])
                    selections[percentage, name] = ids
                    entry["official_utilization"] = float(Fraction(s["total_expected_cost"])/Fraction(Decimal(str(official.amount))))
                    # The engineering probe reuses the original cost table and predictions.
                    # Its fixed subsample need not contain exactly half treated customers.
                    if scope == "full":
                        entry["cost_evidence"] = _selected_metrics(log, table, ids, official.amount)
                rows.append(entry)
            prefix = "" if scope == "full" else "probe-"
            _save(output, f"{prefix}reserve-{percentage:02}-{algorithm}", rows[-len(scenario.results):])
            print("PASS reserve", scope, percentage, algorithm,
                  [(row["algorithm"], row["status"]) for row in rows[-len(scenario.results):]], flush=True)
    base = {r["algorithm"]: r["objective_value_exact"] for r in rows
            if r["reserve_percentage"] == 0 and r["has_valid_solution"]}
    for row in rows:
        p, name = row["reserve_percentage"], row["algorithm"]
        initial, value = base.get(name), row["objective_value_exact"]
        row["net_value_decrease_pct"] = (None if initial is None or value is None or Decimal(initial) <= 0 else
            float((1-Fraction(Decimal(value))/Fraction(Decimal(initial)))*100))
        ids, greedy = selections.get((p, name)), selections.get((p, "greedy"))
        row["selection_jaccard_vs_greedy"] = (None if ids is None or greedy is None else
                                             len(ids & greedy)/len(ids | greedy) if ids | greedy else 1.0)
    _save(output, "reserve-comparison" if scope == "full" else "solver-probe-comparison", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("archive-home", "evidence", "cohorts", "predictions", "replacement-predictions",
                 "development-cost-audit", "development-spec", "output"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--evidence-sha256", required=True)
    parser.add_argument("--baseline-models", type=Path)
    parser.add_argument("--baseline-models-sha256")
    args = parser.parse_args()
    if bool(args.baseline_models) != bool(args.baseline_models_sha256):
        parser.error("--baseline-models and --baseline-models-sha256 must be supplied together")
    run_study(args)


if __name__ == "__main__":
    main()
