"""Cost adapter checks with hand-authored facts published by the official writers."""
from dataclasses import replace
from decimal import Decimal
import json
from shutil import copytree
import sqlite3

import pandas as pd
import pytest

from clv.bundle import file_sha256
from simulate.v4.session_observations import completion_digest
from simulate.v4.simulator.coupon_assignment import assign_coupons
from simulate.v4.simulator.engine import SimulationResult
from simulate.v4.simulator.raw_store import RAW_COLUMNS
from simulate.v4.storage import materialize_features
from simulate.v4.time_spec import LEGACY_WEEKLY_FEATURE_VERSION, WEEKLY_FEATURE_VERSION, weekly_metadata
from simulate.v4.weekly_features import legacy_model_feature_frame

from final_strategy.budget import Budget
from final_strategy.coupon_cost_estimation import (
    EXPOSURE_COLUMNS, ORDER_COLUMNS, EstimationConfig, estimate_coupon_costs,
)
from final_strategy.experiment_runner import run_experiment, verify_experiment_receipt
from final_strategy.experiment_spec import ExperimentSpec
from final_strategy.policy_execution import run_policy_replay, verify_replay_receipt
from final_strategy.policy_search import run_policy_search
from final_strategy.simulator_cost_inputs import (
    POLICY_ID, estimate_simulator_coupon_costs, load_simulator_cost_inputs,
)
from final_strategy.tests.test_policy_execution import fixture_inputs
from final_strategy.weekly_planning import build_strategy_decisions, validate_planning_output
from final_strategy.weekly_prediction_adapter import adapt_weekly_predictions

CONFIG = EstimationConfig("contract-v1", 1, 1, 0, 3, 0, 3)
T0 = pd.Timestamp("2023-01-01T15:00:00Z")
VALIDATION_T0 = T0 + pd.Timedelta(weeks=53)


def publish_facts(root, namespace, point, *, used=True, discount=25, fee=80, design=None,
                  currency="SOURCE_UNSPECIFIED", unit="0.01", raw_schema=5, experiment_id=None,
                  varied_tenure=False):
    """Publisher-backed fixture. No generated use rate or model score is inferred from it."""
    end = point + pd.Timedelta(weeks=52)
    expires = point + pd.Timedelta(weeks=4)
    ids = [f"{namespace}-{i}" for i in range(4)]
    spec = design if design is not None else {"mode": "auto"}
    treatment, probability, assignment = assign_coupons(ids, spec, seed=43, legacy=[1, 1, 0, 0])
    tables = {name: [] for name in RAW_COLUMNS}
    tables["products"] = [dict(product_id="high", category_id="category", unit_price_minor=discount*10),
                          dict(product_id="low", category_id="category", unit_price_minor=10)]
    labels, treatments = [], []
    for i, (customer, treated, p) in enumerate(zip(ids, treatment, probability, strict=True)):
        tables["customers"].append(dict(customer_id=customer, signed_up_at=point-pd.Timedelta(weeks=25)))
        for history in (18 + i if varied_tenure else 18, 2):
            at = point - pd.Timedelta(weeks=history)
            session = f"{customer}-past-{history}"
            tables["sessions"].append(dict(session_id=session, customer_id=customer, started_at=at,
                                          ended_at=at+pd.Timedelta(minutes=5)))
            tables["events"].append(dict(customer_id=customer, session_id=session, event_at=at,
                                         event_type="view", product_id="high",
                                         unit_price_minor=discount*10))
        coupon = f"{customer}:C1" if treated else None
        if coupon:
            tables["coupons"].append(dict(coupon_id=coupon, customer_id=customer, sent_at=point,
                expires_at=expires, discount_rate=.1, policy_id=POLICY_ID, send_cost_minor=fee))
        paid = 0
        if treated and i == 0 and used:
            at = point + pd.Timedelta(days=1)
            session = f"{customer}-future"
            tables["sessions"].append(dict(session_id=session, customer_id=customer, started_at=at,
                                          ended_at=at+pd.Timedelta(minutes=5)))
            tables["events"].extend([
                dict(customer_id=customer, session_id=session, event_at=at, event_type="purchase"),
                dict(customer_id=customer, session_id=session, event_at=at, event_type="coupon_usage",
                     product_id="high", quantity=1, unit_price_minor=discount*10, coupon_id=coupon,
                     order_line_no=1, discount_minor=discount)])
            gross = discount*20+10
            paid = gross-discount
            tables["orders"].append(dict(order_id="order", checkout_source="buy_now", coupon_id=coupon,
                                         gross_minor=gross, discount_minor=discount, paid_minor=paid))
            tables["order_items"].extend([dict(order_id="order", line_no=1, product_id="high",
                                              quantity=2, unit_price_minor=discount*10),
                                          dict(order_id="order", line_no=2, product_id="low",
                                               quantity=1, unit_price_minor=10)])
        labels.append(dict(customer_id=customer, as_of_at=point, snapshot_id=f"{customer}:{point.isoformat()}",
                           outcome_end_at=expires, observation_end_at=end, churn=int(not paid),
                           retained=int(bool(paid)), future_retained=int(bool(paid)), future_revenue_30d=paid,
                           future_revenue_28d=paid, future_revenue=paid, future_revenue_12m=None if treated else 0,
                           clv_outcome_end_at=end, definition_id="future_no_session_28d_active28d",
                           policy_id=POLICY_ID if treated else "no_new_coupon", is_censored=False))
        treatments.append(dict(customer_id=customer, as_of_at=point, assigned_at=point, treatment=int(treated),
                               assignment_probability=float(p), actual_sent=bool(treated), coupon_id=coupon,
                               send_cost_minor=fee if treated else 0))
    if experiment_id is not None:
        for row in treatments:
            row["experiment_id"] = experiment_id
    tables["events"].sort(key=lambda row: row["event_at"])
    for event_id, row in enumerate(tables["events"], 1):
        row["event_id"] = event_id
        if row["event_type"] == "purchase":
            tables["orders"][0]["purchase_event_id"] = event_id
        elif row["event_type"] == "coupon_usage":
            row["related_purchase_event_id"] = event_id - 1
    tables = {name: pd.DataFrame(rows, columns=RAW_COLUMNS[name]) for name, rows in tables.items()}
    tables.update(labels=pd.DataFrame(labels), treatments=pd.DataFrame(treatments))
    completion = {"clock": "ended_at_plus_30min_v1", "censored_session_ids": []}
    metadata = dict(dataset_id=namespace+"-completion-"+completion_digest(completion),
                    seed=43, currency=currency, amount_unit=unit, raw_schema_version=raw_schema,
                    simulator_version="publisher-accounting-fixture", **weekly_metadata(),
                    simulator_code_sha256="a"*64, configuration_sha256="b"*64, model_sha256="c"*64,
                    generation_fingerprint="d"*64, eligible_customers=len(ids),
                    table_rows={name: len(frame) for name, frame in tables.items()},
                    session_completion=completion,
                    as_of_at=point.isoformat(), observation_start_at=(point-pd.Timedelta(weeks=52)).isoformat(),
                    observation_end_at=end.isoformat(), coupon_assignment=assignment, min_customer_history_days=91,
                    definition_id="future_no_session_28d_active28d", outcome_window_days=28,
                    generation_definition_id="future_no_session_30d_active28d", generation_window_days=30,
                    parent_dataset_id=namespace+"-30d",
                    coupon_validity_days=28, eligibility_window_days=28)
    SimulationResult(tables, metadata=metadata).save(root / "dataset")
    materialize_features(root / "dataset", root / "features")
    return root


def load(root, **options):
    return load_simulator_cost_inputs(root / "dataset", root / "features", **options)


def estimate(training, target, config=CONFIG, **options):
    return estimate_simulator_coupon_costs(training, target, config=config,
                                          frozen_at=options.pop("frozen_at", training.cohort.observation_end_at),
                                          **options)


@pytest.fixture(scope="module")
def publication(tmp_path_factory):
    return publish_facts(tmp_path_factory.mktemp("cost") / "training", "historical", T0)


@pytest.fixture(scope="module")
def training(publication):
    return load(publication)


def test_official_normalization_uses_raw_issue_and_order_values(training):
    rows = training.exposures
    assert tuple(rows) == EXPOSURE_COLUMNS and tuple(training.order_lines) == ORDER_COLUMNS
    sent = rows[rows.actual_sent]
    assert rows.charged_minor.tolist() == [80, 80, 0, 0]
    assert sent.request_id.equals(sent.coupon_id)
    assert rows.loc[~rows.actual_sent, ["request_id", "discount_rate", "sent_at"]].isna().all().all()
    assert rows.policy_id.eq(POLICY_ID).all() and rows.known_at.eq(rows.outcome_end_at).all()
    assert rows.outcome_redemption_discount_cost_minor.tolist() == [25, 0, 0, 0]
    assert training.order_lines.paid_minor.tolist() == [485, 485]
    assert training.order_lines.unit_price_minor.tolist() == [250, 10]
    assert training.historical_features.expanded_feature_set_version.eq(WEEKLY_FEATURE_VERSION).all()
    assert training.historical_features.purchase_count_4w.notna().all()
    assert training.audit["assignment_probability_counts"] == {"0.5": 4}
    assert training.audit["counts"]["discount_minor"] == 25
    rows.loc[0, "charged_minor"] = 0
    assert training.exposures.charged_minor.iloc[0] == 80


@pytest.mark.parametrize(("column", "value"), [("send_cost_minor", 81), ("requested_coupon_id", "wrong"),
    ("requested_coupon_id", "historical-1:C1"), ("discount_rate", .2), ("failure_reason", "manufactured"),
    ("redemption_order_id", "missing"), ("outcome_redemption_discount_cost_minor", 26), ("is_censored", True),
    ("label_known_at", T0)])
def test_rehashed_log_must_still_match_audited_facts(publication, tmp_path, column, value):
    root = tmp_path / "changed"
    copytree(publication, root)
    path = root / "features/experiment_log.parquet"
    log = pd.read_parquet(path)
    log.loc[log.customer_id.eq("historical-0"), column] = value
    log.to_parquet(path, index=False)
    manifest = root / "features/manifest.json"
    declarations = json.loads(manifest.read_bytes())
    declarations["file_sha256"][path.name] = file_sha256(path)
    manifest.write_text(json.dumps(declarations), encoding="utf-8")
    with pytest.raises(ValueError, match="audited source.*" + column):
        load(root)


@pytest.mark.parametrize("value", [99., None, 1.])
def test_rehashed_cost_feature_must_agree_with_raw(publication, tmp_path, value):
    root = tmp_path / "changed"
    copytree(publication, root)
    path = root / "features/feature_store.parquet"
    features = pd.read_parquet(path)
    features.loc[0, "purchase_count_4w"] = value
    features.to_parquet(path, index=False)
    manifest = path.with_name("manifest.json")
    declarations = json.loads(manifest.read_bytes())
    declarations["file_sha256"][path.name] = file_sha256(path)
    manifest.write_text(json.dumps(declarations), encoding="utf-8")
    with pytest.raises(ValueError, match="cost Feature versus audited raw.purchase_count_4w"):
        load(root)


@pytest.mark.parametrize("field", ["cost", "redemption", "discount", "line", "cohort", "feature", "purpose"])
def test_estimator_rejects_post_load_changes(training, field, tmp_path):
    target = load(publish_facts(tmp_path / "target", "target", VALIDATION_T0)).historical_features
    if field in ("cost", "redemption", "discount"):
        exposures = training.exposures
        column, value = {"cost": ("charged_minor", 1000), "redemption": ("redeemed_in_outcome", False),
                         "discount": ("outcome_redemption_discount_cost_minor", 26)}[field]
        exposures.loc[0, column] = value
        bad = replace(training, _exposures=exposures)
    elif field == "line":
        lines = training.order_lines
        lines.loc[0, "quantity"] = 9
        bad = replace(training, _order_lines=lines)
    elif field == "cohort":
        bad = replace(training, cohort=replace(training.cohort, observation_end_at=T0.isoformat()))
    elif field == "feature":
        features = training.historical_features
        bad = replace(training, _features=features)
        bad._features.loc[0, "purchase_count_4w"] = 9
    else:
        bad = replace(training, _audit_json=json.dumps(training.audit | {"assignment": {}}))
    with pytest.raises(ValueError, match="differs from audited source"):
        estimate(bad, target)


@pytest.mark.parametrize("path", ["dataset/raw.sqlite", "dataset/treatments.parquet",
                                 "dataset/labels.parquet", "features/feature_store.parquet"])
def test_raw_and_snapshot_checksum_enforcement(publication, tmp_path, path):
    root = tmp_path / "changed"
    copytree(publication, root)
    with (root / path).open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="checksum"):
        load(root)


def test_incomplete_source_or_forged_assignment_is_rejected(publication, tmp_path):
    root = tmp_path / "changed"
    copytree(publication, root)
    manifest = root / "dataset/manifest.json"
    declarations = json.loads(manifest.read_bytes())
    declarations["eligible_customers"] -= 1
    manifest.write_text(json.dumps(declarations), encoding="utf-8")
    with pytest.raises(ValueError, match="manifest disagrees"):
        load(root)


@pytest.mark.parametrize(("sql", "message"), [
    ("DELETE FROM order_items WHERE line_no=2", "order gross"),
    ("UPDATE coupons SET customer_id='historical-2' WHERE coupon_id='historical-0:C1'",
     "coupon"),
])
def test_rehashed_raw_order_inconsistency_is_rejected(publication, tmp_path, sql, message):
    root = tmp_path / "changed"
    copytree(publication, root)
    raw = root / "dataset/raw.sqlite"
    with sqlite3.connect(raw) as connection:
        connection.execute(sql)
    connection.close()
    digest = file_sha256(raw)
    raw_manifest = raw.with_suffix(".manifest.json")
    declarations = json.loads(raw_manifest.read_bytes())
    declarations["database_sha256"] = digest
    raw_manifest.write_text(json.dumps(declarations), encoding="utf-8")
    features = root / "features/feature_store.parquet"
    pd.read_parquet(features).assign(raw_database_sha256=digest).to_parquet(features, index=False)
    manifest = root / "features/manifest.json"
    declarations = json.loads(manifest.read_bytes())
    declarations["file_sha256"][features.name] = file_sha256(features)
    declarations["raw_database_sha256"] = digest
    manifest.write_text(json.dumps(declarations), encoding="utf-8")
    with pytest.raises(ValueError, match=message):
        load(root)


def test_specified_assignment_is_mapping_only(tmp_path, training):
    path = publish_facts(tmp_path / "specified", "specified", VALIDATION_T0,
                         design={"mode": "assign", "customer_ids": ["specified-0"]})
    with pytest.raises(ValueError, match="balanced 1:1"):
        load(path)
    mapped = load(path, diagnostic=True)
    assert mapped.audit["assignment_probability_counts"] == {"0.0": 3, "1.0": 1}
    with pytest.raises(ValueError, match="diagnostic"):
        estimate(mapped, training.historical_features)


def test_diagnostic_generic_estimate_cannot_reach_official_plans(tmp_path):
    path = publish_facts(tmp_path / "specified", "specified", T0,
                         design={"mode": "assign", "customer_ids": ["specified-0"]})
    diagnostic = load(path, diagnostic=True)
    target = publish_facts(tmp_path / "target", "target", VALIDATION_T0)
    features = load(target).historical_features
    result = estimate_coupon_costs(diagnostic.exposures, diagnostic.order_lines, diagnostic.historical_features,
        features, cohort=diagnostic.cohort, config=CONFIG, frozen_at=diagnostic.cohort.observation_end_at)
    assert result.status == "complete"
    batches, opts = fixture_inputs(features, pd.read_parquet(target / "features/clv_weekly_inputs.parquet"))
    opts.pop("cost_inputs")
    opts.pop("cost_metadata")
    handoff = adapt_weekly_predictions(features, **batches)
    with pytest.raises(ValueError, match="unapproved Simulator cost"):
        build_strategy_decisions(handoff, **opts, cost_estimate=result)
    with pytest.raises(ValueError, match="unapproved Simulator cost"):
        run_policy_search(handoff.integrated, [opts["profile"]], opts["eligibility"].iloc[:-1],
            opts["coupons"], opts["redemptions"], result.cost_inputs.iloc[:-1], result.cost_metadata,
            opts["budget"], dataset_id=features.dataset_id.iloc[0], as_of_at=features.as_of_at.iloc[0],
            history_context=opts["history_context"], history_policy=opts["history_policy"])


def test_target_feature_requires_raw_match_for_planning(training, tmp_path):
    target = load(publish_facts(tmp_path / "target", "target", VALIDATION_T0))
    features = target.historical_features
    incomplete = estimate(training, features)
    assert incomplete.audit["cost_origin"]["target_verification"] == "weekly_schema_only"
    features.loc[0, "purchase_count_4w"] = 99
    with pytest.raises(ValueError, match="target cost Feature versus audited raw"):
        estimate(training, features, target_source=target)


def test_archived_raw_schema_is_explicitly_rejected(tmp_path):
    path = publish_facts(tmp_path / "archived", "archived", T0, raw_schema=4)
    with pytest.raises(ValueError, match="raw schema"):
        load(path)


def test_estimator_uses_own_fallback_and_withholding(training, tmp_path):
    target = load(publish_facts(tmp_path / "target", "target", VALIDATION_T0)).historical_features
    target.loc[target.index[0], "purchase_count_4w"] = 1
    result = estimate(training, target,
                      EstimationConfig("fallback", 1, 1, 0, 3, 0, 3, purchase_count_4w_threshold=1))
    assert result.status == "complete" and result.audit["population"]["used"] == 1
    assert result.cost_inputs.redemption_probability.iloc[0] == Decimal(".5")
    assert result.cost_inputs.expected_discount_if_redeemed.iloc[0] == 25
    assert result.cost_inputs.source_id.eq(training.cohort.manifest_sha256).all()
    assert result.audit["applied"]["at_or_above"]["send_cost"]["level"] == "population"
    for requests, redemptions in ((3, 1), (1, 2)):
        result = estimate(training, target, EstimationConfig("sparse", requests, redemptions, 0, 3, 0, 3))
        assert result.status == "withheld"
        with pytest.raises(ValueError, match="withheld"):
            _ = result.cost_inputs


def test_strict_time_identity_feature_and_money(training, tmp_path):
    target = load(publish_facts(tmp_path / "target", "target", VALIDATION_T0)).historical_features
    with pytest.raises(ValueError, match="decision cutoff"):
        estimate(training, target, frozen_at=VALIDATION_T0+pd.Timedelta(days=1))
    with pytest.raises(ValueError, match="historical observation"):
        estimate(training, target, frozen_at=training.historical_features.as_of_at.iloc[0]+pd.Timedelta(days=28))
    overlap = target.assign(customer_id=training.historical_features.customer_id)
    with pytest.raises(ValueError, match="overlap"):
        estimate(training, overlap)
    for configuration in ({"currency": "KRW"}, {"amount_unit": "1"}):
        with pytest.raises(ValueError, match="money|amount_unit"):
            estimate(training, target.assign(**configuration))
    legacy = legacy_model_feature_frame(target).assign(expanded_feature_set_version="kit39-review-cart-v3")
    legacy.attrs.pop("feature_contract")
    with pytest.raises(ValueError, match="Weekly KIT39"):
        estimate(training, legacy)
    mixed = target.copy()
    mixed.loc[mixed.index[0], "expanded_feature_set_version"] = LEGACY_WEEKLY_FEATURE_VERSION
    with pytest.raises(ValueError, match="mixed feature versions"):
        estimate(training, mixed)


def test_weekly_v1_publication_and_targets_are_rejected(training, tmp_path):
    root = publish_facts(tmp_path / "target", "target", VALIDATION_T0)
    source = load(root).historical_features
    legacy = legacy_model_feature_frame(source)
    clock = {key: value for key, value in weekly_metadata().items()
             if key in ("time_spec", "feature_version", "time_windows_days")}
    clock["feature_version"] = LEGACY_WEEKLY_FEATURE_VERSION
    legacy.attrs = {"feature_contract": clock}
    with pytest.raises(ValueError, match="Weekly KIT39"):
        estimate(training, legacy)

    path = root / "features/feature_store.parquet"
    legacy.to_parquet(path, index=False)
    manifest_path = path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_bytes())
    for key in ("time_windows_weeks", "feature_time_unit"):
        del manifest[key]
    manifest.update(clock, feature_set_version=LEGACY_WEEKLY_FEATURE_VERSION,
                    predictors=legacy.columns[-39:].tolist())
    manifest["file_sha256"][path.name] = file_sha256(path)
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    from final_strategy.inputs import load_feature_store

    assert load_feature_store(path.parent).expanded_feature_set_version.eq(LEGACY_WEEKLY_FEATURE_VERSION).all()
    with pytest.raises(ValueError, match=f"expected {WEEKLY_FEATURE_VERSION}"):
        load(root)


def _supplier(training, target_root):
    def supply(features, history):
        predictions, options = fixture_inputs(features, history)
        options.pop("cost_inputs")
        options.pop("cost_metadata")
        options["cost_estimate"] = estimate(training, features, target_source=load(target_root, diagnostic=True))
        options["budget"] = Budget("185", features.currency.iloc[0], features.amount_unit.iloc[0])
        return predictions, options
    return supply


def _later_config():
    from simulate.v4.configuration import POPULATION_CONFIG, load_config

    config = load_config(POPULATION_CONFIG)
    config["simulation"]["start_at"] = "2023-01-09T00:00:00+09:00"
    return config


def test_official_planning_and_policy_search_use_actual_estimator(training, tmp_path):
    root = publish_facts(tmp_path / "target", "target", VALIDATION_T0)
    target = load(root).historical_features
    history = pd.read_parquet(root / "features/clv_weekly_inputs.parquet")
    predictions, opts = _supplier(training, root)(target, history)
    handoff = adapt_weekly_predictions(target, **predictions)
    plan = build_strategy_decisions(handoff, **opts)
    validate_planning_output(plan)
    assert plan.metadata["cost_source"] == "statistical_estimate"
    assert plan.budget_summary["total_expected_cost"] == Decimal("185")
    acquired = opts["cost_estimate"]
    search = run_policy_search(handoff.integrated, [opts["profile"]],
        opts["eligibility"].iloc[:-1], opts["coupons"], opts["redemptions"], acquired.cost_inputs.iloc[:-1],
        acquired.cost_metadata, opts["budget"], dataset_id=target.dataset_id.iloc[0],
        as_of_at=target.as_of_at.iloc[0], history_context=opts["history_context"], history_policy=opts["history_policy"])
    assert search.runs[opts["profile"].policy_id].summary["total_expected_cost"] == Decimal("185")
    held = estimate(training, target, EstimationConfig("sparse", 4, 1, 0, 3, 0, 3),
                    target_source=load(root))
    blocked = build_strategy_decisions(handoff, **(opts | {"cost_estimate": held}))
    assert blocked.budget_summary["status"] == "cost_evidence_unavailable"


def test_actual_replay_and_runner_consume_estimated_costs(training, tmp_path):
    common = dict(mode="simulation_verification", config=_later_config())
    replay = tmp_path / "replay"
    result = run_policy_replay(replay, n_customers=6, seed=17, prepare_inputs=_supplier(training, replay / "baseline"),
                               **common)
    assert verify_replay_receipt(replay) == result and result["selected_ids"]
    assert Decimal(result["expected_cost"]) == Decimal("185")
    run = tmp_path / "runner"
    spec = ExperimentSpec("fixture-cost-five-arm", "1", (1, 1, 1, 1, 1))
    result = run_experiment(run, n_customers=10, simulator_seed=17, assignment_seed=21, random_seed=29,
                            spec=spec, budget_per_customer="92.5",
                            prepare_inputs=_supplier(training, run / "baseline"), **common)
    assert verify_experiment_receipt(run) == result and result["selected_ids"]
    assert any(arm["realized_budget_status"] == "over_budget" for arm in result["by_arm"].values())
    assert json.loads((run / "manifest.json").read_bytes())["cost_provenance"]["evidence"]["status"] == "complete"
