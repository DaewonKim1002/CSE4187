"""Normalize audited weekly Simulator publications for request-based coupon costs."""
from dataclasses import dataclass, replace
import json
from pathlib import Path

import pandas as pd

from clv.bundle import file_sha256
from simulate.v4.data.loader import load_tables
from simulate.v4.data.weekly import build_experiment_log
from simulate.v4.features import build_features
from simulate.v4.time_spec import WEEKLY_FEATURE_VERSION, weekly_metadata
from simulate.v4.validation import audit_coupon_usage, audit_sidecars

from .budget import (DIAGNOSTIC_SIMULATOR_BILLING, UNAPPROVED_SIMULATOR_COST,
                     VERIFIED_SIMULATOR_COST, _clock, _decimal)
from .coupon_cost_estimation import (
    EXPOSURE_COLUMNS, ORDER_COLUMNS, HistoricalCohort, estimate_coupon_costs,
)
from .inputs import load_feature_store
from .policy_execution import _same
from .policy_search import _fingerprint
from .validation import CONTEXT_COLUMNS, InputValidationError, validate_feature_frame

POLICY_ID = "one_coupon_10pct_highest_unit_28d"
BILLING = "simulator_recorded_issue_fee_no_failed_requests_v1"
LOG_FIELDS = {
    "requested_coupon_id": "request_id",
    "send_cost_minor": "charged_minor",
    "label_known_at": "known_at",
}
SNAPSHOT_KEY = ["customer_id", "as_of_at"]
COST_PURCHASE_COUNT = "purchase_count_4w"
COST_FEATURE_FIELDS = [*CONTEXT_COLUMNS, COST_PURCHASE_COUNT]


@dataclass(frozen=True)
class SimulatorCostInputs:
    """An audited publication; diagnostic assignments cannot train or score costs."""

    cohort: HistoricalCohort
    _exposures: pd.DataFrame
    _order_lines: pd.DataFrame
    _features: pd.DataFrame
    _audit_json: str
    _dataset_directory: Path
    _feature_directory: Path

    @property
    def exposures(self):
        return self._exposures.copy(deep=True)

    @property
    def order_lines(self):
        return self._order_lines.copy(deep=True)

    @property
    def historical_features(self):
        return self._features.copy(deep=True)

    @property
    def audit(self):
        return json.loads(self._audit_json)


def _require(condition, message):
    if not condition:
        raise InputValidationError("Simulator costs: " + message)


def _verified_parquet(directory, manifest, name):
    path = directory / name
    _require(path.is_file() and file_sha256(path) == manifest["file_sha256"].get(name),
             f"{name} checksum mismatch")
    return pd.read_parquet(path)


def _snapshot_rows(frame):
    rows = frame.set_index(SNAPSHOT_KEY, verify_integrity=True).sort_index()
    # Raw reconstruction can hold pd.NA in an object column that Parquet reads as None.
    for name in rows.select_dtypes(include="object"):
        rows[name] = rows[name].where(rows[name].notna(), None)
    return rows


def _verify_publication(dataset, features_dir, features, tables, generation, manifest, *, all_features=False):
    meta = tables["_metadata"]
    clock = weekly_metadata()
    # Schema 6 only adds coupons.received_session_id (coupon receipt = visit).
    _require(meta.get("raw_schema_version") in (5, 6), "unsupported raw schema; expected schema 5 or 6")
    _require(all(doc.get(key) == value for doc in (meta, manifest, generation)
                 for key, value in clock.items()), "requires the official weekly time and Feature contract")
    _require(all(key in meta and generation.get(key) == meta[key] for key in
                 ("dataset_id", "coupon_assignment", "generation_fingerprint", "configuration_sha256",
                  "seed", "simulator_version", "session_completion", "table_rows", "eligible_customers",
                  "currency", "amount_unit", "as_of_at", "observation_start_at", "observation_end_at")),
             "dataset manifest disagrees with raw metadata")
    point, start, end = (_clock(meta[name], name)
                         for name in ("as_of_at", "observation_start_at", "observation_end_at"))
    weeks = pd.Timedelta(weeks=52)
    _require(point - start == end - point == weeks and meta.get("min_customer_history_days", 0) >= 91
             and all(meta[name] == 28 for name in
                     ("eligibility_window_days", "coupon_validity_days", "outcome_window_days")),
             "requires 52 weeks on each side, 13 weeks of history and the 28-day contract")
    _require(all(meta["table_rows"].get(name) == len(tables[name]) for name in
                 ("customers", "products", "sessions", "events", "orders", "order_items",
                  "coupons", "labels", "treatments")), "raw table counts disagree with the dataset manifest")
    for field, value in (("dataset_id", meta["dataset_id"]), ("as_of_at", point),
                         ("currency", meta["currency"]),
                         ("raw_database_sha256", meta["raw_database_sha256"]),
                         ("source_model_sha256", meta["model_sha256"])):
        _require(features[field].eq(value).all(), f"Feature Store {field} mismatch")
    unit = _decimal(meta["amount_unit"], "raw amount_unit", positive=True)
    _require(all(_decimal(value, "Feature amount_unit", positive=True) == unit for value in features.amount_unit),
             "Feature Store amount_unit mismatch")
    assigned_ids = set(tables["treatments"].customer_id)
    _require(len(assigned_ids) == len(features) == len(tables["treatments"])
             == len(tables["labels"]) == meta["eligible_customers"] == meta["coupon_assignment"]["customers"]
             and assigned_ids == set(features.customer_id) == set(tables["customers"].customer_id)
             == set(tables["labels"].customer_id), "incomplete original assignment roster")
    for name in ("labels", "treatments"):
        _require(name in generation.get("sidecar_sha256", {}) and (dataset / f"{name}.parquet").is_file(),
                 f"missing checksum for {name} sidecar")
        _same(f"published {name}", _snapshot_rows(tables[name]),
              _snapshot_rows(_verified_parquet(features_dir, manifest, f"{name}.parquet")))
    _same("Feature Store versus labels snapshot", _snapshot_rows(tables["labels"][SNAPSHOT_KEY + ["snapshot_id"]]),
          _snapshot_rows(features[SNAPSHOT_KEY + ["snapshot_id"]]))
    rebuilt_features = build_features(tables)
    if all_features:
        rebuilt_features.attrs["feature_contract"] = clock
        rebuilt = validate_feature_frame(rebuilt_features[list(features.columns)])
        _same("KIT39 Feature versus audited raw", _snapshot_rows(rebuilt), _snapshot_rows(features))
    else:
        fields = [*SNAPSHOT_KEY, "snapshot_id", "reference_week", COST_PURCHASE_COUNT]
        rebuilt = _snapshot_rows(rebuilt_features[fields])
        published = _snapshot_rows(features[fields])
        # The producer emits integral counts. The Feature Store loader normalizes numeric KIT39 to float.
        rebuilt[COST_PURCHASE_COUNT] = rebuilt[COST_PURCHASE_COUNT].astype(float)
        _same("cost Feature versus audited raw", rebuilt, published)
    for name, report in (("coupon accounting", audit_coupon_usage(tables, meta)),
                         ("sidecars", audit_sidecars(tables, meta, tables["labels"], tables["treatments"]))):
        _require(report["passed"], f"{name} mismatch: {report['mismatch_counts']}")
    log = _verified_parquet(features_dir, manifest, "experiment_log.parquet")
    _same("published experiment_log versus audited source", _snapshot_rows(build_experiment_log(tables, meta)),
          _snapshot_rows(log))
    return log


def _normalize(features, tables, log):
    context = features[list(CONTEXT_COLUMNS)].set_index(SNAPSHOT_KEY, verify_integrity=True)
    log = log.set_index(SNAPSHOT_KEY, verify_integrity=True).reindex(context.index)
    requested = log.coupon_action.eq(1)
    _require(log.coupon_action.eq(log.treatment).all() and log.actual_sent.eq(requested).all()
             and log.execution_status.eq(requested.map({True: "sent", False: "not_requested"})).all()
             and log.failure_reason.isna().all(), "failed or unsupported coupon execution")
    _require(log.requested_coupon_id.notna().eq(requested).all()
             and not log.requested_coupon_id.dropna().duplicated().any()
             and log.loc[requested, "requested_coupon_id"].eq(log.loc[requested, "coupon_id"]).all(),
             "duplicate or mismatched request ID")
    _require(log.outcome_observed.eq(True).all() and log.is_censored.eq(False).all()
             and log.label_known_at.eq(log.outcome_end_at).all(), "censored or immature cost outcome")
    _require(tables["coupons"].loc[tables["coupons"].coupon_id.isin(log.coupon_id.dropna()),
                                  "policy_id"].eq(POLICY_ID).all(), "unsupported issued coupon policy")
    exposures = context.join(log.rename(columns=LOG_FIELDS)[
        [name for name in EXPOSURE_COLUMNS if name not in CONTEXT_COLUMNS and name != "policy_id"]
    ]).assign(policy_id=POLICY_ID).reset_index()[list(EXPOSURE_COLUMNS)]
    used = log.loc[log.redeemed_in_outcome, ["redemption_order_id", "coupon_id", "redemption_at"]].reset_index()
    purchases = tables["events"].loc[tables["events"].event_type.eq("purchase"),
                                     ["event_id", "customer_id", "event_at"]]
    orders = tables["orders"].merge(purchases, left_on="purchase_event_id", right_on="event_id",
                                    validate="one_to_one")
    lines = orders.merge(tables["order_items"], on="order_id", validate="one_to_many")
    lines = lines.loc[lines.order_id.isin(used.redemption_order_id)].rename(columns={"event_at": "purchased_at"})
    if used.empty:
        return exposures, lines[list(ORDER_COLUMNS)].reset_index(drop=True)
    paired = lines.merge(used, left_on=["order_id", "customer_id", "coupon_id", "purchased_at"],
                         right_on=["redemption_order_id", "customer_id", "coupon_id", "redemption_at"],
                         validate="many_to_one")
    _require(len(lines) == len(paired) and set(lines.order_id) == set(used.redemption_order_id),
             "missing or mismatched redemption order lines")
    return exposures, lines[list(ORDER_COLUMNS)].reset_index(drop=True)


def _load_publication(dataset, feature_dir, *, all_features=False):
    generation = json.loads((dataset / "manifest.json").read_bytes())
    manifest = json.loads((feature_dir / "manifest.json").read_bytes())
    _require((dataset / "raw.sqlite").is_file(), "canonical raw SQLite required")
    _require(manifest.get("feature_set_version") == WEEKLY_FEATURE_VERSION,
             f"unsupported Cost Feature Store version; expected {WEEKLY_FEATURE_VERSION}")
    features = load_feature_store(feature_dir)
    tables = load_tables(dataset)
    log = _verify_publication(dataset, feature_dir, features, tables, generation, manifest,
                              all_features=all_features)
    return generation, manifest, features, tables, log


def _is_balanced_auto(design, log):
    count = len(log)
    return (design.get("mode") == "auto" and design.get("spec") == {"mode": "auto"}
            and design.get("design") == "fixed_1to1_randomized"
            and design.get("randomized") is True and design["customers"] == count
            and count > 0 and count == 2 * design["treated_count"]
            and log.assignment_probability.eq(.5).all()
            and log.treatment.value_counts().to_dict() == {0: count // 2, 1: count // 2})


def load_simulator_cost_inputs(dataset_directory, feature_directory, *, diagnostic=False):
    """Read raw schema 5 and official Weekly v2 facts; require balanced auto assignment by default."""
    _require(type(diagnostic) is bool, "diagnostic must be a boolean")
    dataset, feature_dir = Path(dataset_directory).resolve(), Path(feature_directory).resolve()
    dataset_manifest, feature_manifest = dataset / "manifest.json", feature_dir / "manifest.json"
    generation, manifest, features, tables, log = _load_publication(dataset, feature_dir)
    meta = tables["_metadata"]
    design = meta["coupon_assignment"]
    _require(diagnostic or _is_balanced_auto(design, log), "cost cohorts require official balanced 1:1 auto assignment")
    exposures, order_lines = _normalize(features, tables, log)
    origin_sha = file_sha256(dataset_manifest)
    billing = DIAGNOSTIC_SIMULATOR_BILLING if diagnostic else BILLING
    cohort = HistoricalCohort(meta["dataset_id"], meta["raw_database_sha256"], origin_sha, POLICY_ID,
                              billing, False, len(exposures), meta["observation_start_at"],
                              meta["observation_end_at"])
    audit = dict(
        purpose="mapping_only" if diagnostic else "balanced_cost_cohort",
        dataset_id=cohort.dataset_id, as_of_at=meta["as_of_at"], simulator_version=meta["simulator_version"],
        simulator_code_sha256=meta["simulator_code_sha256"], raw_schema_version=meta["raw_schema_version"],
        configuration_sha256=meta["configuration_sha256"], generation_fingerprint=meta["generation_fingerprint"],
        seed=meta["seed"], **weekly_metadata(),
        assignment=design, assignment_probability_counts={str(k): int(v) for k, v in
                                                           log.assignment_probability.value_counts().items()},
        source_label_policy_counts={key: int(count) for key, count in
                                    tables["labels"].policy_id.value_counts().items()},
        catalog_sha256=_fingerprint(tables["products"].sort_values("product_id").to_dict("records")),
        model_artifact_sha256={key: value for key, value in meta.items()
                               if key.endswith("_sha256") and "model" in key},
        generation_assets={key: meta[key] for key in ("event_models", "visit_timing", "reward_gmm") if key in meta},
        files={"raw.sqlite": cohort.raw_database_sha256, "dataset/manifest.json": origin_sha,
               "dataset/raw.manifest.json": file_sha256(dataset / "raw.manifest.json"),
               "features/manifest.json": file_sha256(feature_manifest),
               **{f"dataset/{name}.parquet": generation["sidecar_sha256"][name] for name in ("labels", "treatments")},
               **{f"features/{name}": manifest["file_sha256"][name] for name in
                  ("feature_store.parquet", "experiment_log.parquet", "labels.parquet", "treatments.parquet")}},
        counts=dict(assignments=len(exposures), requests=int(exposures.coupon_action.sum()),
                    sent=int(exposures.actual_sent.sum()), redeemed=int(exposures.redeemed_in_outcome.sum()),
                    charges_minor=sum(map(int, exposures.charged_minor)),
                    discount_minor=sum(map(int, exposures.outcome_redemption_discount_cost_minor))),
        field_sources={"snapshot": "verified feature_store.parquet", "assignment": "treatments.parquet",
                       "policy": "issued coupons.policy_id and labels.policy_id; source Control no_new_coupon kept in labels",
                       "request_id": "experiment_log.requested_coupon_id / treatments.coupon_id",
                       "charged_minor": "raw coupons.send_cost_minor reconciled to sidecar; Control zero",
                       "known_at": "complete label_known_at; issue-time Simulator fee only",
                       "redemption": "raw orders, purchase events and full order_items"},
        failure_charging_supported=False, censored_cohorts_supported=False, independence_verified=False,
    )
    return SimulatorCostInputs(cohort, exposures, order_lines, features, json.dumps(audit, allow_nan=False),
                               dataset, feature_dir)


def _verified_inputs(inputs):
    _require(isinstance(inputs, SimulatorCostInputs), "Simulator publication required")
    current = load_simulator_cost_inputs(inputs._dataset_directory, inputs._feature_directory,
                                        diagnostic=inputs.audit["purpose"] == "mapping_only")
    _require(current.cohort == inputs.cohort, "HistoricalCohort differs from audited source")
    _require(current.audit == inputs.audit, "publication evidence differs from audited source")
    for name in ("exposures", "order_lines", "historical_features"):
        _same(f"{name} differs from audited source", getattr(current, name), getattr(inputs, name))
    return current


def _weekly(frame):
    checked = validate_feature_frame(frame)
    _require(checked.expanded_feature_set_version.eq(WEEKLY_FEATURE_VERSION).all(),
             "target and development features must use Weekly KIT39")
    return checked


def _cost_feature_rows(frame):
    return _snapshot_rows(frame[COST_FEATURE_FIELDS])


def _cost_feature_sha256(frame):
    return _fingerprint(_cost_feature_rows(frame).reset_index().to_dict("records"))


def _estimate_verified(history, target_features, *, config, frozen_at, development_features=None,
                       target_source=None):
    _require(history.audit["purpose"] == "balanced_cost_cohort", "diagnostic publication cannot estimate costs")
    target = _weekly(target_features)
    if target_source is not None:
        _same("target cost Feature versus audited raw", _cost_feature_rows(target_source.historical_features),
              _cost_feature_rows(target))
    development = None if development_features is None else _weekly(development_features)
    _require(target.dataset_id.iloc[0] != history.cohort.dataset_id, "training/evaluation dataset overlap")
    if development is not None:
        _require(development.dataset_id.iloc[0] not in (history.cohort.dataset_id, target.dataset_id.iloc[0]),
                 "development dataset overlap")
    estimate = estimate_coupon_costs(history.exposures, history.order_lines, history.historical_features,
                                     target, cohort=history.cohort, config=config, frozen_at=frozen_at,
                                     development_features=development)
    audit = estimate.audit
    audit["cost_origin"] = {
        "kind": "simulator",
        "training_assignment": history.audit["assignment"],
        "training_files": history.audit["files"],
        "target_cost_feature_sha256": _cost_feature_sha256(target),
        "target_files": None if target_source is None else target_source.audit["files"],
        "target_verification": "weekly_schema_only" if target_source is None else "audited_raw",
    }
    definition = UNAPPROVED_SIMULATOR_COST if target_source is None else VERIFIED_SIMULATOR_COST
    return replace(estimate, cost_metadata=replace(estimate.cost_metadata, definition_id=definition),
                   _audit_json=json.dumps(audit, allow_nan=False))


def estimate_simulator_coupon_costs(history, target_features, *, config, frozen_at, development_features=None,
                                    target_source=None):
    """Estimate from reverified source. A Frame alone cannot authorize Simulator planning costs."""
    return _estimate_verified(_verified_inputs(history), target_features, config=config, frozen_at=frozen_at,
                              development_features=development_features,
                              target_source=None if target_source is None else _verified_inputs(target_source))
