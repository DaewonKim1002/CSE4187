"""Receipt-only customers churn; their real shopping activity and revenue remain."""
from copy import deepcopy

import pandas as pd
import pytest

from simulate.v4.data.experiment_exports import export_tables
from simulate.v4.data.weekly import build_experiment_log, build_weekly_panel
from simulate.v4.features import build_features
from simulate.v4.simulator.outcomes import redefine_outcomes
from simulate.v4.simulator.raw_store import RAW_COLUMNS, validate_raw_dataset
from simulate.v4.simulator.receipt_visits import RETENTION_SESSION_SCOPE, receipt_session_ids, return_sessions
from simulate.v4.validation import audit_sidecars
from test_native_four_week_outcomes import native_metadata
from test_v4_source_validation import records


@pytest.fixture
def receipt_only(records):
    tables, metadata, labels, treatments = records
    metadata = native_metadata(metadata)
    metadata.update(raw_schema_version=6, coupon_receipt_contract="session_v1",
                    retention_session_scope=RETENTION_SESSION_SCOPE)
    at = pd.Timestamp(metadata["as_of_at"])
    tables["coupons"]["received_session_id"] = "f1"
    tables["coupons"]["expires_at"] = at + pd.Timedelta(weeks=4)
    tables["coupons"]["policy_id"] = "one_coupon_10pct_highest_unit_28d"
    usage = dict.fromkeys(RAW_COLUMNS["events"])
    usage.update(event_id=5, customer_id="u1", session_id="f1", event_at=at,
                 event_type="coupon_usage", product_id="A", quantity=1, unit_price_minor=5,
                 related_purchase_event_id=4, coupon_id="coupon1", order_line_no=1, discount_minor=1)
    tables["events"] = pd.DataFrame([*tables["events"].to_dict("records"), usage], columns=RAW_COLUMNS["events"])
    labels = labels.rename(columns={"future_revenue_30d": "future_revenue_28d"})
    labels["outcome_end_at"] = at + pd.Timedelta(weeks=4)
    labels["definition_id"] = metadata["definition_id"]
    labels["churn"], labels["retained"], labels["future_retained"] = 1, 0, 0
    tables.update(labels=labels, treatments=treatments, diagnostics=pd.DataFrame({
        "customer_id": ["u1", "u2"], "response_type": ["LC", "ST"],
        "no_coupon_return_probability_28d": [0., .5], "coupon_return_probability_28d": [0., .5]}))
    validate_raw_dataset({name: tables[name] for name in RAW_COLUMNS}, metadata)
    return tables, metadata


def test_filter_excludes_every_receipt_reference_and_preserves_legacy_and_controls(receipt_only):
    tables, _ = receipt_only
    assert receipt_session_ids(tables) == {"f1"}
    assert set(return_sessions(tables).session_id) == {"h1", "h2", "boundary"}
    attached = deepcopy(tables)
    attached["coupons"]["received_session_id"] = "h1"
    assert "h1" not in set(return_sessions(attached).session_id)
    pd.testing.assert_frame_equal(return_sessions(tables).query("customer_id == 'u2'"),
                                  tables["sessions"].query("customer_id == 'u2'"))
    for coupons in (tables["coupons"].drop(columns="received_session_id"),
                    tables["coupons"].assign(received_session_id=None), tables["coupons"].iloc[:0]):
        legacy = {**tables, "coupons": coupons}
        assert return_sessions(legacy) is tables["sessions"]


def test_receipt_only_labels_audit_and_requery_keep_real_revenue(receipt_only):
    tables, metadata = receipt_only
    audit = audit_sidecars(tables, metadata, tables["labels"], tables["treatments"])
    assert audit["passed"], audit["mismatch_counts"]
    assert audit["windows"][0]["recomputed_churn_by_arm"] == {"0": 1., "1": 1.}
    before = tables["labels"].copy(deep=True)
    # Re-query raw records even if an old sidecar counted the receipt as a return.
    stale = {**tables, "labels": before.assign(churn=[0, 1], retained=[1, 0], future_retained=[1, 0])}
    view, info = redefine_outcomes(stale, metadata)
    labels = view["labels"].set_index("customer_id")
    assert labels.churn.to_dict() == {"u1": 1, "u2": 1}
    assert labels.retained.eq(0).all() and labels.future_retained.eq(0).all()
    assert labels.future_revenue_28d.to_dict() == {"u1": 4, "u2": 0}
    assert info["retention_session_scope"] == RETENTION_SESSION_SCOPE
    pd.testing.assert_frame_equal(tables["labels"], before)


def test_exports_use_return_scope_while_activity_and_pair_truth_remain_consistent(receipt_only, tmp_path):
    tables, metadata = receipt_only
    at = pd.Timestamp(metadata["as_of_at"])
    experiment = build_experiment_log(tables, metadata).set_index("customer_id")
    assert experiment.factual_no_session.to_dict() == {"u1": True, "u2": True}
    assert experiment.factual_churn_label.eq(1).all()
    assert experiment.loc["u1", "factual_outcome_net_revenue_minor"] == 4
    panel = build_weekly_panel(tables, metadata)
    week0 = panel.loc[panel.relative_week.eq(0)].set_index("customer_id")
    assert week0.loc["u1", "sessions"] == 1
    assert week0.no_session_this_week.all()
    assert panel.sessions.sum() == len(tables["sessions"])
    assert panel.net_revenue_minor.sum() == 4
    features = build_features({**tables, "_metadata": metadata}, as_of_at=at + pd.Timedelta(hours=1))
    assert features.set_index("customer_id").loc["u1", "session_count_30d"] == 2
    output, private = tmp_path / "facts", tmp_path / "evaluation_only" / "facts"
    report = export_tables(tables, metadata, output, private, repetitions=2)
    pairs = pd.read_parquet(private / "paired_rollouts.parquet")
    truth = pd.read_parquet(private / "latent_truth.parquet")
    assert pairs.loc[pairs.customer_id.eq("u1"), "coupon_churn"].eq(1).all()
    assert truth.set_index("customer_id").loc["u1", "true_retention_uplift"] == 0.
    for frame in (pairs, truth):
        assert frame.retention_session_scope.eq(RETENTION_SESSION_SCOPE).all()
    assert report["fingerprint"]["retention_session_scope"] == RETENTION_SESSION_SCOPE


def test_control_and_later_natural_returns_keep_their_labels(receipt_only):
    tables, metadata = receipt_only
    at = pd.Timestamp(metadata["as_of_at"])
    extra = pd.DataFrame([dict(session_id=f"return-{uid}", customer_id=uid,
                               started_at=at + pd.Timedelta(weeks=1), ended_at=at + pd.Timedelta(weeks=1))
                          for uid in ("u1", "u2")])
    tables = {**tables, "sessions": pd.concat([tables["sessions"], extra], ignore_index=True)}
    view, _ = redefine_outcomes(tables, metadata)
    assert view["labels"].churn.eq(0).all()
