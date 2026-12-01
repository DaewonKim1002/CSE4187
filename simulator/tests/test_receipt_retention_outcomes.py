"""A coupon is claimed on a real visit, so that visit counts as a return."""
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
    metadata.update(raw_schema_version=6, coupon_receipt_contract="next_visit_v1",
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


def test_return_scope_keeps_every_session_including_the_claim_visit(receipt_only):
    tables, _ = receipt_only
    assert receipt_session_ids(tables) == {"f1"}
    assert return_sessions(tables) is tables["sessions"]


def test_claim_visit_is_a_return_in_labels_exports_and_requery(receipt_only, tmp_path):
    tables, metadata = receipt_only
    view, _ = redefine_outcomes(tables, metadata)
    labels = view["labels"].set_index("customer_id")
    assert labels.churn.to_dict() == {"u1": 0, "u2": 1}
    assert labels.future_revenue_28d.to_dict() == {"u1": 4, "u2": 0}
    experiment = build_experiment_log(view, metadata).set_index("customer_id")
    assert experiment.factual_no_session.to_dict() == {"u1": False, "u2": True}
    assert experiment.loc["u1", "factual_outcome_net_revenue_minor"] == 4
    panel = build_weekly_panel(view, metadata)
    assert panel.sessions.sum() == len(tables["sessions"]) and panel.net_revenue_minor.sum() == 4
