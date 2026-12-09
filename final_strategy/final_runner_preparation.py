"""Pre-assignment cohort checks for the official Weekly experiment workflow."""

from contextlib import closing
from pathlib import Path
import sqlite3

import pandas as pd

from .policy_execution import _json
from .retention_strategy import COUPON_COLUMNS, HistoryContext
from .validation import CONTEXT_COLUMNS
from .weekly_validation import require


def _prepare_final_planning(features, baseline_dataset, minimum_eligible):
    """Build the four callback declarations from an already audited baseline."""
    require(type(minimum_eligible) is int and minimum_eligible > 0,
            "minimum eligible customers must be a positive integer")
    return _prepare_cutoff_inputs(features, baseline_dataset, minimum_eligible=minimum_eligible)


def _prepare_cutoff_inputs(features, baseline_dataset, *, minimum_eligible=0):
    """Read only cutoff-bounded eligibility and coupon history from a verified baseline."""
    baseline_dataset = Path(baseline_dataset)
    manifest = _json(baseline_dataset / "raw.manifest.json")
    metadata = manifest["metadata"]
    point = pd.Timestamp(metadata["as_of_at"]).tz_convert("UTC")
    identity = {"dataset_id": metadata["dataset_id"], "as_of_at": point,
                "raw_database_sha256": manifest["database_sha256"]}
    require(manifest["raw_schema_version"] == 6 and metadata["time_spec"] == "weekly_104w_v1"
            and metadata["coupon_assignment"]["spec"] == {"mode": "none"},
            "pre-assignment planning requires the audited Weekly schema 6 none baseline")
    roster = features.loc[:, list(CONTEXT_COLUMNS)].copy()
    require(not roster.empty and roster.customer_id.notna().all() and roster.customer_id.is_unique
            and all(roster[key].eq(value).all() for key, value in identity.items()),
            "baseline planning roster identity mismatch")

    eligibility_days = metadata["eligibility_window_days"]
    history_days = metadata["min_customer_history_days"]
    observation_start = pd.Timestamp(metadata["observation_start_at"])
    require(eligibility_days == 28 and type(history_days) is int and history_days >= 91
            and point - pd.Timedelta(days=history_days) >= observation_start,
            "unexpected Weekly baseline eligibility windows")
    cutoff = point.isoformat(timespec="nanoseconds")
    active_since = (point - pd.Timedelta(days=eligibility_days)).isoformat(timespec="nanoseconds")
    history_cutoff = (point - pd.Timedelta(days=history_days)).isoformat(timespec="nanoseconds")
    database = (baseline_dataset / "raw.sqlite").absolute().as_uri() + "?mode=ro"
    with closing(sqlite3.connect(database, uri=True)) as connection:
        active = {uid for (uid,) in connection.execute(
            "SELECT DISTINCT customer_id FROM sessions WHERE started_at >= ? AND started_at < ?",
            (active_since, cutoff))}
        history = {uid for (uid,) in connection.execute(
            "SELECT DISTINCT customer_id FROM events WHERE event_at <= ? AND event_at < ? "
            "AND event_type IN ('view', 'cart', 'remove_from_cart', 'purchase')",
            (history_cutoff, cutoff))}
        eligible = roster.customer_id.isin(active & history)
        eligible_count = int(eligible.sum())
        require(eligible_count >= minimum_eligible,
                f"pre-assignment eligible customers {eligible_count} below required {minimum_eligible}")

        coupons = pd.read_sql_query(
            f"SELECT {', '.join(COUPON_COLUMNS)} FROM coupons WHERE sent_at < ?",
            connection, params=(cutoff,))
        redemptions = pd.read_sql_query(
            "SELECT orders.coupon_id, events.customer_id, events.event_at AS purchased_at "
            "FROM orders JOIN events ON purchase_event_id = event_id "
            "WHERE orders.coupon_id IS NOT NULL AND events.event_at < ?",
            connection, params=(cutoff,))
    eligibility = roster.assign(
        business_eligible=eligible,
        business_reason=eligible.map({True: None, False: "source_not_eligible"}),
        history_complete=True,
    )
    return dict(eligibility=eligibility, coupons=coupons, redemptions=redemptions,
                history_context=HistoryContext(
                    identity["dataset_id"], identity["raw_database_sha256"], point,
                    "source-sqlite-pre-cutoff", "1", point))
