"""Shopping features from the public transaction ledger before the decision cutoff."""

from contextlib import closing
import sqlite3

import numpy as np
import pandas as pd

from simulate.v4.session_observations import session_availability

from .schema import SHOPPING_FEATURES

WEEK = pd.Timedelta(weeks=1)


def _read_history(ledger, start, cutoff):
    params = tuple(at.isoformat(timespec="nanoseconds") for at in (start, cutoff))
    with closing(sqlite3.connect(f"{ledger.resolve().as_uri()}?mode=ro", uri=True)) as db:
        if not db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='order_items'").fetchone():
            raise ValueError("Shopping funnel features require a session-level retail ledger")
        customers = pd.read_sql_query("SELECT customer_id, signed_up_at FROM customers", db)
        sessions = pd.read_sql_query("""
            SELECT customer_id, session_id, started_at, ended_at
            FROM sessions WHERE started_at >= ? AND started_at < ?
        """, db, params=params)
        events = pd.read_sql_query("""
            SELECT event_id, customer_id, session_id, event_at, event_type, product_id, unit_price_minor
            FROM events WHERE event_at >= ? AND event_at < ?
              AND event_type IN ('view', 'cart', 'remove_from_cart', 'purchase')
        """, db, params=params)
        lines = pd.read_sql_query("""
            SELECT e.customer_id, o.order_id, o.checkout_source, i.unit_price_minor
            FROM events e
            JOIN orders o ON o.purchase_event_id = e.event_id
            JOIN order_items i ON i.order_id = o.order_id
            WHERE e.event_type = 'purchase' AND e.event_at >= ? AND e.event_at < ?
        """, db, params=params)
    return customers, sessions, events, lines


def _session_funnel(sessions, events, metadata, cutoff):
    available = session_availability({"sessions": sessions, "_metadata": metadata})
    completed = available.loc[available.completion_available_at.lt(cutoff),
                              ["customer_id", "session_id", "started_at"]].set_index("session_id")
    sequence = events.sort_values(["event_at", "event_id"]).assign(position=lambda frame: np.arange(len(frame)))
    for action, aggregate, name in (
        ("view", "min", "first_view"), ("cart", "min", "first_cart"),
        ("cart", "max", "last_cart"), ("purchase", "max", "last_purchase"),
    ):
        by_session = sequence.loc[sequence.event_type.eq(action)].groupby("session_id").position
        completed[name] = by_session.agg(aggregate)
    completed["has_view"] = completed.first_view.notna()
    completed["has_cart"] = completed.first_cart.notna()
    completed["has_purchase"] = completed.last_purchase.notna()
    completed["view_then_cart"] = completed.last_cart.gt(completed.first_view).where(completed.has_view)
    completed["cart_then_purchase"] = completed.last_purchase.gt(completed.first_cart).where(completed.has_cart)
    completed["cart_without_purchase"] = completed.has_cart & ~completed.has_purchase
    return completed


def shopping_history_features(ledger, features, metadata):
    """Return one ordered feature row per snapshot from a verified weekly ledger."""
    cutoff = features.as_of_at.iloc[0]
    lower = cutoff - 13 * WEEK
    observation_start = pd.Timestamp(metadata.get("observation_start_at", metadata.get("start_at")))
    if pd.isna(observation_start) or observation_start.tzinfo is None:
        raise ValueError("Shopping funnel features require a timezone-aware observation start")
    customers, sessions, events, lines = _read_history(ledger, lower, cutoff)
    ids = pd.Index(features.customer_id, name="customer_id")
    signed_up = pd.to_datetime(customers.set_index("customer_id").signed_up_at.reindex(ids), utc=True)
    if signed_up.isna().any():
        raise ValueError("Shopping history ledger is missing Feature Store customers")

    sessions = sessions.loc[sessions.customer_id.isin(ids)].copy()
    sessions["started_at"] = pd.to_datetime(sessions.started_at, utc=True)
    events = events.loc[events.customer_id.isin(ids)].copy()
    events["event_at"] = pd.to_datetime(events.event_at, utc=True)
    completed = _session_funnel(sessions, events, metadata, cutoff)
    by_customer = completed.groupby("customer_id")
    recent = completed.loc[completed.started_at.ge(cutoff - 4 * WEEK)]
    views = events.loc[events.event_type.eq("view") & events.product_id.notna()]
    view_groups = views.groupby("customer_id")
    edits = events.loc[events.event_type.isin(["cart", "remove_from_cart"])]
    orders = lines.drop_duplicates("order_id").assign(buy_now=lambda frame: frame.checkout_source.eq("buy_now"))
    active_weeks = sessions.assign(week=(cutoff - sessions.started_at - pd.Timedelta(nanoseconds=1)) // WEEK)
    observed_weeks = np.ceil((cutoff - signed_up) / WEEK).clip(lower=1, upper=13)
    purchase_unit_price = lines.groupby("customer_id").unit_price_minor.median()

    result = pd.DataFrame({
        "observed_session_count_13w": sessions.groupby("customer_id").size().reindex(ids, fill_value=0),
        "active_week_share_13w": active_weeks.groupby("customer_id").week.nunique().reindex(ids, fill_value=0) / observed_weeks,
        "purchase_session_share_13w": by_customer.has_purchase.mean(),
        "view_to_cart_same_session_share_13w": by_customer.view_then_cart.mean(),
        "cart_to_purchase_same_session_share_13w": by_customer.cart_then_purchase.mean(),
        "cart_without_purchase_session_share_4w": recent.groupby("customer_id").cart_without_purchase.mean(),
        "cart_removal_share_13w": edits.event_type.eq("remove_from_cart").groupby(edits.customer_id).mean(),
        "repeated_product_view_share_13w": 1 - view_groups.product_id.nunique() / view_groups.size(),
        "view_to_purchase_unit_price_ratio_13w": (
            view_groups.unit_price_minor.median() / purchase_unit_price.where(purchase_unit_price.gt(0))),
        "buy_now_order_share_13w": orders.groupby("customer_id").buy_now.mean(),
    }, index=ids, columns=SHOPPING_FEATURES, dtype=float)
    observed_13w = signed_up.lt(cutoff) & signed_up.clip(lower=lower).ge(observation_start)
    observed_4w = signed_up.lt(cutoff) & signed_up.clip(lower=cutoff - 4 * WEEK).ge(observation_start)
    old_columns = [name for name in SHOPPING_FEATURES if name.endswith("_13w")]
    result.loc[~observed_13w, old_columns] = np.nan
    result.loc[~observed_4w, "cart_without_purchase_session_share_4w"] = np.nan
    return result.set_axis(features.index)
