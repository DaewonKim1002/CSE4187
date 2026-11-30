"""Long-history activity summaries computed from strict-past ledger rows.

Every value uses only records before the cutoff. Windows follow the dataset's
declared recent/delta/gap contract (4/8/13 weeks for weekly data), so no value
depends on labels, coupon assignment or generator diagnostics. Weekly public data
uses week names and units; the day-based form remains for calendar data and for
models fitted before the weekly v2 contract.
"""
import numpy as np
import pandas as pd

ACTIONS = ("view", "cart", "remove_from_cart", "purchase")
OBSERVED_DAYS = 364
PERIOD_LAGS = (2, 3, 4, 5, 6)

# (formula, window, null condition, meaning). "30d"/"90d" follow the registered naming
# convention and are rendered with the dataset's real recent and gap windows.
ACTIVITY_FEATURES = {
    "sessions_last_7d": ("Number of session starts", "recent 7d", "never", "Very recent visit frequency"),
    "sessions_last_14d": ("Number of session starts", "recent 14d", "never", "Recent visit frequency"),
    "sessions_previous_window": ("Number of session starts", "the 30d before the recent 30d", "never", "Earlier visit frequency"),
    "sessions_gap_window": ("Number of session starts", "recent 90d", "never", "Medium-term visit frequency"),
    "sessions_lifetime": ("Number of session starts", "observed past", "never", "Long-history visit frequency"),
    "session_rate_lifetime": ("Session starts times 30 / days since the first observed session (at least one day)", "observed past", "no session", "Exposure-adjusted visit frequency"),
    "active_days_recent_window": ("Distinct whole-day offsets before the cutoff with a session start", "recent 30d", "never", "Visit regularity"),
    "second_visit_recency_days": ("Days since the second most recent session start", "observed past", "fewer than two sessions", "Visit recency depth"),
    "third_visit_recency_days": ("Days since the third most recent session start", "observed past", "fewer than three sessions", "Visit recency depth"),
    "visit_gap_mean_days_lifetime": ("Mean gap between consecutive session starts", "observed past", "fewer than two sessions", "Usual visit cycle"),
    "visit_gap_max_days_lifetime": ("Largest gap between consecutive session starts", "observed past", "fewer than two sessions", "Longest earlier absence"),
    "visit_gap_std_days_lifetime": ("Sample standard deviation of gaps between session starts", "observed past", "fewer than three sessions", "Visit-cycle variability"),
    "visit_recency_to_mean_gap": ("Days since the latest session start / mean visit gap", "observed past", "unknown or nonpositive mean gap", "Visit-cycle deviation"),
    "visit_recency_to_max_gap": ("Days since the latest session start / largest visit gap", "observed past", "unknown or nonpositive largest gap", "Absence relative to the longest earlier absence"),
    "periods_since_signup": ("Number of consecutive 30d periods, counted back from the cutoff, that overlap the time since max(signup, observation start)", "at most one observed year", "never", "Observed tenure in periods"),
    "active_period_share": ("Periods with a session start / periods since signup", "at most one observed year", "never", "Share of active periods"),
    "older_active_period_share": ("Active share of periods, excluding the most recent period and the period containing signup", "at most one observed year", "no such period", "Earlier activity persistence"),
    "inactive_periods": ("Periods after the signup period without a session start", "at most one observed year", "never", "Earlier absences"),
    "longest_inactive_periods": ("Longest run of consecutive periods without a session start", "at most one observed year", "never", "Longest earlier absence in periods"),
    "sessions_per_active_period": ("Session starts in active periods / active periods", "at most one observed year", "no active period", "Visit intensity while active"),
    **{f"period_sessions_lag{lag}": ("Number of session starts", f"the 30d period ending {lag - 1} period(s) before the cutoff",
                                    "period precedes signup", "Activity history by period") for lag in PERIOD_LAGS},
    "cart_events_recent_window": ("Number of cart-add events", "recent 30d", "never", "Cart engagement"),
    "remove_events_recent_window": ("Number of cart-removal events", "recent 30d", "never", "Cart reconsideration"),
    "purchase_sessions_recent_window": ("Distinct sessions with a purchase event", "recent 30d", "never", "Purchase-session frequency"),
    "view_events_previous_window": ("Number of view events", "the 30d before the recent 30d", "never", "Earlier product interest"),
    "cart_events_previous_window": ("Number of cart-add events", "the 30d before the recent 30d", "never", "Earlier cart engagement"),
    "remove_events_previous_window": ("Number of cart-removal events", "the 30d before the recent 30d", "never", "Earlier cart reconsideration"),
    "cart_event_share_lifetime": ("Cart-add events / all four shopping actions", "observed past", "no shopping actions", "Long-history action composition"),
    "remove_event_share_lifetime": ("Cart-removal events / all four shopping actions", "observed past", "no shopping actions", "Long-history action composition"),
    "purchase_event_share_lifetime": ("Purchase events / all four shopping actions", "observed past", "no shopping actions", "Long-history action composition"),
    "events_per_session_lifetime": ("All four shopping actions / session starts", "observed past", "no session", "Session depth"),
    "cart_session_share_lifetime": ("Sessions with a cart-add event / session starts", "observed past", "no session", "Cart-session propensity"),
    "purchase_session_share_lifetime": ("Sessions with a purchase event / session starts", "observed past", "no session", "Purchase-session propensity"),
    "orders_lifetime": ("Number of purchase events", "observed past", "never", "Long-history purchase frequency"),
    "cart_recency_days": ("Days since the latest cart-add event", "observed past", "no cart-add event", "Cart recency"),
    "last_session_events": ("Shopping actions in the most recently started session, counting a purchase by its ordered item units", "events before the cutoff", "never", "Last-session depth"),
    "last_session_views": ("View events in the most recently started session", "events before the cutoff", "never", "Last-session browsing"),
    "last_session_cart_events": ("Cart-add events in the most recently started session", "events before the cutoff", "never", "Last-session cart engagement"),
    "last_session_remove_events": ("Cart-removal events in the most recently started session", "events before the cutoff", "never", "Last-session cart reconsideration"),
    "last_session_median_viewed_price": ("Median positive viewed unit price in the most recently started session", "events before the cutoff", "no priced view", "Last-session price context"),
    "previous_session_events": ("Shopping actions in the second most recently started session", "events before the cutoff", "fewer than two sessions", "Earlier session depth"),
}

# Weekly public data names elapsed time in weeks. Each entry maps a day-based name to its
# weekly name and the factor that converts the weekly value back to the day-based one.
# A factor of None marks a value that is counted again in week buckets, never rescaled.
WEEKLY_ACTIVITY_CONVERSION = {
    "sessions_last_7d": ("sessions_last_1w", 1.), "sessions_last_14d": ("sessions_last_2w", 1.),
    "active_days_recent_window": ("active_weeks_recent_window", None),
    "second_visit_recency_days": ("second_visit_recency_weeks", 7.),
    "third_visit_recency_days": ("third_visit_recency_weeks", 7.),
    "visit_gap_mean_days_lifetime": ("visit_gap_mean_weeks_lifetime", 7.),
    "visit_gap_max_days_lifetime": ("visit_gap_max_weeks_lifetime", 7.),
    "visit_gap_std_days_lifetime": ("visit_gap_std_weeks_lifetime", 7.),
    "cart_recency_days": ("cart_recency_weeks", 7.),
}
_WEEKLY_FORMULAS = {
    "session_rate_lifetime": "Session starts times 4 / weeks since the first observed session (at least one seventh of a week)",
    "active_days_recent_window": "Distinct whole-week offsets before the cutoff with a session start",
}


def _weekly_text(value):
    for old, new in (("recent 7d", "recent 1w"), ("recent 14d", "recent 2w"), ("90d", "13w"), ("30d", "4w"),
                     ("Days since", "Weeks since")):
        value = value.replace(old, new)
    return value


WEEKLY_ACTIVITY_FEATURES = {
    WEEKLY_ACTIVITY_CONVERSION.get(name, (name,))[0]:
        (_WEEKLY_FORMULAS.get(name, _weekly_text(formula)), *(_weekly_text(value) for value in rest))
    for name, (formula, *rest) in ACTIVITY_FEATURES.items()
}


def _days(point, clock):
    return (point - clock).dt.total_seconds() / 86400


def activity_frames(tables, point):
    """Select the projected inputs from already loaded canonical tables."""
    sessions = tables["sessions"]
    sessions = sessions.loc[sessions.started_at.lt(point), ["customer_id", "session_id", "started_at"]]
    events = tables["events"]
    events = events.loc[events.event_at.lt(point) & events.event_type.isin(ACTIONS)]
    events = events.reindex(columns=["event_id", "customer_id", "session_id", "event_at", "event_type",
                                     "unit_price_minor", "offer_unit_price_minor"])
    orders = tables["orders"][["order_id", "purchase_event_id"]]
    units = tables["order_items"].merge(orders, on="order_id").groupby("purchase_event_id").quantity.sum()
    return {"customers": tables["customers"][["customer_id", "signed_up_at"]], "sessions": sessions,
            "events": events, "purchase_units": units.rename_axis("event_id").rename("units").reset_index()}


def activity_features(frames, point, windows, observed_from=None, *, weekly=False):
    """Return one row per customer, indexed by customer_id, in ACTIVITY_FEATURES order.

    `weekly` returns the weekly public names and units in WEEKLY_ACTIVITY_FEATURES order.
    """
    recent, _, gap = windows
    customers = frames["customers"]
    ids = pd.Index(customers.customer_id, name="customer_id")
    sessions = frames["sessions"].loc[frames["sessions"].started_at.lt(point)].copy()
    events = frames["events"]
    events = events.loc[events.event_at.lt(point) & events.event_type.isin(ACTIONS)].copy()
    sessions["d"] = _days(point, sessions.started_at)
    events["d"] = _days(point, events.event_at)
    out = {}

    def count(frame, mask=None):
        frame = frame if mask is None else frame.loc[mask]
        return frame.groupby("customer_id").size().reindex(ids, fill_value=0).astype(float)

    # Sessions over fixed and contract windows.
    out["sessions_last_7d"] = count(sessions, sessions.d < 7)
    out["sessions_last_14d"] = count(sessions, sessions.d < 14)
    out["sessions_previous_window"] = count(sessions, (sessions.d >= recent) & (sessions.d < 2 * recent))
    out["sessions_gap_window"] = count(sessions, sessions.d < gap)
    lifetime = count(sessions)
    out["sessions_lifetime"] = lifetime
    by_customer = sessions.groupby("customer_id").d
    first, last = by_customer.max().reindex(ids), by_customer.min().reindex(ids)
    out["session_rate_lifetime"] = lifetime * recent / first.clip(lower=1)
    out["active_days_recent_window"] = (sessions.loc[sessions.d < recent].assign(day=lambda f: np.floor(f.d))
                                        .groupby("customer_id").day.nunique().reindex(ids, fill_value=0).astype(float))
    ordered = sessions.sort_values(["customer_id", "d", "session_id"])
    ordered["rank"] = ordered.groupby("customer_id").cumcount()
    for rank, name in ((1, "second_visit_recency_days"), (2, "third_visit_recency_days")):
        out[name] = ordered.loc[ordered["rank"].eq(rank)].set_index("customer_id").d.reindex(ids)
    ordered["gap"] = ordered.groupby("customer_id").d.diff()
    gaps = ordered.groupby("customer_id").gap
    out["visit_gap_mean_days_lifetime"] = gaps.mean().reindex(ids)
    out["visit_gap_max_days_lifetime"] = gaps.max().reindex(ids)
    out["visit_gap_std_days_lifetime"] = gaps.std().reindex(ids)
    for name, source in (("visit_recency_to_mean_gap", "visit_gap_mean_days_lifetime"),
                         ("visit_recency_to_max_gap", "visit_gap_max_days_lifetime")):
        out[name] = last / out[source].where(out[source].gt(0))

    # Activity by contract-length period, counted back from the cutoff.
    periods = OBSERVED_DAYS // recent
    signup = pd.to_datetime(customers.signed_up_at, utc=True)
    if observed_from is not None:
        signup = signup.clip(lower=observed_from)
    tenure = pd.Series(_days(point, signup).to_numpy(), index=ids)
    existing = np.ceil(tenure / recent).clip(lower=1, upper=periods)
    sessions["period"] = np.floor(sessions.d / recent).astype(int) + 1
    table = (sessions.loc[sessions.period <= periods].groupby(["customer_id", "period"]).size().unstack(fill_value=0)
             .reindex(index=ids, columns=range(1, periods + 1), fill_value=0).to_numpy())
    lag = np.arange(1, periods + 1)[None, :]
    exists = lag <= existing.to_numpy()[:, None]
    active = (table > 0) & exists
    after_signup = exists & (lag < existing.to_numpy()[:, None])
    older = after_signup & (lag >= 2)
    idle = exists & ~active
    run = best = np.zeros(len(ids))
    for k in range(periods):
        run = np.where(idle[:, k], run + 1, 0)
        best = np.maximum(best, run)
    out["periods_since_signup"] = existing
    out["active_period_share"] = active.sum(1) / exists.sum(1)
    out["older_active_period_share"] = (active & older).sum(1) / np.where(older.sum(1) > 0, older.sum(1), np.nan)
    out["inactive_periods"] = (after_signup & ~active).sum(1).astype(float)
    out["longest_inactive_periods"] = best
    out["sessions_per_active_period"] = np.where(active, table, 0).sum(1) / np.where(active.sum(1) > 0, active.sum(1), np.nan)
    for k in PERIOD_LAGS:
        out[f"period_sessions_lag{k}"] = np.where(exists[:, k - 1], table[:, k - 1], np.nan) if k <= periods else np.nan

    # Shopping actions.
    kind = {action: events.event_type.eq(action) for action in ACTIONS}
    in_recent, in_previous = events.d < recent, (events.d >= recent) & (events.d < 2 * recent)
    out["cart_events_recent_window"] = count(events, kind["cart"] & in_recent)
    out["remove_events_recent_window"] = count(events, kind["remove_from_cart"] & in_recent)
    out["purchase_sessions_recent_window"] = (events.loc[kind["purchase"] & in_recent].groupby("customer_id").session_id
                                              .nunique().reindex(ids, fill_value=0).astype(float))
    out["view_events_previous_window"] = count(events, kind["view"] & in_previous)
    out["cart_events_previous_window"] = count(events, kind["cart"] & in_previous)
    out["remove_events_previous_window"] = count(events, kind["remove_from_cart"] & in_previous)
    total = count(events)
    known = total.where(total.gt(0))
    out["cart_event_share_lifetime"] = count(events, kind["cart"]) / known
    out["remove_event_share_lifetime"] = count(events, kind["remove_from_cart"]) / known
    orders = count(events, kind["purchase"])
    out["purchase_event_share_lifetime"] = orders / known
    visits = lifetime.where(lifetime.gt(0))
    out["events_per_session_lifetime"] = total / visits
    for action, name in (("cart", "cart_session_share_lifetime"), ("purchase", "purchase_session_share_lifetime")):
        with_action = events.loc[kind[action]].groupby("customer_id").session_id.nunique().reindex(ids, fill_value=0)
        out[name] = with_action / visits
    out["orders_lifetime"] = orders
    out["cart_recency_days"] = events.loc[kind["cart"]].groupby("customer_id").d.min().reindex(ids)

    # Most recent sessions; only events before the cutoff are visible for an open session.
    units = frames["purchase_units"].set_index("event_id").units
    events["weight"] = np.where(kind["purchase"], events.event_id.map(units).fillna(1), 1).astype(float)
    newest = ordered.loc[ordered["rank"].eq(0), "session_id"]
    recent_events = events.loc[events.session_id.isin(set(newest))]
    out["last_session_events"] = recent_events.groupby("customer_id").weight.sum().reindex(ids, fill_value=0)
    for action, name in (("view", "last_session_views"), ("cart", "last_session_cart_events"),
                         ("remove_from_cart", "last_session_remove_events")):
        out[name] = count(recent_events, recent_events.event_type.eq(action))
    views = recent_events.loc[recent_events.event_type.eq("view")]
    price = pd.to_numeric(views.unit_price_minor, errors="coerce").astype(float)
    price = price.fillna(pd.to_numeric(views.offer_unit_price_minor, errors="coerce").astype(float))
    out["last_session_median_viewed_price"] = (views.assign(price=price).loc[price.gt(0)].groupby("customer_id").price
                                               .median().reindex(ids))
    earlier = ordered.loc[ordered["rank"].eq(1), "session_id"]
    out["previous_session_events"] = count(events, events.session_id.isin(set(earlier))).where(lifetime.ge(2))
    names = ACTIVITY_FEATURES
    if weekly:
        # Active weeks are counted in their own buckets; elapsed days become weeks.
        active_weeks = (sessions.loc[sessions.d < recent].assign(week=lambda f: np.floor(f.d / 7))
                        .groupby("customer_id").week.nunique().reindex(ids, fill_value=0).astype(float))
        for legacy, (public, factor) in WEEKLY_ACTIVITY_CONVERSION.items():
            out[public] = active_weeks if factor is None else out[legacy] / factor
        names = WEEKLY_ACTIVITY_FEATURES
    frame = pd.DataFrame({name: np.asarray(out[name], dtype=float) for name in names}, index=ids)
    return frame.replace([np.inf, -np.inf], np.nan)


def session_sequences(frames, point, customer_ids, windows, max_length=64, *, weekly=False):
    """One token per past session, oldest first: action counts, visit gap and age.

    Columns: log counts of view/cart/remove/purchase, log days since the previous
    session, log days before the cutoff, first-observed-session flag and
    recent-window flag. Customers without a past session get one zero token.
    `weekly` measures the gap and the age in weeks instead of days.
    """
    recent = windows[0]
    unit = 7. if weekly else 1.
    sessions = frames["sessions"].loc[frames["sessions"].started_at.lt(point), ["customer_id", "session_id", "started_at"]]
    events = frames["events"]
    events = events.loc[events.event_at.lt(point) & events.event_type.isin(ACTIONS)]
    counts = (events.groupby(["session_id", "event_type"]).size().unstack(fill_value=0)
              .reindex(columns=ACTIONS, fill_value=0))
    table = sessions.join(counts, on="session_id").fillna({action: 0 for action in ACTIONS})
    table["age"] = _days(point, table.started_at)
    table = table.sort_values(["customer_id", "age", "session_id"], ascending=[True, False, True])
    gap = -table.groupby("customer_id").age.diff()
    first = gap.isna()
    tokens = np.column_stack([np.log1p(table[list(ACTIONS)].to_numpy(float)), np.log1p(gap.fillna(0).to_numpy() / unit),
                              np.log1p(table.age.to_numpy() / unit), first.to_numpy(float),
                              table.age.lt(recent).to_numpy(float)]).astype(np.float32)
    owners = table.customer_id.to_numpy()
    starts = np.flatnonzero(np.r_[True, owners[1:] != owners[:-1]])
    by_customer = {owners[start]: tokens[start:stop] for start, stop in zip(starts, np.r_[starts[1:], len(owners)])}
    empty = np.zeros((1, tokens.shape[1] if len(tokens) else 8), dtype=np.float32)
    result, truncated = [], []
    for customer in customer_ids:
        sequence = by_customer.get(customer, empty)
        truncated.append(max(0, len(sequence) - max_length))
        result.append(sequence[-max_length:])
    return result, truncated
