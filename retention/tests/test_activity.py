"""Long-history activity summaries, session sequences and the held-out blend."""
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from retention.activity import (ACTIVITY_FEATURES, WEEKLY_ACTIVITY_CONVERSION, WEEKLY_ACTIVITY_FEATURES,
                                activity_features, activity_frames, session_sequences)
from retention.feature_dictionary import write_dictionary
from retention.models import fit_model, fit_stack, make_model, predict, predict_stack
from retention.pipeline import score, validate_config
from retention.simulator_input import session_diagnostics

AT = pd.Timestamp("2025-01-06T00:00:00Z")
WEEKLY, LEGACY = (28, 56, 91), (30, 60, 90)


def frames(session_days=(100, 40, 29, 10, 1), signup_days=120):
    """One customer whose sessions start the given number of days before the cutoff."""
    sessions = pd.DataFrame({"customer_id": "u", "session_id": [f"s{day}" for day in session_days],
                             "started_at": [AT - pd.Timedelta(days=day) for day in session_days]})
    rows = [("s100", "view", 500, None), ("s40", "view", 300, None), ("s40", "cart", None, None),
            ("s10", "view", 100, None), ("s10", "cart", None, None), ("s10", "remove_from_cart", None, None),
            ("s1", "view", None, 700), ("s1", "view", 900, None), ("s1", "cart", None, None), ("s1", "purchase", None, None)]
    days = dict(zip((f"s{day}" for day in session_days), session_days))
    events = pd.DataFrame([{"event_id": number, "customer_id": "u", "session_id": session,
                            "event_at": AT - pd.Timedelta(days=days[session]) + pd.Timedelta(minutes=number),
                            "event_type": kind, "unit_price_minor": price, "offer_unit_price_minor": offer}
                           for number, (session, kind, price, offer) in enumerate(rows, 1) if session in days])
    return {"customers": pd.DataFrame({"customer_id": ["u", "quiet"],
                                       "signed_up_at": [AT - pd.Timedelta(days=signup_days)] * 2}),
            "sessions": sessions, "events": events,
            "purchase_units": pd.DataFrame({"event_id": [10], "units": [3]})}


def test_weekly_windows_periods_and_last_session_summary():
    row = activity_features(frames(), AT, WEEKLY).loc["u"]
    assert (row.sessions_last_7d, row.sessions_last_14d, row.sessions_previous_window) == (1, 2, 2)
    assert (row.sessions_gap_window, row.sessions_lifetime) == (4, 5)
    assert row.session_rate_lifetime == pytest.approx(5 * 28 / 100)
    assert (row.second_visit_recency_days, row.third_visit_recency_days) == (10, 29)
    assert row.visit_gap_max_days_lifetime == 60 and row.visit_recency_to_max_gap == pytest.approx(1 / 60)
    # Five 28-day periods overlap 120 days of tenure; the third and the signup period are empty.
    assert row.periods_since_signup == 5 and row.active_period_share == pytest.approx(3 / 5)
    assert row.inactive_periods == 1 and row.longest_inactive_periods == 1
    assert row.older_active_period_share == pytest.approx(2 / 3)
    assert (row.period_sessions_lag2, row.period_sessions_lag3, row.period_sessions_lag4) == (2, 0, 1)
    assert np.isnan(row.period_sessions_lag6)
    assert row.cart_events_recent_window == 2 and row.cart_events_previous_window == 1
    assert row.purchase_sessions_recent_window == 1 and row.orders_lifetime == 1
    assert row.cart_event_share_lifetime == pytest.approx(3 / 10)
    # The purchase counts as its three ordered units; an offer price fills a missing viewed price.
    assert row.last_session_events == 6 and row.last_session_views == 2
    assert row.last_session_median_viewed_price == 800
    assert row.previous_session_events == 3


def test_legacy_windows_change_the_same_named_values():
    weekly = activity_features(frames(), AT, WEEKLY).loc["u"]
    legacy = activity_features(frames(), AT, LEGACY).loc["u"]
    assert weekly.sessions_previous_window == 2 and legacy.sessions_previous_window == 1
    assert legacy.periods_since_signup == 4


def test_customer_without_history_keeps_known_zeros_and_unknown_nulls():
    row = activity_features(frames(), AT, WEEKLY).loc["quiet"]
    assert row.sessions_lifetime == 0 and row.orders_lifetime == 0 and row.last_session_events == 0
    assert all(np.isnan(row[name]) for name in ("second_visit_recency_days", "cart_event_share_lifetime",
                                                "visit_gap_mean_days_lifetime", "previous_session_events"))
    assert list(activity_features(frames(), AT, WEEKLY).columns) == list(ACTIVITY_FEATURES)


def test_rows_at_or_after_the_cutoff_never_change_activity_or_sequences():
    past = frames()
    later = frames()
    boundary = later["sessions"].iloc[[0]].assign(session_id="boundary", started_at=AT)
    later["sessions"] = pd.concat([later["sessions"], boundary], ignore_index=True)
    future = later["events"].iloc[[0]].assign(event_id=99, session_id="boundary", event_at=AT, event_type="purchase")
    later["events"] = pd.concat([later["events"], future], ignore_index=True)
    pd.testing.assert_frame_equal(activity_features(past, AT, WEEKLY), activity_features(later, AT, WEEKLY))
    for left, right in zip(session_sequences(past, AT, ["u"], WEEKLY)[0], session_sequences(later, AT, ["u"], WEEKLY)[0]):
        np.testing.assert_array_equal(left, right)


def test_session_sequences_are_oldest_first_and_truncate_the_distant_past():
    sequences, truncated = session_sequences(frames(), AT, ["u", "quiet"], WEEKLY, max_length=3)
    assert truncated == [2, 0] and sequences[0].shape == (3, 8) and sequences[1].shape == (1, 8)
    np.testing.assert_allclose(sequences[0][:, 5], np.log1p([29, 10, 1]))        # days before the cutoff
    np.testing.assert_allclose(sequences[0][:, 4], np.log1p([11, 19, 9]))        # gap to the previous session
    np.testing.assert_allclose(sequences[0][-1, :4], np.log1p([2, 1, 0, 1]))     # view/cart/remove/purchase
    assert sequences[0][:, 7].tolist() == [0, 1, 1] and not sequences[1].any()
    complete, _ = session_sequences(frames(), AT, ["u"], WEEKLY)
    assert complete[0][:, 6].tolist() == [1, 0, 0, 0, 0]


def test_loaded_canonical_tables_project_to_the_same_frames():
    source = frames()
    orders = pd.DataFrame({"order_id": ["o"], "purchase_event_id": [10]})
    items = pd.DataFrame({"order_id": ["o", "o"], "quantity": [2, 1]})
    projected = activity_frames({"customers": source["customers"], "sessions": source["sessions"],
                                 "events": source["events"], "orders": orders, "order_items": items}, AT)
    pd.testing.assert_frame_equal(activity_features(projected, AT, WEEKLY), activity_features(source, AT, WEEKLY))


def test_every_activity_feature_has_a_dictionary_row_with_real_windows(tmp_path):
    write_dictionary(list(ACTIVITY_FEATURES), tmp_path, time_windows_days={"recent_days": 28, "gap_days": 91})
    text = (tmp_path / "feature_dictionary.md").read_text()
    assert all(f"`{name}`" in text for name in ACTIVITY_FEATURES)
    assert "the 28d before the recent 28d" in text and "recent 91d" in text and "recent 7d" in text


def test_weekly_public_form_uses_week_names_and_units_without_rescaling_counts():
    legacy = activity_features(frames(), AT, WEEKLY).loc["u"]
    weekly = activity_features(frames(), AT, WEEKLY, weekly=True)
    assert list(weekly.columns) == list(WEEKLY_ACTIVITY_FEATURES) and len(WEEKLY_ACTIVITY_FEATURES) == len(ACTIVITY_FEATURES)
    assert not any("_days" in name or name.endswith(("_7d", "_14d", "_30d", "_90d")) for name in weekly)
    row = weekly.loc["u"]
    for name, (public, factor) in WEEKLY_ACTIVITY_CONVERSION.items():
        if factor is not None:
            assert row[public] * factor == pytest.approx(legacy[name])
    assert (row.second_visit_recency_weeks, row.visit_gap_max_weeks_lifetime) == (pytest.approx(10 / 7), pytest.approx(60 / 7))
    # Sessions 1 and 10 days back fall in two week buckets; active days are not divided by seven.
    assert legacy.active_days_recent_window == 2 and row.active_weeks_recent_window == 2
    packed = activity_features(frames(session_days=(100, 6, 5, 1)), AT, WEEKLY, weekly=True).loc["u"]
    assert packed.active_weeks_recent_window == 1 and packed.sessions_last_1w == 3
    unchanged = [name for name in ACTIVITY_FEATURES if name not in WEEKLY_ACTIVITY_CONVERSION]
    pd.testing.assert_series_equal(row[unchanged], legacy[unchanged])
    days, _ = session_sequences(frames(), AT, ["u"], WEEKLY)
    weeks, _ = session_sequences(frames(), AT, ["u"], WEEKLY, weekly=True)
    np.testing.assert_allclose(np.expm1(weeks[0][:, 4:6]) * 7, np.expm1(days[0][:, 4:6]), rtol=1e-5)
    np.testing.assert_array_equal(np.delete(weeks[0], [4, 5], axis=1), np.delete(days[0], [4, 5], axis=1))


def test_weekly_dictionary_describes_the_weekly_names(tmp_path):
    from retention.simulator_input import simulator_imports
    simulator_imports()
    write_dictionary(list(WEEKLY_ACTIVITY_FEATURES), tmp_path, time_windows_days={"recent_days": 28, "gap_days": 91})
    text = (tmp_path / "feature_dictionary.md").read_text()
    assert all(f"`{name}`" in text for name in WEEKLY_ACTIVITY_FEATURES)
    assert "the 4w before the recent 4w" in text and "recent 13w" in text and "recent 1w" in text
    assert "Weeks since the second most recent session start" in text and "times 4 / weeks" in text
    assert "28d" not in text and "Days since" not in text
    with pytest.raises(ValueError, match="Missing feature definition"):
        write_dictionary([*WEEKLY_ACTIVITY_FEATURES, "cart_recency_days"], tmp_path)


def test_linear_model_accepts_missing_negative_and_heavy_tailed_values():
    rng = np.random.default_rng(0)
    signal = rng.exponential(50, 200)
    x = pd.DataFrame({"count": signal, "delta": rng.normal(0, 5, 200), "missing": np.nan,
                      "sparse": np.where(rng.random(200) < .5, np.nan, 1.)})
    y = (signal > np.median(signal)).astype(int)
    p = predict(fit_model(make_model("linear", {"C": 1.}), x, y, "linear"), x)
    assert np.isfinite(p).all() and ((p[y == 1].mean() - p[y == 0].mean()) > .3)


def test_stack_weights_are_nonnegative_and_prefer_the_informative_member():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000)
    strong = 1 / (1 + np.exp(-(2 * y - 1 + rng.normal(0, 1, 2000))))
    members = {"strong": strong, "noise": rng.uniform(.01, .99, 2000), "inverse": 1 - strong}
    stack = fit_stack(members, y)
    weights = dict(zip(stack["members"], stack["weights"]))
    assert min(weights.values()) >= 0 and weights["strong"] > 10 * weights["noise"] and weights["inverse"] < 1e-6
    p = predict_stack(stack, members)
    assert ((p > 0) & (p < 1)).all() and abs(p.mean() - y.mean()) < .02


def test_stack_scoring_runs_only_members_with_weight():
    class Estimator:
        def __init__(self, value):
            self.value = value
        def predict_proba(self, x):
            return np.tile([1 - self.value, self.value], (len(x), 1))
    class Unused:
        def predict_proba(self, x):
            raise AssertionError("A zero-weight member was executed")
    bundle = {"models": {"linear": Estimator(.2), "lightgbm": Estimator(.6)}, "columns": {"linear": ["x"], "lightgbm": ["x"]},
              "sequence_models": {"gru": Unused()}, "best_tree": "lightgbm", "best_sequence": "gru",
              "stack": {"members": ["linear", "lightgbm", "gru"], "weights": [.5, .5, 0.], "intercept": 0.}}
    result = score(bundle, pd.DataFrame({"x": [1, 2]}), [], names=["stack"])
    expected = 1 / (1 + np.exp(-(.5 * np.log(.2 / .8) + .5 * np.log(.6 / .4))))
    np.testing.assert_allclose(result["stack"], [expected, expected])


def test_session_diagnostics_must_match_the_generation_manifest(tmp_path):
    sessions = pd.DataFrame({"session_id": ["a", "b"]})
    assert session_diagnostics(tmp_path, sessions) is None
    sidecar = pd.DataFrame({"customer_id": ["u"] * 3, "session_id": ["a", "b", "later"],
                            "termination_reason": ["causal_policy_end", "scheduled_next_start", "causal_policy_end"],
                            "truncated_session": [False, True, False]})
    sidecar.to_parquet(tmp_path / "session_diagnostics.parquet", index=False)
    digest = hashlib.sha256((tmp_path / "session_diagnostics.parquet").read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps({"sidecar_sha256": {"session_diagnostics": digest}}))
    assert session_diagnostics(tmp_path, sessions).session_id.tolist() == ["a", "b"]
    # A record that does not cover every past session cannot define completion.
    assert session_diagnostics(tmp_path, pd.DataFrame({"session_id": ["a", "unknown"]})) is None
    (tmp_path / "manifest.json").write_text(json.dumps({"sidecar_sha256": {"session_diagnostics": "0" * 64}}))
    with pytest.raises(ValueError, match="checksum"):
        session_diagnostics(tmp_path, sessions)


def test_sequence_scope_is_validated():
    base = {"input_mode": "simulator", "input_dir": "unused", "feature_dir": "unused", "output_dir": "unused"}
    assert validate_config({**base, "sequence_scope": "sessions"})["sequence_scope"] == "sessions"
    with pytest.raises(ValueError, match="sequence_scope"):
        validate_config({**base, "sequence_scope": "orders"})
