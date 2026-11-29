"""Public weekly units and the unchanged inputs of fitted legacy predictors."""
import numpy as np
import pandas as pd
import pytest

from test_v4_features_sqlite import T0, dataset
from simulate.v4.behavior_features import build_behavior_features, build_legacy_model_behavior_features
from simulate.v4.features import build_features, build_legacy_model_features, load_tables
from simulate.v4.simulator.online_features import observed_model_snapshot, observed_snapshot
from simulate.v4.time_spec import (
    LEGACY_WEEKLY_FEATURE_VERSION, WEEKLY_FEATURE_VERSION, feature_window_weeks, weekly_metadata,
)
from simulate.v4.weekly_features import (
    LEGACY_FEATURES, WEEKLY_BEHAVIOR_FEATURES, WEEKLY_FEATURES,
    feature_names_for_version,
    legacy_model_feature_frame, legacy_model_feature_vector,
    weekly_feature_frame, weekly_feature_vector,
)


def test_public_weekly_units_and_online_offline_equality_preserve_legacy_model_inputs(dataset):
    tables = load_tables(dataset)
    tables["_metadata"].update(weekly_metadata())
    original = build_legacy_model_features(tables, as_of_at=T0).set_index("customer_id")
    weekly = build_features(tables, as_of_at=T0).set_index("customer_id")
    assert feature_window_weeks(tables["_metadata"]) == (4, 8, 13)
    assert len(WEEKLY_FEATURES) == len(set(WEEKLY_FEATURES)) == 39
    assert weekly.expanded_feature_set_version.eq(WEEKLY_FEATURE_VERSION).all()
    assert not set(LEGACY_FEATURES).difference(WEEKLY_FEATURES).intersection(weekly)
    # These are measured durations, not just renamed compatibility columns.
    np.testing.assert_allclose(weekly.visit_recency_weeks, original.visit_recency_days / 7, equal_nan=True)
    np.testing.assert_allclose(weekly.mean_session_duration_weeks_4w,
                               original.mean_session_duration_minutes_30d / 10080, equal_nan=True)
    np.testing.assert_allclose(weekly.last_session_start_hour_week_fraction,
                               original.last_session_start_hour / 168, equal_nan=True)
    np.testing.assert_allclose(weekly.last_session_start_weekday_week_fraction,
                               original.last_session_start_weekday / 7, equal_nan=True)
    restored = legacy_model_feature_frame(weekly)
    assert restored.expanded_feature_set_version.eq(LEGACY_WEEKLY_FEATURE_VERSION).all()
    np.testing.assert_allclose(restored[list(LEGACY_FEATURES)], original[list(LEGACY_FEATURES)], equal_nan=True,
                               rtol=1e-15, atol=1e-15)
    for uid in weekly.index:
        actual = observed_snapshot(tables, T0, uid)
        expected = weekly.loc[uid, list(WEEKLY_FEATURES)].to_numpy(float)
        np.testing.assert_allclose(actual, expected, equal_nan=True)
        # The direct fitted-model boundary bypasses scaling and restores exact originals.
        np.testing.assert_array_equal(observed_model_snapshot(tables, T0, uid),
                                      original.loc[uid, list(LEGACY_FEATURES)].to_numpy(float))
        np.testing.assert_allclose(legacy_model_feature_vector(actual), observed_model_snapshot(tables, T0, uid),
                                   equal_nan=True, rtol=1e-15, atol=1e-15)


def test_behavior_and_event_gap_sequence_use_weeks(dataset):
    tables = load_tables(dataset)
    tables["_metadata"].update(weekly_metadata())
    snapshots = pd.DataFrame({"customer_id": ["u", "v"], "as_of_at": [T0, T0]})
    public = build_behavior_features(tables, snapshots)
    original = build_legacy_model_behavior_features(tables, snapshots)
    assert set(WEEKLY_BEHAVIOR_FEATURES) <= set(public)
    np.testing.assert_allclose(public.review_recency_weeks, original.review_recency_days / 7, equal_nan=True)
    legacy = build_legacy_model_features(tables, as_of_at=T0)
    public = build_features(tables, as_of_at=T0)
    for actual, expected in zip(public.inter_event_gap_weeks_sequence, legacy.inter_event_gap_sequence):
        np.testing.assert_allclose(actual, np.asarray(expected) / 604800)


def test_conversion_is_explicit_and_does_not_relabel_a_calendar_fit():
    old = pd.DataFrame({"visit_recency_days": [14., np.nan], "session_count_30d": [2., 0.]})
    unchanged = old.copy(deep=True)
    public = weekly_feature_frame(old)
    pd.testing.assert_frame_equal(old, unchanged)
    pd.testing.assert_frame_equal(legacy_model_feature_frame(public), old)
    with pytest.raises(ValueError, match="Ambiguous"):
        weekly_feature_frame(old.assign(visit_recency_weeks=2.))
    with pytest.raises(ValueError, match="do not relabel"):
        weekly_feature_frame(old.assign(expanded_feature_set_version="kit39-review-cart-v3"))
    with pytest.raises(ValueError, match="39"):
        weekly_feature_vector(np.ones(38))


def test_version_selects_public_or_frozen_model_names_without_implicit_fallback():
    assert feature_names_for_version(WEEKLY_FEATURE_VERSION) == WEEKLY_FEATURES
    assert feature_names_for_version(LEGACY_WEEKLY_FEATURE_VERSION) == LEGACY_FEATURES
    assert feature_names_for_version("kit39-review-cart-v2") == LEGACY_FEATURES
    assert feature_names_for_version("kit39-review-cart-v3") == LEGACY_FEATURES
    with pytest.raises(ValueError, match="Unknown KIT39 feature version"):
        feature_names_for_version("weekly")
