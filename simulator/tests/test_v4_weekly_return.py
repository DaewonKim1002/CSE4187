"""Versioned four-week return inputs, labels and native online windows."""
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulate.v4.irl import fit_return as returning
from simulate.v4.simulator.main_campaign import MainCampaignEnv
from test_v4_main_campaign import factory
from test_v4_return_fit import ORIGIN, SEED, _ids, return_fit_events


CONTRACT = {"schema_version": 2, "horizon_weeks": 4, "horizon_days": 28}


def test_weekly_context_uses_four_and_previous_four_weeks_and_week_recencies():
    t0 = ORIGIN + pd.Timedelta(days=100)
    offsets = [-57, -56, -29, -28, -1, 0, 1]
    starts = [t0 + pd.Timedelta(days=day) for day in offsets]
    kinds = ["view", "cart", "purchase", "cart", "view", "purchase", "remove_from_cart"]
    events = [{"event_at": at, "event_type": kind, "session_id": str(index), "unit_price_minor": 100}
              for index, (at, kind) in enumerate(zip(starts, kinds))]
    weekly = returning.return_context(starts, events, t0, model=CONTRACT)
    legacy = returning.return_context(starts, events, t0)
    assert weekly["session_count_4w"] == 2 and weekly["session_count_previous4w"] == 2
    assert weekly["cart_count_4w"] == 1 and weekly["purchase_session_count_4w"] == 0
    assert weekly["remove_count_4w"] == 0
    assert weekly["visit_recency_weeks"] == pytest.approx(1 / 7)
    assert weekly["observed_tenure_weeks"] == pytest.approx(57 / 7)
    assert weekly["weeks_since_purchase"] == pytest.approx(29 / 7)
    assert legacy["session_count_30d"] == 3 and legacy["visit_recency_days"] == 1
    assert not set(returning.CONTEXT_NAMES[:8]) & set(weekly)
    assert returning.context_features(weekly)[0] == pytest.approx(np.log1p(1 / 7))
    assert returning.context_features(legacy)[0] == pytest.approx(np.log1p(1))


def test_weekly_labels_and_cold_start_exclude_day_28_but_legacy_includes_it():
    user = _ids(True, 1)[0]
    anchor = _ids(False, 1)[0]
    rows = pd.DataFrame([{"user_id": uid, "session": f"{uid}:{index}",
                         "at": ORIGIN + pd.Timedelta(days=day), "event_type": "view", "price_minor": 100}
        for uid, days in ((user, [0, 28, 56]), (anchor, [0, 149]))
        for index, day in enumerate(days)])
    cutoff = ORIGIN + pd.Timedelta(days=90)
    features, labels, observation = returning.build_panel(rows, SEED, cutoff_at=cutoff, horizon_weeks=4)
    _, legacy, old_observation = returning.build_panel(rows, SEED, cutoff_at=cutoff)
    first = labels.loc[labels.user_id.eq(user) & labels.as_of_at.eq(ORIGIN + pd.Timedelta(weeks=4))].iloc[0]
    # START exactly at the current anchor is eligible; the next START exactly at its end is not.
    assert first.returned == 1 and first.outcome_end_at == ORIGIN + pd.Timedelta(weeks=8)
    changed = rows.loc[~rows["at"].eq(ORIGIN + pd.Timedelta(weeks=4))].copy()
    _, boundary, _ = returning.build_panel(changed, SEED, cutoff_at=cutoff, horizon_weeks=4)
    same = boundary.loc[boundary.user_id.eq(user) & boundary.as_of_at.eq(first.as_of_at)].iloc[0]
    assert same.returned == 0  # Day 56 belongs to the next four-week window.
    assert legacy.loc[legacy.user_id.eq(user) & legacy.as_of_at.eq(ORIGIN + pd.Timedelta(days=30)), "returned"].iloc[0] == 1
    assert observation["cold_start_probability"] == 0. and old_observation["cold_start_probability"] == 1.
    assert labels.as_of_at.eq(cutoff).any()
    assert labels.outcome_end_at.sub(labels.as_of_at).eq(pd.Timedelta(weeks=4)).all()
    assert "eligible_active30d" not in labels
    assert features.shape[1] == len(returning.WEEKLY_FEATURE_NAMES) == 13


def test_weekly_model_refits_units_and_strict_labels_without_future_information(return_fit_events):
    cutoff = ORIGIN + pd.Timedelta(days=90)
    model = returning.fit_return(return_fit_events, cutoff_at=cutoff, horizon_weeks=4,
                                 available_actions=["view", "cart", "purchase"])
    assert model["schema_version"] == 2 and model["horizon_weeks"] == 4 and model["horizon_days"] == 28
    assert model["feature_names"] == returning.WEEKLY_FEATURE_NAMES
    assert model["context_names"] == returning.WEEKLY_CONTEXT_NAMES
    assert model["validation"]["fit_label_available_rule"] == "outcome_end_at < cutoff"
    assert model["validation"]["splits"]["time_holdout"]["records"] > 0
    rows, _, _ = returning.prepare_source(return_fit_events)
    _, labels, _ = returning.build_panel(rows, cutoff_at=cutoff, horizon_weeks=4)
    assert model["validation"]["splits"]["train"]["records"] == int((labels.train_user & labels.outcome_end_at.lt(cutoff)).sum())
    context = returning.return_context([ORIGIN], [], cutoff, model=model)
    expected = returning.return_probability(model, context)
    context["remove_count_4w"] = float("inf")
    assert returning.return_probability(model, context) == expected  # Source-unavailable action is not an observed zero.
    with pytest.raises(ValueError, match="same fitted time-unit"):
        returning.return_probability(model, returning.return_context([ORIGIN], [], cutoff))
    changed = return_fit_events.copy()
    changed.loc[pd.to_datetime(changed.event_time, utc=True).ge(cutoff), "event_type"] = "view"
    refitted = returning.fit_return(changed, cutoff_at=cutoff, horizon_weeks=4,
                                    available_actions=["view", "cart", "purchase"])
    for name in ("coef", "intercept", "scaler_mean", "scaler_scale", "feature_min", "feature_max", "cold_start_probability"):
        np.testing.assert_array_equal(refitted[name], model[name])


def test_online_native_window_uses_matching_four_week_assets(factory, tmp_path):
    native = factory(warmup_days=0, horizon_days=56)
    config = copy.deepcopy(native.config)
    settings = config["source_simulation"]
    model = copy.deepcopy(native.model)
    model["latent_shopping"]["return_activity"]["horizon_days"] = 28
    returns = {**native.return_model, **CONTRACT, "feature_names": returning.WEEKLY_FEATURE_NAMES}
    for key, value in (("model_path", model), ("return_model_path", returns),
                       ("visit_timing_model_path", {**native.timing_model, "horizon_days": 28})):
        path = tmp_path / f"weekly-{key}.json"
        path.write_text(json.dumps(value))
        settings[key] = str(path)
    env = MainCampaignEnv(config, warmup_days=0, min_history_days=0, horizon_days=56)
    env._reset_candidate(7, 0)
    assert env.activity_days == 28 and env._window["upper"] - env.origin == pd.Timedelta(weeks=4)
    env._run_until(env.origin + pd.Timedelta(weeks=4, seconds=1))
    assert env._window["lower"] == env.origin + pd.Timedelta(weeks=4)
    assert env._window["upper"] == env.origin + pd.Timedelta(weeks=8)
    assert env.records["_metadata"]["activity_window_weeks"] == 4
    assert env.records["_metadata"]["generation_window_days"] == 28
    assert env.records["_metadata"]["generation_time_spec"] == "native_4w_v1"
    mismatched = json.loads(Path(settings["visit_timing_model_path"]).read_text())
    mismatched["horizon_days"] = 30
    Path(settings["visit_timing_model_path"]).write_text(json.dumps(mismatched))
    with pytest.raises(ValueError, match="matching fitted"):
        MainCampaignEnv(config, warmup_days=0, min_history_days=0)
