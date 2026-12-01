import copy
import json
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulate.v4.features import build_features
from simulate.v4.simulator.cart_expiry import expire_cart
from simulate.v4.simulator.engine import EcommerceSimulator
from simulate.v4.simulator.raw_store import RAW_COLUMNS, cart_at, validate_raw_dataset
from simulate.v4.validation import audit_cart_sample
from test_v4_checkout_simulator import checkout_fixture, _customers
from test_v4_gaussian_simulator import gaussian_fixture
from test_v4_main_campaign import factory, oracle


def test_online_expiry_updates_idle_snapshots_without_customer_actions(factory, monkeypatch):
    from uplift.common.features import build_features as uplift_features

    def edit(model):
        model["catalog"].append(dict(product_id="B", category_id="b", unit_price_minor=2000))
    env = factory(edit=edit, warmup_days=0, horizon_days=90)
    env.cart_expiry_weeks = 4
    env.cart_expiry_period = pd.Timedelta(weeks=4)
    env._reset_candidate(17, 0)
    theta, component = env.theta.copy(), env.component
    monkeypatch.setattr(env, "_plan", lambda: None)
    start = env.now
    env._window = {"potential": [], "index": 0, "upper": env.episode_end}
    env._start_session(start, env.episode_end)
    for day, product in ((0, "A"), (0, "B"), (10, "A")):
        monkeypatch.setattr(env, "_item", lambda *args, selected=product: selected)
        env._active["planned"] = (start + pd.Timedelta(days=day), "cart", 0.)
        env._emit_action()
    env._close_session("causal_policy_end")
    event_count = len(env.records["events"])
    env._run_until(start + pd.Timedelta(weeks=4))
    assert dict(+env.state["cart"]) == {"A": 2}
    assert env.records["session_diagnostics"][-1]["cart_quantity_after"] == 3
    assert cart_at(env.tables, env.uid, env.now) == {"A": 2}
    kit = build_features(env.tables, as_of_at=env.now).iloc[0]
    peer = uplift_features(env.tables, pd.DataFrame({"customer_id": [env.uid], "t0": [env.now]})).iloc[0]
    for feature in ("cart_qty_current", "cart_sku_current", "cart_gross_value_current"):
        assert kit[feature] == peer[feature]
    oracle(env)
    assert audit_cart_sample(env.tables, env.now)["passed"]
    env._run_until(start + pd.Timedelta(days=10, weeks=4))
    assert not +env.state["cart"] and cart_at(env.tables, env.uid, env.now) == {}
    assert len(env.records["events"]) == event_count
    assert env.component == component
    np.testing.assert_array_equal(env.theta, theta)
    validate_raw_dataset({key: env.tables[key] for key in RAW_COLUMNS}, env.records["_metadata"])
    oracle(env)


def test_pending_remove_is_cancelled_if_stock_expires_before_emission(factory, monkeypatch):
    from simulate.v4.irl.return_state import make_model
    env = factory(warmup_days=0, horizon_days=90, eta=make_model(.4, .3))
    env.cart_expiry_weeks = 4
    env.cart_expiry_period = pd.Timedelta(weeks=4)
    env._reset_candidate(17, 0)
    monkeypatch.setattr(env, "_plan", lambda: None)
    start = env.now
    env._start_session(start, env.episode_end)
    env._active["planned"] = (start, "cart", 0.)
    env._emit_action()
    count = len(env.records["events"])
    env.state["return_state"].value_at(start + pd.Timedelta(days=15))
    env._active["planned"] = (start + pd.Timedelta(weeks=4), "remove", 4 * 7 * 86400.)
    env._emit_action()
    assert env._active is None and not +env.state["cart"]
    assert len(env.records["events"]) == count
    assert env.records["session_diagnostics"][-1]["termination_reason"] == "cart_expired_before_remove"
    validate_raw_dataset({key: env.tables[key] for key in RAW_COLUMNS}, env.records["_metadata"])


def test_offline_choices_and_saved_features_use_same_expiring_cart(checkout_fixture, monkeypatch):
    from simulate.v4.irl import fit_shopping

    config, _ = copy.deepcopy(checkout_fixture)
    config["source_simulation"]["cart_expiry_weeks"] = 4
    def policy(model, context):
        action = "cart" if context["session_decision_count"] == 1 else "view"
        return {name: float(name == action) for name in fit_shopping.ACTIONS}
    monkeypatch.setattr(fit_shopping, "choice_probabilities", policy)
    result = EcommerceSimulator(config).generate(months=6, seed=17, customers=_customers())
    tables = {**result.tables, "_metadata": result.metadata}
    validate_raw_dataset({key: tables[key] for key in RAW_COLUMNS}, result.metadata)
    expired_units = 0
    for uid, events in tables["events"].groupby("customer_id"):
        inventory, added = Counter(), {}
        for event in events.sort_values("event_id").itertuples(index=False):
            before = sum(inventory.values())
            expire_cart(inventory, added, event.event_at, pd.Timedelta(weeks=4))
            expired_units += before - sum(inventory.values())
            assert cart_at(tables, uid, event.event_at, event.event_id) == dict(+inventory)
            if event.event_type == "cart":
                inventory[event.product_id] += 1
                added[event.product_id] = event.event_at
    assert expired_units > 0
    assert not tables["events"].event_type.eq("remove_from_cart").any()
    assert audit_cart_sample(tables, pd.Timestamp(result.metadata["as_of_at"]))["passed"]
    build_features(tables, as_of_at=result.metadata["as_of_at"])


def test_offline_cancelled_remove_keeps_last_observed_session_clock(gaussian_fixture, monkeypatch):
    from simulate.v4.irl import fit_latent_shopping as latent
    from simulate.v4.irl import fit_return as returns
    from simulate.v4.irl import fit_visit_timing as timing

    config, _, _ = gaussian_fixture
    model_path = Path(config["source_simulation"]["model_path"])
    model = json.loads(model_path.read_text())
    for profile in model["profiles"]:
        profile["choice_gap_seconds"] = [1.]
    model_path.write_text(json.dumps(model))
    timing_path = model_path.with_name("timing.json")
    timing_path.write_text(json.dumps({"source": model["source"], "type": "expiry_boundary_fixture", "horizon_days": 30}))
    config["source_simulation"].update(cart_expiry_weeks=4, retention_mode="source",
                                        visit_timing_model_path=str(timing_path))
    t0 = pd.Timestamp("2024-02-04T15:00:00Z")
    expiry = pd.Timestamp("2024-02-08T00:00:00Z")
    regular_offset = (expiry - t0).total_seconds() - 1

    def policy(model, context, *args, **kwargs):
        if context["observed_session_number"] == 1:
            action = "cart" if context["session_decision_count"] == 0 else "end"
        else:
            action = ("view", "remove", "end")[min(context["session_decision_count"], 2)]
        return {name: float(name == action) for name in latent.ACTIONS}

    monkeypatch.setattr(latent, "policy", policy)
    monkeypatch.setattr(returns, "return_probability", lambda *args, **kwargs: 1.)
    monkeypatch.setattr(timing, "validate_model", lambda *args, **kwargs: None)
    monkeypatch.setattr(timing, "first_session_share", lambda *args, **kwargs: 1.)
    monkeypatch.setattr(timing, "sample_session_offsets", lambda model, key, entry, prior, rng:
                        ([86400.] if entry else [regular_offset], "expiry-boundary"))
    result = EcommerceSimulator(config).generate(n_customers=2, months=3, seed=17,
        customers=_customers(2), coupon_assignment={"mode": "none"})
    diagnostics = result.tables["session_diagnostics"]
    cancelled = diagnostics[diagnostics.termination_reason.eq("cart_expired_before_remove")]
    assert not cancelled.empty
    for row in cancelled.itertuples(index=False):
        events = result.tables["events"].query("session_id == @row.session_id")
        assert events.event_type.tolist() == ["view"]
        assert row.as_of_at == events.event_at.max() == expiry - pd.Timedelta(seconds=1)
        assert row.cart_quantity_after == 1
    tables = {**result.tables, "_metadata": result.metadata}
    assert all(cart_at(tables, uid, expiry) == {} for uid in _customers(2).customer_id)
    validate_raw_dataset({key: tables[key] for key in RAW_COLUMNS}, result.metadata)


@pytest.mark.parametrize("gap_weeks", [4, 5])
def test_offline_cancelled_remove_never_schedules_before_processed_expiry(checkout_fixture, monkeypatch, tmp_path, gap_weeks):
    from simulate.v4.irl import fit_shopping, fit_return

    config, model = copy.deepcopy(checkout_fixture)
    for profile in model["profiles"]:
        profile.update(session_first_action_counts={"cart": 1}, session_counts_active_30d=[2],
                       idle_gap_seconds=[1.], choice_gap_seconds=[gap_weeks * 7 * 86400.],
                       session_choice_lengths=[3])
    path = tmp_path / "expiry-clock.json"
    path.write_text(json.dumps(model))
    config["source_simulation"].update(model_path=str(path), cart_expiry_weeks=4, retention_mode="source")
    model_cart = {}

    def policy(model, context):
        model_cart[context["observed_session_number"]] = context["cart_total_quantity"]
        return {action: float(action == "remove") for action in (*fit_shopping.ACTIONS, "end")}

    monkeypatch.setattr(fit_shopping, "choice_probabilities", policy)
    monkeypatch.setattr(fit_return, "return_probability", lambda *args, **kwargs: 1.)
    customers = pd.DataFrame({"customer_id": ["u"], "signed_up_at": [pd.Timestamp("2024-01-01T00:00:00Z")]})
    result = EcommerceSimulator(config).generate(months=3, seed=17, customers=customers,
                                                coupon_assignment={"mode": "none"})
    tables = {**result.tables, "_metadata": result.metadata}
    sessions = tables["sessions"].sort_values("started_at").reset_index(drop=True)
    diagnostics = tables["session_diagnostics"]
    # The first prospective action falls outside its window. It must not move
    # the processing clock or suppress the next otherwise valid session.
    assert sessions.started_at.iloc[1] - sessions.started_at.iloc[0] == pd.Timedelta(seconds=1)
    cancelled = diagnostics[diagnostics.termination_reason.eq("cart_expired_before_remove")]
    assert cancelled.empty == (gap_weeks == 5)
    for row in sessions.itertuples(index=False):
        events = tables["events"].loc[tables["events"].session_id.eq(row.session_id)]
        assert row.ended_at == events.event_at.max()
        number = int(row.session_id.rsplit("S", 1)[1])
        observed = cart_at(tables, "u", events.event_at.max() + pd.Timedelta(nanoseconds=1))
        assert model_cart[number] == sum(observed.values())
    for row in cancelled.itertuples(index=False):
        later = sessions[sessions.started_at.gt(row.as_of_at)]
        if not later.empty:
            assert later.started_at.iloc[0] >= row.as_of_at + pd.Timedelta(weeks=gap_weeks)
    validate_raw_dataset({key: tables[key] for key in RAW_COLUMNS}, result.metadata)
