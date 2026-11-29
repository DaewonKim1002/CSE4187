import copy
from collections import Counter

import numpy as np
import pandas as pd

from simulate.v4.features import build_features
from simulate.v4.simulator.cart_expiry import expire_cart
from simulate.v4.simulator.engine import EcommerceSimulator
from simulate.v4.simulator.raw_store import RAW_COLUMNS, cart_at, validate_raw_dataset
from simulate.v4.validation import audit_cart_sample
from test_v4_checkout_simulator import checkout_fixture, _customers
from test_v4_main_campaign import factory, oracle


def test_online_expiry_updates_idle_snapshots_without_customer_actions(factory, monkeypatch):
    from uplift.common.features import build_features as uplift_features

    def edit(model):
        model["catalog"].append(dict(product_id="B", category_id="b", unit_price_minor=2000))
    env = factory(edit=edit, warmup_days=0, horizon_days=90)
    env.cart_expiry_days = 30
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
    env._run_until(start + pd.Timedelta(days=30))
    assert dict(+env.state["cart"]) == {"A": 2}
    assert env.records["session_diagnostics"][-1]["cart_quantity_after"] == 3
    assert cart_at(env.tables, env.uid, env.now) == {"A": 2}
    kit = build_features(env.tables, as_of_at=env.now).iloc[0]
    peer = uplift_features(env.tables, pd.DataFrame({"customer_id": [env.uid], "t0": [env.now]})).iloc[0]
    for feature in ("cart_qty_current", "cart_sku_current", "cart_gross_value_current"):
        assert kit[feature] == peer[feature]
    oracle(env)
    assert audit_cart_sample(env.tables, env.now)["passed"]
    env._run_until(start + pd.Timedelta(days=40))
    assert not +env.state["cart"] and cart_at(env.tables, env.uid, env.now) == {}
    assert len(env.records["events"]) == event_count
    assert env.component == component
    np.testing.assert_array_equal(env.theta, theta)
    validate_raw_dataset({key: env.tables[key] for key in RAW_COLUMNS}, env.records["_metadata"])
    oracle(env)


def test_pending_remove_is_cancelled_if_stock_expires_before_emission(factory, monkeypatch):
    from simulate.v4.irl.return_state import make_model
    env = factory(warmup_days=0, horizon_days=90, eta=make_model(.4, .3))
    env.cart_expiry_days = 30
    env._reset_candidate(17, 0)
    monkeypatch.setattr(env, "_plan", lambda: None)
    start = env.now
    env._start_session(start, env.episode_end)
    env._active["planned"] = (start, "cart", 0.)
    env._emit_action()
    count = len(env.records["events"])
    env.state["return_state"].value_at(start + pd.Timedelta(days=15))
    env._active["planned"] = (start + pd.Timedelta(days=30), "remove", 30 * 86400.)
    env._emit_action()
    assert env._active is None and not +env.state["cart"]
    assert len(env.records["events"]) == count
    assert env.records["session_diagnostics"][-1]["termination_reason"] == "cart_expired_before_remove"
    validate_raw_dataset({key: env.tables[key] for key in RAW_COLUMNS}, env.records["_metadata"])


def test_offline_choices_and_saved_features_use_same_expiring_cart(checkout_fixture, monkeypatch):
    from simulate.v4.irl import fit_shopping

    config, _ = copy.deepcopy(checkout_fixture)
    config["source_simulation"]["cart_expiry_days"] = 30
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
            expire_cart(inventory, added, event.event_at, 30)
            expired_units += before - sum(inventory.values())
            assert cart_at(tables, uid, event.event_at, event.event_id) == dict(+inventory)
            if event.event_type == "cart":
                inventory[event.product_id] += 1
                added[event.product_id] = event.event_at
    assert expired_units > 0
    assert not tables["events"].event_type.eq("remove_from_cart").any()
    assert audit_cart_sample(tables, pd.Timestamp(result.metadata["as_of_at"]))["passed"]
    build_features(tables, as_of_at=result.metadata["as_of_at"])
