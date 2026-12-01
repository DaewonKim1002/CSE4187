"""Coupon accounting events use purchased units without another shopping action."""
import json
import sqlite3
from pathlib import Path

import pandas as pd
import pytest

from test_v4_checkout_simulator import checkout_fixture
from test_v4_tianchi_coupon_simulator import _config, _run
from simulate.v4.simulator.raw_store import RAW_COLUMNS, validate_raw_dataset
from simulate.v4.simulator.coupon_receipt import expected_coupon_orders


@pytest.mark.parametrize("a_price,target,line,gross", [(105, "B", 2, 1025), (250, "A", 1, 1750)])
def test_usage_links_purchase_and_selects_highest_unit_with_stable_tie(
        checkout_fixture, tmp_path, a_price, target, line, gross):
    config = _config(checkout_fixture, tmp_path / "fixture", first_action="purchase")
    model_path = Path(config["source_simulation"]["model_path"])
    model = json.loads(model_path.read_text())
    for product in model["catalog"]:
        if product["product_id"] == "A":
            product["unit_price_minor"] = a_price
    templates = [{"items": [{"product_id": "A", "quantity": 5}, {"product_id": "B", "quantity": 2}],
                  "observed_count": 1}]
    for profile in model["profiles"]:
        profile["checkout_templates"] = templates
    for group in model["home_groups"].values():
        group["checkout_templates"] = templates
    model["distributions"]["checkout_templates"] = templates
    model_path.write_text(json.dumps(model))
    result = _run(config)
    tables = result.tables
    usage = tables["events"].loc[tables["events"].event_type.eq("coupon_usage")]
    assert not usage.empty and usage.coupon_id.is_unique
    assert len(usage) == tables["orders"].coupon_id.notna().sum()
    assert usage.product_id.eq(target).all() and usage.order_line_no.eq(line).all()
    assert usage.quantity.eq(1).all() and usage.unit_price_minor.eq(250).all()
    assert usage.discount_minor.eq(25).all()  # One unit, even when the purchased quantity is two or five.
    assert tables["events"].loc[tables["events"].event_type.ne("coupon_usage"),
                                ["related_purchase_event_id", "coupon_id", "order_line_no", "discount_minor"]].isna().all().all()
    purchases = tables["events"].set_index("event_id")
    orders = tables["orders"].set_index("purchase_event_id")
    treated = set(tables["treatments"].loc[tables["treatments"].treatment.eq(1), "customer_id"])
    for event in usage.itertuples(index=False):
        purchase = purchases.loc[event.related_purchase_event_id]
        order = orders.loc[event.related_purchase_event_id]
        assert event.customer_id in treated
        assert purchase.event_type == "purchase" and event.event_id > event.related_purchase_event_id
        assert (event.customer_id, event.session_id, event.event_at) == (
            purchase.customer_id, purchase.session_id, purchase.event_at)
        assert order.coupon_id == event.coupon_id and order.gross_minor == gross
        assert order.discount_minor == 25 and order.paid_minor == gross - 25
    assert result.metadata["event_types"] == ["view", "cart", "remove_from_cart", "purchase", "coupon_usage", "review"]
    assert result.metadata["coupon_application"]["source"].startswith("explicit user-requested")
    validate_raw_dataset({name: tables[name] for name in RAW_COLUMNS}, result.metadata)
    output = tmp_path / "saved"
    result.save(output)
    with sqlite3.connect(output / "raw.sqlite") as db:
        assert db.execute("PRAGMA user_version").fetchone()[0] == 6
        assert db.execute("SELECT COUNT(*) FROM events WHERE event_type='coupon_usage'").fetchone()[0] == len(usage)
        assert db.execute("SELECT COUNT(*) FROM events u JOIN orders o ON o.purchase_event_id=u.related_purchase_event_id "
                          "WHERE u.event_type='coupon_usage' AND u.discount_minor=o.discount_minor "
                          "AND u.coupon_id=o.coupon_id").fetchone()[0] == len(usage)


def test_auto_application_uses_first_eligible_order_once_even_with_zero_source_takeup(checkout_fixture, tmp_path):
    result = _run(_config(checkout_fixture, tmp_path, redeemed=0, first_action="purchase", sessions=31))
    tables = result.tables
    purchases = tables["events"].loc[tables["events"].event_type.eq("purchase")]
    starts = dict(zip(tables["sessions"].session_id, tables["sessions"].started_at))
    expected = expected_coupon_orders(tables["coupons"].to_dict("records"), purchases.to_dict("records"), result.metadata, starts)
    orders = tables["orders"].set_index("purchase_event_id")
    assert any(coupon is not None for coupon in expected.values())
    for event_id, coupon in expected.items():
        actual = orders.loc[event_id, "coupon_id"]
        assert (pd.isna(actual) if coupon is None else actual == coupon)
    treated = tables["coupon_response_diagnostics"].query("treatment == 1")
    assert treated.response_probability.eq(1.).all() and treated.response_uniform.isna().all()
    assert treated.source_delay_days.isna().all()
    validate_raw_dataset({name: tables[name] for name in RAW_COLUMNS}, result.metadata)
    # Remove the first discount consistently: ordinary money checks still pass,
    # but the automatic first-eligible-order policy must reject the ledger.
    used = orders.loc[orders.coupon_id.notna()].iloc[0]
    mutated = {name: tables[name].copy(deep=True) for name in RAW_COLUMNS}
    mask = mutated["orders"].order_id.eq(used.order_id)
    mutated["orders"].loc[mask, "coupon_id"] = None
    mutated["orders"].loc[mask, "discount_minor"] = 0
    mutated["orders"].loc[mask, "paid_minor"] = used.gross_minor
    mutated["events"] = mutated["events"].loc[~mutated["events"].coupon_id.eq(used.coupon_id)]
    with pytest.raises(ValueError, match="automatically applied to the first eligible"):
        validate_raw_dataset(mutated, result.metadata)


def test_auto_application_respects_receipt_expiry_and_fifo():
    at = pd.Timestamp("2024-01-01T00:00:00Z")
    coupons = [{"coupon_id": f"c{i}", "customer_id": "u", "sent_at": at,
                "expires_at": at + pd.Timedelta(weeks=4)} for i in (1, 2)]
    purchases = [{"event_id": i, "customer_id": "u", "event_at": clock} for i, clock in enumerate(
        [at-pd.Timedelta(seconds=1), at, at+pd.Timedelta(seconds=1), at+pd.Timedelta(weeks=4)], 1)]
    assert expected_coupon_orders(coupons, purchases, {}) == {1: None, 2: "c1", 3: "c2", 4: None}
