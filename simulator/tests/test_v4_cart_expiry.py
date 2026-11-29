from collections import Counter

import pandas as pd
import pytest

from simulate.v4.simulator.cart_expiry import cart_expiry_days, expire_cart
from simulate.v4.simulator.raw_store import (
    RAW_COLUMNS, cart_at, load_raw_dataset, save_raw_dataset, validate_raw_dataset,
)


@pytest.fixture
def expiring_cart():
    start = pd.Timestamp("2024-01-01T00:00:00Z")
    actions = [(0, "cart", "A", 1), (0, "cart", "B", 1),
               (19, "cart", "A", 1), (31, "view", "A", None),
               (32, "purchase", None, None), (32, "cart", "B", 1)]
    prices = {"A": 100, "B": 200}
    events, sessions = [], []
    for number, (day, action, product, quantity) in enumerate(actions, 1):
        at = start + pd.Timedelta(days=day)
        session = f"s{number}"
        sessions.append(dict(session_id=session, customer_id="u", started_at=at, ended_at=at))
        events.append(dict(event_id=number, customer_id="u", session_id=session, event_at=at,
                           event_type=action, product_id=product, quantity=quantity,
                           unit_price_minor=prices.get(product)))
    records = {
        "customers": [dict(customer_id="u", signed_up_at=start)],
        "products": [dict(product_id=product, category_id="c", unit_price_minor=price)
                     for product, price in prices.items()],
        "sessions": sessions, "events": events,
        "orders": [dict(order_id="o", purchase_event_id=5, checkout_source="cart", coupon_id=None,
                        gross_minor=200, discount_minor=0, paid_minor=200)],
        "order_items": [dict(order_id="o", line_no=1, product_id="A", quantity=2, unit_price_minor=100)],
        "coupons": [],
    }
    tables = {name: pd.DataFrame(records[name], columns=columns) for name, columns in RAW_COLUMNS.items()}
    metadata = dict(dataset_id="expiry-fixture", seed=42, currency="SOURCE_UNSPECIFIED",
                    amount_unit="0.01", raw_schema_version=5, cart_expiry_days=30)
    return tables, metadata, start


@pytest.mark.parametrize("days", [0, -1, True, 30.0, "30"])
def test_expiry_days_rejects_invalid_metadata(days):
    with pytest.raises(ValueError, match="cart_expiry_days"):
        cart_expiry_days({"cart_expiry_days": days})


def test_shared_expiry_has_exact_boundary_and_does_not_expire_unselected_sku():
    at = pd.Timestamp("2024-01-01T00:00:00Z")
    cart, added = Counter(A=2, B=1), {"A": at, "B": at + pd.Timedelta(days=1)}
    deadline = at + pd.Timedelta(days=30)
    assert expire_cart(cart, added, deadline - pd.Timedelta(nanoseconds=1), 30) == []
    assert expire_cart(cart, added, deadline, 30) == ["A"]
    assert cart == {"B": 1} and added == {"B": at + pd.Timedelta(days=1)}
    assert cart_expiry_days({}) is None


def test_raw_expiry_refreshes_sku_and_replays_idle_cutoffs_and_same_time_prefix(expiring_cart, tmp_path):
    tables, metadata, start = expiring_cart
    validate_raw_dataset(tables, metadata)
    cutoff = start + pd.Timedelta(days=30)
    assert cart_at(tables, "u", cutoff, metadata=metadata) == {"A": 2}
    assert cart_at(tables, "u", cutoff) == {"A": 2, "B": 1}
    assert cart_at({**tables, "_metadata": metadata}, "u", cutoff) == {"A": 2}
    at = start + pd.Timedelta(days=32)
    assert cart_at(tables, "u", at, metadata=metadata) == {"A": 2}
    assert cart_at(tables, "u", at, before_event_id=6, metadata=metadata) == {}
    assert cart_at(tables, "u", at, before_event_id=7, metadata=metadata) == {"B": 1}
    path = tmp_path / "raw.sqlite"
    save_raw_dataset(path, tables, metadata)
    loaded, saved = load_raw_dataset(path)
    assert saved == metadata
    assert cart_at(loaded, "u", at + pd.Timedelta(days=30), metadata=saved) == {}
    assert not loaded["events"].event_type.eq("remove_from_cart").any()


def test_raw_validation_rejects_removal_of_already_expired_stock(expiring_cart):
    tables, metadata, _ = expiring_cart
    tables["events"].loc[3, ["event_type", "product_id", "quantity", "unit_price_minor"]] = [
        "remove_from_cart", "B", 1, 200]
    with pytest.raises(ValueError, match="cart quantity becomes negative"):
        validate_raw_dataset(tables, metadata)


def test_uplift_feature_and_dataset_replay_use_declared_expiry(expiring_cart):
    from uplift.common.features import build_dataset, build_features
    from uplift.common.raw import RawData
    tables, metadata, start = expiring_cart
    snapshot = pd.DataFrame({"customer_id": ["u"], "t0": [start + pd.Timedelta(days=31)]})
    row = build_features({**tables, "_metadata": metadata}, snapshot, start).loc["u"]
    assert tuple(row[["cart_qty_current", "cart_sku_current", "cart_gross_value_current"]]) == (2, 1, 200)
    assert row["cart_removes_per_nonpurchase_session_30d"] == 0
    assignments = snapshot.assign(treatment=0, assignment_probability=.5)
    raw = RawData(tables, assignments, start, start + pd.Timedelta(days=90), metadata)
    assert build_dataset(raw).iloc[0].cart_qty_current == 2
