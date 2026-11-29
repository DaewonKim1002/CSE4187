from collections import Counter

import pandas as pd
import pytest

from simulate.v4.simulator.cart_expiry import cart_expiry_period, expire_cart
from simulate.v4.simulator.raw_store import (
    RAW_COLUMNS, cart_at, load_raw_dataset, save_raw_dataset, validate_raw_dataset,
)


@pytest.fixture
def expiring_cart():
    start = pd.Timestamp("2024-01-01T00:00:00Z")
    actions = [(0, "cart", "A", 1), (0, "cart", "B", 1),
               (2, "cart", "A", 1), (4, "view", "A", None),
               (5, "purchase", None, None), (5, "cart", "B", 1)]
    prices = {"A": 100, "B": 200}
    events, sessions = [], []
    for number, (week, action, product, quantity) in enumerate(actions, 1):
        at = start + pd.Timedelta(weeks=week)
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
                    amount_unit="0.01", raw_schema_version=5, cart_expiry_weeks=4)
    return tables, metadata, start


@pytest.mark.parametrize("key", ["cart_expiry_weeks", "cart_expiry_days"])
@pytest.mark.parametrize("value", [0, -1, True, 4.0, "4"])
def test_expiry_period_rejects_invalid_metadata(key, value):
    with pytest.raises(ValueError, match=key):
        cart_expiry_period({key: value})


@pytest.mark.parametrize("days", [28, 30])
def test_expiry_metadata_rejects_both_units(days):
    with pytest.raises(ValueError, match="not both"):
        cart_expiry_period({"cart_expiry_weeks": 4, "cart_expiry_days": days})


def test_shared_expiry_has_exact_boundary_and_does_not_expire_unselected_sku():
    at = pd.Timestamp("2024-01-01T00:00:00Z")
    cart, added = Counter(A=2, B=1), {"A": at, "B": at + pd.Timedelta(weeks=1)}
    period = cart_expiry_period({"cart_expiry_weeks": 4})
    assert period == pd.Timedelta(days=28)
    deadline = at + period
    assert expire_cart(cart, added, deadline - pd.Timedelta(nanoseconds=1), period) == []
    assert expire_cart(cart, added, deadline, period) == ["A"]
    assert cart == {"B": 1} and added == {"B": at + pd.Timedelta(weeks=1)}
    assert cart_expiry_period({}) is None


def test_raw_expiry_refreshes_sku_and_replays_idle_cutoffs_and_same_time_prefix(expiring_cart, tmp_path):
    tables, metadata, start = expiring_cart
    validate_raw_dataset(tables, metadata)
    cutoff = start + pd.Timedelta(weeks=4)
    assert cart_at(tables, "u", cutoff, metadata=metadata) == {"A": 2}
    assert cart_at(tables, "u", cutoff) == {"A": 2, "B": 1}
    assert cart_at({**tables, "_metadata": metadata}, "u", cutoff) == {"A": 2}
    at = start + pd.Timedelta(weeks=5)
    assert cart_at(tables, "u", at, metadata=metadata) == {"A": 2}
    assert cart_at(tables, "u", at, before_event_id=6, metadata=metadata) == {}
    assert cart_at(tables, "u", at, before_event_id=7, metadata=metadata) == {"B": 1}
    path = tmp_path / "raw.sqlite"
    save_raw_dataset(path, tables, metadata)
    loaded, saved = load_raw_dataset(path)
    assert saved == metadata
    assert cart_at(loaded, "u", at + pd.Timedelta(weeks=4), metadata=saved) == {}
    assert not loaded["events"].event_type.eq("remove_from_cart").any()


def test_raw_validation_rejects_removal_of_already_expired_stock(expiring_cart):
    tables, metadata, _ = expiring_cart
    tables["events"].loc[3, ["event_type", "product_id", "quantity", "unit_price_minor"]] = [
        "remove_from_cart", "B", 1, 200]
    with pytest.raises(ValueError, match="cart quantity becomes negative"):
        validate_raw_dataset(tables, metadata)


def test_legacy_day_metadata_keeps_thirty_days_without_rounding_to_weeks(expiring_cart, tmp_path):
    tables, metadata, start = expiring_cart
    legacy = {key: value for key, value in metadata.items() if key != "cart_expiry_weeks"}
    legacy["cart_expiry_days"] = 30
    assert cart_expiry_period(legacy) == pd.Timedelta(days=30)
    assert cart_at(tables, "u", start + pd.Timedelta(weeks=4), metadata=legacy) == {"A": 2, "B": 1}
    assert cart_at(tables, "u", start + pd.Timedelta(days=30), metadata=legacy) == {"A": 2}
    path = tmp_path / "legacy.sqlite"
    save_raw_dataset(path, tables, legacy)
    loaded, saved = load_raw_dataset(path)
    assert saved == legacy and "cart_expiry_weeks" not in saved
    assert cart_at(loaded, "u", start + pd.Timedelta(weeks=4), metadata=saved) == {"A": 2, "B": 1}


def test_uplift_feature_and_dataset_replay_use_declared_expiry(expiring_cart):
    from uplift.common.features import build_dataset, build_features
    from uplift.common.raw import RawData
    tables, metadata, start = expiring_cart
    snapshot = pd.DataFrame({"customer_id": ["u"], "t0": [start + pd.Timedelta(weeks=4)]})
    row = build_features({**tables, "_metadata": metadata}, snapshot, start).loc["u"]
    assert tuple(row[["cart_qty_current", "cart_sku_current", "cart_gross_value_current"]]) == (2, 1, 200)
    assert row["cart_removes_per_nonpurchase_session_30d"] == 0
    assignments = snapshot.assign(treatment=0, assignment_probability=.5)
    raw = RawData(tables, assignments, start, start + pd.Timedelta(weeks=13), metadata)
    assert build_dataset(raw).iloc[0].cart_qty_current == 2
