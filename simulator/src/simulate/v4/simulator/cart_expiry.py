"""Deterministic SKU expiry, separate from observed customer removals."""
from numbers import Integral

import pandas as pd


def cart_expiry_period(metadata):
    """Read week-based expiry, preserving the exact period in older day metadata."""
    weeks, days = metadata.get("cart_expiry_weeks"), metadata.get("cart_expiry_days")
    if weeks is not None and days is not None:
        raise ValueError("cart expiry metadata must declare weeks or legacy days, not both")
    key = "cart_expiry_weeks" if weeks is not None else "cart_expiry_days"
    value = metadata.get(key)
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, Integral) or value <= 0:
        raise ValueError(f"{key} must be a positive integer or null")
    return pd.Timedelta(weeks=value) if weeks is not None else pd.Timedelta(days=value)


def expire_cart(cart, last_added, at, period):
    """Drop a SKU's held units when its most recent addition reaches the TTL."""
    expired = []
    if period is None:
        return expired
    if type(last_added) is dict and not last_added and type(at) is pd.Timestamp:
        return expired  # no tracked SKU: the cutoff below has nothing to expire
    cutoff = at - period
    for product, added_at in list(last_added.items()):
        if cart.get(product, 0) <= 0:
            last_added.pop(product)
        elif added_at <= cutoff:
            cart.pop(product)
            last_added.pop(product)
            expired.append(product)
    return expired
