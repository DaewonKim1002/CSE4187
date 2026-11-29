"""Deterministic SKU expiry, separate from observed customer removals."""
from numbers import Integral

import pandas as pd


def cart_expiry_days(metadata):
    days = metadata.get("cart_expiry_days")
    if days is not None and (isinstance(days, bool) or not isinstance(days, Integral) or days <= 0):
        raise ValueError("cart_expiry_days must be a positive integer or null")
    return days


def expire_cart(cart, last_added, at, days):
    """Drop a SKU's held units when its most recent addition reaches the TTL."""
    expired = []
    if days is None:
        return expired
    cutoff = at - pd.Timedelta(days=days)
    for product, added_at in list(last_added.items()):
        if cart.get(product, 0) <= 0:
            last_added.pop(product)
        elif added_at <= cutoff:
            cart.pop(product)
            last_added.pop(product)
            expired.append(product)
    return expired
