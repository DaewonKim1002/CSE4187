"""Return outcomes count every visit.

Under the next-visit receipt rule a coupon is claimed on a natural or coupon-induced
visit, so that visit is a real return and stays in retention outcomes.
"""
from __future__ import annotations

RETENTION_SESSION_SCOPE = "all sessions; coupons are claimed on the next natural or coupon-induced visit"


def receipt_session_ids(tables):
    coupons = tables.get("coupons")
    if coupons is None or not len(coupons) or "received_session_id" not in coupons:
        return set()
    return set(coupons.received_session_id.dropna())


def return_sessions(tables):
    """Sessions that count as a return visit in retention/churn outcomes."""
    return tables["sessions"]
