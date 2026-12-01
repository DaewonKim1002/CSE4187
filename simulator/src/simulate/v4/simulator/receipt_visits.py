"""Receipt visits remain activity, but are excluded from return outcomes."""
from __future__ import annotations

RETENTION_SESSION_SCOPE = "sessions excluding coupons.received_session_id"


def receipt_session_ids(tables):
    """Exclude the referenced session even when receipt attaches to an open visit."""
    coupons = tables.get("coupons")
    if coupons is None or not len(coupons) or "received_session_id" not in coupons:
        return set()
    return set(coupons.received_session_id.dropna())


def return_sessions(tables):
    """Sessions that count as a return visit in retention/churn outcomes."""
    sessions = tables["sessions"]
    receipts = receipt_session_ids(tables)
    return sessions.loc[~sessions.session_id.isin(receipts)] if receipts else sessions
