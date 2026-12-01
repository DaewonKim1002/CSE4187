"""Coupon receipt clocks: a sent coupon is claimed on the customer's next visit."""
import hashlib
import json

import numpy as np
import pandas as pd

RECEIPT_CONTRACT = "next_visit_v1"
# Comparisons treat an unclaimed coupon as received after every observable clock.
NEVER = pd.Timestamp.max.tz_localize("UTC")


def recorded_receipt_at(coupon, metadata, session_starts=None):
    """Claim time for one raw coupon row.

    next_visit_v1: start of ``received_session_id`` (NEVER when unclaimed).
    Earlier contracts received at sending.
    """
    if metadata.get("coupon_receipt_contract") != RECEIPT_CONTRACT:
        return pd.Timestamp(coupon["sent_at"])
    sid = coupon.get("received_session_id")
    if sid is None or (not isinstance(sid, str) and pd.isna(sid)):
        return NEVER
    if session_starts is None or sid not in session_starts:
        raise ValueError("coupon receipt requires its received session start")
    return pd.Timestamp(session_starts[sid]).tz_convert("UTC")


def expected_coupon_orders(coupons, purchases, metadata, session_starts=None):
    """Replay the declared FIFO, single-use auto-application policy from raw rows."""
    receipts = sorted(coupons, key=lambda row: (row["sent_at"], row["coupon_id"]))
    clocks = {row["coupon_id"]: recorded_receipt_at(row, metadata, session_starts) for row in receipts}
    used, expected = set(), {}
    for purchase in sorted(purchases, key=lambda row: (row["event_at"], row["event_id"])):
        eligible = next((row for row in receipts if row["customer_id"] == purchase["customer_id"]
            and row["coupon_id"] not in used
            and clocks[row["coupon_id"]] <= purchase["event_at"] < row["expires_at"]), None)
        coupon_id = eligible["coupon_id"] if eligible is not None else None
        expected[purchase["event_id"]] = coupon_id
        if coupon_id is not None:
            used.add(coupon_id)
    return expected


# Sure-thing and persuadable customers always visit to use a sent coupon (user assumption).
MUST_VISIT_TYPES = frozenset({"ST", "P"})


def receipt_hour_probabilities(timing, shopping):
    """Session-weighted UTC START hours from the fitted regular timing bank."""
    counts = np.zeros(24)
    bank = (timing or {}).get("regular_pool")
    if bank:
        anchor = timing.get("regular_anchor_hour_utc", 15)
        for offsets, frequency in zip(bank["offsets_seconds"], bank["frequencies"]):
            for offset in offsets:
                counts[(anchor + int(offset // 3600)) % 24] += frequency
    else:
        hours = shopping.get("distributions", {}).get("session_start_hours", [])
        if not hours:
            hours = [hour for group in shopping.get("home_groups", {}).values()
                     for hour in group.get("session_start_hours", [])]
        for hour in hours:
            counts[int(hour)] += 1
    if not np.isfinite(counts).all() or (counts < 0).any() or counts.sum() <= 0:
        raise ValueError("coupon visit timing requires fitted session START hours")
    return counts / counts.sum()


def receipt_at(seed, customer_id, sent_at, hour_probabilities):
    """Day-0 clock of the coupon visit, on an isolated per-customer stream."""
    key = json.dumps([seed, customer_id, "coupon_receipt_time"]).encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    hour = int(rng.choice(24, p=hour_probabilities))
    seconds = hour * 3600 + float(rng.random()) * 3600
    sent = pd.Timestamp(sent_at).tz_convert("UTC")
    delay = (seconds - (sent - sent.normalize()).total_seconds()) % 86400
    return sent + pd.Timedelta(seconds=delay)
