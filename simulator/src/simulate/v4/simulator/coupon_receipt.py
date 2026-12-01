"""Receipt clocks reuse fitted session START hours, on an isolated random stream."""
import hashlib
import json

import numpy as np
import pandas as pd


def receipt_hour_probabilities(timing, shopping):
    """Session-weighted UTC hours from the existing fitted regular timing bank."""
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
        raise ValueError("coupon receipt timing requires fitted session START hours")
    return counts / counts.sum()


def receipt_at(seed, customer_id, sent_at, hour_probabilities):
    key = json.dumps([seed, customer_id, "coupon_receipt_time"]).encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "big"))
    hour = int(rng.choice(24, p=hour_probabilities))
    seconds = hour * 3600 + float(rng.random()) * 3600
    sent = pd.Timestamp(sent_at).tz_convert("UTC")
    delay = (seconds - (sent - sent.normalize()).total_seconds()) % 86400
    return sent + pd.Timedelta(seconds=delay)


def recorded_receipt_at(coupon, metadata):
    """Reproduce a new receipt clock; legacy datasets received at sending."""
    from .customer_ids import internal_customer_id
    recorded = (metadata.get("coupon_receipt_at") or {}).get(coupon["coupon_id"])
    if recorded is not None:
        # Per-customer environments (campaign exports) record their receipt clocks.
        received = pd.Timestamp(recorded)
        if received.tzinfo is None or not pd.Timestamp(coupon["sent_at"]) <= received < pd.Timestamp(coupon["sent_at"]) + pd.Timedelta(days=1):
            raise ValueError("recorded coupon receipt must be aware and within the first day after sending")
        return received.tz_convert("UTC")
    timing = metadata.get("coupon_receipt_timing")
    if timing is None:
        return pd.Timestamp(coupon["sent_at"])
    if timing.get("policy") != "fitted_start_hour_within_first_day_v1":
        raise ValueError("unsupported coupon receipt timing policy")
    probabilities = np.asarray(timing.get("hour_probabilities_utc"), dtype=float)
    if (probabilities.shape != (24,) or not np.isfinite(probabilities).all() or
            (probabilities < 0).any() or not np.isclose(probabilities.sum(), 1., atol=1e-12, rtol=0)):
        raise ValueError("coupon receipt hours must be 24 normalized probabilities")
    uid = internal_customer_id(coupon["customer_id"], metadata.get("customer_id_prefix"))
    return receipt_at(metadata["seed"], uid, coupon["sent_at"], probabilities)


def expected_coupon_orders(coupons, purchases, metadata):
    """Replay the declared FIFO, single-use auto-application policy from raw rows."""
    receipts = sorted(coupons, key=lambda row: (row["sent_at"], row["coupon_id"]))
    clocks = {row["coupon_id"]: recorded_receipt_at(row, metadata) for row in receipts}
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
