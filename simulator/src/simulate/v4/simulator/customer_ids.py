"""Public cohort identifiers, applied only after simulation and RNG draws finish."""
import json
import re

from .coupon_assignment import assign_coupons


_ID_FIELDS = {"customer_id", "user_id", "session_id", "last_session_id", "received_session_id", "order_id",
              "coupon_id", "snapshot_id", "contact_id", "customer_ids", "censored_session_ids"}
_JSON_FIELDS = {"first_checkout_trace", "first_planned_context"}


def validate_customer_id_prefix(prefix, customers=None):
    if prefix is None:
        return
    if (not isinstance(prefix, str) or len(prefix) > 32
            or re.fullmatch(r"[A-Z][A-Z0-9]*(-[A-Z0-9]+)*", prefix) is None):
        raise ValueError("customer_id_prefix must match ^[A-Z][A-Z0-9]*(-[A-Z0-9]+)*$ and be at most 32 characters")
    if customers is not None:
        raise ValueError("customer_id_prefix cannot be combined with --customers; supplied customer IDs are user-owned")


def internal_customer_id(customer_id, prefix):
    """Restore an RNG key or explicit assignment selector from its public ID."""
    if prefix is None:
        return customer_id
    match = re.fullmatch(re.escape(prefix) + r"-([0-9]{7,})", customer_id)
    if match is None or match[1] != f"{int(match[1]):07d}":
        raise ValueError(f"coupon customer IDs must use the public {prefix}-0000001 scheme")
    return "U" + match[1]


def relabel_customer_ids(tables, metadata, prefix):
    """Relabel customer-bearing fields without touching source/product IDs or RNG state."""
    if prefix is None:
        return tables, metadata
    mapping = {uid: f"{prefix}-{uid[1:]}" for uid in tables["customers"].customer_id}

    def relabel(value, field=None):
        if isinstance(value, dict):
            return {key: relabel(item, key) for key, item in value.items()}
        if isinstance(value, list):
            return [relabel(item, field) for item in value]
        if isinstance(value, str) and field in _ID_FIELDS:
            uid, separator, suffix = value.partition(":")
            return mapping.get(uid, uid) + separator + suffix
        if isinstance(value, str) and field in _JSON_FIELDS:
            decoded = json.loads(value)
            replaced = relabel(decoded)
            return json.dumps(replaced, allow_nan=False) if replaced != decoded else value
        return value

    for frame in tables.values():
        for column in frame.columns.intersection(_ID_FIELDS | _JSON_FIELDS):
            frame[column] = frame[column].map(lambda value: relabel(value, column))
        frame.attrs = relabel(frame.attrs)
    metadata = relabel(metadata)
    assignments = tables["treatments"]
    _, _, metadata["coupon_assignment"] = assign_coupons(
        assignments.customer_id, metadata["coupon_assignment"]["spec"],
        seed=metadata["seed"], legacy=assignments.treatment.to_numpy())
    return tables, metadata
