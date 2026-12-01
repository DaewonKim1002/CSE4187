"""Verified train-only Tianchi events with redeemed coupon receipts restored."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import re
from pathlib import Path
import subprocess

import pandas as pd


_COUPON_EFFECT_V4_HOLDOUT = object()
_V4_OUTPUT = Path(__file__).resolve().parents[3] / "artifacts/coupon_effect_v4_20261201"


def _require_holdout_authorization(token):
    """The sealed range is available only after the v4 stage reserves its one opening."""
    if token is not _COUPON_EFFECT_V4_HOLDOUT:
        raise ValueError("sealed user range requires the coupon-effect v4 holdout stage")
    marker_path = _V4_OUTPUT / "holdout_opened.json"
    if not marker_path.is_file():
        raise ValueError("sealed user range requires a frozen, opened v4 holdout stage")
    spec = importlib.util.spec_from_file_location(
        "_coupon_effect_v4_stage_guard", _V4_OUTPUT.parents[1] / "scripts/calibrate_coupon_effect_v4.py")
    stage = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(stage)
    frozen = stage.verify_frozen(_V4_OUTPUT)
    marker = json.loads(marker_path.read_text())
    if (marker.get("protocol_sha256") != frozen["protocol_sha256"]
            or marker.get("candidate_sha256") != frozen["candidate_sha256"]
            or (_V4_OUTPUT / "holdout_report.json").exists()):
        raise ValueError("sealed user range is not authorized for this holdout stage")


def _assert_holdout_users(users, token):
    _require_holdout_authorization(token)
    if any(not 153 <= hashlib.sha256(f"193:{int(uid)}".encode()).digest()[0] < 205
           for uid in pd.unique(users)):
        raise ValueError("sealed user range must contain only bytes 153 through 204")


def file_sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as source:
        for block in iter(lambda: source.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def is_train_user(uid):
    return hashlib.sha256(f"193:{int(uid)}".encode()).digest()[0] < 153


def read_tianchi_events(path, expected_sha256, chunksize=250_000, *,
                        user_byte_range=None, _holdout_token=None):
    """Verify first, then split users before parsing any behavioral outcome dates.

    Internal user IDs are canonical strings; callers must hash them before saving.
    Raw duplicate rows are retained because Tianchi has no unique event identifier.
    """
    holdout = user_byte_range is not None
    if holdout:
        if user_byte_range != (153, 205):
            raise ValueError("only the sealed user range (153, 205) can be requested")
        _require_holdout_authorization(_holdout_token)
    elif _holdout_token is not None:
        raise ValueError("holdout authorization requires the sealed user range")
    path = Path(path)
    before = path.stat()
    actual_sha256 = file_sha256(path)
    if actual_sha256 != expected_sha256:
        raise ValueError(f"raw Tianchi SHA256 mismatch: {actual_sha256}")
    behavior_parts, receipt_parts = [], []
    train_cache, user_strings = {}, {}
    raw_rows = train_rows = 0
    actions = {str(action): 0 for action in (0, 1, 2)}
    columns = ["User_id", "Action", "Coupon_id", "Date_received", "Date"]
    reader = pd.read_csv(
        path, usecols=columns, chunksize=chunksize,
        dtype={"User_id": "int64", "Action": "int8", "Coupon_id": "string",
               "Date_received": "string", "Date": "string"},
    )
    for chunk in reader:
        raw_rows += len(chunk)
        for uid in chunk.User_id.unique():
            if uid not in train_cache:
                train_cache[uid] = (153 <= hashlib.sha256(f"193:{int(uid)}".encode()).digest()[0] < 205
                                    if holdout else is_train_user(uid))
                if train_cache[uid]:
                    user_strings[uid] = str(uid)
        chunk = chunk.loc[chunk.User_id.map(train_cache.__getitem__)].copy()
        train_rows += len(chunk)
        if chunk.empty:
            continue
        if not chunk.Action.isin([0, 1, 2]).all():
            raise ValueError("unknown train-user Tianchi action")
        for action in actions:
            actions[action] += int(chunk.Action.eq(int(action)).sum())
        users = chunk.User_id.map(user_strings.__getitem__)
        behavior_mask = chunk.Action.isin([0, 1])
        dates = pd.to_datetime(chunk.loc[behavior_mask, "Date"], format="%Y%m%d", utc=True)
        if dates.isna().any():
            raise ValueError("train-user click/purchase lacks Date")
        behavior_parts.append(pd.DataFrame({
            "user_id": users.loc[behavior_mask], "at": dates,
            "action": chunk.loc[behavior_mask, "Action"].map({0: "view", 1: "purchase"}),
            "action_code": chunk.loc[behavior_mask, "Action"],
        }))
        # pandas converts the literal 'null' to NA, so string comparisons lose receipts.
        receipt_mask = chunk.Date_received.notna()
        if not chunk.loc[receipt_mask, "Action"].isin([1, 2]).all():
            raise ValueError("unexpected receipt-bearing Tianchi action")
        received = pd.to_datetime(chunk.loc[receipt_mask, "Date_received"], format="%Y%m%d", utc=True)
        receipt_parts.append(pd.DataFrame({
            "user_id": users.loc[receipt_mask], "at": received,
            "redeemed": chunk.loc[receipt_mask, "Action"].eq(1),
            "coupon_id": chunk.loc[receipt_mask, "Coupon_id"],
            "old_receipt": chunk.loc[receipt_mask, "Action"].eq(2),
        }))
    after = path.stat()
    if (before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns):
        raise ValueError("raw Tianchi file changed during extraction")
    behavior = (pd.concat(behavior_parts, ignore_index=True) if behavior_parts else
                pd.DataFrame({"user_id": pd.Series(dtype="object"),
                              "at": pd.Series(dtype="datetime64[ns, UTC]"),
                              "action": pd.Series(dtype="object"),
                              "action_code": pd.Series(dtype="int8")}))
    receipts = (pd.concat(receipt_parts, ignore_index=True) if receipt_parts else
                pd.DataFrame({"user_id": pd.Series(dtype="object"),
                              "at": pd.Series(dtype="datetime64[ns, UTC]"),
                              "redeemed": pd.Series(dtype="bool"),
                              "coupon_id": pd.Series(dtype="string"),
                              "old_receipt": pd.Series(dtype="bool")}))
    def coverage(frame):
        return {"minimum": str(frame["at"].min()) if len(frame) else None,
                "maximum": str(frame["at"].max()) if len(frame) else None}
    audit = {
        "raw_sha256": actual_sha256, "raw_rows": raw_rows,
        "train_rows": train_rows, "excluded_rows": raw_rows - train_rows,
        "raw_users": len(train_cache), "train_users": sum(train_cache.values()),
        "excluded_users": len(train_cache) - sum(train_cache.values()),
        "train_action_counts": actions, "behavior_events": len(behavior),
        "corrected_receipt_events": len(receipts),
        "redeemed_receipt_events": int(receipts.redeemed.sum()),
        "old_receipt_events": int(receipts.old_receipt.sum()),
        "behavior_coverage": coverage(behavior), "receipt_coverage": coverage(receipts),
        "split": "sha256('193:' + str(int(User_id))).digest()[0] < 153 before date/outcome construction",
        "duplicates": "Raw rows preserved; no event ID permits deduplication.",
    }
    if holdout:
        _assert_holdout_users(behavior.user_id, _holdout_token)
        _assert_holdout_users(receipts.user_id, _holdout_token)
        for key in ("train_rows", "train_users", "train_action_counts"):
            audit[key.replace("train_", "selected_")] = audit.pop(key)
        audit["split"] = "153 <= sha256('193:' + str(int(User_id))).digest()[0] < 205 before date/outcome construction"
        audit["user_byte_range"] = [153, 205]
    return behavior, receipts, audit


def list_action2_receipt_calls(root):
    """Report direct legacy Action-2 receipt predicates in src/ and scripts/."""
    root = Path(root)
    pattern = r"(?:\.(?:Action|action_code)|\[['\"](?:Action|action_code)['\"]\])\s*(?:\.eq\(\s*2\s*\)|==\s*2\b)"
    regex = re.compile(pattern)
    result = []
    for folder in ("src", "scripts"):
        for path in sorted((root / folder).rglob("*.py")):
            relative = path.relative_to(root).as_posix()
            if relative == "src/analysis/uplift/tianchi_events.py":
                continue
            for number, source in enumerate(path.read_text(errors="replace").splitlines(), 1):
                if regex.search(source):
                    result.append({"path": relative, "line": number, "text": source.strip()})
    return result
