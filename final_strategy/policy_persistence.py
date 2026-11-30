"""Save a selected policy's reusable rules as versioned JSON."""
from dataclasses import asdict, fields
from decimal import Decimal, InvalidOperation
import json
from pathlib import Path

import numpy as np

from .budget import _decimal
from .policy_search import PolicyCandidate, _json_value, _restore_policy_candidate
from .retention_strategy import SegmentPolicy, _duration
from .segmentation import SegmentationConfig
from .validation import InputValidationError


_FORMAT_VERSION = 1
_NUMPY_FLOATS = {kind.__name__: kind for kind in (np.float16, np.float32, np.float64, np.longdouble)}


def _require_fields(value, names, label):
    if not isinstance(value, dict) or set(value) != set(names):
        raise InputValidationError(f"policy persistence: invalid {label} fields")


def _unique_fields(pairs):
    value = dict(pairs)
    if len(value) != len(pairs):
        raise InputValidationError("policy persistence: duplicate JSON field")
    return value


def _restore_scalar(value):
    if not isinstance(value, dict):
        return value
    _require_fields(value, ("dtype", "value"), "NumPy threshold")
    kind, number = value["dtype"], value["value"]
    if not isinstance(kind, str) or kind not in _NUMPY_FLOATS or not isinstance(number, str):
        raise InputValidationError("policy persistence: invalid NumPy threshold")
    try:
        stored = Decimal(number)
        with np.errstate(over="ignore", invalid="ignore"):
            restored = _NUMPY_FLOATS[kind](number)
    except (InvalidOperation, ValueError, OverflowError) as exc:
        raise InputValidationError("policy persistence: invalid NumPy threshold") from exc
    if not stored.is_finite() or not np.isfinite(restored):
        raise InputValidationError("policy persistence: invalid NumPy threshold")
    # Compare the stored decimal value using the scalar's own precision.
    if Decimal(str(restored)) != stored:
        raise InputValidationError(f"policy persistence: precision loss restoring {kind} threshold")
    return restored


def save_policy_candidate(candidate: PolicyCandidate, path: str | Path) -> Path:
    """Write rules to a new UTF-8 file and return its path."""
    if not isinstance(candidate, PolicyCandidate):
        raise InputValidationError("policy persistence: PolicyCandidate required")
    config = asdict(candidate)
    for name, value in config["segmentation"].items():
        # A NumPy scalar's text and promoted float can represent different thresholds.
        if isinstance(value, np.floating):
            config["segmentation"][name] = {"dtype": type(value).__name__, "value": str(value)}
    for rule in config["policies"]:
        rule["min_uplift"] = str(_decimal(rule["min_uplift"], "min_uplift"))
        rule["send_delay"] = _duration(rule["send_delay"], "send_delay").isoformat()
    document = {
        "format_version": _FORMAT_VERSION,
        "configuration": _json_value(config),
        "configuration_fingerprint": candidate.configuration_fingerprint(),
    }
    payload = json.dumps(document, ensure_ascii=False, allow_nan=False, indent=2) + "\n"
    path = Path(path)
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(payload)
    return path


def load_policy_candidate(path: str | Path) -> PolicyCandidate:
    """Read and validate a policy declaration and verify its behavior fingerprint."""
    try:
        with Path(path).open(encoding="utf-8") as stream:
            document = json.load(stream, object_pairs_hook=_unique_fields)
    except (UnicodeError, json.JSONDecodeError) as exc:
        raise InputValidationError("policy persistence: invalid UTF-8 JSON") from exc
    _require_fields(document, ("format_version", "configuration", "configuration_fingerprint"), "document")
    version = document["format_version"]
    if type(version) is not int or version != _FORMAT_VERSION:
        raise InputValidationError("policy persistence: unsupported format_version")
    config = document["configuration"]
    _require_fields(config, (field.name for field in fields(PolicyCandidate)), "policy configuration")
    segmentation = config["segmentation"]
    _require_fields(segmentation, (field.name for field in fields(SegmentationConfig)), "segmentation")
    rules = config["policies"]
    if not isinstance(rules, list):
        raise InputValidationError("policy persistence: expected a list of segment policies")
    for rule in rules:
        _require_fields(rule, (field.name for field in fields(SegmentPolicy)), "segment policy")
        rule["min_uplift"] = _decimal(rule["min_uplift"], "min_uplift")
        rule["send_delay"] = _duration(rule["send_delay"], "send_delay")
    for name in ("churn_threshold", "uplift_threshold", "high_clv_fraction"):
        segmentation[name] = _restore_scalar(segmentation[name])
    candidate = _restore_policy_candidate(config)
    if candidate.configuration_fingerprint() != document["configuration_fingerprint"]:
        raise InputValidationError("policy persistence: configuration fingerprint mismatch")
    return candidate
