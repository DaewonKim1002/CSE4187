"""Private paired-validation settings and source-world fingerprints; no fitting."""
from copy import deepcopy
import hashlib
import json
from numbers import Real
from pathlib import Path
import numpy as np

PARAMETERS = ("purchase_strength", "return_strength", "redemption_odds_multiplier")


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def effect_parameters(parameters):
    if (not isinstance(parameters, dict) or set(parameters) != set(PARAMETERS)
            or any(isinstance(value, (bool, np.bool_)) or not isinstance(value, Real)
                   or not np.isfinite(value) or value < 0 for value in parameters.values())):
        raise ValueError("paired validation requires three finite nonnegative effect parameters")
    return dict(parameters)


def calibration_world(config):
    """Bind all behavior assets/settings and simulator code; exclude fitted outputs."""
    source = deepcopy(config["source_simulation"])
    source.pop("coupon_effect_calibration_model_path", None)
    source.pop("coupon_effect_calibration", None)
    for key, value in source.items():
        if value and key.endswith("_path"):
            source[key] = {"sha256": file_sha(value)}
        elif value and key.endswith("_paths") and isinstance(value, dict):
            source[key] = {name: {"sha256": file_sha(path)} for name, path in value.items()}
    root = Path(__file__).resolve().parents[1]
    return {"schema_version": 1,
            "configuration_sha256": digest({"simulation": config.get("simulation", {}), "source_simulation": source}),
            "runtime_sha256": {str(path.relative_to(root)): file_sha(path) for path in sorted(root.rglob("*.py"))}}
