"""Pinned inputs for calibrated five-arm experiments and read-only Baseline reuse."""
import json
import re
from hashlib import sha256
from pathlib import Path

from .coupon_cost_calibration import apply_discount_calibration
from .extended_coupon_costs import _history_features, load_frozen_extended_costs
from .policy_execution import _read_generation, file_sha256
from .policy_search import _fingerprint
from .weekly_validation import require

CALIBRATED_COST = "calibrated_customer_cost_v2"
FIXED_BASELINE = "fixed_baseline_comparison"
INDEPENDENT_COHORT = "independent_simulator_cohort"


def _reference(ref, directory, path_fields, digest_fields, other=()):
    require(isinstance(ref, dict) and ref.keys() == set(path_fields) | set(digest_fields) | set(other),
            "invalid experiment source reference fields")
    result = dict(ref)
    for name in path_fields:
        value = ref[name]
        require(isinstance(value, str) and bool(value.strip()), f"invalid {name}")
        result[name] = str((Path(directory) / value).resolve())
    for name in digest_fields:
        require(isinstance(ref[name], str) and re.fullmatch(r"[0-9a-f]{64}", ref[name]) is not None,
                f"invalid {name}")
    return result


def cost_reference(ref, directory):
    result = _reference(ref, directory, ("model_path", "calibration_path"),
                        ("model_file_sha256", "calibration_file_sha256", "model_sha256", "calibration_sha256"),
                        ("version", "family"))
    require(result["version"] == CALIBRATED_COST and result["family"] in ("extended_linear", "extended_xgboost"),
            "unsupported calibrated cost contract")
    return result


def baseline_reference(ref, directory):
    return _reference(ref, directory, ("bundle",), ("receipt_sha256",))


def _pinned_json(path, digest):
    content = Path(path).read_bytes()
    require(sha256(content).hexdigest() == digest, f"experiment source SHA-256 differs: {path}")
    return json.loads(content)


def load_calibrated_cost(ref):
    ref = cost_reference(ref, Path.cwd())
    model = _pinned_json(ref["model_path"], ref["model_file_sha256"])[ref["family"]]
    calibration = _pinned_json(ref["calibration_path"], ref["calibration_file_sha256"])[ref["family"]]
    frozen = load_frozen_extended_costs(model, expected_sha256=ref["model_sha256"])
    document = calibration["document"]
    require(frozen.document["family"] == ref["family"]
            and calibration["sha256"] == ref["calibration_sha256"] == _fingerprint(document)
            and document["base_model_sha256"] == frozen.fingerprint,
            "calibration does not belong to the frozen cost model")
    return frozen, calibration


def reproduce_costs(ref, features, history, baseline, inputs):
    frozen, calibration = load_calibrated_cost(ref)
    target = dict(dataset_id=baseline["dataset_id"], raw_sha256=baseline["raw_database_sha256"],
                  cutoff=inputs["as_of_at"])
    prices, metadata = frozen.predict(_history_features(features, history), target)
    return apply_discount_calibration(prices, metadata, calibration, expected_sha256=ref["calibration_sha256"])


def baseline_directory(root, ref):
    if ref is None:
        return root / "baseline"
    ref = baseline_reference(ref, Path.cwd())
    bundle = Path(ref["bundle"])
    require(not root.is_relative_to(bundle) and not bundle.is_relative_to(root),
            "new experiment output must be separate from the original Baseline bundle")
    return bundle / "baseline"


def archived_receipt(root, ref):
    bundle = baseline_directory(root, ref).parent
    require(not (bundle / "failure.json").exists(), "archived Baseline has a failure record")
    receipt = _pinned_json(bundle / "receipt.json", ref["receipt_sha256"])
    require(receipt.get("status") == "five_arm_contract_verified" and receipt.get("public_pre_state") == "verified"
            and "baseline_source" not in receipt and "calibrated_cost" not in receipt,
            "Baseline reference must point to an original successful V1 receipt")
    return receipt


def read_archived_baseline(root, ref, count, seeds, prefix):
    receipt = archived_receipt(root, ref)
    require(receipt["seeds"] == seeds, "archived Baseline Simulator, assignment or Random seed differs")
    data = _read_generation(baseline_directory(root, ref), count, seeds["simulator"], {"mode": "none"}, **prefix)
    require(data[4] == receipt["baseline"] and data[3] == receipt["generation_inputs"],
            "archived Baseline publication differs from its receipt")
    return data, receipt


def archived_assignments(ref, receipt):
    path = Path(ref["bundle"]) / "ledgers/assignments.parquet"
    require(file_sha256(path) == receipt["files"]["ledgers/assignments.parquet"], "archived assignment SHA-256 differs")
    return path
