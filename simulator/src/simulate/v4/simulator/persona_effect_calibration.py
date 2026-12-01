"""Frozen-bank paired calibration of the existing paper persona effect path."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path
import tempfile
from time import perf_counter

import numpy as np

from ..configuration import POPULATION_CONFIG, load_config
from . import population_response
from .initial_bank import file_sha

OUTCOMES = ("purchase_any", "return")


def q_payload_bytes(canonical):
    """Everything outside coupon_effects is frozen, including every q field."""
    return json.dumps({key: value for key, value in canonical.items() if key != "coupon_effects"},
                      separators=(",", ":"), allow_nan=False).encode()


def candidate_asset(canonical, strengths, shopping, gmm):
    roles = canonical["persona_transport"]["cluster_personas"]
    strength = np.asarray(strengths)
    if (strength.dtype.kind not in "iuf" or strength.shape != (len(roles), 2)
            or not np.isfinite(strength).all() or (strength < 0).any()):
        raise ValueError("persona strengths require a finite nonnegative persona by two-outcome matrix")
    candidate = deepcopy(canonical)
    counts = np.asarray(canonical["persona_transport"]["soft_customer_counts"], float)
    effects = candidate["coupon_effects"]
    effects.update(persona_logit_offsets=dict(zip(roles, strength.tolist())),
                   component_logit_offsets=((counts / counts.sum(axis=1, keepdims=True)) @ strength).tolist(),
                   default_strength=1., strength_status="persona_v3_train_calibrated_candidate",
                   calibration_protocol_sha256=population_response.PERSONA_EFFECT_PROTOCOL_SHA256)
    if q_payload_bytes(candidate) != q_payload_bytes(canonical):
        raise AssertionError("candidate changed frozen q or baseline fields")
    with tempfile.TemporaryDirectory(prefix="persona-effect-") as directory:
        path = Path(directory) / "candidate.json"
        path.write_text(json.dumps(candidate, allow_nan=False))
        loaded = population_response.load_response(path, shopping, gmm)
    if loaded != candidate:
        raise AssertionError("candidate differs after runtime loading")
    return candidate


def _pairs_module():
    path = Path(__file__).resolve().parents[4] / "scripts/population_coupon_pairs.py"
    spec = importlib.util.spec_from_file_location("persona_population_coupon_pairs", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _BankCaptured(Exception):
    pass


class PairedEvaluator:
    """Reuse deterministic control paths and the bank's common-random-number closure."""

    def __init__(self, canonical, bank, continuation, shopping, gmm):
        self.canonical, self.bank, self.continuation = canonical, bank, continuation
        self.shopping, self.gmm = shopping, gmm
        self.roles = canonical["persona_transport"]["cluster_personas"]
        counts = np.asarray(canonical["persona_transport"]["soft_customer_counts"], float)
        actor_weights = counts / counts.sum(axis=1, keepdims=True)
        self.weights = actor_weights[[entry["actor"] for entry in bank]]
        self.mass = self.weights.sum(axis=0)
        if (not len(bank) or not np.isfinite(self.weights).all() or (self.mass <= 0).any()):
            raise ValueError("paired bank must support every persona")
        self.pairs = _pairs_module()
        self._control = None
        self._fixed_receipts = {}
        self.control_seconds = None

    @classmethod
    def from_protocol(cls, protocol, config=None):
        from .engine import EcommerceSimulator
        generated = protocol["calibration"]["generated"]
        if generated["customers"] != 1000 or generated["seed"] != 1042:
            raise ValueError("v3 calibration requires exactly the frozen 1000-customer seed1042 bank")
        descriptor = {"path": generated["initial_bank"], "sha256": generated["initial_bank_sha256"]}
        if file_sha(descriptor["path"]) != descriptor["sha256"]:
            raise ValueError("v3 initial bank SHA256 differs")
        config = deepcopy(config if config is not None else load_config(POPULATION_CONFIG))
        config["source_simulation"].pop("coupon_effect_model_path", None)
        settings = config["source_simulation"]
        shopping, gmm = [json.loads(Path(settings[key]).read_text())
                         for key in ("model_path", "reward_gmm_model_path")]
        captured = {}

        def capture(bank, continuation, context):
            if context.get("effect_model") is not None or context["prefix_bank_sha256"] != descriptor["sha256"]:
                raise ValueError("paired calibration must use the frozen bank and paper effect path")
            captured.update(bank=bank, continuation=continuation, context=context)
            # The continuation closes over the accepted prefixes; a 52-week future is unnecessary.
            raise _BankCaptured

        started = perf_counter()
        try:
            EcommerceSimulator(config).generate(n_customers=1000, weeks=104, seed=1042,
                coupon_assignment={"mode": "none"}, _initial_bank=descriptor, _initial_bank_callback=capture)
        except _BankCaptured:
            pass
        if not captured:
            raise RuntimeError("existing-bank continuation was not captured")
        result = cls(captured["context"]["canonical_model"], captured["bank"],
                     captured["continuation"], shopping, gmm)
        result.setup_seconds = perf_counter() - started
        result.context = captured["context"]
        return result

    def _outcomes(self, result):
        future = self.pairs._future(result)
        return np.asarray([any(row["event_type"] == "purchase" for row in future["events"]),
                           bool(future["sessions"])], float)

    def _run_arm(self, entry, treatment):
        result = self.continuation(entry, None, treatment, days=28)
        caps = sum(row["termination_reason"] == "max_events" for row in result["session_diagnostics"])
        return self._outcomes(result), caps

    def evaluate(self, strengths):
        started = perf_counter()
        candidate = candidate_asset(self.canonical, strengths, self.shopping, self.gmm)
        # This is the same model object held by continue_snapshot; installed files stay untouched.
        self.canonical["coupon_effects"] = candidate["coupon_effects"]
        if self._control is None:
            control_started = perf_counter()
            control = [self._run_arm(entry, 0) for entry in self.bank]
            self._control = np.asarray([row[0] for row in control])
            self._control_caps = sum(row[1] for row in control)
            self.control_seconds = perf_counter() - control_started
        receipt_started = perf_counter()
        receipts, receipt_caps = [], 0
        for index, entry in enumerate(self.bank):
            if entry["state"]["canonical_type_response"]["canonical_type"] in ("ST", "LC"):
                if index not in self._fixed_receipts:
                    self._fixed_receipts[index] = self._run_arm(entry, 1)
                outcome, caps = self._fixed_receipts[index]
            else:
                outcome, caps = self._run_arm(entry, 1)
            receipts.append(outcome)
            receipt_caps += caps
        receipt = np.asarray(receipts)
        delta = self.weights.T @ (receipt - self._control) / self.mass[:, None]
        return {"delta": delta.tolist(), "seconds": perf_counter() - started,
                "receipt_seconds": perf_counter() - receipt_started,
                "control_seconds": self.control_seconds, "customers": len(self.bank),
                "persona_mass": self.mass.tolist(),
                "control_rates": (self.weights.T @ self._control / self.mass[:, None]).tolist(),
                "receipt_rates": (self.weights.T @ receipt / self.mass[:, None]).tolist(),
                "session_caps": {"control": self._control_caps, "receipt": receipt_caps},
                "reuse": "exact cached controls and strength-invariant ST/LC receipt paths; CRN seed unchanged",
                "outcomes": list(OUTCOMES)}
