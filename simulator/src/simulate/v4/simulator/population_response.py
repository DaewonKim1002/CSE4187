"""Weakly supervise one IRL-coefficient softmax from reported persona proportions."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import logit, softmax

from ..irl.conditional_return import prepare_conditional_return

TYPES = ("ST", "P", "SD", "LC")
PARAMETERS = ("view", "cart", "remove", "purchase", "return_logit")
TYPE = "irl_coefficient_canonical_softmax"
REPORT_PERCENTAGES = {
    "P0": [2.82, 19.50, 9.82, 67.85],
    "P2": [4.69, 21.98, 12.89, 60.44],
    "P3": [2.72, 19.54, 9.50, 68.25],
    "P_LT": [10.49, 23.86, 20.05, 45.60],
}
TRANSPORT = Path(__file__).parents[1] / "config/population_persona_transport.json"
P1_TARGET = TRANSPORT.with_name("population_p1_target.json")
PAPER_SHA256 = "96410bbdf75ea0edc6f1e509f442675694c1d8398ee46522f1b75dcbeb6c4c6a"
PERSONA_EFFECT_PROTOCOL_SHA256 = "abf01b71b1a11e7d1bfba63568cf052c9f3d757eabec2ec0fb0db24c849b03eb"
COUPON_EFFECT_V4_PROTOCOL_SHA256 = "e3fc629c9917902ec659063343a997cd121dbf799a6eb97489919fb412f92c9a"
COUPON_EFFECT_V5_PROTOCOL_SHA256 = "39b6e9bee6be3a63a1666f8306adfceecd2a73807fdc12948886dd0ba560c665"
COUPON_EFFECT_V5_Q_PAYLOAD_SHA256 = "dda8e74679dc808e6cac084746222900290048d8dce14752602b2ede0c2c8923"
REPORT_RETURN_RATES = {"P0": [.082, .189], "P2": [.183, .276], "P3": [.178, .317]}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _transport(shopping_model, value=None):
    model = json.loads(Path(value or TRANSPORT).read_text()) if not isinstance(value, dict) else value
    if not isinstance(model, dict):
        raise ValueError("persona transport must be an object")
    counts = np.asarray(model.get("soft_customer_counts"), float)
    roles = model.get("cluster_personas", [])
    size = len(shopping_model["latent_shopping"]["component_offsets"])
    if (model.get("schema_version") != 1 or model.get("type") != "frozen_persona_actor_transport"
            or model.get("latent_shopping_sha256") != _digest(shopping_model["latent_shopping"])
            or counts.shape != (size, 4) or roles != ["P1", "P0", "P3", "P2"]
            or not np.isfinite(counts).all() or (counts < 0).any() or (counts.sum(axis=0) <= 0).any()):
        raise ValueError("persona transport requires its exact frozen IRL actor model and finite aggregate counts")
    return model


def _binding(shopping_model, gmm_model):
    latent = shopping_model["latent_shopping"]
    evidence = {
        "latent_shopping": latent,
        "home_groups": {name: {key: group[key] for key in ("customers", "component_probabilities")}
                        for name, group in shopping_model["population"]["home_groups"].items()},
        "conditional_return_gmm": gmm_model,
    }
    return _digest(evidence)


def _p1_target(transport, value=None):
    evidence = json.loads(Path(value or P1_TARGET).read_text()) if not isinstance(value, dict) else value
    if (not isinstance(evidence, dict) or evidence.get("schema_version") != 1
            or evidence.get("type") != "tianchi_matched_p1_canonical_target"
            or evidence.get("persona") != "P1" or evidence.get("types") != list(TYPES)):
        raise ValueError("P1 requires a matched Tianchi target in the original four-type order")
    rates = np.asarray([evidence.get("purchase_probability_control"),
                        evidence.get("purchase_probability_receipt")], float)
    if rates.shape != (2,) or not np.isfinite(rates).all() or (rates < 0).any() or (rates > 1).any():
        raise ValueError("P1 matched purchase rates must be probabilities")
    p0, p1 = rates
    expected = np.array([p0 * p1, (1 - p0) * p1, p0 * (1 - p1), (1 - p0) * (1 - p1)])
    probability = np.asarray(evidence.get("target_probabilities"), float)
    if probability.shape != (4,) or not np.isfinite(probability).all() or not np.allclose(probability, expected, rtol=0, atol=1e-10):
        raise ValueError("P1 target must retain the maximum-entropy joint of its matched marginals")
    pairs, smd = evidence.get("matched_pairs"), evidence.get("max_abs_matched_smd")
    if (type(pairs) is not int or pairs < 100 or isinstance(smd, bool)
            or not isinstance(smd, (int, float)) or not np.isfinite(smd) or not 0 <= smd <= .1):
        raise ValueError("P1 target requires at least 100 matched pairs and max matched SMD <= 0.1")
    gates = evidence.get("quality_gates")
    outcome = evidence.get("outcome", {})
    anchors = outcome.get("anchor_ats", [outcome.get("anchor_at")]) if isinstance(outcome, dict) else []
    weekly_anchors = [f"2016-05-{day:02d}T00:00:00+00:00" for day in (1, 8, 15, 22)]
    if (evidence.get("usable_for_p1_scenario_target") is not True or not isinstance(gates, dict)
            or not {"matched_pairs_at_least100", "matched_treated_fraction_at_least0.25",
                    "all_matched_smd_available_and_at_most0.1", "both_arms_at_least10_recorded_2w_purchasers"} <= set(gates)
            or not all(value is True for value in gates.values())
            or not isinstance(outcome, dict)
            or outcome.get("weeks") != 2 or outcome.get("anchor_day_excluded") is not True
            or anchors not in (["2016-05-15T00:00:00+00:00"], weekly_anchors)):
        raise ValueError("P1 target must pass all matching gates and retain its strict-past two-week outcome contract")
    support = evidence.get("transport", {})
    if (not isinstance(support, dict) or support.get("allowed_pre_purchase_any") != [0]
            or support.get("supported_train_counts", {}).get("1") != 0
            or support.get("supported_train_counts", {}).get("0", 0) <= 0):
        raise ValueError("P1 target must respect the observed sparse-browsing reference purchase-history support")
    counts = evidence.get("uncertainty", {})
    if (not isinstance(counts, dict) or counts.get("pairs") != pairs or any(type(counts.get(key)) is not int or not 10 <= counts[key] <= pairs
                                          for key in ("control_successes", "treated_successes"))
            or not np.allclose(rates, [counts["control_successes"] / pairs, counts["treated_successes"] / pairs], rtol=0, atol=1e-12)):
        raise ValueError("P1 matched purchase rates must agree with their paired event counts")
    if anchors == weekly_anchors:
        graph = evidence.get("matching", {}).get("user_graph", {})
        if (graph.get("pairs") != pairs or graph.get("components", 0) < 2
                or counts.get("bootstrap", {}).get("unit") != "matched-user graph connected component with replacement"):
            raise ValueError("P1 pooled weekly targets must preserve repeated-customer uncertainty")
    returns = np.asarray([evidence.get("return_probability_control"), evidence.get("return_probability_receipt")], float)
    if not np.isfinite(returns).all() or (returns < 0).any() or (returns > 1).any() or evidence.get("return_outcome_weeks") != 2:
        raise ValueError("P1 return offsets require the matched two-week recorded-activity marginals")
    return_counts = evidence.get("return_uncertainty", {})
    if (not isinstance(return_counts, dict) or return_counts.get("pairs") != pairs
            or any(type(return_counts.get(key)) is not int or not 0 <= return_counts[key] <= pairs
                   for key in ("control_successes", "treated_successes"))
            or not np.allclose(returns, [return_counts["control_successes"] / pairs, return_counts["treated_successes"] / pairs], rtol=0, atol=1e-12)):
        raise ValueError("P1 return rates must agree with their paired recorded-activity counts")
    provenance = evidence.get("provenance", {})
    original = transport["provenance"]
    if (not isinstance(provenance, dict)
            or provenance.get("cosmetics_assignments_sha256") != original["frozen_assignments_sha256"]
            or provenance.get("cosmetics_source_sha256") != original["source_sha256"]
            or any(not isinstance(provenance.get(key), str) or len(provenance[key]) != 64
                   or not set(provenance[key]) <= set("0123456789abcdef")
                   for key in ("tianchi_source_sha256", "analysis_source_sha256"))):
        raise ValueError("P1 target requires the same frozen persona/source and inspectable analysis provenance")
    return evidence


def _paper_effects(transport, targets, evidence):
    roles = transport["cluster_personas"]
    rows = []
    for role in roles:
        target = targets[role]
        purchase_rates = [target[0] + target[2], target[0] + target[1]]
        return_rates = ([evidence["return_probability_control"], evidence["return_probability_receipt"]]
                        if role == "P1" else REPORT_RETURN_RATES[role])
        rows.append([abs(float(np.diff(logit(np.clip(rates, 1e-6, 1 - 1e-6)))[0]))
                     for rates in (purchase_rates, return_rates)])
    counts = np.asarray(transport["soft_customer_counts"], float)
    probabilities = counts / counts.sum(axis=1, keepdims=True)
    return {"type": "paper_equation4_type_signed_logit_memory", "paper_sha256": PAPER_SHA256,
            "section": "3.4, equations (3)-(4)",
            "kernel": "sqrt(sum(max(0,1-floor(age_days/7)/5)^2))",
            "zero_at_weeks": 5, "default_strength": 4.,
            "component_logit_offsets": (probabilities @ np.asarray(rows)).tolist(),
            "persona_logit_offsets": dict(zip(roles, rows)),
            "return_reference_rates": {**REPORT_RETURN_RATES, "P1": [evidence["return_probability_control"], evidence["return_probability_receipt"]]},
            "reference_model_sha256": "e48d72adf7d066ff803f5152416f9642a01d071c8c1348bf0b00dfe3b2b7484e",
            "transport": "P(frozen persona | IRL actor) from the same training-prefix soft counts; no home-group relabeling",
            "strength_status": "original paper-model initializer; not recalibrated for the current IRL population",
            "return_scope": "Original P0/P2/P3 seven-day return assumptions; P1 matched two-week activity proxy. Cross-horizon transport is a scenario."}


def effect_response(model, kind, component, *, effect_model=None, coefficients=None):
    """Keep the birth type fixed; a separate learned head only sets its magnitude."""
    if effect_model is not None:
        from .population_effect import effect_offsets
        return effect_offsets(effect_model, kind, coefficients)
    effects = model["coupon_effects"]
    offsets = effects["component_logit_offsets"][component]
    sign = effect_sign(kind)
    return {"purchase_offset": sign * offsets[0], "return_offset": sign * offsets[1],
            "strength": effects["default_strength"]}


def reference_coefficients(shopping_model, gmm_model, *, seed=42, draws_per_component=512, persona_transport=None):
    """Use the same conditional return sampler as customer creation, on a separate RNG."""
    latent = shopping_model["latent_shopping"]
    actions = np.asarray(latent["component_offsets"], float)
    returns = np.asarray(latent["return_activity"]["component_logit_offsets"], float)
    if (actions.ndim != 2 or actions.shape[1:] != (4,) or returns.shape != (len(actions),)
            or not np.isfinite(actions).all() or not np.isfinite(returns).all()
            or type(draws_per_component) is not int or draws_per_component < 2):
        raise ValueError("canonical reference requires finite fitted IRL coefficients and at least two draws")
    draw = (prepare_conditional_return(gmm_model, actions, returns) if gmm_model is not None
            else lambda component, rng: float(returns[component]))
    rng = np.random.default_rng(seed)
    values = np.repeat(np.column_stack([actions, returns]), draws_per_component, axis=0)
    values[:, 4] = [draw(component, rng) for component in range(len(actions)) for _ in range(draws_per_component)]
    transport = _transport(shopping_model, persona_transport)
    counts = np.asarray(transport["soft_customer_counts"])
    weights = {}
    for index, role in enumerate(transport["cluster_personas"]):
        if role not in REPORT_PERCENTAGES and role != "P1":
            continue
        prior = counts[:, index] / counts[:, index].sum()
        weights[role] = np.repeat(prior / draws_per_component, draws_per_component)
    return values, weights


def response_probabilities(model, coefficients, persona):
    """The persona validates support; only the actual five coefficients enter logits."""
    if persona not in model["personas"] and persona not in model["runtime_personas"]:
        raise ValueError(f"unsupported canonical persona: {persona}")
    values = np.asarray(coefficients, float)
    if values.shape[-1:] != (5,) or not np.isfinite(values).all():
        raise ValueError("canonical response requires five finite IRL coefficients")
    standardized = (values - np.asarray(model["latent_mean"])) / np.asarray(model["latent_scale"])
    return softmax(standardized @ np.asarray(model["weights"]) + np.asarray(model["intercept"]), axis=-1)


def sample_response(model, coefficients, persona, rng):
    probabilities = response_probabilities(model, coefficients, persona)
    if probabilities.shape != (4,):
        raise ValueError("one customer needs one IRL coefficient vector")
    return {"canonical_type": TYPES[int(rng.choice(4, p=probabilities))],
            "canonical_probabilities": probabilities.tolist(), "latent_coefficients": np.asarray(coefficients, float).tolist()}


def effect_sign(kind):
    return {"ST": 0, "P": 1, "SD": -1, "LC": 0}[kind]


def load_response(path, shopping_model, gmm_model):
    model = json.loads(Path(path).read_text())
    if (not isinstance(model, dict) or type(model.get("schema_version")) is not int or model["schema_version"] != 1
            or model.get("type") != TYPE or model.get("types") != list(TYPES)
            or model.get("parameter_names") != list(PARAMETERS)
            or model.get("coefficient_binding_sha256") != _binding(shopping_model, gmm_model)
            or set(model.get("runtime_personas", [])) != set(shopping_model["population"]["home_groups"])
            or not isinstance(model.get("persona_transport"), dict)
            or set(model.get("personas", {})) not in ({"P0", "P2", "P3"}, {"P0", "P1", "P2", "P3"})):
        raise ValueError("canonical response requires its exact fitted IRL and conditional-return world")
    transport = _transport(shopping_model, model.get("persona_transport"))
    if model.get("persona_transport_sha256") != _digest(transport):
        raise ValueError("canonical persona transport aggregate counts changed")
    if "P1" in model["personas"]:
        if not isinstance(model.get("p1_target_evidence"), dict):
            raise ValueError("canonical P1 needs its matched target evidence")
        evidence = _p1_target(transport, model["p1_target_evidence"])
        if (model.get("p1_target_evidence_sha256") != _digest(evidence)
                or model["personas"]["P1"].get("target_probabilities") != evidence["target_probabilities"]):
            raise ValueError("canonical P1 target evidence changed")
        effects = model.get("coupon_effects")
        expected_effects = _paper_effects(transport, {name: spec["target_probabilities"] for name, spec in model["personas"].items()}, evidence)
        if not (_paper_effects_match(effects, expected_effects)
                or _calibrated_paper_effects_match(effects, expected_effects, transport)):
            raise ValueError("canonical coupon offsets must retain the paper formula and bound persona magnitudes")
    for key, shape in (("weights", (5, 4)), ("intercept", (4,)), ("latent_mean", (5,)), ("latent_scale", (5,))):
        values = np.asarray(model.get(key), float)
        if values.shape != shape or not np.isfinite(values).all() or key == "latent_scale" and (values <= 0).any():
            raise ValueError("invalid canonical linear softmax parameters")
    if not np.allclose(np.asarray(model["weights"]).sum(axis=1), 0., atol=1e-10, rtol=0):
        raise ValueError("canonical softmax weights must retain their sum-zero gauge")
    for persona, specification in model["personas"].items():
        for key in ("target_probabilities", "reference_expected_probabilities", "holdout_expected_probabilities"):
            probability = np.asarray(specification.get(key), float)
            if (probability.shape != (4,) or not np.isfinite(probability).all() or (probability < 0).any()
                    or not np.isclose(probability.sum(), 1., rtol=0, atol=1e-10)):
                raise ValueError(f"invalid canonical persona distribution: {persona}")
    effects = model.get("coupon_effects")
    if (isinstance(effects, dict)
            and effects.get("calibration_protocol_sha256") == COUPON_EFFECT_V5_PROTOCOL_SHA256):
        payload = json.dumps({key: value for key, value in model.items() if key != "coupon_effects"},
                             separators=(",", ":"), allow_nan=False).encode()
        if hashlib.sha256(payload).hexdigest() != COUPON_EFFECT_V5_Q_PAYLOAD_SHA256:
            raise ValueError("coupon effect v5 requires unchanged frozen q payload bytes")
    return model


def _calibrated_paper_effects_match(actual, expected, transport):
    """Frozen strength candidates change magnitudes, never type or transport law."""
    mutable = {"component_logit_offsets", "persona_logit_offsets", "default_strength", "strength_status"}
    versions = {PERSONA_EFFECT_PROTOCOL_SHA256: "persona_v3_train_calibrated_candidate",
                COUPON_EFFECT_V4_PROTOCOL_SHA256: "coupon_effect_v4_train_calibrated_candidate",
                COUPON_EFFECT_V5_PROTOCOL_SHA256: "coupon_effect_v5_paper_calibrated_candidate"}
    if (not isinstance(actual, dict) or actual.keys() != expected.keys() | {"calibration_protocol_sha256"}
            or actual.get("calibration_protocol_sha256") not in versions
            or type(actual.get("default_strength")) not in (int, float) or actual.get("default_strength") != 1.
            or actual.get("strength_status") != versions[actual["calibration_protocol_sha256"]]
            or any(actual[key] != expected[key] for key in expected.keys() - mutable)):
        return False
    roles = transport["cluster_personas"]
    offsets = actual.get("persona_logit_offsets")
    if not isinstance(offsets, dict) or offsets.keys() != set(roles):
        return False
    try:
        strength = np.asarray([offsets[role] for role in roles])
        component = np.asarray(actual.get("component_logit_offsets"))
        counts = np.asarray(transport["soft_customer_counts"], float)
        probabilities = counts / counts.sum(axis=1, keepdims=True)
        if (actual["calibration_protocol_sha256"] == COUPON_EFFECT_V4_PROTOCOL_SHA256
                and (strength.shape != (len(roles), 2) or not np.array_equal(strength, np.tile(strength[0], (len(roles), 1))))):
            return False
        if actual["calibration_protocol_sha256"] == COUPON_EFFECT_V5_PROTOCOL_SHA256:
            if strength.dtype.kind not in "iuf" or strength.shape != (len(roles), 2):
                return False
            paper_rows = np.asarray([expected["persona_logit_offsets"][role] for role in roles], float)
            multipliers = strength[:, 0] / paper_rows[:, 0]
            if (not np.isfinite(multipliers).all() or (multipliers < 0).any() or (multipliers > 8 + 1e-12).any()
                    or not np.allclose(strength, multipliers[:, None] * paper_rows, rtol=0, atol=1e-12)
                    or not np.isclose(multipliers[roles.index("P0")], multipliers[roles.index("P2")], rtol=0, atol=1e-12)):
                return False
        return (strength.dtype.kind in "iuf" and strength.shape == (len(roles), 2)
                and np.isfinite(strength).all() and (strength >= 0).all()
                and component.dtype.kind in "iuf" and component.shape == (len(counts), 2)
                and np.isfinite(component).all()
                and np.allclose(component, probabilities @ strength, rtol=0, atol=1e-12))
    except (TypeError, ValueError):
        return False


def _paper_effects_match(actual, expected):
    """SciPy logit/BLAS may differ by a few ULP; semantic/source fields stay exact."""
    numeric = {"component_logit_offsets", "persona_logit_offsets"}
    if (not isinstance(actual, dict) or actual.keys() != expected.keys()
            or any(actual[key] != expected[key] for key in expected.keys() - numeric)):
        return False

    def close(values, reference):
        try:
            array, target = np.asarray(values), np.asarray(reference)
            return (array.dtype.kind in "iuf" and array.shape == target.shape
                    and np.isfinite(array).all() and np.allclose(array, target, rtol=0, atol=1e-12))
        except (TypeError, ValueError):
            return False

    roles = expected["persona_logit_offsets"]
    observed = actual["persona_logit_offsets"]
    return (close(actual["component_logit_offsets"], expected["component_logit_offsets"])
            and isinstance(observed, dict) and observed.keys() == roles.keys()
            and all(close(observed[role], roles[role]) for role in roles))


def fit_response(shopping_model, gmm_model, *, seed=42, draws_per_component=512, persona_transport=None, p1_target=None):
    """Fit shared W,b; persona labels supply aggregate targets, never extra logits."""
    transport = _transport(shopping_model, persona_transport)
    p1_evidence = _p1_target(transport, p1_target)
    values, weights = reference_coefficients(shopping_model, gmm_model, seed=seed,
                                             draws_per_component=draws_per_component, persona_transport=transport)
    holdout, holdout_weights = reference_coefficients(shopping_model, gmm_model, seed=seed + 1,
                                                      draws_per_component=draws_per_component, persona_transport=transport)
    targets = {name: (np.asarray(p1_evidence["target_probabilities"], float) if name == "P1" else
                     np.asarray(REPORT_PERCENTAGES[name]) / sum(REPORT_PERCENTAGES[name]))
               for name in weights}
    group_counts = dict(zip(transport["cluster_personas"], np.asarray(transport["soft_customer_counts"]).sum(axis=0)))
    mass = sum(group_counts[name] * weight for name, weight in weights.items())
    mass /= mass.sum()
    mean = np.average(values, weights=mass, axis=0)
    scale = np.sqrt(np.average(np.square(values - mean), weights=mass, axis=0))
    scale[scale == 0] = 1.
    x = np.column_stack([np.ones(len(values)), (values - mean) / scale])
    test_x = np.column_stack([np.ones(len(holdout)), (holdout - mean) / scale])

    def full_matrix(free):
        free = free.reshape(6, 3)
        return np.column_stack([free, -free.sum(axis=1)])

    def fit(l2):
        def objective(free):
            matrix = full_matrix(free)
            probability = softmax(x @ matrix, axis=1)
            gradient = np.zeros_like(matrix)
            loss = 0.
            for name, weight in weights.items():
                average = weight @ probability
                derivative = -targets[name] / average
                loss -= np.sum(targets[name] * np.log(average)) / len(weights)
                logits_gradient = probability * (derivative - (probability * derivative).sum(axis=1, keepdims=True))
                gradient += x.T @ (logits_gradient * weight[:, None]) / len(weights)
            loss += .5 * l2 * np.square(matrix[1:]).sum()
            gradient[1:] += l2 * matrix[1:]
            return float(loss), (gradient[:, :-1] - gradient[:, [-1]]).ravel()
        result = minimize(objective, np.zeros(18), method="L-BFGS-B", jac=True,
                          options={"maxiter": 1000, "ftol": 1e-13, "gtol": 1e-9})
        if not result.success:
            raise RuntimeError(f"canonical softmax fitting failed: {result.message}")
        return full_matrix(result.x)

    candidates = []
    for l2 in (1e-5, 1e-4, 1e-3, 1e-2):
        matrix = fit(l2)
        probability = softmax(test_x @ matrix, axis=1)
        rmse = float(np.sqrt(np.mean([np.square(holdout_weights[name] @ probability - targets[name])
                                     for name in weights])))
        candidates.append((l2, rmse, matrix))
    acceptable = [candidate for candidate in candidates if candidate[1] <= .01]
    selected = max(acceptable, key=lambda candidate: candidate[0]) if acceptable else min(candidates, key=lambda candidate: candidate[1])
    l2, rmse, matrix = selected
    train_probability, test_probability = softmax(x @ matrix, axis=1), softmax(test_x @ matrix, axis=1)
    return {
        "schema_version": 1, "type": TYPE, "types": list(TYPES), "parameter_names": list(PARAMETERS),
        "weights": matrix[1:].tolist(), "intercept": matrix[0].tolist(),
        "latent_mean": mean.tolist(), "latent_scale": scale.tolist(),
        "coefficient_binding_sha256": _binding(shopping_model, gmm_model),
        "runtime_personas": list(shopping_model["population"]["home_groups"]),
        "persona_transport": transport, "persona_transport_sha256": _digest(transport),
        "p1_target_evidence": p1_evidence, "p1_target_evidence_sha256": _digest(p1_evidence),
        "coupon_effects": _paper_effects(transport, targets, p1_evidence),
        "personas": {name: {"target_role": name, "target_probabilities": targets[name].tolist(),
                            "reference_expected_probabilities": (weight @ train_probability).tolist(),
                            "holdout_expected_probabilities": (holdout_weights[name] @ test_probability).tolist(),
                            "holdout_distribution_error": (holdout_weights[name] @ test_probability - targets[name]).tolist(),
                            "holdout_max_absolute_error": float(np.max(np.abs(holdout_weights[name] @ test_probability - targets[name])))}
                     for name, weight in weights.items()},
        "fit": {"objective": "equal-persona aggregate cross entropy plus 0.5*l2*sum(W**2); sum-zero columns",
                "l2": l2, "heldout_persona_distribution_rmse": rmse,
                "selection": "strongest fixed L2 with heldout persona RMSE <= 0.01; otherwise lowest RMSE",
                "grid": [{"l2": penalty, "heldout_rmse": error} for penalty, error, _ in candidates],
                "reference_seed": seed, "holdout_seed": seed + 1, "draws_per_component": draws_per_component,
                "return_sampler": "conditional_return.prepare_conditional_return" if gmm_model is not None else "discrete IRL return offsets"},
        "report": {"published_percentages": REPORT_PERCENTAGES,
                   "source": "paper.pdf canonical table; reconstructed in analysis/uplift/paper_response.py PUBLISHED_PERCENTAGES",
                   "source_reconstruction_sha256": "2c2f53b7f1e0f421f549e45c2f036a81ce6d2bd765295c2798729308f8c7846f",
                   "normalization": "divide each reported four-type percentage row by its rounded row sum"},
        "assumptions": [
            "Reported canonical proportions are scenario assumptions, not identified individual causal types.",
            "Frozen training-prefix soft actor counts yield P(IRL actor | frozen persona P0/P1/P2/P3) by Bayes normalization; home groups are not relabeled as report personas.",
            "The original actor mapping's complete latent model is byte-equivalent after canonical JSON serialization to the current latent model; other model changes do not alter these actor identities.",
            "P1 targets are maximum-entropy scenarios from matched recorded-purchase marginals in a supported Tianchi behavioral proxy; P_LT is retained for provenance only.",
            "P1 evidence covers a supported sparse-browsing subset; application to other P1 customers is an explicit shared-coefficient extrapolation.",
            "Overlapping IRL actor mixtures can make persona targets incompatible; reported fit residuals are not removed with persona-specific offsets.",
            "Within-persona coefficient gradients are weakly supervised and regularized assumptions; one shared W,b has no persona intercept.",
            "Birth-population proportions can change after observed-history eligibility; heldout draws check sampler approximation, not external causal validity.",
        ],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shopping", type=Path, required=True)
    parser.add_argument("--gmm", type=Path)
    parser.add_argument("--persona-transport", type=Path)
    parser.add_argument("--p1-target", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    fitted = fit_response(json.loads(args.shopping.read_text()), json.loads(args.gmm.read_text()) if args.gmm else None,
                          persona_transport=args.persona_transport, p1_target=args.p1_target)
    with args.output.open("x") as stream:
        json.dump(fitted, stream, indent=2, allow_nan=False)
        stream.write("\n")
