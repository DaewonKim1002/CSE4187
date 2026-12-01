from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pytest

from simulate.v4.simulator.population_response import (
    PARAMETERS, TYPES, effect_sign, fit_response, load_response,
    reference_coefficients, response_probabilities, sample_response, effect_response,
)

CONFIG = Path(__file__).parents[1] / "src/simulate/v4/config"


@pytest.fixture(scope="module")
def response():
    shopping = json.loads((CONFIG / "population_shopping.json").read_text())
    gmm = json.loads((CONFIG / "population_gmm.json").read_text())
    model = load_response(CONFIG / "population_canonical.json", shopping, gmm)
    return model, shopping, gmm


def test_actual_irl_coefficients_alone_determine_one_shared_linear_softmax(response):
    model, shopping, _ = response
    latent = shopping["latent_shopping"]
    coefficients = np.r_[latent["component_offsets"][0], latent["return_activity"]["component_logit_offsets"][0]]
    assert tuple(model["parameter_names"]) == PARAMETERS
    logits = ((coefficients - model["latent_mean"]) / model["latent_scale"]) @ np.asarray(model["weights"]) + model["intercept"]
    expected = np.exp(logits - logits.max())
    expected /= expected.sum()
    actual = response_probabilities(model, coefficients, "browse_only")
    np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-15)
    np.testing.assert_array_equal(actual, response_probabilities(model, coefficients, "repeat_buyer"))
    for coordinate in range(5):
        changed = coefficients.copy()
        changed[coordinate] += model["latent_scale"][coordinate]
        assert np.max(np.abs(actual - response_probabilities(model, changed, "browse_only"))) > 1e-6
    assert np.isfinite(actual).all() and (actual > 0).all() and actual.sum() == pytest.approx(1.)
    assert np.isfinite(response_probabilities(model, np.array([1e5] * 5), "browse_only")).all()


def test_seeded_sampling_includes_all_four_types_with_expected_frequencies(response):
    model, _, _ = response
    coefficients = np.asarray(model["latent_mean"])
    left, right = np.random.default_rng(82), np.random.default_rng(82)
    first = [sample_response(model, coefficients, "browse_only", left) for _ in range(10000)]
    second = [sample_response(model, coefficients, "browse_only", right) for _ in range(10000)]
    assert first == second
    assert {row["canonical_type"] for row in first} == set(TYPES)
    expected = response_probabilities(model, coefficients, "browse_only")
    actual = np.asarray([sum(row["canonical_type"] == kind for row in first) for kind in TYPES]) / len(first)
    np.testing.assert_array_less(np.abs(actual - expected), 5 * np.sqrt(expected * (1 - expected) / len(first)))
    assert first[0]["latent_coefficients"] == coefficients.tolist()
    assert [effect_sign(kind) for kind in TYPES] == [0, 1, -1, 0]


def test_conditional_return_reference_reproduces_recorded_persona_fit_and_holdout(response):
    model, shopping, gmm = response
    errors = []
    for split, seed_name, expected_name in (
        ("fit", "reference_seed", "reference_expected_probabilities"),
        ("holdout", "holdout_seed", "holdout_expected_probabilities"),
    ):
        values, weights = reference_coefficients(shopping, gmm, seed=model["fit"][seed_name],
                                                draws_per_component=model["fit"]["draws_per_component"])
        for persona, weight in weights.items():
            specification = model["personas"][persona]
            average = weight @ response_probabilities(model, values, persona)
            np.testing.assert_allclose(average, specification[expected_name], atol=1e-14, rtol=0)
            # Overlapping actor mixtures constrain the fit; verify the reported residual instead of forcing counts.
            error = average - specification["target_probabilities"]
            if split == "holdout":
                np.testing.assert_allclose(error, specification["holdout_distribution_error"], atol=1e-14, rtol=0)
                assert np.max(np.abs(error)) == pytest.approx(specification["holdout_max_absolute_error"])
            if split == "holdout":
                errors.extend(average - specification["target_probabilities"])
    assert np.sqrt(np.mean(np.square(errors))) == pytest.approx(model["fit"]["heldout_persona_distribution_rmse"])
    assert set(model["personas"]) == {"P0", "P1", "P2", "P3"}
    assert "repeat_buyer" in model["runtime_personas"]
    transport = model["persona_transport"]
    counts = np.asarray(transport["soft_customer_counts"])
    frozen_transport = json.loads((CONFIG / "population_persona_transport.json").read_text())
    np.testing.assert_allclose(counts, frozen_transport["soft_customer_counts"], atol=1e-10)
    assert counts.sum() == pytest.approx(sum(group["customers"] for group in shopping["population"]["home_groups"].values()))
    assert counts.sum() == pytest.approx(frozen_transport["provenance"]["training_users"])
    assert "P_LT" in model["report"]["published_percentages"]
    assert np.linalg.norm(model["weights"]) > .01


@pytest.mark.parametrize("change", ["action", "return", "persona_prior", "gmm"])
def test_loading_rejects_changed_irl_or_conditional_return_world(response, change):
    _, shopping, gmm = response
    shopping, gmm = deepcopy(shopping), deepcopy(gmm)
    if change == "action":
        shopping["latent_shopping"]["component_offsets"][0][0] += .1
    elif change == "return":
        shopping["latent_shopping"]["return_activity"]["component_logit_offsets"][0] += .1
    elif change == "persona_prior":
        shopping["population"]["home_groups"]["browse_only"]["component_probabilities"][0] += .1
    else:
        gmm["means"][0][4] += .1
    with pytest.raises(ValueError, match="exact fitted IRL"):
        load_response(CONFIG / "population_canonical.json", shopping, gmm)


@pytest.mark.parametrize("key,value", [("weights", [[0.] * 4] * 4), ("latent_scale", [0.] * 5), ("intercept", [float("nan")] * 4)])
def test_loading_rejects_invalid_linear_parameters(response, tmp_path, key, value):
    model, shopping, gmm = response
    changed = deepcopy(model)
    changed[key] = value
    path = tmp_path / "response.json"
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="linear softmax"):
        load_response(path, shopping, gmm)


def test_no_future_behavior_or_customer_identifier_is_needed(response):
    model, _, _ = response
    with pytest.raises(ValueError, match="five finite"):
        response_probabilities(model, [0.] * 4, "browse_only")
    with pytest.raises(ValueError, match="five finite"):
        response_probabilities(model, [0., 0., 0., 0., np.inf], "browse_only")
    with pytest.raises(ValueError, match="unsupported"):
        response_probabilities(model, [0.] * 5, "unknown")
    with pytest.raises(ValueError, match="one customer"):
        sample_response(model, [[0.] * 5] * 2, "browse_only", np.random.default_rng(1))


def test_small_refit_is_reproducible_and_keeps_report_assumptions(response):
    _, shopping, _ = response
    # The deterministic discrete-return path exercises fitting without expensive actor simulation.
    first = fit_response(shopping, None, seed=19, draws_per_component=2)
    second = fit_response(shopping, None, seed=19, draws_per_component=2)
    assert first == second
    assert first["fit"]["return_sampler"] == "discrete IRL return offsets"
    assert first["assumptions"] and first["report"]["source_reconstruction_sha256"]


def test_transport_is_bound_and_runtime_asset_is_self_contained(response, tmp_path, monkeypatch):
    from simulate.v4.simulator import population_response as module
    model, shopping, gmm = response
    path = tmp_path / "response.json"
    path.write_text(json.dumps(model))
    monkeypatch.setattr(module, "TRANSPORT", tmp_path / "absent.json")
    assert load_response(path, shopping, gmm) == model
    changed = deepcopy(model)
    changed["persona_transport"]["soft_customer_counts"][0][0] += 1
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="transport aggregate counts"):
        load_response(path, shopping, gmm)
    changed["persona_transport"]["latent_shopping_sha256"] = "0" * 64
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="exact frozen IRL"):
        load_response(path, shopping, gmm)
    path.write_text("[]")
    with pytest.raises(ValueError, match="exact fitted IRL"):
        load_response(path, shopping, gmm)


@pytest.mark.parametrize("change", ["quality", "window", "counts", "source", "joint"])
def test_p1_target_rejects_failed_study_or_changed_estimand(response, tmp_path, change):
    model, shopping, gmm = response
    model = deepcopy(model)
    evidence = model["p1_target_evidence"]
    if change == "quality":
        evidence["quality_gates"]["matched_pairs_at_least100"] = False
    elif change == "window":
        evidence["outcome"]["anchor_day_excluded"] = False
    elif change == "counts":
        evidence["uncertainty"]["control_successes"] += 1
    elif change == "source":
        evidence["provenance"]["cosmetics_assignments_sha256"] = "0" * 64
    else:
        evidence["target_probabilities"][0] += .01
    path = tmp_path / "changed.json"
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="P1"):
        load_response(path, shopping, gmm)


def test_paper_effects_use_existing_actor_persona_transport_and_fixed_type_sign(response):
    model, _, _ = response
    from simulate.v4.simulator.canonical_response import response_offsets
    effects = model["coupon_effects"]
    counts = np.asarray(model["persona_transport"]["soft_customer_counts"])
    roles = model["persona_transport"]["cluster_personas"]
    magnitudes = np.asarray([effects["persona_logit_offsets"][role] for role in roles])
    expected = (counts / counts.sum(axis=1, keepdims=True)) @ magnitudes
    np.testing.assert_allclose(effects["component_logit_offsets"], expected, rtol=0, atol=1e-12)
    for component in range(len(counts)):
        for kind in TYPES:
            private = effect_response(model, kind, component)
            at_receipt = response_offsets(private, [0.])
            assert np.sign(at_receipt["purchase"]) == effect_sign(kind)
            assert np.sign(at_receipt["return"]) == effect_sign(kind)
            assert response_offsets(private, [35.]) == {"purchase": 0., "return": 0.}


@pytest.mark.parametrize("field", ["component_logit_offsets", "persona_logit_offsets"])
def test_paper_effect_loading_tolerates_platform_roundoff(response, tmp_path, field):
    model, shopping, gmm = response
    model = deepcopy(model)
    effects = model["coupon_effects"]
    rows = effects[field].values() if isinstance(effects[field], dict) else effects[field]
    for row in rows:
        for i, value in enumerate(row):
            row[i] = float(np.nextafter(np.nextafter(value, np.inf), np.inf))
    path = tmp_path / "roundoff.json"
    path.write_text(json.dumps(model))
    assert load_response(path, shopping, gmm) == model


@pytest.mark.parametrize("change", ["component_value", "persona_value", "kernel", "missing", "extra",
                                    "component_shape", "persona_shape", "role_keys", "nan", "numeric_string"])
def test_paper_effect_loading_still_rejects_real_tampering(response, tmp_path, change):
    model, shopping, gmm = response
    model = deepcopy(model)
    effects = model["coupon_effects"]
    if change == "component_value":
        effects["component_logit_offsets"][0][0] += 1e-6
    elif change == "persona_value":
        effects["persona_logit_offsets"]["P0"][0] += 1e-6
    elif change == "kernel":
        effects["kernel"] = "other kernel"
    elif change == "missing":
        effects.pop("paper_sha256")
    elif change == "extra":
        effects["unknown"] = 1
    elif change == "component_shape":
        effects["component_logit_offsets"][0].append(0.)
    elif change == "persona_shape":
        effects["persona_logit_offsets"]["P0"].append(0.)
    elif change == "role_keys":
        effects["persona_logit_offsets"]["unknown"] = effects["persona_logit_offsets"].pop("P0")
    elif change == "nan":
        effects["component_logit_offsets"][0][0] = float("nan")
    else:
        effects["component_logit_offsets"][0][0] = str(effects["component_logit_offsets"][0][0])
    path = tmp_path / "changed_effects.json"
    path.write_text(json.dumps(model))
    with pytest.raises(ValueError, match="paper formula"):
        load_response(path, shopping, gmm)
