"""Synthetic checks of the frozen source matching and estimation formulas."""
from copy import deepcopy

import numpy as np
import pytest

from analysis.uplift import persona_contrast as contrast
from analysis.uplift.type_effect import bridge_prior


def _bridge():
    return {"center": [0.] * 13, "scale": [1.] * 13,
            "centroids": [[0.] * 13, [.1] * 13, [.2] * 13, [.3] * 13],
            "radii": [1.] * 4, "role_priors": [.1, .2, .3, .4],
            "roles": ["P1", "P0", "P3", "P2"],
            "actor_given_persona": [[.8, .2], [.6, .4], [.4, .6], [.2, .8]],
            "actor_indices": [0] * 8 + [1] * 8,
            "q_support": [[.1, .2, .3, .4]] * 8 + [[.4, .3, .2, .1]] * 8}


def test_matching_obeys_strata_phase_caliper_order_and_no_replacement():
    logits = np.array([.2, .1, .095, .19, 1., 1.001, .199, 10.])
    treated = np.array([1, 1, 0, 0, 1, 0, 0, 1])
    past = np.array([0, 0, 0, 0, 1, 1, 1, 0])
    support = np.array([1, 1, 1, 1, 1, 1, 1, 0])
    pairs, report = contrast.match_pairs(logits, treated, past, support)
    np.testing.assert_array_equal(pairs, [[0, 3], [1, 2], [4, 5]])
    assert len(set(pairs[:, 1])) == len(pairs)
    assert np.all(past[pairs[:, 0]] == past[pairs[:, 1]])
    assert np.all(np.abs(logits[pairs[:, 0]] - logits[pairs[:, 1]]) <= report["caliper"])
    assert report["caliper"] == pytest.approx(.2 * logits.std())
    assert report["unmatched"]["unsupported_treated"] == 1
    assert report["strata"]["no_past_purchase"]["matched_pairs"] == 2
    far_pairs, far = contrast.match_pairs([0., 1.], [1, 0], [0, 0], [1, 1])
    assert len(far_pairs) == 0 and far["unmatched"]["all_treated"] == 1


def test_persona_memberships_reproduce_bridge_prior_and_p1_eligibility():
    bridge = _bridge()
    features = np.zeros((3, 14))
    features[1, 0] = .2
    features[2, 2] = 100.
    persona, support = contrast.persona_memberships(bridge, features)
    prior, reference_support = bridge_prior(bridge, features)
    actor = persona @ np.asarray(bridge["actor_given_persona"])
    np.testing.assert_allclose(prior, actor[:, np.asarray(bridge["actor_indices"])] / 8., atol=1e-15)
    np.testing.assert_array_equal(support, reference_support)
    assert persona[1, 0] == 0. and persona[0, 0] > 0.
    assert support.tolist() == [True, True, False]


def test_bootstrap_resamples_pairs_and_shrinkage_matches_frozen_formula():
    treated = np.array([[1., 1.], [0., 1.], [1., 0.], [0., 0.]])
    control = np.array([[0., 1.], [1., 0.], [0., 0.], [0., 1.]])
    weights = np.array([[.1, .9], [.2, .8], [.8, .2], [.9, .1]])
    actual = contrast.pair_bootstrap(treated, control, weights)
    rng = np.random.default_rng(107)
    samples = []
    for _ in range(2000):
        indices = rng.integers(0, 4, size=4)
        samples.append(weights[indices].T @ (treated[indices] - control[indices]) / weights[indices].sum(axis=0)[:, None])
    np.testing.assert_allclose(actual, np.asarray(samples).std(axis=0, ddof=1), atol=1e-15)
    delta, se = np.array([.01, .1, .2, .3]), np.array([.02, .03, .04, .05])
    target, report = contrast.empirical_bayes(delta, se)
    precision = 1 / se ** 2
    pooled = np.average(delta, weights=precision)
    tau2 = max(0, np.average((delta - pooled) ** 2, weights=precision) - np.mean(se ** 2))
    np.testing.assert_allclose(target, pooled + tau2 / (tau2 + se ** 2) * (delta - pooled))
    assert report["pooled"] == pytest.approx(pooled)
    assert report["tau2"] == pytest.approx(tau2)


def test_frozen_q_averages_actor_support_before_persona_transport():
    bridge = _bridge()
    bridge["actor_indices"] = [0, 0, 0, 1]
    bridge["q_support"] = [[.1, .2, .3, .4]] * 3 + [[.4, .3, .2, .1]]
    expected = np.asarray(bridge["actor_given_persona"]) @ np.array([[.1, .2, .3, .4], [.4, .3, .2, .1]])
    np.testing.assert_allclose(contrast.frozen_q_persona_means(bridge), expected)


def test_propensity_is_train_only_and_scores_with_saved_standardization():
    context = {"features": np.arange(20 * 14).reshape(20, 14) / 100., "treated": [0, 1] * 10}
    model = contrast.fit_propensity(context)
    expected = ((context["features"] - model["feature_mean"]) / model["feature_scale"]) @ model["coef"] + model["intercept"]
    np.testing.assert_allclose(contrast.propensity_logits(context, model), expected)
    forbidden = deepcopy(context)
    forbidden["user_id"] = ["1"] * 20
    import hashlib
    uid = next(str(index) for index in range(100) if hashlib.sha256(f"193:{index}".encode()).digest()[0] >= 153)
    forbidden["user_id"][0] = uid
    with pytest.raises(ValueError, match="TRAIN-byte"):
        contrast.fit_propensity(forbidden)
