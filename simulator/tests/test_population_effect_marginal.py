from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit

from analysis.uplift import type_effect_marginal as m
from simulate.v4.simulator.population_effect import effect_offsets, validate_effect


def fixture(n=8):
    rng = np.random.default_rng(19)
    theta = rng.normal(scale=.4, size=(8, 5))
    q = rng.dirichlet(np.ones(4), size=8)
    canonical = {'types': ['ST', 'P', 'SD', 'LC'],
        'parameter_names': ['view', 'cart', 'remove', 'purchase', 'return_logit'],
        'weights': np.zeros((5, 4)).tolist(), 'intercept': [0.] * 4,
        'latent_mean': [.1, -.2, .3, -.1, .2], 'latent_scale': [1., 2., .7, 1.2, .8],
        'persona_transport': {'stub': True}}
    bridge = {'features': list(m.base.FEATURES), 'center': [0.] * 13, 'scale': [1.] * 13,
        'roles': ['P1', 'P2', 'P3', 'P4'], 'centroids': [[0.] * 13 for _ in range(4)],
        'radii': [100.] * 4, 'role_priors': [.25] * 4,
        'actor_given_persona': [[1.] for _ in range(4)], 'actor_indices': [0] * 8,
        'theta_support': theta.tolist(), 'q_support': q.tolist(), 'support_rank': 5}
    features = rng.normal(scale=.2, size=(n, 14))
    prior, support = m.base.bridge_prior(bridge, features)
    total = rng.integers(0, 4, size=(n, 28)).astype(float)
    total[:, 0] = 2
    buy = np.floor(total * rng.uniform(size=total.shape))
    context = {'features': features, 'support': support, 'theta_prior': prior,
        'treated': np.arange(n) % 2, 'buy': buy, 'total': total,
        'dose': rng.uniform(0, 1.2, size=(n, 28)), 'return_dose': rng.uniform(0, 1.2, size=n),
        'return_y': (total.sum(axis=1) > 0).astype(int), 'later_receipts': np.zeros(n, int),
        'user_id': np.array([str(k) for k in range(n)])}
    nu = {'feature_mean': [0.] * 14, 'feature_scale': [1.] * 14,
        'propensity_intercept': 0., 'propensity_coef': [0.] * 14,
        'purchase_baseline_coef': [-1., *([0.] * 14)],
        'return_baseline_coef': [-.4, *([0.] * 14)],
        'nuisance_modes': {'purchase': 'ALL', 'return': 'ALL'},
        'nuisance_fit': {'purchase': {'success': True}, 'return': {'success': True}}}
    return rng, context, canonical, bridge, nu


def numerical_gradient(fun, parameters):
    result = []
    for k in range(len(parameters)):
        plus, minus = parameters.copy(), parameters.copy()
        plus[k] += 1e-6
        minus[k] -= 1e-6
        result.append((fun(plus)[0] - fun(minus)[0]) / 2e-6)
    return np.asarray(result)


@pytest.mark.parametrize('outcome', ['purchase', 'return'])
@pytest.mark.parametrize('regularization', [.01, 0.])
def test_marginal_gradient_matches_finite_difference(outcome, regularization):
    rng, context, canonical, bridge, nu = fixture()
    context['return_y'][::2] = 0
    context['total'][0] = 0  # Purchase's denominator excludes users with no behavior.
    context['buy'][0] = 0
    theta = (np.asarray(bridge['theta_support']) - canonical['latent_mean']) / canonical['latent_scale']
    q = np.asarray(bridge['q_support'])
    bp, br, weight, _ = m.base.context_logits(context, nu)
    parameters = rng.normal(scale=.2, size=12)
    head = parameters.reshape(2, 6)
    eta = np.column_stack([np.ones(len(theta)), theta]) @ head.T
    signed = np.column_stack([np.zeros(len(theta)), np.logaddexp(0., eta[:, 0]), -np.logaddexp(0., eta[:, 1])])
    probabilities = expit((bp if outcome == 'purchase' else br)[:, None, None] + 1.2 * signed[None])
    assert probabilities.min() > .01 and probabilities.max() < .99
    fun = lambda p: m.loss_gradient(p, context, theta, q, bp if outcome == 'purchase' else br,
                                    weight, outcome, regularization)
    value, gradient = fun(parameters)
    assert np.isfinite(value)
    np.testing.assert_allclose(gradient, numerical_gradient(fun, parameters), atol=1e-7, rtol=1e-5)


@pytest.mark.parametrize('outcome', ['purchase', 'return'])
def test_shared_control_gradient_is_sum_of_intercept_gradients(monkeypatch, outcome):
    _, context, canonical, bridge, nu = fixture()
    context['support'][0] = False
    theta = (np.asarray(bridge['theta_support']) - canonical['latent_mean']) / canonical['latent_scale']
    bp, br, weight, _ = m.base.context_logits(context, nu)
    called = []
    def check_minimize(fun, initial, **kwargs):
        assert np.asarray(initial).shape == (1,) and kwargs['jac'] is True
        parameter = np.array([-.3])
        value, gradient = fun(parameter)
        full = np.zeros((2, 6))
        full[:, 0] = parameter[0]
        expected_value, expected_gradient = m.loss_gradient(full.ravel(), context, theta,
            np.asarray(bridge['q_support']), bp if outcome == 'purchase' else br, weight, outcome, .01)
        assert value == pytest.approx(expected_value)
        np.testing.assert_allclose(gradient, [expected_gradient.reshape(2, 6)[:, 0].sum()], atol=1e-12)
        np.testing.assert_allclose(gradient, numerical_gradient(fun, parameter), atol=1e-7, rtol=1e-5)
        called.append(True)
        return SimpleNamespace(x=parameter, success=True, fun=value, jac=gradient, nit=1, message='synthetic')
    monkeypatch.setattr(m, 'minimize', check_minimize)
    result = m.fit_control(context, canonical, bridge, nu, outcome, .01)
    assert called and result.success


def test_user_phase_partition_includes_exact_boundaries_and_excludes_old_fold():
    seen = {}
    for number in range(10000):
        uid = str(number)
        byte = hashlib.sha256(f'193:{uid}'.encode()).digest()[0]
        expected = 'train' if byte < 153 else 'validation' if byte < 205 else None
        assert m.user_phase_v2(uid) == expected
        seen.setdefault(byte, uid)
    assert all(byte in seen for byte in (0, 152, 153, 204, 205, 255))
    for byte in (205, 255):
        assert m.user_phase_v2(seen[byte]) is None


def test_context_requires_strict_past_without_future_eligibility():
    _, _, _, bridge, _ = fixture()
    phase_users = {phase: [str(k) for k in range(1000) if m.user_phase_v2(str(k)) == phase][:3]
                   for phase in ('train', 'validation', None)}
    anchor = pd.Timestamp('2016-04-17', tz='UTC')
    rows = []
    for phase, users in phase_users.items():
        for uid in users:
            rows.append({'user_id': uid, 'at': anchor, 'action_code': 2})
        # The first user is eligible without any future behavior or receipts.
        rows.append({'user_id': users[0], 'at': anchor - pd.Timedelta(weeks=4), 'action_code': 0})
        # The other users have only too-old or future behavior.
        rows.append({'user_id': users[1], 'at': anchor - pd.Timedelta(weeks=4) - pd.Timedelta(days=1), 'action_code': 1})
        rows.append({'user_id': users[2], 'at': anchor + pd.Timedelta(days=1), 'action_code': 1})
    records = pd.DataFrame(rows)
    audit = {'minimum': {str(k): str(anchor - pd.Timedelta(weeks=5)) for k in (0, 1, 2)},
             'maximum': {str(k): str(anchor + pd.Timedelta(weeks=4)) for k in (0, 1, 2)}}
    for phase in ('train', 'validation'):
        context = m.make_context_v2(records, anchor, phase, bridge, audit)
        assert list(context['user_id']) == [phase_users[phase][0]]
        assert context['return_y'].tolist() == [0]
        assert not context['total'].any()
        assert phase in audit['dropped_no_past']
    assert not set(phase_users[None]) & set(context['user_id'])


def test_predictions_are_invariant_to_outcome_labels():
    _, context, canonical, bridge, nu = fixture()
    parameters = np.arange(12) / 40 - .2
    model = m.model_with_head(bridge, canonical, nu, 'purchase', parameters)
    model['heads']['return'] = deepcopy(model['heads']['purchase'])
    before = m.predict_source(model, context)
    changed = deepcopy(context)
    changed['buy'][:] = 999
    changed['total'][:] = 1000
    changed['return_y'] = 1 - context['return_y']
    after = m.predict_source(model, changed)
    for key in before:
        np.testing.assert_array_equal(before[key], after[key])


def protocol():
    return {'raw_online_sha256': '0' * 64,
        'source_units': {'purchase': 'purchase versus click conditional on observed behavior records',
                         'return': 'any recorded click/purchase within four weeks'},
        'user_split': {'seed': 193, 'train_byte_upper': 153, 'validation_byte_lower': 153, 'validation_byte_upper': 205},
        'training_anchor': '2016-04-17T00:00:00+00:00', 'validation_anchor': '2016-05-17T00:00:00+00:00',
        'pretrained_nuisance_limit': 'conditional fixture'}


def build_fixture(monkeypatch, protocol_sha='1' * 64):
    rng, context, canonical, bridge, nu = fixture()
    parameters = {outcome: rng.normal(scale=.2, size=12) for outcome in ('purchase', 'return')}
    report = {'baseline_cv': [], 'head_cv': [], 'selected_nuisance_modes': nu['nuisance_modes'],
              'selected_lambda': {'purchase': .01, 'return': .001},
              'final_optimizers': {outcome: {'success': True, 'objective': .5, 'iterations': 1, 'message': 'synthetic'}
                                   for outcome in ('purchase', 'return')}}
    monkeypatch.setattr(m, 'fit_control', lambda *args: SimpleNamespace(
        x=np.array([-.3]), success=True, fun=.5, nit=1, message='synthetic'))
    model, control, report = m.build_models(context, canonical, {'latent_shopping': {'stub': True}}, {'stub': True},
        bridge, protocol(), protocol_sha, parameters, nu, report, Path(__file__))
    return context, model, control, report


def test_build_models_validate_and_runtime_offsets_match_source_predictions(monkeypatch):
    context, model, control, report = build_fixture(monkeypatch)
    assert validate_effect(model) is model and validate_effect(control) is control
    assert model['fit']['recipe'] == 'marginal_v2'
    assert model['fit']['objective'] == pytest.approx(m.fitted_objective(model, context)[0])
    assert model['fit']['objective'] >= 0
    assert model['source_model']['nuisance']['nuisance_modes'] == {'purchase': 'ALL', 'return': 'ALL'}
    rng = np.random.default_rng(25)
    for theta in rng.normal(size=(5, 5)):
        for kind in ('ST', 'P', 'SD', 'LC'):
            offsets = effect_offsets(model, kind, theta)
            if kind in ('ST', 'LC'):
                assert offsets == {'purchase_offset': 0., 'return_offset': 0., 'strength': 1.}
            else:
                z = (theta - model['theta_mean']) / model['theta_scale']
                for outcome in ('purchase', 'return'):
                    row = model['heads'][outcome][kind]
                    expected = (1. if kind == 'P' else -1.) * np.logaddexp(0., row['intercept'] + z @ row['weights'])
                    assert offsets[outcome + '_offset'] == pytest.approx(expected)
            one = m.take(context, np.array([0]))
            one['theta_prior'] = np.ones((1, 1))
            custom = deepcopy(model)
            custom['source_model']['bridge']['theta_support'] = [theta.tolist()]
            custom['source_model']['bridge']['q_support'] = [[float(k == kind) for k in ('ST', 'P', 'SD', 'LC')]]
            prediction = m.predict_source(custom, one)
            bp, br, _, _ = m.base.context_logits(one, custom['source_model']['nuisance'])
            np.testing.assert_allclose(prediction['purchase'][0], expit(bp[0] + one['dose'][0] * offsets['purchase_offset']), atol=1e-14)
            assert prediction['return'][0] == pytest.approx(expit(br[0] + one['return_dose'][0] * offsets['return_offset']))


def test_cv_nuisance_uses_no_heldout_fold_user(monkeypatch):
    _, context, canonical, bridge, nu = fixture(n=10)
    users = []
    for f in range(5):
        users.extend([str(k) for k in range(10000) if m.fold(str(k)) == f][:2])
    context['user_id'] = np.array(users)
    all_users = set(users)
    calls = []
    def nuisance_spy(training, mode):
        actual = set(training['user_id'])
        calls.append((actual, mode))
        if len(calls) <= 10:
            f = (len(calls) - 1) // 2
            assert actual == {uid for uid in users if m.fold(uid) != f}
            assert all(m.fold(uid) != f for uid in actual)
        else:
            assert actual == all_users
        return deepcopy(nu)
    def optimize_spy(training, actual_bridge, actual_canonical, actual_nu, outcome, regularization):
        ids = set(training['user_id'])
        assert ids == all_users or any(ids == {uid for uid in users if m.fold(uid) != f} for f in range(5))
        assert regularization in (.0001, .001, .01)
        return SimpleNamespace(x=np.array([-.4, 0., 0., 0., 0., 0.] * 2), success=True, fun=.5, nit=1, message='synthetic')
    monkeypatch.setattr(m, 'nuisance', nuisance_spy)
    monkeypatch.setattr(m, 'optimize', optimize_spy)
    _, _, report = m.fit_cv(context, canonical, bridge)
    assert len(calls) >= 11
    assert {row['fold'] for row in report['baseline_cv']} == set(range(5))
    assert {row['lambda'] for row in report['head_cv']} == {.0001, .001, .01}


def test_existing_fit_verifier_replays_tiny_validation_fixture_and_rejects_training_user(monkeypatch, tmp_path):
    plan = protocol()
    (tmp_path / 'protocol.json').write_text(json.dumps(plan))
    context, model, control, _ = build_fixture(monkeypatch, m.base.file_sha(tmp_path / 'protocol.json'))
    validation_ids = [str(k) for k in range(1000) if m.user_phase_v2(str(k)) == 'validation']
    context['user_id'] = np.array(validation_ids[:len(context['user_id'])])
    script = Path(__file__).parents[1] / 'scripts/fit_population_effect_v2.py'
    for item in (model, control):
        item['fit']['producer_sha256'] = m.base.file_sha(script)
    (tmp_path / 'population_effect.json').write_text(json.dumps(model))
    (tmp_path / 'control_effect.json').write_text(json.dumps(control))
    np.savez_compressed(tmp_path / 'validation_context.private.npz', **context)
    replay_path = Path(__file__).parents[1] / 'scripts/replay_population_effect.py'
    spec = importlib.util.spec_from_file_location('marginal_test_replay', replay_path)
    replay = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(replay)
    replay.source_rows(model, context, control).to_parquet(tmp_path / 'source_validation_rows.parquet', index=False)
    frozen = {'protocol_sha256': m.base.file_sha(tmp_path / 'protocol.json'),
        'effect_sha256': m.base.file_sha(tmp_path / 'population_effect.json'),
        'control_sha256': m.base.file_sha(tmp_path / 'control_effect.json'),
        'analysis_source_sha256': m.base.file_sha(m.__file__),
        'base_analysis_source_sha256': m.base.file_sha(m.base.__file__),
        'producer_sha256': m.base.file_sha(script)}
    (tmp_path / 'head_frozen_before_validation.json').write_text(json.dumps(frozen))
    inputs = {'source_effect_directory': str(tmp_path), 'effect_model': str(tmp_path / 'population_effect.json'),
              'source_effect_rows': str(tmp_path / 'source_validation_rows.parquet')}
    assert m.verify_existing_source_fit_v2(inputs, plan)['passed'] is True
    for phase in ('train', None):
        changed = deepcopy(context)
        changed['user_id'][0] = next(str(k) for k in range(1000) if m.user_phase_v2(str(k)) == phase)
        np.savez_compressed(tmp_path / 'validation_context.private.npz', **changed)
        with pytest.raises(ValueError, match='validation|training|reserved'):
            m.verify_existing_source_fit_v2(inputs, plan)


def test_no_coupon_and_zero_effect_predictions_equal_nuisance_baseline():
    _, context, canonical, bridge, nu = fixture()
    model = m.model_with_head(bridge, canonical, nu, 'purchase', np.zeros(12))
    no_coupon = deepcopy(context)
    no_coupon['dose'][:] = 0
    no_coupon['return_dose'][:] = 0
    for candidate, data in ((model, no_coupon), (deepcopy(model), context)):
        if data is context:
            for head in candidate['heads'].values():
                for row in head.values():
                    row.update(intercept=-1000., weights=[0.] * 5)
        prediction = m.predict_source(candidate, data)
        for outcome in ('purchase', 'return'):
            np.testing.assert_allclose(prediction[outcome], prediction['baseline_' + outcome], atol=1e-14, rtol=0)


@pytest.mark.parametrize(('stage', 'existing'), [
    ('extract', 'train_context.private.npz'), ('extract', 'validation_context.private.npz'),
    ('fit', 'population_effect.json')])
def test_stage_refuses_existing_outputs_before_loading_any_context(monkeypatch, tmp_path, stage, existing):
    path = Path(__file__).parents[1] / 'scripts/fit_population_effect_v2.py'
    spec = importlib.util.spec_from_file_location('marginal_test_producer', path)
    producer = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(producer)
    plan = {'status': 'frozen_before_fresh_fold_materialization', 'bindings': {}}
    monkeypatch.setattr(producer, 'read', lambda path: plan if Path(path).name == 'protocol.json' else {})
    monkeypatch.setattr(producer, 'load_config', lambda _: {'source_simulation': {
        key: key for key in ('canonical_type_model_path', 'model_path', 'reward_gmm_model_path')}})
    monkeypatch.setattr(producer, 'effect_binding', lambda *args: {})
    monkeypatch.setattr(m.base, 'file_sha', lambda path: '0' * 64)
    monkeypatch.setattr(producer, 'load_context', lambda path: pytest.fail('existing outputs must be refused before context load'))
    (tmp_path / existing).touch()
    with pytest.raises(ValueError, match='preserv'):
        producer.run(stage, tmp_path)
