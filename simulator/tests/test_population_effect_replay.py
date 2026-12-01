from copy import deepcopy
import importlib.util
from pathlib import Path

import numpy as np
import pytest


PATH = Path(__file__).parents[1]/'scripts/replay_population_effect.py'
SPEC = importlib.util.spec_from_file_location('population_effect_replay', PATH)
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


def fixture():
    nuisance = {'feature_mean': [0.], 'feature_scale': [1.], 'propensity_intercept': 0., 'propensity_coef': [0.],
        'purchase_baseline_coef': [np.log(.2/.8), 0.], 'return_baseline_coef': [np.log(.4/.6), 0.]}
    bridge = {'theta_support': [[0.]*5, [1., 0., 0., 0., 0.]], 'q_support': [[.2, .4, .1, .3], [.1, .2, .3, .4]]}
    heads = {name: {kind: {'intercept': -.5, 'weights': [0.]*5} for kind in ('P', 'SD')} for name in ('purchase', 'return')}
    model = {'source_model': {'bridge': bridge, 'nuisance': nuisance}, 'theta_mean': [0.]*5, 'theta_scale': [1.]*5, 'heads': heads}
    total, buy = np.zeros((2, 28)), np.zeros((2, 28))
    total[:, 0] = [3, 2]
    buy[:, 0] = [1, 0]
    context = {'features': np.array([[0.], [1.]]), 'support': np.array([True, True]), 'treated': np.array([1, 0]),
        'theta_prior': np.array([[.6, .4], [.4, .6]]), 'dose': np.ones((2, 28)), 'return_dose': np.array([1., 0.]),
        'total': total, 'buy': buy, 'return_y': np.array([1, 1]), 'user_id': np.array(['a', 'b'])}
    return model, context


def test_replay_uses_prior_and_real_integer_counts_without_future_outcome_posterior():
    model, context = fixture()
    first = v.source_rows(model, context, model)
    purchase = first.loc[first.metric.eq('purchase')].set_index('user_id')
    assert purchase.loc['a', 'purchases'] == 1 and purchase.loc['a', 'clicks'] == 2
    assert purchase.loc['a', 'probability'] != pytest.approx(.2)
    modified = deepcopy(context)
    modified['buy'][0, 0] = 2
    second = v.source_rows(model, modified, model)
    np.testing.assert_array_equal(first.probability, second.probability)
    assert not first.purchases.equals(second.purchases)
    returning = first.loc[first.metric.eq('return')].set_index('user_id')
    assert returning.loc['b', 'probability'] == pytest.approx(.4)  # exact dose0 baseline


def test_replay_detects_saved_probability_tampering_and_inconsistent_return_labels():
    model, context = fixture()
    expected = v.source_rows(model, context, model)
    v.compare_rows(expected, expected)
    changed = expected.copy()
    changed.loc[0, 'probability'] += 1e-6
    with pytest.raises(ValueError, match='actual fitted-model replay'):
        v.compare_rows(changed, expected)
    context['return_y'][0] = 0
    with pytest.raises(ValueError, match='four-week observations'):
        v.source_rows(model, context, model)


def test_source_count_replay_rejects_fractional_purchase_or_invented_zero_followup():
    model, context = fixture()
    context['buy'][0, 0] = .5
    with pytest.raises(ValueError, match='counts'):
        v.source_rows(model, context, model)


def test_production_must_consume_exact_fitted_head_even_when_other_nuisance_matches(tmp_path):
    candidate = tmp_path/'source-fitted.json'
    public = tmp_path/'production.json'
    candidate.write_text('{"head":"actually-fitted"}')
    public.write_bytes(candidate.read_bytes())
    v.verify_consumed_effect({'coupon_effect_model_path': str(public)}, v.sha(candidate))
    public.write_text('{"head":"another-initializer"}')
    with pytest.raises(ValueError, match='production configuration'):
        v.verify_consumed_effect({'coupon_effect_model_path': str(public)}, v.sha(candidate))
    with pytest.raises(ValueError, match='missing'):
        v.verify_consumed_effect({}, v.sha(candidate))
