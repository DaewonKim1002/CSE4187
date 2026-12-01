"""Score the declared unit, respect evidence clocks and never manufacture support."""
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).parents[1] / 'scripts/validate_cart_price.py'
SPEC = importlib.util.spec_from_file_location('cart_price_validation', PATH)
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)
DESIGN = {'bootstrap_replicates': 100, 'bootstrap_seed': 97}


def test_source_action_loss_is_customer_macro_not_event_weighted_and_zero_support_fails():
    users = ['heavy'] * 100 + ['light']
    p = np.array([[.9, .1]] * 100 + [[.1, .9]])
    q = np.array([[.8, .2]] * 100 + [[.5, .5]])
    result = v.proper_scores(users, np.zeros(101, int), p, q, DESIGN)
    assert not result['passed']
    assert result['customer_macro']['candidate_nll'] == pytest.approx((-.5) * (np.log(.9) + np.log(.1)))
    p[0] = [0., 1.]
    result = v.proper_scores(users, np.zeros(101, int), p, q, DESIGN)
    assert result['zero_target_support'] == 1 and not result['epsilon_used']


def test_selected_sku_log_score_uses_actual_sku_probability_and_does_not_hide_zero():
    result = v.selected_probability_score(['a', 'b'], [.8, .8], [.4, .4], DESIGN)
    assert result['passed'] and result['customer_macro']['delta'] == pytest.approx(-np.log(2))
    result = v.selected_probability_score(['a', 'b'], [.8, 0.], [.4, .4], DESIGN)
    assert not result['passed'] and result['zero_target_support'] == 1


def test_prequential_component_posterior_cannot_use_tied_or_future_labels():
    at = pd.Timestamp('2020-01-01T00:00Z')
    records = pd.DataFrame({'user_id': ['u'] * 3, 'action': [0] * 3,
        'at': [at, at, at + pd.Timedelta(seconds=1)],
        'target_at': [at, at, at + pd.Timedelta(seconds=1)]})
    sessions = pd.DataFrame({'record_start': [0], 'record_end': [3],
        'invalid_total_cart': [False], 'ambiguous_clock_sessions': [False], 'is_censored': [False],
        'terminal_known_at': [at + pd.Timedelta(minutes=30)]})
    data = {'sessions': sessions, 'records': records}
    policies = np.array([[[.9, .1, 0., 0., 0.]], [[.1, .9, 0., 0., 0.]]])
    result = v.prequential_action_rows(data, np.zeros(3, int), policies, [.5, .5],
        pd.DataFrame(columns=['user_id']), [0., 0.], at + pd.Timedelta(days=1))
    assert result[0][3][0] == pytest.approx(.5)
    assert result[1][3][0] == pytest.approx(.5)
    assert result[2][3][0] == pytest.approx((.9**3 + .1**3) / (.9**2 + .1**2))
    sessions['terminal_known_at'] = at + pd.Timedelta(days=2)
    assert not v.prequential_action_rows(data, np.zeros(3, int), policies, [.5, .5],
        pd.DataFrame(columns=['user_id']), [0., 0.], at + pd.Timedelta(days=1))


def trace():
    at = pd.Timestamp('2024-01-01T00:00Z')
    rows = pd.DataFrame({'customer_id': [f'u{i}' for i in range(10)], 'first_planned_action': 'view',
        'first_planning_at': at, 'first_planned_at': at + pd.Timedelta(seconds=1),
        'first_planned_context': '{}', 'first_action_mask': '[true,true,false,true,false]'})
    for action in v.ACTIONS:
        rows['first_action_probability_' + action] = float(action == 'view')
    return rows, at


def test_first_action_sampling_counts_each_customer_once_and_keeps_censored_plan():
    rows, at = trace()
    rows['first_planned_at'] = at + pd.Timedelta(weeks=5)  # Planning, not future emission, defines the query.
    result = v.first_action_check(rows, at)
    assert result['passed'] and result['customers'] == 10 and len(result['cells']) == 5
    rows.loc[0, 'first_planned_action'] = 'cart'
    assert not v.first_action_check(rows, at)['passed']
    rows.loc[0, 'customer_id'] = rows.loc[1, 'customer_id']
    with pytest.raises(ValueError, match='unique'):
        v.first_action_check(rows, at)


def test_freeze_never_reads_reserved_source_outcomes(tmp_path, monkeypatch):
    protocol, inputs, output = tmp_path / 'protocol.json', tmp_path / 'inputs.json', tmp_path / 'evaluation'
    protocol.write_text('{}');inputs.write_text('{}')
    monkeypatch.setattr(v, 'snapshot', lambda *args: {'frozen': True})
    def unopened(*args, **kwargs):
        raise AssertionError('final outcomes opened before freeze')
    monkeypatch.setattr(v.pd, 'read_parquet', unopened)
    monkeypatch.setattr(v.sys, 'argv', ['validate', '--protocol', str(protocol), '--inputs', str(inputs),
                                      '--output', str(output), '--stage', 'freeze'])
    v.main()
    assert json.loads((output / 'freeze.json').read_text()) == {'frozen': True}
