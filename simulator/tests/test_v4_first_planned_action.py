import json
from copy import deepcopy
import numpy as np
import pandas as pd
import pytest

from simulate.v4.simulator.decision_trace import record_first_planned_action


def test_trace_keeps_first_actual_draw_even_if_plan_exceeds_observation_boundary():
    snapshot = pd.Timestamp('2020-01-29T00:00:00Z')
    state = {}
    probabilities = {'view': 2., 'cart': 1., 'remove': 0., 'purchase': 1., 'end': 0.}
    rng = np.random.default_rng(42)
    before = deepcopy(rng.bit_generator.state)
    record_first_planned_action(state, snapshot, snapshot, snapshot + pd.Timedelta(weeks=5),
                                probabilities, 'cart', {'cart_total_quantity': np.int64(0)})
    trace = deepcopy(state['first_planned_action_trace'])
    record_first_planned_action(state, snapshot, snapshot + pd.Timedelta(days=1), snapshot,
                                probabilities, 'view', {})
    assert state['first_planned_action_trace'] == trace
    assert trace['first_action_probability_view'] == .5
    assert sum(trace[f'first_action_probability_{a}'] for a in probabilities) == 1
    assert trace['first_planned_at'] == snapshot + pd.Timedelta(weeks=5)
    assert json.loads(trace['first_action_mask'])['remove'] is False
    assert json.loads(trace['first_planned_context']) == {'cart_total_quantity': 0}
    assert rng.bit_generator.state == before


def test_trace_excludes_prehistory_and_four_week_boundary_and_rejects_impossible_draw():
    snapshot = pd.Timestamp('2020-01-29T00:00:00Z')
    state = {}
    for when in (snapshot - pd.Timedelta(seconds=1), snapshot + pd.Timedelta(weeks=4)):
        record_first_planned_action(state, snapshot, when, when, {'view': 1.}, 'view', {})
    assert not state
    with pytest.raises(ValueError):
        record_first_planned_action(state, snapshot, snapshot, snapshot, {'view': 1.}, 'remove', {})
