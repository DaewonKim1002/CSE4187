"""Two observed past windows reach offline, online and analytic visit consumers."""
from collections import Counter
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from simulate.v4.configuration import POPULATION_CONFIG, load_config
from simulate.v4.irl.fit_return import WEEKLY_FEATURE_NAMES
from simulate.v4.irl.fit_visit_timing import _pack, first_session_share, validate_model
from simulate.v4.simulator import main_campaign
from simulate.v4.simulator.engine import EcommerceSimulator
from simulate.v4.simulator.outcomes import paper_return_probability, redefine_outcomes
from simulate.v4.simulator.population_timing import aggregate_visit_timing
from test_count_timing_runtime import count_timing, timing, factory
from test_count_timing_runtime import test_online_zero_effect_coupon_preserves_count_conditioned_shopping as _zero_effect
from test_native_four_week_outcomes import native_fixture


@pytest.fixture
def memory_timing(count_timing):
    model = deepcopy(count_timing)
    model['schema_version'] = 4
    model['count_memory'] = {
        'schema_version': 1, 'type': 'two_window_count_softmax', 'history_window_weeks': 8,
        'feature_names': ['log1p_prior4w', 'log1p_older4w'], 'feature_mean': [0., 0.], 'feature_scale': [1., 1.],
        'coef': [[0., i - 2.5] for i in range(6)], 'intercept': [0.] * 6, 'l2': .001,
        'class_lower_bounds': [1, 2, 3, 5, 9, 17], 'class_labels': ['1', '2', '3-4', '5-8', '9-16', '17+'],
        'training_support': {'positive_windows': 180, 'distinct_users': 30,
            'classes': [{'class_index': i, 'windows': 30, 'distinct_users': 30} for i in range(6)]}}
    model['regular_class_banks'] = {
        str(i): _pack(Counter({tuple(first * 86400. + j * 60 for j in range(n)): 30}))
        for i, (n, first) in enumerate(zip((1, 2, 3, 5, 9, 17), (1, 2, 3, 15, 20, 21)))}
    validate_model(model)
    return model


def test_short_outcomes_use_both_frozen_windows(memory_timing):
    tables, metadata, _ = native_fixture()
    metadata['canonical_type_assignment'] = {'effect_kernel': 'paper_equation4'}
    d = tables['diagnostics']
    d['home_persona'] = 'H'
    d['timing_prior_session_count_4w'] = 1
    d['timing_older_session_count_4w'] = [0, 17, 0, 17]
    d['timing_history_complete_8w'] = True
    d['canonical_coupon_return_offset'] = [.6, .6, 0., -.6]
    d['canonical_coupon_strength'] = 4.
    before = d.copy(deep=True)
    view, info = redefine_outcomes(tables, metadata, outcome_days=14, visit_timing_model=memory_timing)
    assert info['analytic_outcome_view']['conditioning_columns'] == [
        'timing_prior_session_count_4w', 'timing_older_session_count_4w']
    expected = [paper_return_probability(row.no_coupon_return_probability_28d,
        row.canonical_coupon_return_offset, row.canonical_coupon_strength, memory_timing, 'H', 14,
        prior_session_count=1, older_session_count=row.timing_older_session_count_4w) for row in before.itertuples()]
    np.testing.assert_allclose(view['diagnostics'].coupon_return_probability_14d, expected)
    assert first_session_share(memory_timing, 'H', True, 14, prior_session_count=1, older_session_count=0) > \
        first_session_share(memory_timing, 'H', True, 14, prior_session_count=1, older_session_count=17)
    for recent in (0, 1, 17, 100):
        for older in (0, 1, 17, 100):
            assert first_session_share(memory_timing, 'H', True, 28, prior_session_count=recent, older_session_count=older) == 1.
    pd.testing.assert_frame_equal(d, before)
    tables['diagnostics'] = d.drop(columns='timing_older_session_count_4w')
    with pytest.raises(ValueError, match='frozen older'):
        redefine_outcomes(tables, metadata, outcome_days=14, visit_timing_model=memory_timing)


@pytest.mark.parametrize('elapsed_weeks,expected_older', [(4, None), (8, 2)])
def test_online_observability_and_disjoint_window_boundaries(factory, monkeypatch, elapsed_weeks, expected_older):
    env = factory(warmup_days=0, horizon_days=90)
    env._reset_candidate(3, 0)
    env.activity_days = 28
    env.return_model.update(schema_version=2, horizon_days=28, horizon_weeks=4, feature_names=WEEKLY_FEATURE_NAMES)
    env.timing_model = {'schema_version': 4}
    lower = env.origin + pd.Timedelta(weeks=elapsed_weeks)
    env._next_window = lower
    clocks = [lower - pd.Timedelta(weeks=8, seconds=1), lower - pd.Timedelta(weeks=8),
              lower - pd.Timedelta(weeks=4, seconds=1), lower - pd.Timedelta(weeks=4),
              lower - pd.Timedelta(seconds=1), lower]
    env.records['sessions'] = [{'session_id': f's{i}', 'started_at': at, 'ended_at': at} for i, at in enumerate(clocks)]
    seen = []
    def draw(model, key, entry, active, rng, *, prior_session_count, older_session_count):
        seen.append((prior_session_count, older_session_count))
        return [0.], 'memory-test'
    monkeypatch.setattr(main_campaign, 'sample_session_offsets', draw)
    env._new_window()
    assert seen == [(2, expected_older)]
    assert env._window['history_complete_8w'] == (expected_older is not None)


def test_offline_frozen_older_count_matches_raw_ledger(memory_timing, tmp_path, monkeypatch):
    from simulate.v4.irl import fit_return
    monkeypatch.setattr(fit_return, 'return_probability', lambda *_: 1.)
    config = load_config(POPULATION_CONFIG)
    shopping = json.loads(open(config['source_simulation']['model_path']).read())
    calibration = aggregate_visit_timing(memory_timing)
    calibration['source_sample_sha256'] = shopping['source']['sample_sha256']
    path = tmp_path / 'memory.json'
    path.write_text(json.dumps(calibration))
    config['source_simulation']['visit_timing_model_path'] = str(path)
    result = EcommerceSimulator(config).generate(n_customers=4, weeks=104, seed=42, coupon_assignment={'mode': 'none'})
    at = pd.Timestamp(result.metadata['as_of_at'])
    sessions = result.tables['sessions']
    older = sessions.loc[sessions.started_at.ge(at-pd.Timedelta(weeks=8)) &
                         sessions.started_at.lt(at-pd.Timedelta(weeks=4))].groupby('customer_id').size()
    d = result.tables['diagnostics'].set_index('customer_id')
    pd.testing.assert_series_equal(d.timing_older_session_count_4w,
        older.reindex(d.index, fill_value=0).astype('int64'), check_names=False)
    assert d.timing_history_complete_8w.all() and 'count_memory' in result.metadata['visit_timing']
    assert all('timing_older_session_count_4w' not in result.tables[name] for name in ('customers', 'events', 'orders'))


def test_online_memory_zero_effect_coupon_invariance(memory_timing, tmp_path, monkeypatch):
    _zero_effect(memory_timing, tmp_path, monkeypatch)
