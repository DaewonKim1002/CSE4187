"""Runtime and analytic outcomes consume the same strictly past count bank."""
from collections import Counter, defaultdict
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from simulate.v4.simulator.coupon_receipt import MUST_VISIT_TYPES, receipt_at, receipt_hour_probabilities
from simulate.v4.configuration import POPULATION_CONFIG, load_config
from simulate.v4.irl.fit_return import WEEKLY_FEATURE_NAMES
from simulate.v4.irl.fit_visit_timing import _count_conditioning, _pack, first_session_share, validate_model
from simulate.v4.simulator import main_campaign
from simulate.v4.simulator.engine import EcommerceSimulator
from simulate.v4.simulator.outcomes import paper_return_probability, redefine_outcomes
from simulate.v4.simulator.population_timing import aggregate_visit_timing
from test_native_four_week_outcomes import native_fixture
from test_paper_coupon_outcomes import timing
from test_v4_main_campaign import factory


@pytest.fixture
def count_timing(timing):
    model = deepcopy(timing)
    small, large = Counter({(0.,): 30}), Counter({(21 * 86400., 22 * 86400.): 30})
    pool = small + large
    banks = defaultdict(Counter, {'1': small, '6': large})
    users = defaultdict(set, {'1': set(range(30)), '6': set(range(30, 60))})
    prior = defaultdict(list, {'1': [1] * 30, '6': [17] * 30})
    conditioning, conditional_banks = _count_conditioning(banks, users, prior, pool)
    model.update(schema_version=3, horizon_days=28, horizon_weeks=4, seed=42,
                 entry_pool=_pack(Counter({(18 * 3600.,): 30})), regular_pool=_pack(pool),
                 entry_profile_banks={}, regular_profile_banks={}, regular_stratum_banks={},
                 count_conditioning=conditioning, regular_count_banks=conditional_banks)
    validate_model(model)
    return model


def test_short_outcomes_use_the_frozen_snapshot_count_and_reject_missing_context(count_timing):
    tables, metadata, _ = native_fixture()
    metadata['canonical_type_assignment'] = {'effect_kernel': 'paper_equation4'}
    diagnostic = tables['diagnostics']
    diagnostic['home_persona'] = 'H'
    diagnostic['timing_prior_session_count_4w'] = [1, 17, 1, 17]
    diagnostic['canonical_coupon_return_offset'] = [.6, .6, 0., -.6]
    diagnostic['canonical_coupon_strength'] = 4.
    before = diagnostic.copy(deep=True)
    view, info = redefine_outcomes(tables, metadata, outcome_days=14, visit_timing_model=count_timing)
    assert info['analytic_outcome_view']['conditioning_column'] == 'timing_prior_session_count_4w'
    assert 'frozen snapshot prior4w START count' in info['analytic_outcome_view']['timing_source']
    expected = [paper_return_probability(row.no_coupon_return_probability_28d,
        row.canonical_coupon_return_offset, row.canonical_coupon_strength, count_timing, 'H', 14,
        prior_session_count=row.timing_prior_session_count_4w) for row in before.itertuples()]
    np.testing.assert_allclose(view['diagnostics'].coupon_return_probability_14d, expected)
    share = [first_session_share(count_timing, 'H', True, 14, prior_session_count=n) for n in (1, 17, 1, 17)]
    np.testing.assert_allclose(view['diagnostics'].no_coupon_return_probability_14d,
                               before.no_coupon_return_probability_28d * share)
    assert share[0] > share[1]
    assert paper_return_probability(.4, 0., 4., count_timing, 'H', 14, prior_session_count=1) == .4 * share[0]
    pd.testing.assert_frame_equal(tables['diagnostics'], before)
    tables['diagnostics'] = diagnostic.drop(columns='timing_prior_session_count_4w')
    with pytest.raises(ValueError, match='strict-past four-week session count'):
        redefine_outcomes(tables, metadata, outcome_days=14, visit_timing_model=count_timing)


def test_online_window_passes_only_starts_inside_the_strict_past_four_weeks(factory, monkeypatch):
    env = factory(warmup_days=0, horizon_days=56)
    env._reset_candidate(3, 0)
    env.activity_days = 28
    env.return_model.update(schema_version=2, horizon_days=28, horizon_weeks=4, feature_names=WEEKLY_FEATURE_NAMES)
    env.timing_model = {'schema_version': 3}
    lower = env.origin + pd.Timedelta(weeks=4)
    env._next_window = lower
    clocks = [lower - pd.Timedelta(weeks=4, seconds=1), lower - pd.Timedelta(weeks=4),
              lower - pd.Timedelta(seconds=1), lower, lower + pd.Timedelta(seconds=1)]
    env.records['sessions'] = [{'session_id': f's{i}', 'started_at': at, 'ended_at': at} for i, at in enumerate(clocks)]
    seen = []
    def draw(model, key, entry, active, rng, *, prior_session_count):
        seen.append((entry, active, prior_session_count))
        return [0., 86400.], 'count-test'
    monkeypatch.setattr(main_campaign, 'sample_session_offsets', draw)
    env._new_window()
    assert seen == [(False, True, 2)]
    assert env._window['prior_session_count_4w'] == 2


def test_offline_snapshot_count_reconciles_with_past_ledger_and_survives_future_generation(count_timing, tmp_path, monkeypatch):
    from simulate.v4.irl import fit_return
    monkeypatch.setattr(fit_return, 'return_probability', lambda *_: 1.)
    config = load_config(POPULATION_CONFIG)
    shopping = json.loads(open(config['source_simulation']['model_path']).read())
    calibration = aggregate_visit_timing(count_timing)
    calibration['source_sample_sha256'] = shopping['source']['sample_sha256']
    path = tmp_path / 'count_timing.json'
    path.write_text(json.dumps(calibration))
    config['source_simulation']['visit_timing_model_path'] = str(path)
    result = EcommerceSimulator(config).generate(n_customers=4, weeks=104, seed=42, coupon_assignment={'mode': 'none'})
    at = pd.Timestamp(result.metadata['as_of_at'])
    sessions = result.tables['sessions']
    actual = sessions.loc[sessions.started_at.ge(at-pd.Timedelta(weeks=4)) & sessions.started_at.lt(at)].groupby('customer_id').size()
    diagnostic = result.tables['diagnostics'].set_index('customer_id')
    pd.testing.assert_series_equal(diagnostic.timing_prior_session_count_4w,
        actual.reindex(diagnostic.index).astype('int64'), check_names=False)
    assert diagnostic.timing_prior_session_count_4w.gt(0).all()
    assert 'count_conditioning' in result.metadata['visit_timing']
    assert not any('timing_prior_session_count_4w' in result.tables[name] for name in ('customers','events','orders'))


def test_online_zero_effect_coupon_preserves_count_conditioned_shopping(count_timing, tmp_path, monkeypatch):
    from simulate.v4.irl import fit_return
    monkeypatch.setattr(fit_return, 'return_probability', lambda *_: 1.)
    config = load_config(POPULATION_CONFIG)
    shopping = json.loads(open(config['source_simulation']['model_path']).read())
    calibration = aggregate_visit_timing(count_timing)
    calibration['source_sample_sha256'] = shopping['source']['sample_sha256']
    path = tmp_path / 'timing.json'
    path.write_text(json.dumps(calibration))
    config['source_simulation']['visit_timing_model_path'] = str(path)
    initial = main_campaign.MainCampaignEnv(config, warmup_days=28, min_history_days=0, horizon_days=28)
    initial.reset(42)
    initial.state['canonical_type_response'].update(return_offset=0., purchase_offset=0.)
    control, treated = deepcopy(initial), deepcopy(initial)
    # R7 compares with the same R1 receipt visit, without a coupon.
    # Without a coupon, only ST/P would have made the day-0 coupon visit.
    if (control.state.get('canonical_type_response') or {}).get('canonical_type') in MUST_VISIT_TYPES:
        control._force_visit(receipt_at(control.seed, control.uid, control.now,
            receipt_hour_probabilities(control.timing_model, control.model)))
    control.advance(0, 28)
    treated.advance(1, 28)
    assert len(treated.records['coupons']) == 1 and not control.records['coupons']
    columns = ['event_at','event_type','product_id','quantity']
    def behavior(env):
        events = env.tables['events']
        return events.loc[events.event_type.isin(['view','cart','remove_from_cart','purchase']), columns].reset_index(drop=True)
    assert not behavior(control).empty
    pd.testing.assert_frame_equal(behavior(control), behavior(treated))
    pd.testing.assert_frame_equal(control.tables['sessions'], treated.tables['sessions'])
