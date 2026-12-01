"""Native schedule support, strict training clocks and analytic/runtime agreement."""
from collections import Counter
from copy import deepcopy
import hashlib

import numpy as np
import pandas as pd
import pytest

from simulate.v4.irl.fit_visit_timing import (
    CUTOFF, HORIZON_SECONDS, _pack, fit_visit_timing, first_session_share,
    sample_session_offsets, validate_model, count_bin_index,
)


def _users(train, count):
    return [str(i) for i in range(1000) if (hashlib.sha256(f'42:{i}'.encode()).digest()[0] < 205) == train][:count]


@pytest.fixture
def source():
    a, b, c, d = _users(True, 4)
    heldout = _users(False, 1)[0]
    sequences = {
        a: ['2019-10-01T09:00Z', '2019-10-01T09:00Z', '2019-10-01T10:00Z',
            '2019-11-05T08:00Z', '2019-11-05T08:00Z', '2019-11-10T16:00Z', '2019-12-01T16:00Z'],
        b: ['2019-10-10T18:00Z', '2019-11-01T18:00Z', '2019-12-29T20:00Z'],
        c: ['2019-10-01T20:00Z', '2019-12-05T15:00Z'],
        d: ['2019-12-30T05:00Z', '2020-02-01T05:00Z'],
        heldout: ['2019-10-02T23:00Z', '2019-10-31T17:00Z', '2019-11-30T16:00Z'],
    }
    rows = [dict(user_id=uid, session=f'{uid}:{i}', at=pd.Timestamp(at))
            for uid, times in sequences.items() for i, at in enumerate(times)]
    return pd.DataFrame(rows), (a, b, c, d, heldout)


def _fit(rows):
    return fit_visit_timing(rows, '2019-10-01T00:00:00Z', '2020-03-01T00:00:00Z')


def _pid(uid):
    return hashlib.sha256(f'cosmetics:{uid}'.encode()).hexdigest()[:16]


def test_retail_timing_preserves_explicit_cutoff_and_domain_identity(source):
    rows, (uid, *_) = source
    cutoff = "2020-01-15T00:00:00+00:00"
    model = fit_visit_timing(rows, "2019-10-01T00:00:00Z", "2020-03-01T00:00:00Z",
                             cutoff=cutoff, domain="electronics")
    assert model["cutoff_at"] == cutoff
    assert pd.Timestamp(model["training"]["max_window_end_at"]) < pd.Timestamp(cutoff)
    assert hashlib.sha256(f"electronics:{uid}".encode()).hexdigest()[:16] in model["entry_profile_banks"]
    assert _pid(uid) not in model["entry_profile_banks"]
    with pytest.raises(ValueError, match="identified source domain"):
        fit_visit_timing(rows, "2019-10-01T00:00:00Z", "2020-03-01T00:00:00Z", domain="tianchi")


def test_fit_uses_native_joint_count_time_ties_and_strict_available_training_users(source):
    rows, (a, b, c, d, heldout) = source
    model = _fit(rows)
    validate_model(model)
    assert model['regular_anchors'] == ['2019-10-31T15:00:00+00:00', '2019-11-30T15:00:00+00:00']
    assert _pid(d) not in model['entry_profile_banks']  # Entry window ends exactly at cutoff.
    assert _pid(heldout) not in model['entry_profile_banks']
    assert _pid(heldout) not in model['regular_profile_banks']
    entry = model['entry_profile_banks'][_pid(a)]['offsets_seconds']
    assert entry == [[9 * 3600., 9 * 3600., 10 * 3600.]]  # Native day phase and ties survive.
    assert set(model['regular_profile_banks'][_pid(c)]) == {'0'}
    assert pd.Timestamp(model['training']['max_window_end_at']) < pd.Timestamp(CUTOFF)
    assert model['training']['entry_duplicate_start_clocks'] == 1
    assert model['training']['regular_duplicate_start_clocks'] == 1
    assert model['training']['source_training_users'] == 3


def test_future_post_cutoff_changes_cannot_change_fitted_bank(source):
    rows, (a, *_) = source
    original = _fit(rows)
    future = pd.DataFrame([dict(user_id=a, session='future', at=pd.Timestamp('2020-02-10T00:00:00Z'))])
    assert _fit(pd.concat([rows, future], ignore_index=True)) == original


def test_four_week_fit_and_population_draws_have_native_28day_support(source):
    from simulate.v4.simulator.population_timing import aggregate_visit_timing, materialize_visit_timing

    rows, (uid, *_) = source
    model = fit_visit_timing(rows, '2019-10-01T00:00:00Z', '2020-03-01T00:00:00Z', horizon_weeks=4)
    assert (model['schema_version'], model['horizon_weeks'], model['horizon_days']) == (2, 4, 28)
    anchors = pd.to_datetime(model['regular_anchors'], utc=True)
    assert all(delta == pd.Timedelta(weeks=4) for delta in anchors[1:] - anchors[:-1])
    assert first_session_share(model, _pid(uid), True, 28) == 1
    with pytest.raises(ValueError, match='outcome_days'):
        first_session_share(model, _pid(uid), True, 30)
    calibration = aggregate_visit_timing(model, [{'profile_id': _pid(uid), 'home_group': 'group'}])
    generated = materialize_visit_timing(calibration, {'dataset': 'fixture'})
    assert generated['horizon_days'] == 28 and generated['horizon_weeks'] == 4
    banks = [generated['entry_pool'], generated['regular_pool'],
             *generated['regular_stratum_banks'].values(), generated['entry_profile_banks']['group']]
    assert all(0 <= offset < 28 * 86400 for bank in banks for offsets in bank['offsets_seconds'] for offset in offsets)
    broken = deepcopy(model)
    broken['entry_pool']['offsets_seconds'][0] = [28 * 86400.]
    with pytest.raises(ValueError, match='28d'):
        validate_model(broken)


def count_source():
    low, high = _users(True, 62)[:31], _users(True, 62)[31:]
    rows = []
    for uid in low + high:
        past = [pd.Timestamp('2019-10-01T09:00Z'), pd.Timestamp('2019-10-02T09:00Z')]
        future = [pd.Timestamp('2019-11-01T09:00Z')]
        if uid in high:
            past = [past[0], *[pd.Timestamp('2019-10-10T09:00Z') + pd.Timedelta(hours=i) for i in range(8)]]
            future = [pd.Timestamp('2019-11-05T09:00Z') + pd.Timedelta(hours=i // 2) for i in range(8)]
        rows.extend(dict(user_id=uid, session=f'{uid}:{i}', at=at) for i, at in enumerate(past + future))
    return pd.DataFrame(rows)


def count_fit(rows):
    return fit_visit_timing(rows, '2019-10-01T00:00Z', '2020-03-01T00:00Z',
                            horizon_weeks=4, condition_on_count=True)


def test_count_conditioning_preserves_empirical_alpha_one_schedule_distribution():
    model = count_fit(count_source())
    assert model['schema_version'] == 3
    metadata = model['count_conditioning']
    assert metadata['pool_active_windows'] == 62
    assert metadata['support']['1'] == dict(active_windows=31, distinct_users=31, supported=True,
                                           prior_count_min=1, prior_count_max=1)
    assert set(model['regular_count_banks']) == {'1', '4'}
    for count, probability in [(1, 63 / 64), (8, 1 / 64)]:
        bank = model['regular_count_banks'][str(count_bin_index(model, count))]
        assert bank['observed_windows'] == (31 + 1) * 62  # Proportional weights, not source sample size.
        assert first_session_share(model, 'unknown', True, 4, prior_session_count=count) == probability
        draws = [sample_session_offsets(model, 'unknown', False, True, ExactDraw(i), prior_session_count=count)
                 for i in range(bank['observed_windows'])]
        assert sum(offsets[0] < 4 * 86400 for offsets, _ in draws) / len(draws) == probability
        assert Counter(len(offsets) for offsets, _ in draws) == Counter({1: int(probability * len(draws)),
                                                                       8: int((1 - probability) * len(draws))})
        assert all(scope == f'regular_count_bin_{count_bin_index(model, count)}' for _, scope in draws)
        assert any(len(offsets) != len(set(offsets)) for offsets, _ in draws)  # Native source ties survive.
    assert [count_bin_index(model, n) for n in (0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 100000)] == [0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6]


def test_count_fit_strict_past_boundary_and_holdouts_are_not_conditioning_inputs():
    rows = count_source()
    original = count_fit(rows)
    future = rows.iloc[:1].copy(); future['at'] = pd.Timestamp('2020-02-10T00:00Z'); future['session'] = 'future'
    heldout = rows.copy(); heldout['user_id'] = _users(False, 1)[0]
    assert count_fit(pd.concat([rows, future, heldout], ignore_index=True)) == original
    tied = rows.copy()
    tied.loc[tied['at'].eq(pd.Timestamp('2019-11-01T09:00Z')), 'at'] = pd.Timestamp('2019-10-29T15:00Z')
    changed = count_fit(tied)
    assert changed['count_conditioning']['support'] == original['count_conditioning']['support']
    assert [0.] in changed['regular_count_banks']['1']['offsets_seconds']  # At-anchor START is future, not prior.


def test_sparse_count_support_falls_back_explicitly_and_entry_legacy_rng_are_unchanged(source):
    rows = source[0]
    model = count_fit(rows)
    assert not model['regular_count_banks']
    for active in (False, True):
        offsets, scope = sample_session_offsets(model, 'unknown', False, active, ExactDraw(0), prior_session_count=8)
        assert offsets == model['regular_pool']['offsets_seconds'][0] and scope == 'regular_count_pool_fallback'
    for invalid in (None, True, -1, 1.5, float('nan')):
        with pytest.raises(ValueError, match='prior_session_count'):
            sample_session_offsets(model, 'unknown', False, True, np.random.default_rng(1), prior_session_count=invalid)
    for horizon in (None, 4):
        legacy = fit_visit_timing(rows, '2019-10-01T00:00Z', '2020-03-01T00:00Z', horizon_weeks=horizon)
        explicit = fit_visit_timing(rows, '2019-10-01T00:00Z', '2020-03-01T00:00Z',
                                   horizon_weeks=horizon, condition_on_count=False)
        assert legacy == explicit
        assert sample_session_offsets(legacy, 'unknown', False, True, np.random.default_rng(8)) == sample_session_offsets(
            explicit, 'unknown', False, True, np.random.default_rng(8), prior_session_count=99)
    weekly = fit_visit_timing(rows, '2019-10-01T00:00Z', '2020-03-01T00:00Z', horizon_weeks=4)
    assert model['entry_pool'] == weekly['entry_pool'] and model['entry_profile_banks'] == weekly['entry_profile_banks']
    assert sample_session_offsets(model, 'unknown', True, False, np.random.default_rng(9)) == sample_session_offsets(
        weekly, 'unknown', True, False, np.random.default_rng(9))
    with pytest.raises(ValueError, match='four-week'):
        fit_visit_timing(rows, '2019-10-01T00:00Z', '2020-03-01T00:00Z', condition_on_count=True)


def test_count_metadata_validation_keeps_data_support_separate_from_frequency_scaling():
    model = count_fit(count_source())
    scaled = deepcopy(model)
    for bank in scaled['regular_count_banks'].values():
        bank['frequencies'] = [n * 2048 for n in bank['frequencies']]
        bank['cumulative_frequencies'] = np.cumsum(bank['frequencies']).tolist()
        bank['observed_windows'] *= 2048
    validate_model(scaled)
    assert first_session_share(model, '', True, 4, prior_session_count=8) == first_session_share(
        scaled, '', True, 4, prior_session_count=8)
    for key, value in [('alpha_windows', 0), ('bin_lower_bounds', [0, 1, 8]), ('min_distinct_users', True)]:
        broken = deepcopy(model); broken['count_conditioning'][key] = value
        with pytest.raises(ValueError, match='count-conditioned'):
            validate_model(broken)
    broken = deepcopy(model); del broken['regular_count_banks']['1']
    with pytest.raises(ValueError, match='source support'):
        validate_model(broken)


class ExactDraw:
    def __init__(self, value):
        self.value = value
    def integers(self, high):
        assert 0 <= self.value < high
        return self.value


def test_sampler_preserves_empirical_frequency_and_correlated_whole_schedule(source):
    model = _fit(source[0])
    bank = _pack(Counter({(0., 10., 10.): 1, (28 * 86400.,): 2}))
    model['regular_profile_banks']['p'] = {'1': bank}
    validate_model(model)
    draws = [sample_session_offsets(model, 'p', False, True, ExactDraw(i)) for i in range(3)]
    assert Counter(tuple(offsets) for offsets, _ in draws) == Counter({(0., 10., 10.): 1, (28 * 86400.,): 2})
    assert all(scope == 'regular_profile_active30_1' for _, scope in draws)
    assert first_session_share(model, 'p', True, 28) == pytest.approx(1 / 3)
    assert sum(offsets[0] < 28 * 86400 for offsets, _ in draws) / 3 == first_session_share(model, 'p', True, 28)
    assert first_session_share(model, 'p', True, 30) == 1
    assert first_session_share(model, 'p', True, 0) == 0
    draws[0][0].clear()
    assert bank['offsets_seconds'][0] == [0., 10., 10.]  # Caller cannot mutate trained evidence.


def test_fallback_uses_only_matching_mode_and_observed_prior_activity(source):
    model = _fit(source[0])
    assert sample_session_offsets(model, 'unknown', True, False, np.random.default_rng(3))[1] == 'entry_pool'
    assert sample_session_offsets(model, 'unknown', False, False, np.random.default_rng(3))[1] == 'regular_active30_0_pool'
    del model['regular_stratum_banks']['0']
    assert sample_session_offsets(model, 'unknown', False, False, np.random.default_rng(3))[1] == 'regular_pool'


def test_population_schedules_drop_donor_keys_and_preserve_visit_counts(source):
    from simulate.v4.simulator.population_timing import aggregate_visit_timing, materialize_visit_timing

    original = _fit(source[0])
    calibration = aggregate_visit_timing(original)
    assert not {"entry_profile_banks", "regular_profile_banks", "entry_pool", "regular_pool"} & calibration.keys()
    source_metadata = {"dataset": "fixture"}
    generated = materialize_visit_timing(calibration, source_metadata)
    assert generated == materialize_visit_timing(calibration, source_metadata)
    assert not generated["entry_profile_banks"] and not generated["regular_profile_banks"]
    expected = sum(len(offsets) * n for offsets, n in zip(original["entry_pool"]["offsets_seconds"],
                                                       original["entry_pool"]["frequencies"]))
    result = sum(len(offsets) * n for offsets, n in zip(generated["entry_pool"]["offsets_seconds"],
                                                     generated["entry_pool"]["frequencies"]))
    assert (result / generated["entry_pool"]["observed_windows"]
            == pytest.approx(expected / original["entry_pool"]["observed_windows"]))

    profiles = [{"home_group": "group", "profile_id": _pid(uid)} for uid in source[1]]
    by_group = materialize_visit_timing(aggregate_visit_timing(original, profiles), source_metadata)
    assert by_group["profile_key_scope"] == "synthetic_home_group"
    assert set(by_group["entry_profile_banks"]) == set(by_group["regular_profile_banks"]) == {"group"}


@pytest.mark.parametrize('bad', ['frequency', 'empty', 'order', 'nan', 'horizon', 'total', 'maturity', 'schema'])
def test_invalid_source_bank_is_rejected(source, bad):
    model = deepcopy(_fit(source[0])); bank = model['entry_pool']
    if bad == 'frequency':bank['frequencies'][0] = True
    elif bad == 'empty':bank['offsets_seconds'][0] = []
    elif bad == 'order':bank['offsets_seconds'][0] = [10., 1.]
    elif bad == 'nan':bank['offsets_seconds'][0] = [float('nan')]
    elif bad == 'horizon':bank['offsets_seconds'][0] = [float(HORIZON_SECONDS)]
    elif bad == 'total':bank['observed_windows'] = True
    elif bad == 'maturity':model['training']['max_window_end_at'] = CUTOFF
    else:model['schema_version'] = True
    with pytest.raises(ValueError):validate_model(model)


@pytest.mark.parametrize('days', [True, -1, 31, float('nan')])
def test_invalid_analytic_horizon_is_rejected(source, days):
    with pytest.raises(ValueError, match='outcome_days'):
        first_session_share(_fit(source[0]), 'unknown', True, days)


def test_shorter_outcome_uses_exact_sampler_bank_and_preserves_factual_records(source):
    from simulate.v4.simulator.outcomes import redefine_outcomes
    from test_v4_outcome_definitions import outcome_fixture
    tables, metadata, old_model = outcome_fixture()
    timing = _fit(source[0])
    timing['regular_profile_banks']['pA'] = {'1': _pack(Counter({(0.,): 1, (28 * 86400.,): 2}))}
    timing['regular_profile_banks']['pB'] = {'1': _pack(Counter({(28 * 86400.,): 1}))}
    timing['regular_stratum_banks']['1'] = _pack(Counter({(1.,): 1, (29 * 86400.,): 1}))
    before = tables['diagnostics'].copy(deep=True)
    view, info = redefine_outcomes(tables, metadata, shopping_model=old_model, visit_timing_model=timing)
    shares = np.asarray([1 / 3, 0, .5, .5])
    np.testing.assert_allclose(view['diagnostics'].first_session_within_28d_share, shares)
    np.testing.assert_allclose(view['diagnostics'].no_coupon_return_probability_28d, shares * before.no_coupon_return_probability_30d)
    assert 'first_native_session_offset' in info['analytic_outcome_view']['formula']
    assert 'one_second_fallback_customers' not in info['analytic_outcome_view']
    pd.testing.assert_frame_equal(tables['diagnostics'], before)
    for name in ('customers', 'products', 'sessions', 'events', 'orders', 'order_items', 'coupons', 'treatments'):
        assert view[name] is tables[name]
    assert view['labels'].churn.tolist() == [0, 1, 1, 0]
    legacy, original = redefine_outcomes(tables, metadata, shopping_model=old_model)
    assert 'positive_idle_gap' in original['analytic_outcome_view']['formula']
    assert legacy['diagnostics'].first_session_within_28d_share.tolist() != shares.tolist()


def test_calibrated_return_view_preserves_contact_horizon(source):
    from simulate.v4.simulator.outcomes import redefine_outcomes
    from test_v4_outcome_definitions import outcome_fixture

    tables, metadata, _ = outcome_fixture()
    timing = _fit(source[0])
    timing['regular_profile_banks']['pA'] = {'1': _pack(Counter({(day * 86400.,): 1 for day in (1, 7, 20, 29)}))}
    metadata['coupon_effect_calibration'] = {'contact_days': 14}
    diagnostics = tables['diagnostics']
    diagnostics['coupon_return_probability_30d'] = diagnostics.no_coupon_return_probability_30d
    profile = diagnostics.source_profile_id.eq('pA')
    diagnostics.loc[profile, ['no_coupon_return_probability_30d', 'coupon_return_probability_30d']] = [.4, .5]
    for days, expected in ((3, .15), (14, .3), (28, .4), (30, .5)):
        view, _ = redefine_outcomes(tables, metadata, outcome_days=days, visit_timing_model=timing)
        assert view['diagnostics'].loc[profile, f'coupon_return_probability_{days}d'].item() == pytest.approx(expected)
