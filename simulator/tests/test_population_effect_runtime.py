"""Synthetic-head runtime contracts, not fitted-asset or causal-effect validation.

Reference: population.yaml models and source Eq4 dose(inclusive=True). One seed
(42), four paired customer fixtures, native 104-week generation (52/52), four-week
continuations; the user explicitly permits small runtime fixtures. Check every
probability row/session with absolute tolerance 1e-12 (no statistical gates).
Synthetic fit metadata only exercises the real loader. Existing stub-head tests
live in test_v4_main_population_campaign; reuse the paired gross/ledger helpers.
"""
from collections import Counter
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from analysis.uplift.type_effect import dose
from simulate.v4.simulator.coupon_receipt import MUST_VISIT_TYPES, receipt_at, receipt_hour_probabilities
from simulate.v4.configuration import POPULATION_CONFIG, load_config
from simulate.v4.simulator import canonical_response, engine, main_campaign, population_effect, population_response
from simulate.v4.simulator.engine import EcommerceSimulator
from simulate.v4.simulator.outcomes import paper_return_probability, shift_return_probability
from simulate.v4.simulator.raw_store import RAW_COLUMNS, validate_raw_dataset
from test_population_coupon_pairs import pairs

SEED = 42
TOL = 1e-12
LOCAL_TABLES = ('sessions', 'events', 'orders', 'order_items')
DECISION_EVENTS = ('view', 'cart', 'remove_from_cart', 'purchase')


@pytest.fixture(scope='module')
def world(tmp_path_factory):
    config = load_config(POPULATION_CONFIG)
    settings = config['source_simulation']
    canonical, shopping, gmm = [json.loads(Path(settings[key]).read_text()) for key in
        ('canonical_type_model_path', 'model_path', 'reward_gmm_model_path')]
    root = tmp_path_factory.mktemp('population_effect_runtime')
    models, paths = {}, {}
    for name in ('large', 'zeroish'):
        model = {
            'schema_version': 1, 'type': population_effect.TYPE,
            'parameter_names': list(population_effect.PARAMETERS),
            'theta_mean': canonical['latent_mean'], 'theta_scale': canonical['latent_scale'],
            'binding': population_effect.effect_binding(canonical, shopping, gmm),
            'kernel': 'sqrt(sum(max(0,1-floor(age_days/7)/5)^2))',
            'heads': {outcome: {kind: {
                'intercept': (-50. if name == 'zeroish' else
                              3. if outcome == 'return' else 33. if kind == 'P' else 35.),
                'weights': ([0.]*5 if name == 'zeroish' else [.1, -.08, .06, -.04, .02]),
            } for kind in ('P', 'SD')} for outcome in ('purchase', 'return')},
            'fit': {'status': 'fitted', 'optimizer_success': True, 'objective': 1.,
                'training_users': 100, 'supported_overlap_users': 50, 'purchase_records': 300,
                'source_units': {
                    'purchase': 'purchase versus click conditional on observed behavior records',
                    'return': 'any recorded click/purchase within four weeks'},
                'latent_types_observed': False, 'individual_causal_identification': False,
                **{key: '0'*64 for key in ('protocol_sha256', 'raw_source_sha256',
                    'analysis_source_sha256', 'producer_sha256')}},
            'transport_assumptions': ['Synthetic runtime test asset; no source fit or causal claim.'],
        }
        paths[name] = root / f'{name}.json'
        paths[name].write_text(json.dumps(model, allow_nan=False))
        models[name] = population_effect.load_effect(paths[name], canonical, shopping, gmm)
    config['source_simulation']['coupon_effect_model_path'] = str(paths['large'])
    return {'config': config, 'models': models, 'canonical': canonical}


def _env(world):
    return main_campaign.MainCampaignEnv(deepcopy(world['config']), warmup_days=28,
        min_history_days=0, horizon_days=28)


@pytest.fixture(scope='module')
def bank(world):
    captured = {'probe': {'enabled': False, 'actions': {}, 'last': {}}}
    probe = captured['probe']
    original_policy = main_campaign.shopping.policy
    original_offsets = canonical_response.response_offsets
    original_shift = canonical_response.shift_purchase_probabilities
    # Engine imports these into its continuation closure at generation time.
    def policy(model, context, component, probabilities=None):
        result = original_policy(model, context, component, probabilities)
        if probe['enabled']:
            probe['last']['context'] = deepcopy(context)
        return result
    def offsets(response, ages, strength=1.):
        result = original_offsets(response, ages, strength)
        if probe['enabled']:
            probe['last'].update(response=deepcopy(response), ages=list(ages), offsets=result)
        return result
    def shift(probabilities, value, *, purchase_index=3):
        result = original_shift(probabilities, value, purchase_index=purchase_index)
        if probe['enabled']:
            row = deepcopy(probe['last'])
            probe['actions'][int(row['ages'][0]//7)] = {**row, 'shifted': result.copy()}
        return result
    def capture(entries, continuation, context):
        captured.update(entries=deepcopy(entries), continuation=continuation, context=context)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(main_campaign.shopping, 'policy', policy)
        patch.setattr(canonical_response, 'response_offsets', offsets)
        patch.setattr(canonical_response, 'shift_purchase_probabilities', shift)
        captured['result'] = EcommerceSimulator(deepcopy(world['config'])).generate(
            n_customers=4, weeks=104, seed=SEED, coupon_assignment={'mode': 'none'},
            _initial_bank_callback=capture)
    return captured


def _local(records):
    return {name: records[name] for name in LOCAL_TABLES}


def _assert_rng_equal(left, right):
    for name in ('rng', 'visit_rng', 'review_rng', 'response_rng', 'profile_rng'):
        assert getattr(left, name).bit_generator.state == getattr(right, name).bit_generator.state, name


def _schedule_start(env):
    # A shared potential START/gate uniform prevents empty post-coupon comparisons.
    env._next_window = env.now
    env._new_window()
    env._window.update(potential=[env.now+pd.Timedelta(seconds=1)], index=0, draw=0., entry=False)


def test_real_bound_heads_preserve_type_signs_and_actual_theta(world, bank):
    for model in world['models'].values():
        values = []
        for entry in bank['entries']:
            theta = entry['state']['canonical_type_response']['latent_coefficients']
            for kind, sign in (('P', 1), ('SD', -1), ('ST', 0), ('LC', 0)):
                result = population_effect.effect_offsets(model, kind, theta)
                assert result['strength'] == 1.0
                assert result == population_response.effect_response(world['canonical'], kind,
                    entry['actor'], effect_model=model, coefficients=theta)
                for outcome in ('purchase', 'return'):
                    offset = result[outcome+'_offset']
                    assert np.isfinite(offset)
                    assert sign*offset > 0 if sign else offset == 0.0
                if kind == 'P':
                    values.append(result['purchase_offset'])
        if model is world['models']['large']:
            assert np.ptp(values) > 0  # Slopes must use the sampled customer's theta.
            assert min(values) > 30
        else:
            assert 0 < max(values) < 1e-20  # -50 is tiny, not an exact zero effect.


def test_eq4_runtime_matches_analysis_dose_and_multiple_receipts():
    at = np.datetime64('2024-07-01T00:00:00', 'ns')
    response = {'purchase_offset': 1., 'return_offset': -2., 'strength': 1.}
    for age in range(43):
        receipts = np.array([at - np.timedelta64(age, 'D')])
        expected = dose(receipts, at, inclusive=True)
        result = canonical_response.response_offsets(response, [age])
        assert result['purchase'] == pytest.approx(expected, abs=TOL, rel=0)
        assert result['return'] == pytest.approx(-2*expected, abs=TOL, rel=0)
        if age < 7:
            assert result['purchase'] == 1.
        elif 28 <= age < 35:
            assert result['purchase'] == pytest.approx(.2, abs=TOL, rel=0)
        elif age >= 35:
            assert result == {'purchase': 0., 'return': 0.}
    for ages in ([], [0]*9, [0, 6, 7, 14, 21, 28, 34, 35, 42]):
        receipts = at - np.asarray(ages, dtype='timedelta64[D]')
        result = canonical_response.response_offsets(response, ages)
        assert result['purchase'] == pytest.approx(dose(receipts, at, inclusive=True), abs=TOL, rel=0)
        expected = np.sqrt(sum(max(0., 1-(age//7)/5)**2 for age in ages))
        assert result['purchase'] == pytest.approx(expected, abs=TOL, rel=0)
    assert canonical_response.response_offsets(response, [0]*9)['purchase'] == 3.


def test_large_purchase_shifts_are_normalized_and_keep_conditional_odds(world, bank):
    base = np.array([[.2, .1, 0., .3, .4], [0., 0., 0., 1., 0.],
        [0., 0., 0., 0., 1.], [1e-300, .1, .1, .2, .6]])
    for shift in (-105., -35., 0., 35., 105.):
        with np.errstate(over='raise', invalid='raise', divide='raise'):
            result = canonical_response.shift_purchase_probabilities(base, shift)
        assert np.isfinite(result).all() and (result >= 0).all()
        np.testing.assert_allclose(result.sum(axis=1), 1., atol=TOL, rtol=0)
        assert (result[base == 0] == 0).all()
        for row, shifted in zip(base, result):
            np.testing.assert_array_equal(shifted, canonical_response.shift_purchase_probabilities(row, shift))
        if shift < -35:
            assert result[0, 3] < 1e-40
        assert np.log(result[0, 3]/result[0, 0])-np.log(base[0, 3]/base[0, 0]) == pytest.approx(shift, abs=TOL, rel=0)
    theta = bank['entries'][0]['state']['canonical_type_response']['latent_coefficients']
    for kind in ('P', 'SD'):
        response = population_effect.effect_offsets(world['models']['large'], kind, theta)
        shift = canonical_response.response_offsets(response, [0]*9)['purchase']
        result = canonical_response.shift_purchase_probabilities(base, shift)
        assert np.isfinite(result).all() and (result >= 0).all()
        np.testing.assert_allclose(result.sum(axis=1), 1., atol=TOL, rtol=0)
        if kind == 'SD':
            assert result[0, 3] < 1e-40


def test_large_return_shifts_and_paper_probabilities_are_bounded_monotone(world):
    env = _env(world)
    env.reset(SEED)
    for baseline in (0., 1e-12, .2, .8, 1-1e-12, 1.):
        direct = [shift_return_probability(baseline, offset) for offset in (-105., -9., 0., 9., 105.)]
        assert np.isfinite(direct).all() and all(0 <= value <= 1 for value in direct)
        assert all(a <= b for a, b in zip(direct, direct[1:]))
        assert direct[2] == baseline
        for weeks in (1, 4):
            integrated = [paper_return_probability(baseline, offset, 3., env.timing_model,
                env.profile['home_group'], weeks*7, prior_session_count=1, older_session_count=1)
                for offset in (-35., -3., 0., 3., 35.)]
            assert np.isfinite(integrated).all() and all(0 <= value <= 1 for value in integrated)
            assert all(a <= b for a, b in zip(integrated, integrated[1:]))


@pytest.fixture(scope='module', params=['P', 'SD'])
def large_arm(bank, request):
    kind = request.param
    entry = deepcopy(bank['entries'][0 if kind == 'P' else -1])
    entry['state']['canonical_type_response']['canonical_type'] = kind
    probe = bank['probe']
    probe['actions'].clear()
    returns = []
    def return_probability(baseline, shift):
        result = shift_return_probability(baseline, shift)
        returns.append({'baseline': baseline, 'shift': shift, 'probability': result,
            'ages': list(probe['last']['ages'])})
        return result
    probe['enabled'] = True
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(engine, 'shift_return_probability', return_probability)
            offline = bank['continuation'](entry, None, 1, 28)
    finally:
        probe['enabled'] = False
    assert probe['actions'], 'offline treatment must reach the purchase consumer'
    assert returns, 'offline treatment must reach the return consumer'
    return {'kind': kind, 'entry': entry, 'result': offline,
        'actions': deepcopy(probe['actions']), 'returns': returns}


def test_offline_online_large_head_offsets_and_probabilities_agree(world, large_arm, monkeypatch):
    entry, offline = large_arm['entry'], large_arm['result']
    last = {}
    original_policy = main_campaign.shopping.policy
    def policy(model, context, component, probabilities=None):
        result = original_policy(model, context, component, probabilities)
        last['policy'] = result
        return result
    env = _env(world)
    env.reset(SEED)
    private = env.state['canonical_type_response']
    expected = population_effect.effect_offsets(world['models']['large'], private['canonical_type'], private['latent_coefficients'])
    assert all(private[key] == value for key, value in expected.items())
    env.state['canonical_type_response'] = deepcopy(offline['state']['canonical_type_response'])
    env.component = entry['actor']
    env._policy = np.asarray(env.latent['component_policies'][env.component])
    env._shifted_policies = {0.: env._policy}
    env._receipts = [{'sent_at': entry['as_of_at']}]
    monkeypatch.setattr(env, '_close_session', lambda reason: None)
    for row in large_arm['actions'].values():
        at = entry['as_of_at'] + pd.Timedelta(days=row['ages'][0])
        online = env._offsets(at)
        assert online[env.purchase_shift_name] == pytest.approx(row['offsets']['purchase'], abs=TOL, rel=0)
        assert online['return_logit_shift'] == pytest.approx(row['offsets']['return'], abs=TOL, rel=0)
        env._active = {'last_at': at, 'decisions': 1, 'window_upper': at+pd.Timedelta(weeks=4), 'next_start': None}
        env.episode_end = at+pd.Timedelta(weeks=4)
        monkeypatch.setattr(env, '_context', lambda session, ctx=row['context']: deepcopy(ctx))
        monkeypatch.setattr(main_campaign.shopping, 'policy', policy)
        env._plan()
        online_p = np.array([last['policy'][action] for action in main_campaign.shopping.ACTIONS])
        np.testing.assert_allclose(online_p, row['shifted'], atol=TOL, rtol=0)
    gate_probabilities = []
    def online_return(baseline, shift):
        probability = shift_return_probability(baseline, shift)
        gate_probabilities.append(probability)
        return probability
    monkeypatch.setattr(main_campaign, 'shift_return_probability', online_return)
    for row in large_arm['returns']:
        at = entry['as_of_at'] + pd.Timedelta(days=row['ages'][0])
        baseline = row['baseline']
        env._window = {'logit': np.log(baseline/(1-baseline)), 'entry': False, 'draw': .5}
        env._gate(at)
        assert gate_probabilities[-1] == pytest.approx(row['probability'], abs=TOL, rel=0)


def test_no_coupon_generation_is_asset_and_rng_invariant(world, bank):
    config = deepcopy(world['config'])
    config['source_simulation'].pop('coupon_effect_model_path')
    captured = {}
    def capture(entries, continuation, context):
        captured.update(entries=deepcopy(entries), continuation=continuation, context=context)
    control = EcommerceSimulator(config).generate(n_customers=4, weeks=104, seed=SEED,
        coupon_assignment={'mode': 'none'}, _initial_bank_callback=capture)
    for name in RAW_COLUMNS:
        pd.testing.assert_frame_equal(bank['result'].tables[name], control.tables[name])
    assert bank['context']['outer_rng_state'] == captured['context']['outer_rng_state']
    for left, right in zip(bank['entries'], captured['entries']):
        assert pairs._sha(left['local']) == pairs._sha(right['local'])
        a = bank['continuation'](left, None, 0, 28)
        b = captured['continuation'](right, None, 0, 28)
        for name in ('local', 'source_rng_state', 'review_rng_state'):
            assert pairs._sha(a[name]) == pairs._sha(b[name]), name


def test_no_coupon_online_is_asset_and_rng_invariant(world):
    treated = _env(world)
    config = deepcopy(world['config'])
    config['source_simulation'].pop('coupon_effect_model_path')
    control = main_campaign.MainCampaignEnv(config, warmup_days=28, min_history_days=0, horizon_days=28)
    treated.reset(SEED)
    control.reset(SEED)
    for env in (treated, control):
        _schedule_start(env)
    before = len(control.records['events'])
    for _ in range(4):
        a, b = treated.advance(0, 7), control.advance(0, 7)
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:] == b[1:]
        for name in RAW_COLUMNS:
            pd.testing.assert_frame_equal(treated.tables[name], control.tables[name])
        _assert_rng_equal(treated, control)
    assert len(control.records['events']) > before


def test_zero_effect_receipts_equal_visit_only_offline_gross_path_and_rng(bank, monkeypatch):
    monkeypatch.setattr(population_effect, 'effect_offsets', lambda *args:
        {'purchase_offset': 0., 'return_offset': 0., 'strength': 1.})
    for entry in bank['entries']:
        control = bank['continuation'](entry, None, 'control', 28)
        receipt = bank['continuation'](entry, None, 'zero_effect_receipt', 28)
        assert receipt['state']['coupon_sent_at'] == entry['as_of_at']
        if entry['state']['canonical_type_response']['canonical_type'] in MUST_VISIT_TYPES:
            # ST/P make the day-0 coupon visit and claim the coupon there.
            assert receipt['received_session_id'] is not None
            continue
        assert pairs._sha(pairs._gross_path(control['local'])) == pairs._sha(pairs._gross_path(receipt['local']))
        for name in ('source_rng_state', 'review_rng_state'):
            assert control[name] == receipt[name]


def test_zero_effect_receipts_equal_visit_only_online_gross_path_and_rng(world, monkeypatch):
    monkeypatch.setattr(population_effect, 'effect_offsets', lambda *args:
        {'purchase_offset': 0., 'return_offset': 0., 'strength': 1.})
    control = _env(world)
    control.reset(SEED)
    _schedule_start(control)
    before = len(control.records['events'])
    receipt = deepcopy(control)
    # Without a coupon, only ST/P would have made the day-0 coupon visit.
    if (control.state.get('canonical_type_response') or {}).get('canonical_type') in MUST_VISIT_TYPES:
        control._force_visit(receipt_at(control.seed, control.uid, control.now,
            receipt_hour_probabilities(control.timing_model, control.model)))
    control.advance(0, 28)
    receipt.advance(1, 28)
    assert len(receipt.records['coupons']) == 1
    assert len(control.records['events']) > before
    assert pairs._sha(pairs._gross_path(_local(control.records))) == pairs._sha(pairs._gross_path(_local(receipt.records)))
    _assert_rng_equal(control, receipt)


def _assert_session_caps(local, diagnostics, cap):
    counts = Counter(row['session_id'] for row in local['events'] if row['event_type'] in DECISION_EVENTS)
    assert max(counts.values(), default=0) <= cap
    capped = {sid for sid, count in counts.items() if count == cap}
    sessions = {row['session_id']: row for row in local['sessions']}
    diagnostics = {row['session_id']: row for row in diagnostics}
    for sid in capped:
        assert sessions[sid]['ended_at'] is not None
        assert sessions[sid]['ended_at'] >= sessions[sid]['started_at']
        assert diagnostics[sid]['termination_reason'] == 'max_events'
        assert diagnostics[sid]['truncated_session'] is True
        assert diagnostics[sid]['as_of_at'] == sessions[sid]['ended_at']
    return len(capped)


def test_large_head_session_caps_close_offline_and_online_ledgers(world, large_arm, record_property):
    kind = large_arm['kind']
    cap = world['config']['source_simulation']['max_events_per_session']
    entry, result = large_arm['entry'], large_arm['result']
    future = pairs._future(result)
    assert result['state']['coupon_sent_at'] == entry['as_of_at']
    offline_caps = _assert_session_caps(future, result['session_diagnostics'], cap)
    sessions = len(future['sessions'])
    pairs._accounting(result['local'], entry['as_of_at'], 28)
    env = _env(world)
    env.reset(SEED)
    private = env.state['canonical_type_response']
    private['canonical_type'] = kind
    private.update(population_effect.effect_offsets(world['models']['large'], kind, private['latent_coefficients']))
    _schedule_start(env)
    failed = False
    try:
        env.advance(1, 28)
    except RuntimeError as error:
        assert 'session cap reached' in str(error)
        failed = True
    online_future = pairs._future({'local': _local(env.records), 'as_of_at': env.decision_start,
        'outcome_end_at': env.episode_end})
    online_caps = _assert_session_caps(online_future, env.records['session_diagnostics'], cap)
    assert len(env.records['coupons']) == 1
    if failed:
        assert online_caps > 0 and env._failed and env._active is None
        with pytest.raises(RuntimeError, match='session cap'):
            env.advance(0, 7)
    else:
        assert online_caps == 0 and not env._failed
    pairs._accounting(_local(env.records), env.decision_start, 28)
    tables = env.tables
    validate_raw_dataset({name: tables[name] for name in RAW_COLUMNS}, tables['_metadata'])
    if kind == 'P':
        # Offline bank entry and online reset are different customers, so only
        # the offline path is guaranteed to reach the cap here; online cap
        # handling (RuntimeError + failed env) is asserted above when reached.
        assert offline_caps > 0, 'large P must exercise offline cap closure'
    record_property('session_caps', json.dumps({'type': kind, 'cap': cap,
        'offline_hit': offline_caps, 'offline_sessions': sessions,
        'online_hit': online_caps, 'online_sessions': len(online_future['sessions'])}))
    print(f'CAP_COUNTS {kind}: offline={offline_caps}/{sessions}, online={online_caps}/{len(online_future["sessions"])}, cap={cap}')
