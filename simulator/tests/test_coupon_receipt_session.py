"""Receipt-session gates: fixed seed 42, small paired runtime fixtures, 1e-12 tolerance.

R5 reference is the pre-change working tree: engine SHA256
6e2c36dd5d17bc715afdecb2b48f79656c9b8e65c14f51ce2bb6eac201eedbae;
Main SHA256 edee8c68b4c515a79292250b5f55d2f9e32b6ab0cdf098cbfbd9b8e4c173ead8.
CSV bytes and RNG states are exact gates, not population effect-size validation.
"""
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulate.v4.data.weekly import build_experiment_log, build_weekly_panel
from simulate.v4.features import build_features
from simulate.v4.simulator import canonical_response
from simulate.v4.simulator import engine
from simulate.v4.simulator.coupon_receipt import receipt_at, receipt_hour_probabilities
from simulate.v4.simulator.raw_store import RAW_COLUMNS, validate_raw_dataset
from simulate.v4.validation import validate_directory
from test_customer_id_prefix import prefix_config, prefix_runs
from test_population_effect_runtime import SEED, _env, bank, world
from test_population_coupon_pairs import pairs
from test_v4_main_campaign import factory


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, default=str,
        separators=(',', ':')).encode()).hexdigest()


def _raw_hashes(tables):
    return {name: hashlib.sha256(tables[name].drop(columns='received_session_id', errors='ignore')
        .to_csv(index=False, lineterminator='\n').encode()).hexdigest() for name in RAW_COLUMNS}


def test_no_coupon_offline_bytes_and_rng_match_frozen_prechange(bank, world):
    assert _raw_hashes(bank['result'].tables) == {
        'customers': '6517e3209414518ca4783e67ae899987eaaa45dbc964f923fc4c68fccdc485f8',
        'products': '45ca8c3edc2e1cd291ee4e98d63770c7951e8f4c7a82695a1437ce5e56859e00',
        'sessions': '0913a5bfee3eb543ccd2a7201bf599ad50ebd581063605dd76e25303c3182da5',
        'events': 'f30188a8cda9f1a52f9137175d83ed4282948bbbf9df1f81ceddaa23fcb616cb',
        'orders': 'b3d554534bf73eb7a5dd9e29fdf13cddeb167d1f34d1253bd3b0bfc51b0d69bc',
        'order_items': '8e085d1c1c101e9de496f09f5a323e1581223f6b141dab79bacd95d3bba0f015',
        'coupons': '51808e23418a9bf5e473a75edcb83c60fd4bdabed471d52b74794c94891b74ca',
    }
    assert _hash(bank['context']['outer_rng_state']) == '16882ddb79ece67faec0d5ed9f53bbe58885d184f3678694b3d5b0c124a1e9bb'
    metadata = deepcopy(bank['result'].metadata)
    config = deepcopy(world['config'])
    config['source_simulation']['coupon_effect_model_path'] = '<synthetic-effect-head>'
    bundled_root = json.dumps(str(Path(config['source_simulation']['model_path']).parent))[1:-1]
    metadata['configuration_sha256'] = hashlib.sha256(json.dumps(config, sort_keys=True)
        .replace(bundled_root, '<bundled-config>').encode()).hexdigest()
    for key in ('schema_version', 'raw_schema_version', 'coupon_receipt_contract',
                'simulator_code_sha256', 'runtime_code_sha256', 'generation_fingerprint'):
        metadata.pop(key, None)
    # The installed coupon-strength asset is described in metadata; the no-coupon
    # raw bytes and RNG above stay identical, so normalize only those descriptions.
    for key in ('coupon_memory', 'marketing_effect_source'):
        metadata.pop(key, None)
    metadata.get('canonical_type_assignment', {}).pop('model_sha256', None)
    metadata.get('coupon_effect_calibration', {}).pop('aggregate_effects_recalibrated', None)
    dataset_id = metadata.pop('dataset_id')
    # Code provenance and its derived dataset identity change truthfully; the
    # fixture's temporary head path is represented by its stable name.
    normalized = json.dumps(metadata, sort_keys=True, default=str, separators=(',', ':'))
    normalized = normalized.replace(dataset_id, '<dataset>').replace(bundled_root, '<bundled-config>')
    assert hashlib.sha256(normalized.encode()).hexdigest() == '6ac074e4b3e3df5408877d88383b7e1dfa58fd3260f521ed9bbfd160518ae394'


def test_no_coupon_online_bytes_and_rng_match_frozen_prechange(world):
    env = _env(world)
    env.reset(SEED)
    for _ in range(4):
        env.advance(0, 7)
    assert _raw_hashes(env.tables) == {
        'customers': '9aee911a7070f57ef53aa74364694ee46728b20e6c322bd03121ce99af415c52',
        'products': '45ca8c3edc2e1cd291ee4e98d63770c7951e8f4c7a82695a1437ce5e56859e00',
        'sessions': 'f932279e41fa787751b57f67e845f6695dbccf9fcd32bccc854fa8d6bd587216',
        'events': 'cdf327536aab89effd8ec32d4cb1f40d1f6d506548882f45b31bceb7f07fc94b',
        'orders': '5401f37aae05cbeeb9aeec1fa406810223b77ebe105c29db36570769d020d737',
        'order_items': '99bba2ad43ada0e73008ed23839ea507f3c76c02cf50662c4bec66a0df74203c',
        'coupons': '51808e23418a9bf5e473a75edcb83c60fd4bdabed471d52b74794c94891b74ca',
    }
    assert {name: _hash(getattr(env, name).bit_generator.state) for name in
        ('rng', 'visit_rng', 'review_rng', 'response_rng', 'profile_rng')} == {
        'rng': '24d584a19dc4c2ffccebd8e46fdaa13305641ae6e4871b5db60a48050697634d',
        'visit_rng': '593dd158caa1e0222b2784644954b18ea645ce3ac491d67ffa7ce589dd8284eb',
        'review_rng': '2adb4e951c1565837e4b4cd340851888fdae75969f6c71c644bc0bcd43b10882',
        'response_rng': 'a9143f3ebf8fdb0fda756e058c425f989899fc22611f2e2fba905d3b53d3af8c',
        'profile_rng': '9013426a49aedb4d9f9835ff017516bb402456f612840934599e1221a2886729',
    }

    metadata = deepcopy(env.records['_metadata'])
    for key in ('raw_schema_version', 'coupon_receipt_contract'):
        metadata.pop(key, None)
    # Only the installed coupon-strength asset hash differs from the pre-change run.
    metadata['model_sha256']['canonical_type_model_path'] = '<canonical-asset>'
    assert _hash(metadata) == 'c9c2ea50802b63807ebd367fdc2d21004d6e5933ca08178efa221407d57f0da9'


def test_visit_only_and_zero_receipt_share_prefix_gross_path_and_rng(bank):
    for entry in bank['entries']:
        before = pairs._sha(entry['local'])
        control, visit, zero = [bank['continuation'](entry, None, arm, 28) for arm in
            ('control', 'visit_only', 'zero_effect_receipt')]
        assert pairs._sha(entry['local']) == before
        for result in (control, visit, zero):
            for name, rows in entry['local'].items():
                assert result['local'][name][:len(rows)] == rows
        t = entry['as_of_at']
        assert not any(row['started_at'] == t for row in control['local']['sessions'])
        assert any(t <= row['started_at'] < t + pd.Timedelta(days=1) for row in visit['local']['sessions'])
        assert not visit['coupons'] and len(zero['coupons']) == 1
        coupon = zero['coupons'][0]
        received = next(row for row in zero['local']['sessions']
            if row['session_id'] == coupon['received_session_id'])
        assert received['customer_id'] == coupon['customer_id'] == entry['customer_id']
        assert coupon['sent_at'] == t
        assert t <= received['started_at'] < t + pd.Timedelta(days=1)
        assert received['started_at'] == zero['state']['coupon_received_at']
        assert received['ended_at'] >= t
        assert pairs._sha(pairs._gross_path(visit['local'])) == pairs._sha(pairs._gross_path(zero['local']))
        for key in ('source_rng_state', 'review_rng_state', 'forced_session_rng_state', 'forced_review_rng_state'):
            assert visit[key] == zero[key]


def test_offline_receipt_attaches_to_synthetic_in_progress_session(bank):
    entry = deepcopy(bank['entries'][0])
    at = entry['as_of_at']
    current = entry['local']['sessions'][-1]
    current['ended_at'] = at + pd.Timedelta(days=1)
    entry['state']['last_end'] = current['ended_at']
    result = bank['continuation'](entry, None, 'receipt', 1)
    assert result['received_session_id'] == current['session_id']
    assert result['coupons'][0]['received_session_id'] == current['session_id']
    assert not any(row['started_at'] == at for row in result['local']['sessions'])


@pytest.mark.parametrize('duration', [0, 60, 3600])
def test_zero_effect_first_window_uses_snapshot_independent_of_receipt_length(bank, monkeypatch, duration):
    entry = deepcopy(bank['entries'][0])
    at = entry['as_of_at']
    monkeypatch.setattr(engine, 'receipt_at', lambda seed, uid, at, p: at)
    entry['local']['sessions'][-1]['ended_at'] = at + pd.Timedelta(seconds=duration)
    entry['state']['last_end'] = at + pd.Timedelta(seconds=duration)
    original = engine.shift_return_probability
    seen = []
    def probability(baseline, shift):
        seen.append((float(baseline), float(shift)))
        return original(baseline, shift)
    monkeypatch.setattr(engine, 'shift_return_probability', probability)
    for arm in ('control', 'visit_only', 'zero_effect_receipt'):
        seen.clear()
        result = bank['continuation'](entry, None, arm, 28)
        assert seen[0] == (entry['first_window']['baseline_probability'], 0.)
        for row in result['local']['sessions'][len(entry['local']['sessions']):]:
            assert row['started_at'] > at + pd.Timedelta(seconds=duration)


def test_online_receipt_restores_snapshot_window_and_probability(factory):
    env = factory(horizon_days=60)
    env.reset(SEED)
    at = env.now
    env._new_window()
    window = deepcopy(env._window)
    env._force_visit(at)
    while env._active is not None:
        env._emit_action()
    assert env._window['lower'] == at
    assert env._window['upper'] == at + pd.Timedelta(days=env.activity_days)
    assert env._window['logit'] == window['logit']
    assert env._window['draw'] == window['draw']
    assert env._next_window == window['upper']


def test_receipt_clock_reuses_fitted_start_hours_and_is_keyed_without_other_rng(bank):
    model = {'regular_anchor_hour_utc': 15, 'regular_pool': {
        'offsets_seconds': [[0, 3600], [7200]], 'frequencies': [1, 2]}}
    probability = receipt_hour_probabilities(model, {})
    np.testing.assert_array_equal(probability, np.array([0.]*15 + [.25, .25, .5] + [0.]*6))
    at = bank['entries'][0]['as_of_at']
    before = _hash(bank['context']['outer_rng_state'])
    clocks = [receipt_at(SEED, f'U{i:07d}', at, probability) for i in range(1000)]
    assert clocks == [receipt_at(SEED, f'U{i:07d}', at, probability) for i in range(1000)]
    assert all(at <= clock < at + pd.Timedelta(days=1) for clock in clocks)
    assert len(set(clocks)) == 1000
    assert _hash(bank['context']['outer_rng_state']) == before
    counts = np.bincount([clock.hour for clock in clocks], minlength=24)
    assert (np.abs(counts - 1000*probability) <= 5*np.sqrt(1000*probability*(1-probability)) + 1).all()


def test_online_receipt_attaches_to_synthetic_in_progress_session(factory, monkeypatch):
    env = factory(horizon_days=7, response_sampler=lambda env, at:
        {'response_selected': True, 'response_ready_at': at})
    env.reset(SEED)
    at = env.now
    monkeypatch.setattr('simulate.v4.simulator.main_campaign.receipt_at', lambda seed, uid, at, p: at)
    monkeypatch.setattr('simulate.v4.simulator.coupon_receipt.receipt_at', lambda seed, uid, at, p: at)
    env._window = {'lower': at, 'upper': env.episode_end, 'potential': [], 'index': 0}
    env._start_session(at - pd.Timedelta(seconds=1), None)
    sid = env._active['id']
    env._active['planned'] = (at + pd.Timedelta(seconds=1), 'view', 0.)
    env.advance(1, 1)
    assert env.records['coupons'][0]['received_session_id'] == sid
    assert not any(row['started_at'] == at for row in env.records['sessions'])
    validate_raw_dataset({name: env.tables[name] for name in RAW_COLUMNS}, env.tables['_metadata'])


@pytest.mark.parametrize('kind', ['P', 'SD', 'ST', 'LC'])
def test_receipt_first_choice_has_type_sign_and_five_week_zero(bank, kind):
    entry = deepcopy(bank['entries'][0])
    entry['state']['canonical_type_response']['canonical_type'] = kind
    visit = bank['continuation'](entry, None, 'visit_only', 1)
    receipt = bank['continuation'](entry, None, 'receipt', 1)
    baseline = visit['state']['first_planned_action_trace']
    treated = receipt['state']['first_planned_action_trace']
    assert pd.Timestamp(treated['first_planning_at']) == receipt['state']['coupon_received_at']
    p0, p1 = [row['first_action_probability_purchase'] for row in (baseline, treated)]
    assert p1 > p0 if kind == 'P' else p1 < p0 if kind == 'SD' else p1 == p0
    private = receipt['state']['canonical_type_response']
    for age in (0, 7, 14, 21, 28, 35, 42):
        offsets = canonical_response.response_offsets(private, [age])
        for outcome in ('purchase', 'return'):
            value = offsets[outcome]
            if age >= 35 or kind in ('ST', 'LC'):
                assert value == 0.
            else:
                assert value > 0 if kind == 'P' else value < 0


def test_legacy_receipt_ledger_directory_weekly_and_experiment_exports(prefix_runs, prefix_config, tmp_path):
    _, result = prefix_runs
    tables, coupons = result.tables, result.tables['coupons']
    assert len(coupons) > 0
    joined = coupons.merge(tables['sessions'], left_on='received_session_id', right_on='session_id',
        suffixes=('_coupon', '_session'), validate='one_to_one')
    assert joined.customer_id_coupon.eq(joined.customer_id_session).all()
    assert joined.started_at.ge(joined.sent_at).all()
    assert joined.started_at.lt(joined.sent_at + pd.Timedelta(days=1)).all()
    assert joined.sent_at.le(joined.ended_at).all()
    diagnostics = tables['session_diagnostics'].set_index('session_id')
    assert diagnostics.loc[coupons.received_session_id, 'session_origin'].eq('coupon_receipt').all()
    assert 'session_origin' not in tables['sessions'] and 'session_origin' not in tables['events']
    output = tmp_path / 'receipt-ledger'
    result.save(output)
    report = validate_directory(output, Path(prefix_config['source_simulation']['model_path']))
    assert report['exact_checks_passed'], report
    panel = build_weekly_panel(tables, result.metadata)
    experiment = build_experiment_log(tables, result.metadata)
    assert panel.sessions.sum() == len(tables['sessions'])
    assert panel.coupons_sent.sum() == len(coupons)
    assert experiment.factual_no_session.astype(int).tolist() == experiment.factual_churn_label.tolist()
    assert panel.net_revenue_minor.sum() == tables['orders'].paid_minor.sum()
    assert panel.redemption_discount_cost_minor.sum() == tables['orders'].discount_minor.sum()
    at = pd.Timestamp(result.metadata['as_of_at']) + pd.Timedelta(minutes=31)
    feature_tables = {**tables, '_metadata': result.metadata}
    features = build_features(feature_tables, as_of_at=at).set_index('customer_id')
    # This legacy source fixture retains its named 30d feature contract.
    recent = tables['sessions'].loc[tables['sessions'].started_at.ge(at-pd.Timedelta(days=30))
        & tables['sessions'].started_at.lt(at)].groupby('customer_id').size()
    assert features.session_count_30d.to_dict() == recent.reindex(features.index, fill_value=0).to_dict()
    for frame in (panel, experiment, features):
        assert frame.attrs['coupon_receipt_contract'] == 'session_v1'
    assert result.metadata['raw_schema_version'] == 6
    assert result.metadata['coupon_receipt_contract'] == 'session_v1'


def _online_from_entry(world, bank, entry):
    """Put the online actor on the same private prefix, catalog and source stream."""
    env = _env(world)
    env.reset(SEED)
    env.uid, env.profile = entry['customer_id'], deepcopy(entry['profile'])
    env.source_profile_id, env.component = env.profile['profile_id'], entry['actor']
    env.home_groups = deepcopy(bank['context']['source_model']['home_groups'])
    env._policy = np.asarray(env.latent['component_policies'][env.component])
    env._shifted_policies = {0.: env._policy}
    env.state = deepcopy(entry['state'])
    env.state['observed_session_number'] = env.state['sessions']
    env.state.setdefault('last_purchase_session', None)
    if 'return_dynamics' in env.state:
        env.state['return_state'] = env.state['return_dynamics']
    env.origin = env.origin_clock = entry['signed_up_at']
    env.now = env.decision_start = entry['as_of_at']
    env.episode_end = env.now + pd.Timedelta(days=1)
    for name, rows in entry['local'].items():
        env.records[name] = deepcopy(rows)
    env.records['session_diagnostics'] = []
    env.records['runtime_lifecycle'] = []
    env._last_start = entry['local']['sessions'][-1]['started_at']
    env._lifecycle_phase = 'HOME'
    env._active = env._window = None
    env._basket_banks = {}
    env._next_window = env.now
    key = json.dumps(['source-event-stream-v1', SEED, env.uid, 'coupon-calibrated-outcome']).encode()
    env.rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], 'big'))
    env.review_rng = deepcopy(entry['state']['review_rng'])
    env._reviews = deepcopy(entry['state']['reviews'])
    env._prior_orders = deepcopy(entry['state']['prior_orders'])
    env._review_queue = []
    return env


@pytest.mark.parametrize('arm', ['visit_only', 'zero_effect_receipt'])
def test_offline_online_same_forced_session_and_session_rng(world, bank, arm, monkeypatch):
    entry = deepcopy(bank['entries'][0])
    entry['state']['canonical_type_response']['canonical_type'] = 'LC'
    result = bank['continuation'](entry, None, arm, 1)
    env = _online_from_entry(world, bank, entry)
    if arm == 'visit_only':
        sid = env._force_visit(result['state']['coupon_received_at'], origin='visit_only')
        while env._active is not None:
            env._emit_action()
    else:
        env.response_sampler = lambda env, at: deepcopy(result['state']['coupon_response'])
        def run_receipt_only(until):
            while env._active is not None:
                env._emit_action()
        monkeypatch.setattr(env, '_run_until', run_receipt_only)
        env.advance(1, 1)
        sid = env.records['coupons'][0]['received_session_id']
    offline_session = next(row for row in result['local']['sessions'] if row['session_id'] == sid)
    assert env.records['sessions'][-1] == offline_session
    def session_path(local):
        future = pairs._future({'local': local, 'as_of_at': entry['as_of_at'],
            'outcome_end_at': entry['as_of_at'] + pd.Timedelta(days=1)})
        future['events'] = [row for row in future['events'] if row.get('session_id') == sid]
        purchases = {row['event_id'] for row in future['events'] if row['event_type'] == 'purchase'}
        future['orders'] = [row for row in future['orders'] if row['purchase_event_id'] in purchases]
        orders = {row['order_id'] for row in future['orders']}
        future['order_items'] = [row for row in future['order_items'] if row['order_id'] in orders]
        future['sessions'] = [row for row in future['sessions'] if row['session_id'] == sid]
        return future
    assert session_path(result['local'])['events'], 'agreement must exercise emitted session behavior'
    def normalized(local):
        path = session_path(local)
        purchase_orders = {row['purchase_event_id']: row['order_id'] for row in path['orders']}
        return pairs._comparison(path, purchase_orders)
    assert normalized(result['local']) == normalized(env.records)
    assert env.rng.bit_generator.state == result['forced_session_rng_state']
    assert env.review_rng.bit_generator.state == result['forced_review_rng_state']
