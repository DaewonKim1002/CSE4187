from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import pandas as pd
import pytest

path = Path(__file__).resolve().parents[1]/'scripts/population_coupon_pairs.py'
spec = importlib.util.spec_from_file_location('population_coupon_pairs', path)
pairs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(pairs)


def fixture_bank():
    at = pd.Timestamp('2020-01-29T00:00:00Z')
    head = {'theta_mean': [0.]*5, 'theta_scale': [1.]*5, 'heads': {
        outcome: {kind: {'intercept': 0., 'weights': [0.]*5} for kind in ('P', 'SD')}
        for outcome in ('purchase', 'return')}}
    bank = []
    for index in range(1000):
        private = {'canonical_type': ('ST', 'P', 'SD', 'LC')[index % 4],
                   'canonical_probabilities': [.25]*4, 'latent_coefficients': [1., 2., 3., 4., .5]}
        bank.append({'customer_id': f'U{index}', 'actor': index % 4, 'as_of_at': at,
                     'state': {'canonical_type_response': private},
                     'local': {'sessions': [], 'events': [], 'orders': [], 'order_items': []}})
    def continuation(entry, parameters, treatment, days):
        uid = entry['customer_id']
        local = deepcopy(entry['local'])
        receipt = treatment in (1, 'receipt', 'zero_effect_receipt')
        forced = receipt or treatment == 'visit_only'
        clock = at if forced else at+pd.Timedelta(hours=1)
        redeem = bool(receipt and parameters is None)
        local['sessions'] = [{'session_id': uid+':S1', 'customer_id': uid, 'started_at': clock, 'ended_at': clock+pd.Timedelta(hours=1)}]
        purchase = {'event_id': uid+':E1', 'customer_id': uid, 'session_id': uid+':S1', 'event_at': clock,
                    'event_type': 'purchase', 'product_id': None, 'quantity': None, 'related_purchase_event_id': None}
        local['events'].append(purchase)
        if redeem:
            local['events'].append({'event_id': uid+':E2', 'event_at': clock, 'event_type': 'coupon_usage',
                'quantity': 1, 'product_id': 'A', 'order_line_no': 1, 'discount_minor': 10,
                'related_purchase_event_id': purchase['event_id'], 'coupon_id': uid+':C1'})
        local['events'].append({'event_id': uid+(':E3' if redeem else ':E2'), 'event_at': clock,
                                'customer_id': uid, 'session_id': uid+':S1',
                                'event_type': 'view', 'product_id': 'A', 'quantity': 1})
        local['orders'].append({'order_id': uid+':O1', 'purchase_event_id': purchase['event_id'],
            'coupon_id': uid+':C1' if redeem else None, 'gross_minor': 100, 'discount_minor': 10 if redeem else 0,
            'paid_minor': 90 if redeem else 100})
        local['order_items'].append({'order_id': uid+':O1', 'line_no': 1, 'product_id': 'A', 'quantity': 1, 'unit_price_minor': 100})
        return {'local': local, 'state': deepcopy(entry['state']), 'as_of_at': at, 'outcome_end_at': at+pd.Timedelta(days=days),
                'session_diagnostics': [{'session_id': uid+':S1', 'termination_reason': 'causal_policy_end', 'truncated_session': False}],
                'source_rng_state': {'uid': uid}, 'review_rng_state': {'review': uid}}
    protocol = {'paired': {'customers': 1000, 'seed': 1042, 'horizon_days': 42, 'mechanism_tolerance': 1e-12,
        'zero_effect': {'purchase_strength': 0., 'return_strength': 0., 'redemption_odds_multiplier': 0.}}}
    context = {'seed': 1042, 'effect_model': head, 'effect_model_sha256': 'head', 'calibration_world': {'exact': 'world'},
               'coupon_validity_days': 28, 'prefix_bank_sha256': 'prefix'}
    return bank, continuation, context, protocol


def test_same_bank_actual_paths_reproduce_without_conflating_coupon_ids(tmp_path):
    bank, continuation, context, protocol = fixture_bank()
    output = tmp_path/'paired'
    report = pairs.run_paired(bank, continuation, context, protocol, output)
    assert report['canonical_counts'] == {'ST': 250, 'P': 250, 'SD': 250, 'LC': 250}
    assert report['coupon_effect_contrast'] == 'receipt_minus_visit_only'
    assert report['zero_effect_gross_and_rng_exact']
    assert report['coupon_effect_by_type']['ST'] == {'sessions': 0, 'orders': 0, 'buyers': 0, 'redemptions': 250}
    assert {key.split('_sessions')[0] for key in report['contrasts']['ST'] if key.endswith('_sessions')} == {
        'control', 'visit_only', 'receipt', 'zero_effect_receipt'}
    dataset = tmp_path/'dataset'; dataset.mkdir()
    (dataset/'manifest.json').write_text(json.dumps({'private_validation_world': context['calibration_world'],
        'coupon_effect_head': {'model_sha256': 'head'}, 'private_initial_bank_reuse': {'bank_sha256': 'prefix'}}))
    tables = {name: [] for name in ('events', 'sessions', 'orders', 'order_items')}
    for entry in bank:
        result = continuation(entry, None, 0, 42)
        for name in tables:
            tables[name].extend(result['local'][name])
    for name, records in tables.items():
        pd.DataFrame(records).to_parquet(dataset/f'{name}.parquet', index=False)
    result = pairs.verify_existing_bank({'paired_output': output, 'dataset': dataset}, protocol)
    assert result['passed'] and result['raw_paths_replayed'] and result['world_matches_final']
    assert result['prefix_bank_sha256'] == 'prefix'
    with pytest.raises(ValueError, match='overwrite'):
        pairs.run_paired(bank, continuation, context, protocol, output)


def test_zero_path_and_accounting_failures_are_not_pass_flags():
    bank, continuation, context, protocol = fixture_bank()
    entry = bank[0]
    control = continuation(entry, None, 0, 42)
    bad = deepcopy(control)
    bad['local']['order_items'][0]['quantity'] = 240
    with pytest.raises(ValueError, match='per-line'):
        pairs._accounting(bad['local'], entry['as_of_at'], 28)
    receipt = continuation(entry, None, 1, 42)
    receipt['local']['events'][1]['event_at'] += pd.Timedelta(days=28)
    with pytest.raises(ValueError, match='coupon use'):
        pairs._accounting(receipt['local'], entry['as_of_at'], 28)
    private = entry['state']['canonical_type_response']
    row = {'canonical_type': 'ST', 'as_of_at': entry['as_of_at'], 'birth_traits_before': private,
           'birth_traits_after': private, 'prefix_before_sha256': 'same', 'prefix_after_sha256': 'same', 'arms': {}}
    for key in ('control', 'visit_only', 'receipt', 'zero_effect_receipt'):
        row['arms'][key] = {'local': deepcopy(control['local']), 'source_rng_state': {'x': 1},
                            'review_rng_state': {'x': 1}, 'birth_traits': private,
                            'as_of_at': entry['as_of_at'], 'outcome_end_at': entry['as_of_at']+pd.Timedelta(days=42),
                            'session_diagnostics': deepcopy(control['session_diagnostics'])}
    row['arms']['zero_effect_receipt']['source_rng_state']['x'] = 2
    with pytest.raises(ValueError, match='zero receipt'):
        pairs._check_rows([row], {'customers': 1}, 28)
    row['arms']['zero_effect_receipt']['source_rng_state']['x'] = 1
    row['arms']['receipt']['session_diagnostics'][0].update(termination_reason='max_events', truncated_session=True)
    with pytest.raises(ValueError, match='session cap'):
        pairs._check_rows([row], {'customers': 1}, 28)
    row['arms']['receipt']['session_diagnostics'][0]['termination_reason'] = 'window_boundary'
    row['arms']['receipt']['outcome_end_at'] -= pd.Timedelta(days=1)
    with pytest.raises(ValueError, match='full six-week'):
        pairs._check_rows([row], {'customers': 1}, 28)
