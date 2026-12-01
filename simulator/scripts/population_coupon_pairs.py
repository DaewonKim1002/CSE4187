"""Private paired validation of the existing accepted population, never parameter fitting."""
from collections import Counter, defaultdict
from copy import deepcopy
from datetime import datetime
import hashlib
import json
from pathlib import Path
import pickle

import numpy as np
import pandas as pd

from simulate.v4.simulator.canonical_response import response_offsets, shift_purchase_probabilities
from simulate.v4.simulator.outcomes import shift_return_probability
from simulate.v4.simulator.population_effect import effect_offsets
from simulate.v4.simulator.raw_store import RAW_COLUMNS, discount_minor


def _plain(value):
    if isinstance(value, dict):
        return {str(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(item) for item in value]
    if isinstance(value, (pd.Timestamp, datetime)):
        return value.isoformat()
    if isinstance(value, np.generic):
        return _plain(value.item())
    if isinstance(value, float) and np.isnan(value):
        return None
    return value


def _sha(value):
    return hashlib.sha256(json.dumps(_plain(value), sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _file_sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _future(result):
    local, start, end = result['local'], result['as_of_at'], result['outcome_end_at']
    events = [row for row in local['events'] if start <= row['event_at'] < end]
    purchase_ids = {row['event_id'] for row in events if row['event_type'] == 'purchase'}
    orders = [row for row in local['orders'] if row['purchase_event_id'] in purchase_ids]
    order_ids = {row['order_id'] for row in orders}
    return {'events': events, 'orders': orders,
            'sessions': [row for row in local['sessions'] if start <= row['started_at'] < end],
            'order_items': [row for row in local['order_items'] if row['order_id'] in order_ids]}


def _gross_path(local):
    """Coupon usage inserts raw IDs; compare its exact shopping/review path separately."""
    result = deepcopy(local)
    purchase_orders = {row['purchase_event_id']: row['order_id'] for row in result['orders']}
    result['events'] = [row for row in result['events'] if row['event_type'] != 'coupon_usage']
    for row in result['events']:
        row.pop('event_id', None)
        if row.get('related_purchase_event_id') is not None:
            row['related_purchase_event_id'] = purchase_orders.get(row['related_purchase_event_id'], row['related_purchase_event_id'])
    for row in result['orders']:
        row['purchase_event_id'] = row['order_id']
        for key in ('coupon_id', 'discount_minor', 'paid_minor'):
            row.pop(key, None)
    return result


def _accounting(local, start, validity_days):
    events = {row['event_id']: row for row in local['events']}
    lines = defaultdict(list)
    for line in local['order_items']:
        quantity = line['quantity']
        if isinstance(quantity, bool) or int(quantity) != quantity or not 1 <= quantity <= 2:
            raise ValueError('paired checkout quantity is outside its source-supported per-line unit support')
        lines[line['order_id']].append(line)
    uses = [row for row in local['events'] if row['event_type'] == 'coupon_usage']
    if len(uses) > 1:
        raise ValueError('single receipt redeemed repeatedly')
    for order in local['orders']:
        if not lines[order['order_id']] or order['purchase_event_id'] not in events:
            raise ValueError('paired order lost its purchase or item lines')
        gross = sum(row['quantity'] * row['unit_price_minor'] for row in lines[order['order_id']])
        if gross != order['gross_minor'] or not 0 <= order['discount_minor'] <= gross or order['paid_minor'] != gross-order['discount_minor']:
            raise ValueError('paired order money does not reconcile')
        usage = [row for row in uses if row['related_purchase_event_id'] == order['purchase_event_id']]
        if bool(order['coupon_id']) != bool(usage):
            raise ValueError('coupon accounting is disconnected from an actual purchase')
        if usage:
            use = usage[0]
            chosen = next((row for row in lines[order['order_id']] if row['line_no'] == use['order_line_no']), None)
            if (chosen is None or use['quantity'] != 1 or use['product_id'] != chosen['product_id']
                    or use['discount_minor'] != order['discount_minor']
                    or use['coupon_id'] != order['coupon_id']
                    or chosen['unit_price_minor'] != max(line['unit_price_minor'] for line in lines[order['order_id']])
                    or order['discount_minor'] != discount_minor(chosen['unit_price_minor'], .1)
                    or events[order['purchase_event_id']]['event_type'] != 'purchase'
                    or events[order['purchase_event_id']]['event_at'] != use['event_at']
                    or not start <= use['event_at'] < start+pd.Timedelta(days=validity_days)):
                raise ValueError('coupon use violates line, quantity or expiry accounting')


def _mechanism(head, coefficients, tolerance):
    for kind, sign in (('P', 1), ('SD', -1), ('ST', 0), ('LC', 0)):
        response = effect_offsets(head, kind, coefficients)
        for outcome in ('purchase', 'return'):
            base = response[outcome+'_offset']
            if not np.isfinite(base) or (sign and sign*base <= 0) or (not sign and base != 0):
                raise ValueError('type-specific effect sign violated')
            values = [response_offsets(response, [day])[outcome] for day in (0, 7, 14, 21, 28, 35, 42)]
            if not np.allclose(values, np.asarray([1, .8, .6, .4, .2, 0, 0])*base, atol=tolerance, rtol=0):
                raise ValueError('paper weekly receipt decay changed')
            if (response_offsets(response, [35, 42])[outcome] != 0 or response_offsets(response, [0], 0)[outcome] != 0
                    or response_offsets(response, [])[outcome] != 0):
                raise ValueError('zero-memory or zero-strength invariant violated')
            if not np.isclose(response_offsets(response, [0, 0])[outcome], np.sqrt(2)*base, atol=tolerance, rtol=0):
                raise ValueError('multiple-receipt diminishing exposure changed')
        for probability in (0., 1e-12, .01, .5, .99, 1-1e-12, 1.):
            shifted = shift_return_probability(probability, response['return_offset'])
            if not 0 <= shifted <= 1 or sign*(shifted-probability) < 0 or (not sign and shifted != probability):
                raise ValueError('conditional return probability sign violated')
            p = shift_purchase_probabilities([probability, 1-probability], response['purchase_offset'], purchase_index=0)
            purchase = p[0]/p.sum()
            if sign*(purchase-probability) < -tolerance or (not sign and purchase != probability):
                raise ValueError('conditional purchase probability sign violated')


def _check_rows(rows, paired, validity_days):
    counts = Counter()
    contrasts = defaultdict(lambda: Counter())
    soft_personas = defaultdict(lambda: Counter())
    terminations = defaultdict(Counter)
    depths = defaultdict(Counter)
    for row in rows:
        kind, arms = row['canonical_type'], row['arms']
        if row['birth_traits_before'] != row['birth_traits_after'] or row['prefix_before_sha256'] != row['prefix_after_sha256']:
            raise ValueError('paired continuation changed its accepted initial customer')
        if set(arms) != {'control', 'visit_only', 'receipt', 'zero_effect_receipt'}:
            raise ValueError('paired validation requires control, visit_only, receipt and zero_effect_receipt')
        visit, zero = arms['visit_only'], arms['zero_effect_receipt']
        if _sha(_gross_path(visit['local'])) != _sha(_gross_path(zero['local'])):
            raise ValueError('zero receipt changed the visit-only gross shopping path')
        for key in ('source_rng_state', 'review_rng_state'):
            if _sha(visit[key]) != _sha(zero[key]):
                raise ValueError('zero receipt changed source/review noise relative to visit_only')
        if kind in ('ST', 'LC'):
            receipt = arms['receipt']
            if _sha(_gross_path(visit['local'])) != _sha(_gross_path(receipt['local'])):
                raise ValueError('zero-sign type changed its gross shopping path')
            for key in ('source_rng_state', 'review_rng_state'):
                if _sha(visit[key]) != _sha(receipt[key]):
                    raise ValueError('zero-sign type consumed different source/review noise')
        counts[kind] += 1
        for arm, result in arms.items():
            if (result['as_of_at'] != row['as_of_at']
                    or result['outcome_end_at'] != row['as_of_at']+pd.Timedelta(days=42)):
                raise ValueError('paired branch did not complete its full six-week followup')
            diagnostics = result['session_diagnostics']
            if any(item['termination_reason'] == 'max_events' for item in diagnostics):
                raise ValueError('paired branch hit the session cap and is unscorable')
            terminations[kind+':'+arm].update(item['termination_reason'] for item in diagnostics)
            session_depth = Counter(event.get('session_id') for event in result['local']['events']
                                    if event['event_type'] in ('view', 'cart', 'remove', 'purchase'))
            depths[kind+':'+arm].update(session_depth.get(item['session_id'], 0) for item in result['local']['sessions'])
            if result['birth_traits'] != row['birth_traits_before']:
                raise ValueError('a paired branch resampled type, q or coefficients')
            _accounting(result['local'], row['as_of_at'], validity_days)
            contrasts[kind][arm+'_sessions'] += len(result['local']['sessions'])
            contrasts[kind][arm+'_orders'] += len(result['local']['orders'])
            contrasts[kind][arm+'_buyers'] += bool(result['local']['orders'])
            contrasts[kind][arm+'_redemptions'] += sum(event['event_type']=='coupon_usage' for event in result['local']['events'])
            for role, weight in row.get('soft_personas', {}).items():
                soft_personas[role][arm+'_sessions'] += weight*len(result['local']['sessions'])
                soft_personas[role][arm+'_orders'] += weight*len(result['local']['orders'])
                soft_personas[role][arm+'_buyers'] += weight*bool(result['local']['orders'])
        for role, weight in row.get('soft_personas', {}).items():
            soft_personas[role]['effective_customer_mass'] += weight
    if len(rows) != paired['customers'] or sum(counts.values()) != paired['customers']:
        raise ValueError('paired bank customer count changed')
    return {'passed': True, 'customers': len(rows), 'canonical_counts': dict(counts),
            'contrasts': {kind: dict(values) for kind, values in contrasts.items()},
            'soft_persona_weighted_totals': {role: dict(values) for role, values in soft_personas.items()},
            'session_termination_counts': {key: dict(values) for key, values in terminations.items()},
            'observed_shopping_actions_per_session_histogram': {key: dict(values) for key, values in depths.items()},
            'persona_scope': 'P(source persona | fixed IRL actor) soft descriptive membership; never a hard customer label.',
            'interpretation': 'Actual-type paired scenario diagnostics; no historical rate acceptance targets.',
            'coupon_effect_contrast': 'receipt_minus_visit_only',
            'coupon_effect_by_type': {kind: {metric: values['receipt_'+metric]-values['visit_only_'+metric]
                for metric in ('sessions', 'orders', 'buyers', 'redemptions')}
                for kind, values in contrasts.items()},
            'zero_effect_gross_and_rng_exact': True, 'ST_LC_gross_and_rng_exact': True,
            'birth_traits_fixed': True, 'receipt_accounting_valid': True}


def run_paired(bank, continuation, context, protocol, output):
    paired = protocol['paired']
    if paired['customers'] != 1000 or paired['seed'] != 1042 or context['seed'] != 1042 or len(bank) != 1000 or paired['horizon_days'] != 42:
        raise ValueError('paired validation requires the frozen existing 1000/1042/six-week bank')
    if context.get('effect_model') is None:
        raise ValueError('paired validation requires a loaded learned effect head')
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    if (output/'manifest.json').exists() or (output/'paired_raw.private.pkl').exists():
        raise ValueError('preserve the existing paired evidence; do not overwrite it')
    rows = []
    transport = context.get('canonical_model', {}).get('persona_transport')
    for entry in bank:
        private = entry['state']['canonical_type_response']
        traits = {key: deepcopy(private[key]) for key in ('canonical_type', 'canonical_probabilities', 'latent_coefficients')}
        prefix = hashlib.sha256(pickle.dumps((entry['state'], entry['local']), protocol=5)).hexdigest()
        _mechanism(context['effect_model'], traits['latent_coefficients'], paired['mechanism_tolerance'])
        arms = {}
        for arm, parameters in (('control', None), ('visit_only', None), ('receipt', None),
                                ('zero_effect_receipt', paired['zero_effect'])):
            result = continuation(entry, parameters, arm, days=42)
            arms[arm] = {'local': _future(result), 'source_rng_state': result['source_rng_state'],
                         'review_rng_state': result['review_rng_state'],
                         'as_of_at': result['as_of_at'], 'outcome_end_at': result['outcome_end_at'],
                         'session_diagnostics': result['session_diagnostics'],
                         'purchase_order_ids': {row['purchase_event_id']: row['order_id'] for row in result['local']['orders']},
                         'birth_traits': {key: deepcopy(result['state']['canonical_type_response'][key]) for key in traits}}
        weights = {}
        if transport:
            counts = np.asarray(transport['soft_customer_counts'], float)[entry['actor']]
            weights = dict(zip(transport['cluster_personas'], (counts/counts.sum()).tolist()))
        rows.append({'customer_id': entry['customer_id'], 'canonical_type': traits['canonical_type'], 'soft_personas': weights,
                     'actor': entry['actor'], 'as_of_at': entry['as_of_at'], 'birth_traits_before': traits,
                     'birth_traits_after': {key: deepcopy(private[key]) for key in traits},
                     'prefix_before_sha256': prefix,
                     'prefix_after_sha256': hashlib.sha256(pickle.dumps((entry['state'], entry['local']), protocol=5)).hexdigest(), 'arms': arms})
    evidence = {'rows': rows, 'protocol_sha256': _sha(protocol), 'world': context['calibration_world'],
                'effect_model_sha256': context['effect_model_sha256'], 'effect_model': context['effect_model'],
                'prefix_bank_sha256': context.get('prefix_bank_sha256'), 'coupon_validity_days': context['coupon_validity_days']}
    raw = output/'paired_raw.private.pkl'
    with raw.open('xb') as stream:
        pickle.dump(evidence, stream, protocol=5)
    try:
        report = _check_rows(rows, paired, evidence['coupon_validity_days'])
    except Exception as error:
        (output/'paired_report.json').write_text(json.dumps({'passed': False, 'error': str(error), 'customers': len(rows)}, indent=2))
        raise
    (output/'paired_report.json').write_text(json.dumps(_plain(report), indent=2, allow_nan=False))
    manifest = {'protocol_sha256': _sha(protocol), 'world': context['calibration_world'],
                'effect_model_sha256': evidence['effect_model_sha256'], 'prefix_bank_sha256': evidence['prefix_bank_sha256'],
                'producer_sha256': _file_sha(__file__), 'file_sha256': {name: _file_sha(output/name) for name in ('paired_raw.private.pkl', 'paired_report.json')}}
    (output/'manifest.json').write_text(json.dumps(manifest, indent=2, allow_nan=False))
    return report


def _comparison(local, purchase_orders):
    numeric = {'quantity', 'unit_price_minor', 'offer_unit_price_minor', 'order_line_no', 'discount_minor',
               'rating', 'gross_minor', 'paid_minor', 'line_no'}
    normalized = {}
    for name, rows in local.items():
        result = []
        for row in rows:
            record = {}
            for key in RAW_COLUMNS[name]:
                if key == 'event_id' or name == 'sessions' and key == 'ended_at':
                    continue
                value = row.get(key)
                if value is None or isinstance(value, float) and np.isnan(value):
                    value = None
                elif key == 'purchase_event_id' or key == 'related_purchase_event_id':
                    value = purchase_orders.get(value, value)
                elif key in numeric:
                    value = int(value)
                record[key] = _plain(value)
            result.append(record)
        normalized[name] = sorted(result, key=lambda row: json.dumps(row, sort_keys=True))
    return normalized


def _final_bridge(dataset, rows):
    """Compare the same controls with actual output; censor future session endpoints."""
    events = pd.read_parquet(dataset/'events.parquet')
    orders = pd.read_parquet(dataset/'orders.parquet')
    items = pd.read_parquet(dataset/'order_items.parquet')
    sessions = pd.read_parquet(dataset/'sessions.parquet')
    purchase_orders = dict(zip(orders.purchase_event_id, orders.order_id))
    orders = orders.assign(_uid=orders.purchase_event_id.map(events.set_index('event_id').customer_id))
    items = items.assign(_uid=items.order_id.map(orders.set_index('order_id')._uid))
    grouped = [dict(tuple(frame.groupby(key, sort=False))) for frame, key in (
        (events, 'customer_id'), (orders, '_uid'), (items, '_uid'), (sessions, 'customer_id'))]
    for row in rows:
        start = row['as_of_at']; stop = start+pd.Timedelta(days=42)
        uid = row['customer_id']
        e = grouped[0].get(uid, events.iloc[:0])
        e = e.loc[e.event_at.ge(start) & e.event_at.lt(stop)]
        o = grouped[1].get(uid, orders.iloc[:0])
        o = o.loc[o.purchase_event_id.isin(e.loc[e.event_type.eq('purchase'), 'event_id'])]
        i = grouped[2].get(uid, items.iloc[:0])
        s = grouped[3].get(uid, sessions.iloc[:0])
        local = {'events': e.to_dict('records'), 'orders': o.to_dict('records'),
                 'order_items': i.loc[i.order_id.isin(o.order_id)].to_dict('records'),
                 'sessions': s.loc[s.started_at.ge(start) & s.started_at.lt(stop)].to_dict('records')}
        control = row['arms']['control']
        if _sha(_comparison(local, purchase_orders)) != _sha(_comparison(control['local'], control['purchase_order_ids'])):
            raise ValueError('paired control does not match the same actual final no-coupon prefix')
    return {'raw_control_vs_final_exact': True,
            'bridge_scope': 'Exact raw events/orders/items and STARTs in [t0,t0+6w), with purchase-ID translation; clipped last-session ENDs excluded.'}


def verify_existing_bank(inputs, protocol):
    output = Path(inputs['paired_output'])
    manifest = json.loads((output/'manifest.json').read_text())
    if manifest['protocol_sha256'] != _sha(protocol) or manifest['producer_sha256'] != _file_sha(__file__):
        raise ValueError('paired protocol or executing validation code differs')
    for name, expected in manifest['file_sha256'].items():
        if _file_sha(output/name) != expected:
            raise ValueError('paired raw/report evidence changed: '+name)
    with (output/'paired_raw.private.pkl').open('rb') as stream:
        evidence = pickle.load(stream)
    if any(evidence[key] != manifest[key] for key in ('protocol_sha256', 'world', 'effect_model_sha256', 'prefix_bank_sha256')):
        raise ValueError('paired evidence binding differs from its manifest')
    for row in evidence['rows']:
        _mechanism(evidence['effect_model'], row['birth_traits_before']['latent_coefficients'], protocol['paired']['mechanism_tolerance'])
    report = _check_rows(evidence['rows'], protocol['paired'], evidence['coupon_validity_days'])
    if _sha(report) != _sha(json.loads((output/'paired_report.json').read_text())):
        raise ValueError('paired report does not reproduce from saved raw paths')
    metadata_path = Path(inputs['dataset'])/'manifest.json'
    metadata = json.loads(metadata_path.read_text())
    if (metadata.get('private_validation_world') != evidence['world']
            or metadata.get('coupon_effect_head', {}).get('model_sha256') != evidence['effect_model_sha256']):
        raise ValueError('paired world/head differs from the actual final dataset')
    if evidence['prefix_bank_sha256'] is not None and metadata.get('private_initial_bank_reuse', {}).get('bank_sha256') != evidence['prefix_bank_sha256']:
        raise ValueError('paired accepted prefix differs from the actual final dataset')
    bridge = _final_bridge(Path(inputs['dataset']), evidence['rows'])
    return {**report, **bridge, 'raw_paths_replayed': True, 'world_matches_final': True,
            'prefix_bank_sha256': evidence['prefix_bank_sha256'], 'effect_model_sha256': evidence['effect_model_sha256']}
