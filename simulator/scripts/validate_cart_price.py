"""Freeze and evaluate the single preregistered cart/price candidate, never fit it."""
from __future__ import annotations

import argparse
from collections import Counter
from copy import deepcopy
import heapq
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    return loaded


v = module(Path(__file__).with_name('validate_visit_persistence.py'), 'cart_validation_shared')
memory = module(Path(__file__).with_name('validate_visit_memory.py'), 'cart_validation_memory')
ACTIONS = ('view', 'cart', 'remove', 'purchase', 'end')


def reserved(uid):
    return (v.hashlib.sha256(f'42:{uid}'.encode()).digest()[0] < 205
            and v.hashlib.sha256(f'97:{uid}'.encode()).digest()[0] >= 205)


def proper_scores(users, outcomes, candidate, comparator, design):
    """Customer-macro proper scores; zero target support is never hidden."""
    candidate, comparator = np.asarray(candidate, float), np.asarray(comparator, float)
    outcomes = np.asarray(outcomes, int)
    if (not len(outcomes) or candidate.shape != comparator.shape or candidate.shape[0] != len(outcomes)
            or len(users) != len(outcomes) or candidate.ndim != 2):
        raise ValueError('source score needs matching nonempty conditional probability vectors')
    for probability in (candidate, comparator):
        if (not np.isfinite(probability).all() or (probability < 0).any()
                or not np.allclose(probability.sum(axis=1), 1., rtol=0, atol=1e-12)):
            raise ValueError('source conditional probabilities must be finite and normalized')
    if ((outcomes < 0) | (outcomes >= candidate.shape[1])).any():
        raise ValueError('source outcome class lies outside the frozen action space')
    index = np.arange(len(outcomes))
    bad = (candidate[index, outcomes] <= 0) | (comparator[index, outcomes] <= 0)
    if bad.any():
        return {'passed': False, 'records': len(outcomes), 'users': len(set(users)),
                'zero_target_support': int(bad.sum()), 'epsilon_used': False}
    truth = np.eye(candidate.shape[1])[outcomes]
    rows = pd.DataFrame({'user_id': users,
        'candidate_nll': -np.log(candidate[index, outcomes]), 'comparator_nll': -np.log(comparator[index, outcomes]),
        'candidate_brier': np.square(candidate - truth).sum(axis=1),
        'comparator_brier': np.square(comparator - truth).sum(axis=1)})
    macro = rows.groupby('user_id', sort=True).mean().reset_index()
    macro['delta'] = macro.candidate_nll - macro.comparator_nll
    interval = v.cluster_interval(macro, 'delta', replicates=design['bootstrap_replicates'], seed=design['bootstrap_seed'])
    means = macro.drop(columns='user_id').mean().to_dict()
    return {'passed': interval[1] < 0 and means['candidate_brier'] <= means['comparator_brier'],
            'records': len(rows), 'users': len(macro), 'zero_target_support': 0, 'epsilon_used': False,
            'customer_macro': means, 'delta_nll_ci95': interval,
            'observed_class_share': truth.mean(axis=0).tolist(), 'mean_predicted_share': candidate.mean(axis=0).tolist()}


def selected_probability_score(users, candidate, comparator, design):
    """SKU log score without allocating an observations-by-catalog matrix."""
    p, q = np.asarray(candidate, float), np.asarray(comparator, float)
    if (not len(p) or p.shape != q.shape or len(users) != len(p)
            or not np.isfinite(p).all() or not np.isfinite(q).all()
            or ((p < 0) | (p > 1) | (q < 0) | (q > 1)).any()):
        raise ValueError('selected SKU probabilities must be finite in[0,1]')
    if ((p == 0) | (q == 0)).any():
        return {'passed': False, 'records': len(p), 'zero_target_support': int(((p == 0) | (q == 0)).sum()), 'epsilon_used': False}
    macro = pd.DataFrame({'user_id': users, 'candidate_nll': -np.log(p), 'comparator_nll': -np.log(q)}).groupby('user_id').mean().reset_index()
    macro['delta'] = macro.candidate_nll - macro.comparator_nll
    interval = v.cluster_interval(macro, 'delta', replicates=design['bootstrap_replicates'], seed=design['bootstrap_seed'])
    return {'passed': float(macro.delta.mean()) < 0 and interval[1] < 0,
            'records': len(p), 'users': len(macro), 'zero_target_support': 0, 'epsilon_used': False,
            'customer_macro': macro.drop(columns='user_id').mean().to_dict(), 'delta_nll_ci95': interval}


def prequential_action_rows(data, states, policies, weights, activity, return_offsets, cutoff):
    """Update persistent-component evidence only when its target clock is past."""
    from simulate.v4.irl.fit_latent_shopping import valid_record_indices
    sessions = data['sessions']
    supported = (~sessions.invalid_total_cart & ~sessions.ambiguous_clock_sessions & ~sessions.is_censored)
    scored_sessions = supported & sessions.terminal_known_at.lt(cutoff)
    if not scored_sessions.any():
        return []
    evidence_indices = valid_record_indices(data, supported)
    selected = set(valid_record_indices(data, scored_sessions))
    groups = {str(uid): group for uid, group in data['records'].iloc[evidence_indices].groupby('user_id', sort=False)}
    activities = {str(uid): group for uid, group in activity.groupby('user_id', sort=False)}
    policies, return_offsets = np.asarray(policies), np.asarray(return_offsets)
    records = []
    for uid in sorted(set(groups) | set(activities)):
        pending, serial = [], 0
        posterior = np.log(np.asarray(weights, float))
        queries = []
        if uid in groups:
            queries.extend((row['at'], 0, int(index), row) for index, row in groups[uid].iterrows() if row['at'] < cutoff)
        if uid in activities:
            queries.extend((row['at'], 1, int(index), row) for index, row in activities[uid].iterrows() if row['at'] < cutoff)
        for clock, kind, index, row in sorted(queries, key=lambda query: query[:3]):
            while pending and pending[0][0] < clock:
                _, _, update = heapq.heappop(pending)
                posterior += update
            q = np.exp(posterior - logsumexp(posterior))
            if kind == 0:
                probability = q @ policies[:, states[index]]
                likelihood = policies[:, states[index], int(row.action)]
                if index in selected:
                    records.append((uid, index, int(row.action), probability))
                # A zero posterior component remains impossible, not hidden positive mass.
                with np.errstate(divide='ignore'):
                    update = np.log(likelihood)
            else:
                eta = float(row.base_logit) + return_offsets
                update = int(row.label) * eta - np.logaddexp(0, eta)
            heapq.heappush(pending, (row.target_at, serial, update))
            serial += 1
    return records


def action_score(rows, native, return_model, protocol):
    from simulate.v4.irl import fit_latent_shopping as shopping, fit_joint_latent_shopping as joint
    block = shopping._block(native)
    end = pd.Timestamp(block['return_activity']['panel_audit']['observation_end'])
    data = shopping.build_source(rows, end, available_actions=block['encoder'].get('available_actions'),
                                 lifecycle_memory=block['encoder'].get('lifecycle_memory'), cart_expiry_weeks=4)
    states, _ = shopping.encode(block['encoder'], data['features'])
    activity, _ = joint.build_activity_panel(rows, return_model)
    candidate = prequential_action_rows(data, states, block['component_policies'], block['mixture_weights'], activity,
                                        block['return_activity']['component_logit_offsets'], pd.Timestamp(protocol['cutoff_at']))
    control = block['single_reward_control']
    baseline = prequential_action_rows(data, states, [control['policy']], [1.], activity,
                                       control['return_logit_offsets'], pd.Timestamp(protocol['cutoff_at']))
    if [(uid, index, label) for uid, index, label, _ in candidate] != [(uid, index, label) for uid, index, label, _ in baseline]:
        raise ValueError('candidate/control source decision denominators differ')
    result = proper_scores([row[0] for row in candidate], [row[2] for row in candidate],
                           [row[3] for row in candidate], [row[3] for row in baseline], protocol['source_validation'])
    result.update(source_audit=data['audit'], scope='complete source97 sessions; checkout decisions and inferred END; preclock action/activity posterior')
    return result


def item_score(rows, base, kernel, protocol):
    from simulate.v4.simulator.cart_expiry import expire_cart
    from simulate.v4.simulator.item_choice import (compile_population_items, population_item_probabilities, _item_group, ITEM_RELATIONS)
    cutoff = pd.Timestamp(protocol['cutoff_at'])
    anchor = cutoff - pd.Timedelta(weeks=4)
    products = {str(product['product_id']): product for product in base['catalog']}
    catalog_index = compile_population_items(products)
    ablation = deepcopy(kernel)
    ablation['home_groups'] = {}
    ablation['global']['transitions'] = {}
    users, actual, predicted, baseline, sku_p, sku_q = [], [], [], [], [], []
    counts = Counter()
    for uid, history in rows.sort_values(['user_id', 'at', 'source_event_id'], kind='stable').groupby('user_id', sort=True):
        prefix = history.loc[history['at'].lt(anchor)]
        positive = prefix.loc[prefix.price_minor.gt(0)]
        preferred = positive.loc[positive.action.eq('purchase'), 'price_minor']
        if preferred.empty:
            preferred = positive.loc[positive.action.eq('view'), 'price_minor']
        if preferred.empty:
            counts['users_without_preanchor_preference'] += 1
            continue
        ordered = np.sort(preferred.to_numpy(float))
        profile = {'home_group': _item_group(prefix), 'preferred_price_minor': float(ordered[(len(ordered) - 1) // 2])}
        held, last_added, exposures = Counter(), {}, Counter()
        previous_action, previous_product, previous_session = 'start', None, None
        for row in history.itertuples(index=False):
            if row.at >= cutoff:
                break
            expire_cart(held, last_added, row.at, pd.Timedelta(weeks=4))
            if row.session != previous_session:
                previous_action, previous_product = 'start', None
            product = str(row.product_id)
            if row.at >= anchor and row.action in ('view', 'cart', 'remove'):
                counts['target_rows'] += 1
                if product not in products:
                    counts['outside_positive_training_catalog'] += 1
                elif row.action == 'remove' and not held[product]:
                    counts['unmatched_remove_unsupported'] += 1
                else:
                    p, _ = population_item_probabilities(kernel, profile, row.action, previous_action, previous_product, products,
                        held=held, exposures=exposures, catalog_index=catalog_index)
                    q, _ = population_item_probabilities(ablation, profile, row.action, previous_action, previous_product, products,
                        held=held, exposures=exposures, catalog_index=catalog_index)
                    relation = (0 if product == previous_product else 1 if held[product] else 2 if exposures[product] else 3)
                    def relation_mass(distribution):
                        mass = np.zeros(4)
                        for pid, probability in distribution.items():
                            index = 0 if pid == previous_product else 1 if held[pid] else 2 if exposures[pid] else 3
                            mass[index] += probability
                        return mass
                    users.append(str(uid));actual.append(relation);predicted.append(relation_mass(p));baseline.append(relation_mass(q))
                    sku_p.append(p.get(product, 0.));sku_q.append(q.get(product, 0.))
                    counts['actual_sku_zero_candidate_mass'] += p.get(product, 0.) <= 0
                    counts['actual_sku_zero_ablation_mass'] += q.get(product, 0.) <= 0
            if row.action == 'cart':
                held[product] += 1;last_added[product] = row.at
            elif row.action in ('remove', 'purchase'):
                held[product] -= min(held[product], 1)
            exposures[product] += 1
            previous_action, previous_product, previous_session = row.action, product, row.session
    result = selected_probability_score(users, sku_p, sku_q, protocol['source_validation'])
    result['relation_diagnostics'] = proper_scores(users, actual, predicted, baseline, protocol['source_validation'])
    result.update(counts=dict(counts), anchor_at=anchor.isoformat(), target_end_at=cutoff.isoformat(),
                  scope='actual runtime SKU target logloss; relation scores descriptive; fixed preanchor profile; matched remove and positive training catalog only')
    if counts['actual_sku_zero_candidate_mass'] or counts['actual_sku_zero_ablation_mass']:
        result['passed'] = False
    return result


def first_action_check(diagnostic, as_of, runtime_model=None):
    names = ['first_action_probability_' + action for action in ACTIONS]
    required = [*names, 'first_planned_action', 'first_planning_at', 'first_planned_at', 'first_planned_context', 'first_action_mask']
    if not set(required) <= set(diagnostic):
        raise ValueError('private first-planned-action trace is missing')
    selected = diagnostic.loc[diagnostic.first_planned_action.notna()].copy()
    if selected.empty or selected.customer_id.duplicated().any():
        raise ValueError('first planned trace must contain unique supported customers')
    at = pd.to_datetime(selected.first_planning_at, utc=True)
    if not (at.ge(as_of) & at.lt(as_of + pd.Timedelta(weeks=4))).all():
        raise ValueError('first planned action lies outside the frozen four-week window')
    probabilities = selected[names].to_numpy(float)
    if not np.isfinite(probabilities).all() or (probabilities < 0).any() or not np.allclose(probabilities.sum(axis=1), 1., rtol=0, atol=1e-12):
        raise ValueError('first planned action probabilities are not finite normalized vectors')
    if runtime_model is not None:
        from simulate.v4.irl.fit_latent_shopping import policy
        for position, row in enumerate(selected.itertuples()):
            context = json.loads(row.first_planned_context) if isinstance(row.first_planned_context, str) else row.first_planned_context
            actual = policy(runtime_model, context, int(row.latent_reward_component))
            if not np.allclose(probabilities[position], [actual[action] for action in ACTIONS], rtol=0, atol=1e-12):
                raise ValueError('logged first action probabilities differ from the actual runtime policy')
            if context['cart_total_quantity'] == 0 and probabilities[position, 2] != 0:
                raise ValueError('empty-cart remove probability must be zero')
            if context['session_decision_count'] == 0 and probabilities[position, 4] != 0:
                raise ValueError('START END probability must be zero')
            mask = json.loads(row.first_action_mask) if isinstance(row.first_action_mask, str) else row.first_action_mask
            if mask != {action: bool(probabilities[position, index] > 0) for index, action in enumerate(ACTIONS)}:
                raise ValueError('logged first-action support mask differs from the actual distribution')
    labels = selected.first_planned_action.map({action: index for index, action in enumerate(ACTIONS)})
    if labels.isna().any():
        raise ValueError('unknown first planned action')
    cells = []
    for index, action in enumerate(ACTIONS):
        mass = memory.poisson_binomial(probabilities[:, index])
        observed = int(labels.eq(index).sum())
        lower, upper = float(mass[:observed + 1].sum()), float(mass[observed:].sum())
        cells.append({'action': action, 'observed': observed, 'expected': float(probabilities[:, index].sum()),
                      'lower_tail': lower, 'upper_tail': upper, 'passed': lower >= .05 / 10 and upper >= .05 / 10})
    return {'passed': all(cell['passed'] for cell in cells), 'customers': len(selected), 'cells': cells,
            'familywise_alpha': .05, 'tail_alpha': .005, 'unit': 'one first planned action per customer, including later censored plans'}


def generated_descriptives(directory, frame):
    from simulate.v4.simulator.cart_expiry import expire_cart
    directory = Path(directory)
    with sqlite3.connect(f'file:{directory / "raw.sqlite"}?mode=ro', uri=True) as connection:
        events = pd.read_sql_query('SELECT * FROM events ORDER BY customer_id,event_at,event_id', connection)
        orders = pd.read_sql_query('SELECT * FROM orders', connection)
        items = pd.read_sql_query('SELECT * FROM order_items', connection)
    events['event_at'] = pd.to_datetime(events.event_at, utc=True)
    item_groups = {order: group for order, group in items.groupby('order_id', sort=False)}
    by_event = orders.set_index('purchase_event_id').order_id.to_dict()
    readds = adds = held_checkout_units = capacity_units = fulfilled_units = supported_checkouts = 0
    price_rows = []
    for uid, history in events.groupby('customer_id', sort=False):
        held, last_added = Counter(), {}
        for event in history.itertuples(index=False):
            expire_cart(held, last_added, event.event_at, pd.Timedelta(weeks=4))
            if event.event_type == 'cart':
                adds += 1;readds += held[event.product_id] > 0
                held[event.product_id] += int(event.quantity);last_added[event.product_id] = event.event_at
            elif event.event_type == 'remove_from_cart':
                held[event.product_id] -= int(event.quantity)
                if held[event.product_id] < 0:
                    raise ValueError('raw cart removal exceeded known unexpired stock')
            elif event.event_type == 'purchase':
                lines = item_groups[by_event[event.event_id]]
                available = sum(held.values())
                matched = 0
                for line in lines.itertuples(index=False):
                    amount = min(held[line.product_id], int(line.quantity))
                    matched += amount;held[line.product_id] -= amount
                if available:
                    supported_checkouts += 1;held_checkout_units += available;fulfilled_units += matched
                    capacity_units += min(available, int(lines.quantity.sum()))
                units = int(lines.quantity.sum())
                gross = sum(int(line.quantity) * int(line.unit_price_minor) for line in lines.itertuples(index=False))
                price_rows.append((str(uid), gross / units))
    sessions = pd.read_parquet(directory / 'session_diagnostics.parquet')
    depth = events.groupby('session_id').size().reindex(sessions.session_id, fill_value=0).to_numpy()
    natural = sessions.termination_reason.eq('causal_policy_end').to_numpy()
    classes = lambda values: np.bincount([v.count_class(int(value), positive=True) for value in values if value > 0], minlength=6).tolist()
    prices = pd.DataFrame(price_rows, columns=['user_id', 'mean_price_minor'])
    prices['log_price'] = np.log(prices.mean_price_minor)
    previous_price = prices.groupby('user_id').log_price.shift()
    correlation = prices.log_price.corr(previous_price) if previous_price.notna().sum() >= 3 else None
    common, strata = v.age_strata(frame)
    _, weighted = v.weighted_metrics(strata, maximum_count=int(common.post_count.max()))
    return {'cart_adds': adds, 'cart_readds': readds, 'checkout_with_known_held_stock': supported_checkouts,
            'cart_matched_units': fulfilled_units, 'held_units_at_supported_checkouts': held_checkout_units,
            'eligible_checkout_capacity_units': capacity_units,
            'unit_weighted_cart_fulfillment': fulfilled_units / capacity_units if capacity_units else None,
            'purchased_fraction_of_all_held_units': fulfilled_units / held_checkout_units if held_checkout_units else None,
            'purchase_unit_weighted_price_minor': sum(int(row.quantity) * int(row.unit_price_minor) for row in items.itertuples()) / int(items.quantity.sum()) if len(items) else None,
            'checkout_weighted_mean_price_minor': float(prices.mean_price_minor.mean()) if len(prices) else None,
            'lagged_checkout_log_price_correlation': float(correlation) if correlation is not None and np.isfinite(correlation) else None,
            'natural_end_sessions': int(natural.sum()), 'natural_end_depth_classes': classes(depth[natural]),
            'zero_action_sessions': int(np.sum(depth == 0)),
            'one_view_sessions': int((events.groupby('session_id').event_type.agg(list).map(lambda values: values == ['view'])).sum()),
            'termination_reasons': sessions.termination_reason.value_counts().to_dict(),
            'depth_scope': 'one generated purchase event is one checkout decision; right-censored sessions are not natural END',
            'source_age_common_n': len(common), 'source_age_weighted_post4w': weighted,
            'scope': 'descriptive fixed eligible1000 panel and source-age-common4w; annual extrapolation is not source-validated'}


def snapshot(inputs, protocol, protocol_path, inputs_path):
    root = Path(inputs['candidate_root']) / 'simulator'
    config = root / 'src/simulate/v4/config'
    for name, digest in protocol['frozen_assets'].items():
        if v.sha(config / name) != digest:
            raise ValueError('completed item1/coupon/review asset changed: ' + name)
    files = {key: v.sha(inputs[key]) for key in ('source_prepared', 'native_actor_model', 'source_base_model', 'return_model', 'checkout_helper', 'evaluation_contract')}
    baseline = Path(protocol_path).parent / protocol['baseline']['dataset']
    files['baseline_generation_manifest'] = v.sha(baseline / 'manifest.json')
    files['baseline_completion_manifest'] = v.sha(Path(protocol_path).parent / protocol['baseline']['completion'])
    files.update({key: v.sha(value) for key, value in inputs.items() if isinstance(value, str) and Path(value).is_file()})
    contract = json.loads(Path(inputs['evaluation_contract']).read_text())
    if contract['training_protocol_sha256'] != v.sha(protocol_path):
        raise ValueError('the evaluation contract belongs to another training protocol')
    if pd.Timestamp(contract['item_context_anchor'].split('=')[0]) != pd.Timestamp(protocol['cutoff_at']) - pd.Timedelta(weeks=4):
        raise ValueError('item context anchor differs from the prespecified pretarget window')
    if files['source_prepared'] != protocol['source_prepared_sha256']:
        raise ValueError('prepared source differs from the protocol')
    from simulate.v4.irl.fit_latent_shopping import _block
    native = _block(json.loads(Path(inputs['native_actor_model']).read_text()))
    population = json.loads((config / 'population_shopping.json').read_text())
    provenance = native.get('provenance', {})
    if (provenance.get('protocol_sha256') != v.sha(protocol_path)
            or provenance.get('prepared_source_sha256') != protocol['source_prepared_sha256']
            or '97:user_id' not in provenance.get('training_user_rule', '')):
        raise ValueError('native actor was not fitted under the frozen97-excluded contract')
    for key in ('encoder', 'action_mask', 'transition_csr', 'component_policies', 'component_offsets',
                'common_reward', 'mixture_weights', 'cart_inventory_contract'):
        if native[key] != population['latent_shopping'].get(key):
            raise ValueError('runtime action projection differs from the fitted native actor: ' + key)
    item = population['population']['item_choice']
    spending = population['population']['checkout_spending']
    base = json.loads(Path(inputs['source_base_model']).read_text())
    if (item.get('fit', {}).get('training_fold_seed') != 97
            or item.get('source', {}).get('protocol_sha256') != v.sha(protocol_path)
            or item['source'].get('base_artifact_sha256') != files['source_base_model']
            or item['source'].get('prepared_sha256') != protocol['source_prepared_sha256']
            or '97:user_id' not in base['source'].get('training_user_filter', '')
            or '97:user_id' not in spending['fit']['user_rule']
            or native['cart_inventory_contract'].get('cart_expiry_weeks') != 4
            or item['fit']['cart_expiry_weeks'] != 4
            or spending['cart_fulfillment'].get('cart_expiry_weeks') != 4
            or native['return_activity']['component_logit_offsets'] != population['latent_shopping']['return_activity']['component_logit_offsets']):
        raise ValueError('runtime item/spending/cart consumers differ from the frozen97-excluded fit')
    tests = set()
    for target in inputs['required_pytest_targets']:
        path = root / target.split('::')[0]
        tests.update(path.rglob('*.py')) if path.is_dir() else tests.add(path)
    return {'protocol_sha256': v.sha(protocol_path), 'inputs_sha256': v.sha(inputs_path), 'validator_sha256': v.sha(__file__),
            'shared_validator_sha256': v.sha(v.__file__), 'memory_validator_sha256': v.sha(memory.__file__),
            'world': v.fingerprint(inputs['candidate_root']), 'files': files,
            'tests_sha256': {str(path.relative_to(root)): v.sha(path) for path in sorted(tests)}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'inputs', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stage', choices=('freeze', 'final'), required=True)
    args = parser.parse_args()
    protocol, inputs = json.loads(args.protocol.read_text()), json.loads(args.inputs.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    current = snapshot(inputs, protocol, args.protocol, args.inputs)
    if args.stage == 'freeze':
        v.write(args.output / 'freeze.json', current)
        return
    frozen = json.loads((args.output / 'freeze.json').read_text())
    if frozen != current or (args.output / 'final.started.json').exists():
        raise ValueError('final world changed or its outcomes were already opened')
    exact = v.run_required_tests(inputs, args.output)
    if frozen != snapshot(inputs, protocol, args.protocol, args.inputs):
        raise ValueError('required tests changed the frozen world')
    run = json.loads(Path(inputs['candidate_run']).with_suffix('.run.json').read_text())
    if (run.get('code_assets_sha256', run.get('source_assets_sha256')) != frozen['world']
            or run.get('unchanged_during_run') is not True or run.get('returncode') != 0):
        raise ValueError('generation differs from the exact frozen world')
    v.claim_final(args.output, v.sha(args.output / 'freeze.json'), exact)
    try:
        rows = pd.read_parquet(inputs['source_prepared'])
        rows = rows.loc[rows.user_id.map(lambda uid: reserved(str(uid)))].copy()
        native = json.loads(Path(inputs['native_actor_model']).read_text())
        base = json.loads(Path(inputs['source_base_model']).read_text())
        return_model = json.loads(Path(inputs['return_model']).read_text())
        config = Path(inputs['candidate_root']) / 'simulator/src/simulate/v4/config'
        population = json.loads((config / 'population_shopping.json').read_text())
        kernel = population['population']['item_choice']
        action = action_score(rows, native, return_model, protocol)
        item = item_score(rows, base, kernel, protocol)
        checkout = module(inputs['checkout_helper'], 'frozen_checkout_evaluator').evaluate_checkout(inputs, protocol)
        frame, raw = v.cohort_from_dataset(inputs['candidate_run'], seed=1042, customers=1000)
        diagnostic = pd.read_parquet(Path(inputs['candidate_run']) / 'diagnostics.parquet')
        metadata = json.loads((Path(inputs['candidate_run']) / 'manifest.json').read_text())
        planned = first_action_check(diagnostic, pd.Timestamp(metadata['as_of_at']), population)
        active_ids = set(frame.loc[frame.post_count.gt(0)].index.str.removeprefix('1042:'))
        traced_ids = set(diagnostic.loc[diagnostic.first_planned_action.notna(), 'customer_id'].astype(str))
        if traced_ids != active_ids:
            raise ValueError('first-action trace does not cover exactly the observed post4w active customers')
        descriptive = generated_descriptives(inputs['candidate_run'], frame)
        baseline_directory = args.protocol.parent / protocol['baseline']['dataset']
        baseline_frame, baseline_raw = v.cohort_from_dataset(baseline_directory, seed=1042, customers=1000)
        baseline_descriptive = generated_descriptives(baseline_directory, baseline_frame)
        if frozen != snapshot(inputs, protocol, args.protocol, args.inputs):
            raise ValueError('world changed during final evaluation')
        report = {'passed': all(check['passed'] for check in (action, item, checkout, planned)),
                  'source_action': action, 'source_item': item, 'source_checkout': checkout,
                  'first_action_sampling': planned, 'raw': raw, 'descriptive': descriptive,
                  'cached_stage1_baseline': {'raw': baseline_raw, 'descriptive': baseline_descriptive,
                                             'scope': 'descriptive same seed and1000budget; regenerated worlds are not paired individual counterfactuals'},
                  'exact_tests': exact, 'publication_authorized': False}
        v.write(args.output / 'final.report.json', report)
    except Exception as error:
        v.write(args.output / 'final.failure.json', {'passed': False, 'error_type': type(error).__name__, 'error': str(error)})
        raise
    print(json.dumps({'passed': report['passed'], 'publication_authorized': False}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
