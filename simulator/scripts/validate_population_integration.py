"""Freeze and verify one final1000 population dataset and its paired evidence.

No fitting, customer generation, target-rate matching or extra random customers.
Source scores are reusable only through their exact frozen nuisance bindings.
"""
from __future__ import annotations

import argparse
from functools import cache
import importlib.util
import json
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


@cache
def shared():
    return module(Path(__file__).with_name('validate_visit_persistence.py'), 'population_integration_shared')


def bound_manifest(path):
    """Verify actual evidence bytes, not only a saved pass flag."""
    path = Path(path)
    bindings = json.loads(path.read_text()).get('file_sha256')
    if not isinstance(bindings, dict) or not bindings:
        raise ValueError('evidence needs a nonempty file_sha256 manifest')
    actual = {}
    for name, expected in bindings.items():
        target = Path(name) if Path(name).is_absolute() else path.parent / name
        value = shared().sha(target)
        if value != expected:
            raise ValueError('evidence bytes changed: ' + name)
        actual[str(target.resolve())] = value
    return actual


def checkout_cells(traces, poisson_binomial):
    """One checkout/customer; conditional57-cell family, no sequential IID claim."""
    if not traces:
        raise ValueError('no first-checkout support')
    probabilities = np.column_stack(([t['intent']['probabilities48'] for t in traces],
        [t['first_unit_price_probabilities'] for t in traces], [t['first_unit_held_probability'] for t in traces]))
    if (probabilities.shape != (len(traces), 57) or not np.isfinite(probabilities).all()
            or ((probabilities < 0) | (probabilities > 1)).any()
            or not np.allclose(probabilities[:, :48].sum(axis=1), 1., rtol=0, atol=1e-12)
            or not np.allclose(probabilities[:, 48:56].sum(axis=1), 1., rtol=0, atol=1e-12)):
        raise ValueError('checkout family needs48+8 normalized cells and one Bernoulli probability')
    intent = np.asarray([t['intent']['chosen_class'] for t in traces])
    price = np.asarray([t['first_unit_price_class'] for t in traces])
    held = np.asarray([t['first_unit_was_held'] for t in traces])
    if (not np.isin(intent, np.arange(48)).all() or not np.isin(price, np.arange(8)).all()
            or not np.isin(held, [False, True]).all()):
        raise ValueError('checkout labels outside the prescribed support')
    observed = np.column_stack((np.eye(48)[intent.astype(int)], np.eye(8)[price.astype(int)], held))
    tail = .05 / (2 * 57)
    cells = []
    for index in range(57):
        mass = poisson_binomial(probabilities[:, index])
        count = int(observed[:, index].sum())
        lower, upper = float(mass[:count + 1].sum()), float(mass[count:].sum())
        cells.append({'cell': index, 'observed': count, 'expected': float(probabilities[:, index].sum()),
                      'lower_tail': lower, 'upper_tail': upper, 'passed': lower >= tail and upper >= tail})
    return {'passed': all(row['passed'] for row in cells), 'customers': len(traces), 'cells': cells,
            'familywise_alpha': .05, 'tail_alpha': tail, 'unit': 'one first checkout percustomer'}


def source_score_rows(rows, *, replicates, seed):
    """Recompute proper scores from reserved, model-replayed source probabilities.

    Caller must independently bind/replay the probability producer. Types remain
    latent: each probability is already marginalized over the source latent law.
    Repeated source observations are clustered by user, never by receipt row.
    """
    required = {'user_id', 'metric', 'probability', 'baseline_probability', 'weight'}
    if not required <= set(rows) or rows.empty or type(replicates) is not int or replicates < 1:
        raise ValueError('source evidence needs reserved weighted binary probability rows')
    numeric = rows[['probability', 'baseline_probability', 'weight']].to_numpy(float)
    if (rows[['user_id', 'metric']].isna().any().any() or not np.isfinite(numeric).all()
            or (numeric[:, 2] <= 0).any() or ((numeric[:, :2] < 0) | (numeric[:, :2] > 1)).any()):
        raise ValueError('invalid source labels, weights or probabilities')
    results = {}
    for index, (metric, group) in enumerate(rows.groupby('metric', sort=True)):
        p, q = (group[name].to_numpy(float) for name in ('probability', 'baseline_probability'))
        if metric == 'purchase' and {'purchases', 'clicks'} <= set(group) and group[['purchases', 'clicks']].notna().all().all():
            positive, negative = (group[name].to_numpy(float) for name in ('purchases', 'clicks'))
            counts = np.column_stack((positive, negative))
            if not np.isfinite(counts).all() or (counts < 0).any() or not np.equal(counts, np.floor(counts)).all() or ((positive+negative) <= 0).any():
                raise ValueError('purchase score needs positive integer action0/1 count support')
        else:
            if 'observed' not in group or not np.isin(group.observed.to_numpy(float), [0, 1]).all():
                raise ValueError('source observations must be binary labels or integer purchase/click counts')
            positive = group.observed.to_numpy(float)
            negative = 1-positive
        if any(((probability == 0) & (positive > 0) | (probability == 1) & (negative > 0)).any() for probability in (p, q)):
            raise ValueError('source likelihood has zero observed-target support; no epsilon imputation')
        weight = group.weight.to_numpy(float)

        def losses(probability):
            # Evaluate only observed terms: zero successes with p0 has zero
            # contribution, while positive successes with p0 were rejected.
            loss = np.zeros(len(probability))
            yes, no = positive > 0, negative > 0
            loss[yes] -= positive[yes]*np.log(probability[yes])
            loss[no] -= negative[no]*np.log1p(-probability[no])
            brier = positive*(1-probability)**2+negative*probability**2
            return loss*weight, brier*weight

        nll, brier = losses(p)
        base_nll, base_brier = losses(q)
        scores = pd.DataFrame({'user': group.user_id.astype(str).to_numpy(), 'weight': weight*(positive+negative),
            'nll': nll, 'baseline_nll': base_nll, 'brier': brier, 'baseline_brier': base_brier}).groupby('user', sort=True).sum()
        if len(scores) < 2:
            raise ValueError('a source heldout score needs at least two independent users; singleton bootstrap is unsupported')
        scores = scores.div(scores.weight, axis=0)
        delta = (scores.nll-scores.baseline_nll).to_numpy()
        rng = np.random.default_rng(seed+index)
        bootstrap = np.asarray([delta[rng.integers(len(delta), size=len(delta))].mean() for _ in range(replicates)])
        interval = np.quantile(bootstrap, [.025, .975]).tolist()
        results[str(metric)] = {'rows': len(group), 'observed_records': int((positive+negative).sum()), 'users': len(scores),
            'candidate_nll': float(scores.nll.mean()), 'baseline_nll': float(scores.baseline_nll.mean()),
            'candidate_brier': float(scores.brier.mean()), 'baseline_brier': float(scores.baseline_brier.mean()),
            'delta_nll': float(delta.mean()), 'delta_nll_ci95': interval,
            'passed': bool(interval[1] < 0 and scores.brier.mean() <= scores.baseline_brier.mean())}
    return {'passed': all(value['passed'] for value in results.values()), 'metrics': results,
            'unit': 'weighted-within-user then equal-user proper score; paired user bootstrap',
            'bootstrap_replicates': replicates, 'bootstrap_seed': seed}


def baseline_raw_invariance(candidate, baseline):
    """Same accepted people, exact no-coupon facts; metadata may gain diagnostics."""
    from simulate.v4.simulator.raw_store import load_raw_dataset, RAW_COLUMNS
    current, _ = load_raw_dataset(Path(candidate)/'raw.sqlite')
    previous, _ = load_raw_dataset(Path(baseline)/'raw.sqlite')
    keys = {'customers': ['customer_id'], 'products': ['product_id'], 'sessions': ['session_id'],
            'events': ['event_id'], 'orders': ['order_id'], 'order_items': ['order_id', 'line_no'], 'coupons': ['coupon_id']}
    counts = {}
    for name in RAW_COLUMNS:
        left, right = [tables[name].sort_values(keys[name]).reset_index(drop=True) for tables in (current, previous)]
        try:
            pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)
        except AssertionError as error:
            raise ValueError('no-coupon raw facts changed from the same-customer item2 baseline: '+name) from error
        counts[name] = len(left)
    return {'passed': True, 'tables': counts, 'scope': 'all canonical raw facts exact; metadata/private traces excluded'}


def line_quantity_contract(items):
    values = items.quantity.to_numpy(float)
    if (not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all()
            or ((values < 1) | (values > 2)).any()):
        raise ValueError('every actual order line must retain integer source support1..2')
    return {'passed': True, 'order_lines': len(values), 'maximum_quantity': int(values.max()) if len(values) else None,
            'quantity_ge10_revenue': 0, 'scope': 'all104w realized order lines, not only the traced first checkout'}


def verify_generation(inputs, metadata, world):
    v = shared()
    directory = Path(inputs['candidate_run'])
    record = json.loads(directory.with_suffix('.run.json').read_text())
    if (record.get('code_assets_sha256', record.get('source_assets_sha256')) != world
            or record.get('unchanged_during_run') is not True or record.get('returncode') != 0
            or record.get('output_manifest_sha256') != v.sha(directory/'manifest.json')
            or record.get('raw_database_sha256') != v.sha(directory/'raw.sqlite')):
        raise ValueError('final generation is not independently bound to its exact world/output bytes')
    if (metadata.get('seed') != 1042 or metadata.get('generation_time_spec') != 'native_4w_v1'
            or metadata.get('generation_window_days') != 28):
        raise ValueError('final dataset must retain seed1042 and native4w generation')
    start, end, at = map(pd.Timestamp, (metadata['observation_start_at'], metadata['observation_end_at'], metadata['as_of_at']))
    if at-start != pd.Timedelta(weeks=52) or end-at != pd.Timedelta(weeks=52):
        raise ValueError('final dataset must cover exactly104w,52w before and after')
    return {'passed': True, 'run_manifest_sha256': v.sha(directory.with_suffix('.run.json')),
            'output_manifest_sha256': record['output_manifest_sha256'], 'raw_database_sha256': record['raw_database_sha256']}


def check_reuse_chain(inputs, world):
    """Preserve original failures and reuse only unchanged source-scored models."""
    v = shared()
    completion_path = Path(inputs['stage1_completion'])
    completion = json.loads(completion_path.read_text())
    for name, expected in completion['evidence_sha256'].items():
        if v.sha(completion_path.parent/name) != expected:
            raise ValueError('stage1 evidence bytes changed: '+name)
    frozen = json.loads(Path(inputs['stage2_freeze']).read_text())
    for name in inputs['protected_stage2_files']:
        if world.get(name) != frozen['world'].get(name) or name not in world:
            raise ValueError('source-scored nuisance changed; cannot reuse: '+name)
    report = json.loads(Path(inputs['stage2_report']).read_text())
    item, action, checkout = (report[name] for name in ('source_item101', 'reused_source_action97', 'reused_nominal_checkout97'))
    for name, score in [('item101', item), ('action97', action)]:
        if score.get('passed') is not True or score.get('zero_target_support') != 0 or score['delta_nll_ci95'][1] >= 0:
            raise ValueError('reused source proper-score criterion failed: '+name)
        macro = score['customer_macro']
        if not np.isclose(macro['delta'], macro['candidate_nll']-macro['comparator_nll'], rtol=0, atol=1e-12):
            raise ValueError('reused source proper-score arithmetic changed')
    if (checkout.get('passed') is not True or action['customer_macro']['candidate_brier'] > action['customer_macro']['comparator_brier']
            or checkout['customer_macro_brier'] > checkout['independent_pool_brier']
            or report['failed_item97_preserved']['passed'] is not False):
        raise ValueError('source Brier gate or historical failed evidence changed')
    return {'passed': True, 'stage1_completion_sha256': v.sha(completion_path),
            'stage2_report_sha256': v.sha(inputs['stage2_report']), 'stage2_freeze_sha256': v.sha(inputs['stage2_freeze']),
            'reused_source_item101': item, 'reused_source_action97': action, 'reused_nominal_checkout97': checkout,
            'historical_item97_failure_preserved': report['failed_item97_preserved']}


def verify_checkouts(data, diagnostic, shopping, poisson_binomial):
    from simulate.v4.simulator.checkout_diagnostics import verify_checkout_trace, digest
    from simulate.v4.simulator.raw_store import cart_at
    customer_tables = module(Path(__file__).with_name('check_population_features.py'), 'integration_checkout_features').customer_tables
    at = pd.Timestamp(data['_metadata']['as_of_at'])
    purchases = data['events'].loc[data['events'].event_type.eq('purchase')].copy()
    clock = pd.to_datetime(purchases.event_at, utc=True)
    future = purchases.loc[clock.ge(at) & clock.lt(at+pd.Timedelta(weeks=4))].sort_values(['event_at', 'event_id'])
    selected = diagnostic.loc[diagnostic.first_checkout_trace.notna()]
    if selected.customer_id.duplicated().any() or set(selected.customer_id) != set(future.customer_id):
        raise ValueError('first checkout trace must cover exactly all post4w buyers')
    products = data['products'].set_index('product_id').to_dict('index')
    spending = shopping['population']['checkout_spending']
    orders = data['orders'].set_index('order_id')
    items = {key: group.sort_values('line_no') for key, group in data['order_items'].groupby('order_id')}
    first = future.drop_duplicates('customer_id').set_index('customer_id')
    by_purchase = data['orders'].set_index('purchase_event_id')
    metadata = data['_metadata']
    scope_start = pd.Timestamp(metadata['checkout_preference_check_scope_start_at'])
    expected_start = at if metadata.get('private_initial_bank_reuse') else pd.Timestamp(metadata['observation_start_at'])
    if scope_start != expected_start:
        raise ValueError('persistent preference check scope differs from actual fresh/reused prefix provenance')
    counts = purchases.loc[clock.ge(scope_start)].groupby('customer_id').size()
    traces = []
    for row in diagnostic.itertuples():
        total = int(counts.get(row.customer_id, 0))
        if row.checkout_preference_checks != total:
            raise ValueError('persistent spending preference was not checked on every checkout in its declared scope')
        preference = [float(row.checkout_preference_log_units), float(row.checkout_preference_log_price)]
        if not np.isfinite(preference).all() or (total and digest(preference) != row.checkout_preference_sha256):
            raise ValueError('persistent preference digest changed')
    for row in selected.itertuples():
        trace = json.loads(row.first_checkout_trace) if isinstance(row.first_checkout_trace, str) else row.first_checkout_trace
        verify_checkout_trace(trace, products, spending, spending.get('cart_fulfillment'), shopping['population']['item_choice'])
        purchase = first.loc[row.customer_id]
        order_id = by_purchase.loc[purchase.event_id, 'order_id']
        basket = [[item.product_id, int(item.quantity)] for item in items[order_id].itertuples()]
        local = customer_tables(data, row.customer_id)
        held = cart_at(local, row.customer_id, purchase.event_at, before_event_id=int(purchase.event_id))
        recorded = {pid: int(qty) for pid, qty in trace['alignment']['cart'] if qty > 0}
        if (trace['emission']['order_id'] != order_id or basket != trace['alignment']['output_basket']
                or orders.loc[order_id, 'gross_minor'] != trace['emission']['gross_minor'] or held != recorded):
            raise ValueError('checkout replay inputs/output do not match the actual raw first-order/cart prefix')
        preference = [float(row.checkout_preference_log_units), float(row.checkout_preference_log_price)]
        if trace['intent']['preference'] != preference:
            raise ValueError('first checkout used a different persistent preference')
        traces.append(trace)
    return {**checkout_cells(traces, poisson_binomial), 'whole_baskets_and_rng_replayed': True,
            'raw_order_and_prior_cart_matched': True, 'persistent_preference_checked_every_scoped_checkout': True,
            'preference_check_scope_start_at': scope_start.isoformat(),
            'past_preference_scope': 'captured prefix/AST binding; no fabricated retrospective checks' if metadata.get('private_initial_bank_reuse') else 'all generated history'}


def snapshot(inputs, protocol_path, inputs_path):
    v = shared()
    root = Path(inputs['candidate_root'])/'simulator'
    tests = set()
    for target in inputs['required_pytest_targets']:
        path = root/target.split('::')[0]
        tests.update(path.rglob('*.py')) if path.is_dir() else tests.add(path)
    return {'validator_sha256': v.sha(__file__), 'protocol_sha256': v.sha(protocol_path), 'inputs_sha256': v.sha(inputs_path),
        'world': v.fingerprint(inputs['candidate_root']),
        # Paired records are produced by the final generation callback. Their
        # prospective paths are bound by inputs_sha, actual bytes/world checked
        # after generation; they cannot exist in a pre-generation freeze.
        'files': {key: v.sha(value) for key, value in inputs.items() if key != 'paired_evidence_manifest'
                  and isinstance(value, str) and Path(value).is_file()},
        'source_evidence_files': bound_manifest(inputs['source_effect_evidence_manifest']),
        'baseline_raw_sha256': v.sha(Path(inputs['stage2_baseline_run'])/'raw.sqlite'),
        'baseline_manifest_sha256': v.sha(Path(inputs['stage2_baseline_run'])/'manifest.json'),
        'validator_dependencies_sha256': {name: v.sha(root/'scripts'/name) for name in (
            'validate_visit_persistence.py', 'validate_visit_memory.py', 'audit_visit_personas.py',
            'validate_cart_price.py', 'check_population_features.py', 'source_checkout_eval.py')},
        'required_test_sha256': {str(path.relative_to(root)): v.sha(path) for path in sorted(tests)}}


def verify_test_stamp(inputs, protocol_path, inputs_path, output):
    """Shared pre-callback/final guard: no second run of an unchanged test suite."""
    v = shared()
    output = Path(output)
    frozen = json.loads((output/'freeze.json').read_text())
    if snapshot(inputs, protocol_path, inputs_path) != frozen:
        raise ValueError('test stamp world, source evidence or required test files changed')
    stamp = json.loads((output/'tests.passed.json').read_text())
    exact = stamp['exact_tests']
    junit = output/'final.tests.xml'
    command = [sys.executable, '-m', 'pytest', *inputs['required_pytest_targets'], '-q', '--junitxml', str(junit)]
    cases = list(ET.parse(junit).getroot().iter('testcase')) if junit.exists() else []
    if (stamp['freeze_sha256'] != v.sha(output/'freeze.json') or exact.get('passed') is not True
            or exact.get('command') != command or exact.get('junit_sha256') != v.sha(junit)
            or exact.get('testcases') != len(cases) or not v.junit_passed(junit)):
        raise ValueError('pre-generation test stamp is missing, stale, skipped, empty or unsuccessful')
    return {**exact, 'stamp_sha256': v.sha(output/'tests.passed.json')}


def run(inputs, protocol, output, tests):
    if tests.get('passed') is not True or protocol['status'] != 'frozen':
        raise ValueError('final outcomes require frozen criteria and complete passing tests')
    v = shared()
    from simulate.v4.configuration import load_config
    from simulate.v4.data.loader import load_tables
    from simulate.v4.data.weekly import build_weekly_panel, build_experiment_log
    from simulate.v4.simulator.population_timing import materialize_visit_timing
    from simulate.v4.validation import validate_directory
    verify_exports_from_raw = module(Path(__file__).with_name('check_population_features.py'), 'integration_features').verify_exports_from_raw
    root = Path(__file__).parent
    memory = module(root/'validate_visit_memory.py', 'integration_memory')
    persona = module(root/'audit_visit_personas.py', 'integration_persona')
    cart = module(root/'validate_cart_price.py', 'integration_cart')
    config = load_config(inputs['final_config'])
    settings = config['source_simulation']
    shopping = json.loads(Path(settings['model_path']).read_text())
    canonical = json.loads(Path(settings['canonical_type_model_path']).read_text())
    gmm = json.loads(Path(settings['reward_gmm_model_path']).read_text())
    from simulate.v4.simulator.population_effect import load_effect
    if Path(settings['coupon_effect_model_path']).resolve() != Path(inputs['effect_model']).resolve():
        raise ValueError('the actual configured effect head differs from the fitted/verified artifact')
    load_effect(inputs['effect_model'], canonical, shopping, gmm)
    data = load_tables(inputs['candidate_run'])
    if len(data['customers']) != 1000 or data['treatments'].treatment.ne(0).any():
        raise ValueError('reuse exactly1000 seed1042 no-coupon customers')
    world = v.fingerprint(inputs['candidate_root'])
    generation = verify_generation(inputs, data['_metadata'], world)
    reuse = check_reuse_chain(inputs, world)
    official = validate_directory(Path(inputs['candidate_run']), Path(settings['model_path']), Path(inputs['source_prepared']))
    if official['exact_checks_passed'] is not True:
        raise ValueError('official raw/sidecar/probability/accounting validation failed')
    quantities = line_quantity_contract(data['order_items'])
    source = module(inputs['source_effect_replay_helper'], 'integration_source_effects').verify_existing_source_fit(inputs, protocol)
    if (source.get('passed') is not True or source.get('probabilities_replayed_from_model') is not True
            or source.get('effect_model_sha256') != v.sha(inputs['effect_model'])):
        raise ValueError('source score evidence must replay actual fitted model probabilities')
    score = source_score_rows(pd.read_parquet(inputs['source_effect_rows']),
        replicates=protocol['source_score']['bootstrap_replicates'], seed=protocol['source_score']['bootstrap_seed'])
    if set(score['metrics']) != {'purchase', 'return'}:
        raise ValueError('both source heads require independently scored observations')
    native = json.loads(Path(inputs['stage1_native_model']).read_text())
    runtime = materialize_visit_timing(json.loads(Path(settings['visit_timing_model_path']).read_text()), shopping['source'])
    visits = memory.generated_score({'candidate_run': inputs['candidate_run']}, native, runtime)
    frame, latent = persona.load_run(Path(inputs['candidate_run']), 1042, shopping, canonical, gmm, 'final')
    replay = latent['gmm']['exact_existing_draw_replay']
    if not replay['all_return_offsets_match_exactly'] or not replay['all_canonical_hard_draws_match']:
        raise ValueError('initial GMM/theta/canonical draw replay failed')
    diagnostics = pd.read_parquet(Path(inputs['candidate_run'])/'diagnostics.parquet')
    first = cart.first_action_check(diagnostics, pd.Timestamp(data['_metadata']['as_of_at']), shopping)
    checkout = verify_checkouts(data, diagnostics, shopping, memory.poisson_binomial)
    if Path(inputs['dataset']).resolve() != Path(inputs['candidate_run']).resolve():
        raise ValueError('paired readback must use the exact same final1000 dataset')
    paired_bytes = bound_manifest(inputs['paired_evidence_manifest'])
    paired = module(inputs['paired_replay_helper'], 'integration_paired').verify_existing_bank(inputs, protocol)
    if (paired.get('raw_paths_replayed') is not True or paired.get('world_matches_final') is not True
            or paired.get('effect_model_sha256') != source['effect_model_sha256']):
        raise ValueError('paired coupon proof lacks actual raw replay under the final world')
    if paired_bytes != bound_manifest(inputs['paired_evidence_manifest']):
        raise ValueError('paired evidence changed during readback')
    weekly, experiment = build_weekly_panel(data, data['_metadata']), build_experiment_log(data, data['_metadata'])
    if weekly.duplicated(['customer_id', 'reference_week']).any():
        raise ValueError('weekly export grain changed')
    forbidden = ('canonical_irl_', 'persona_soft_', 'profile_posterior', 'latent_reward_component', 'source_profile_id')
    if any(str(column).startswith(forbidden) for column in [*weekly, *experiment]):
        raise ValueError('private traits leaked into public exports')
    for public, raw in [('gross_revenue_minor', 'gross_minor'), ('net_revenue_minor', 'paid_minor'), ('redemption_discount_cost_minor', 'discount_minor')]:
        if int(weekly[public].sum()) != int(data['orders'][raw].sum()):
            raise ValueError('weekly export money does not reconcile: '+public)
    features = verify_exports_from_raw(inputs, data['_metadata'])
    baseline = baseline_raw_invariance(inputs['candidate_run'], inputs['stage2_baseline_run'])
    weekly.to_parquet(output/'weekly_panel.parquet', index=False)
    experiment.to_parquet(output/'experiment_log.parquet', index=False)
    return {'passed': all(value['passed'] for value in (score, visits, first, checkout, paired, features)),
        'generation': generation, 'reuse': reuse, 'official': official, 'line_quantities': quantities,
        'source_model_replay': source, 'source_proper_scores': score,
        'visits': visits, 'latent': latent, 'first_action': first, 'first_checkout': checkout, 'paired': paired,
        'paired_evidence_files': paired_bytes, 'features': features,
        'descriptive': cart.generated_descriptives(inputs['candidate_run'], frame), 'tests': tests, 'baseline_raw_invariance': baseline,
        'exports': {name: v.sha(output/name) for name in ('weekly_panel.parquet', 'experiment_log.parquet')},
        'publication_authorized': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('inputs', 'protocol', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--stage', choices=('freeze', 'tests', 'final'), required=True)
    args = parser.parse_args()
    inputs, protocol = json.loads(args.inputs.read_text()), json.loads(args.protocol.read_text())
    if protocol['status'] != 'frozen' or protocol['generation'] != {'customers': 1000, 'seed': 1042, 'weeks': 104, 'coupon_mode': 'none'}:
        raise ValueError('freeze exactly one1000-customer seed1042 native104w contract')
    v = shared()
    args.output.mkdir(parents=True, exist_ok=True)
    current = snapshot(inputs, args.protocol, args.inputs)
    if args.stage == 'freeze':
        v.write(args.output/'freeze.json', current)
        return
    frozen = json.loads((args.output/'freeze.json').read_text())
    if current != frozen or (args.output/'final.started.json').exists():
        raise ValueError('world/evidence changed or final outcomes already opened')
    if args.stage == 'tests':
        exact = v.run_required_tests(inputs, args.output)
        if snapshot(inputs, args.protocol, args.inputs) != frozen:
            raise ValueError('tests changed the frozen final world')
        v.write(args.output/'tests.passed.json', {'freeze_sha256': v.sha(args.output/'freeze.json'), 'exact_tests': exact})
        return
    exact = verify_test_stamp(inputs, args.protocol, args.inputs, args.output)
    v.claim_final(args.output, v.sha(args.output/'freeze.json'), exact)
    try:
        report = run(inputs, protocol, args.output, exact)
        if snapshot(inputs, args.protocol, args.inputs) != frozen:
            raise ValueError('world/evidence changed during final verification')
        v.write(args.output/'integration.report.json', report)
    except Exception as error:
        v.write(args.output/'final.failure.json', {'passed': False, 'error_type': type(error).__name__, 'error': str(error)})
        raise
    raise SystemExit(0 if report['passed'] else 1)


if __name__ == '__main__':
    main()
