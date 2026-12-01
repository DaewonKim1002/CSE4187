"""Evaluate the preregistered visit-count candidate; never fit or select a model.

Run internal, freeze, then final once. ``--inputs`` names baseline_root,
candidate_root, native_model, source_prepared, source_reference,
baseline_runs/candidate_runs (seed->dataset directory), and required_pytest_targets.
Final generation is performed separately against the frozen roots. A failed final
evaluation is preserved and cannot be overwritten or silently retried.
"""
from __future__ import annotations

import argparse
from collections import Counter
from datetime import datetime, timezone
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import scipy

PRIOR_LOWER = np.asarray([0, 1, 2, 3, 5, 9, 17])
POSITIVE_LOWER = PRIOR_LOWER[1:]
AGE_EDGES = np.asarray([13., 15., 17., 120 / 7 + 1e-9])
AGE_WEIGHTS = np.asarray([110, 162, 22]) / 294


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def write(path, document):
    with Path(path).open('x') as stream:
        json.dump(document, stream, indent=2, allow_nan=False)
        stream.write('\n')


def integer_count(value):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or value < 0:
        raise ValueError('session count must be an observed nonnegative integer')
    return int(value)


def count_class(value, *, positive=False):
    value = integer_count(value)
    if positive and not value:
        raise ValueError('positive-count law cannot score an inactive outcome')
    lower = POSITIVE_LOWER if positive else PRIOR_LOWER
    return int(np.searchsorted(lower, value, side='right') - 1)


def bank_pmf(bank):
    mass = np.zeros(6)
    offsets, frequencies = bank['offsets_seconds'], bank['frequencies']
    if (not offsets or len(offsets) != len(frequencies)
            or any(integer_count(n) == 0 for n in frequencies)
            or sum(frequencies) != bank['observed_windows']):
        raise ValueError('invalid positive template bank')
    for row, frequency in zip(offsets, frequencies):
        mass[count_class(len(row), positive=True)] += frequency
    probability = mass / bank['observed_windows']
    if not np.isfinite(probability).all() or not np.isclose(probability.sum(), 1., atol=1e-12, rtol=0):
        raise ValueError('invalid count probability vector')
    return probability


def integer_count_probabilities(bank):
    """Full integer law, without coarse classes or floating-point comparisons."""
    counts = Counter()
    for offsets, frequency in zip(bank['offsets_seconds'], bank['frequencies']):
        counts[len(offsets)] += integer_count(frequency)
    total = integer_count(bank['observed_windows'])
    if not counts or not total or sum(counts.values()) != total or 0 in counts:
        raise ValueError('invalid full positive count law')
    return {count: Fraction(frequency, total) for count, frequency in counts.items()}


def native_bundle_link(native, bundle, baseline_bundle, source):
    """The scored native count law must be the one used by the actual runtime."""
    from simulate.v4.irl.fit_visit_timing import _bank, validate_model
    from simulate.v4.simulator.population_timing import materialize_visit_timing

    validate_model(native)
    fields = ('schema_version', 'type', 'horizon_days', 'horizon_weeks', 'cutoff_at', 'fit_available_rule',
              'regular_anchor_hour_utc', 'observation_start_at', 'observation_end_at', 'seed')
    if (any(native.get(key) != bundle.get(key) for key in fields)
            or native['count_conditioning'] != bundle.get('count_conditioning')
            or native['training']['max_window_end_at'] != bundle.get('training', {}).get('max_window_end_at')):
        raise ValueError('native and bundled count metadata/support differ')
    if (bundle['entry'] != baseline_bundle['entry'] or set(bundle.get('groups', {})) != set(baseline_bundle.get('groups', {}))
            or any(group['entry'] != baseline_bundle['groups'][key]['entry'] for key, group in bundle.get('groups', {}).items())):
        raise ValueError('the bundled entry law differs from the fixed baseline')
    materialized = materialize_visit_timing(bundle, source)
    old = materialize_visit_timing(baseline_bundle, source)
    if any(materialized[key] != old[key] for key in ('entry_pool', 'entry_profile_banks')):
        raise ValueError('materialized entry banks differ from the fixed baseline')
    checks = []
    for index, previous in enumerate(PRIOR_LOWER):
        native_bank, native_scope = _bank(native, '__link_pooled__', False, bool(previous), prior_session_count=int(previous))
        runtime_bank, runtime_scope = _bank(materialized, '__link_pooled__', False, bool(previous), prior_session_count=int(previous))
        expected, actual = integer_count_probabilities(native_bank), integer_count_probabilities(runtime_bank)
        if expected != actual:
            raise ValueError(f'native-to-bundle full integer count probability law differs in prior bin {index}')
        left = right = Fraction(0)
        for count in range(1, max(expected) + 1):
            left += expected.get(count, Fraction(0))
            right += actual.get(count, Fraction(0))
            if left != right:
                raise ValueError(f'native-to-bundle count CDF differs in prior bin {index}')
        checks.append({'prior_bin': index, 'native_scope': native_scope, 'runtime_scope': runtime_scope,
                       'integer_support_size': len(expected), 'maximum_count': max(expected),
                       'exact_full_count_pmf': True, 'exact_count_cdf': True})
    return {'passed': True, 'metadata_support_equal': True, 'entry_banks_equal_baseline': True, 'bins': checks,
            'clock_scope': 'Clock histograms retain their declared finite synthetic-bank approximation; native first-time CDF equality is not asserted. Analytic/runtime CDF agreement is tested on the same materialized bank.'}


def training_protocol_hash(inputs, protocol_path):
    protocol = json.loads(Path(protocol_path).read_text())
    training_path = inputs.get('training_protocol_path', protocol_path)
    training = json.loads(Path(training_path).read_text())
    if any(protocol[key] != training[key] for key in ('training', 'source_prepared_sha256', 'source_training_cutoff_at')):
        raise ValueError('validation budget changes cannot alter the fitted source or training contract')
    digest = sha(training_path)
    if str(training_path) != str(protocol_path) and protocol.get('user_amendment', {}).get('previous_protocol_sha256') != digest:
        raise ValueError('validation budget amendment must retain its original training protocol hash')
    return digest


def check_native_bundle_files(inputs, protocol_path):
    config = Path(inputs['candidate_root']) / 'simulator/src/simulate/v4/config'
    baseline_path = Path(inputs['baseline_root']) / 'simulator/src/simulate/v4/config/population_visit_timing.json'
    bundle_path = config / 'population_visit_timing.json'
    native = json.loads(Path(inputs['native_model']).read_text())
    bundle = json.loads(bundle_path.read_text())
    baseline = json.loads(baseline_path.read_text())
    protocol = json.loads(Path(protocol_path).read_text())
    expected = {'native_model_sha256': sha(inputs['native_model']), 'protocol_sha256': training_protocol_hash(inputs, protocol_path),
                'baseline_population_sha256': sha(baseline_path), 'source_prepared_sha256': protocol['source_prepared_sha256']}
    if any(bundle.get('fit_provenance', {}).get(key) != value for key, value in expected.items()):
        raise ValueError('the executable visit bundle is not bound to the frozen native fit/protocol/source')
    if bundle['fit_provenance'].get('count_support') != native['count_conditioning']['support']:
        raise ValueError('executable bundle changed the original observed source support')
    source = json.loads((config / 'population_shopping.json').read_text())['source']
    report = native_bundle_link(native, bundle, baseline, source)
    report['files_sha256'] = {**expected, 'executable_bundle_sha256': sha(bundle_path)}
    return report


def ablation_pmf(model, previous):
    """The identical one-pooled-window prior on a binary past-activity law."""
    pool = bank_pmf(model['regular_pool'])
    flag_bank = model['regular_stratum_banks'].get(str(int(integer_count(previous) > 0)))
    if flag_bank is None:
        return pool
    n = flag_bank['observed_windows']
    return (n * bank_pmf(flag_bank) + pool) / (n + 1)


def candidate_pmf(model, previous):
    from simulate.v4.irl.fit_visit_timing import _bank
    bank, _ = _bank(model, '__teacher_pooled__', False, integer_count(previous) > 0,
                    prior_session_count=previous)
    return bank_pmf(bank)


def teacher_windows(rows, model, protocol, phase):
    """Build the complete holdout roster directly from observed source STARTs."""
    if (phase not in ('internal', 'final') or not {'user_id', 'session', 'at'} <= set(rows)
            or rows[['user_id', 'session', 'at']].isna().any().any()
            or not isinstance(rows['at'].dtype, pd.DatetimeTZDtype)):
        raise ValueError('prepared source IDs and clocks must be observed')
    sessions = rows.groupby(['user_id', 'session'], sort=False)['at'].min().reset_index()
    cutoff = pd.Timestamp(protocol['source_training_cutoff_at'])
    anchors = ([pd.Timestamp(value) for value in model['regular_anchors']] if phase == 'internal' else [cutoff])
    anchors = [value for value in anchors if value + pd.Timedelta(weeks=4) < cutoff] if phase == 'internal' else anchors
    records = []
    for uid, group in sessions.groupby('user_id', sort=True):
        uid = str(uid)
        if hashlib.sha256(f'42:{uid}'.encode()).digest()[0] < 205:
            continue
        starts = group['at'].sort_values().tolist()
        for anchor in anchors:
            if starts[0] >= anchor:
                continue
            records.append({'user_id': uid, 'as_of_at': anchor, 'outcome_end_at': anchor + pd.Timedelta(weeks=4),
                'first_start_at': starts[0],
                'prior_count': sum(anchor - pd.Timedelta(weeks=4) <= at < anchor for at in starts),
                'future_count': sum(anchor <= at < anchor + pd.Timedelta(weeks=4) for at in starts)})
    return pd.DataFrame(records)


def cluster_interval(frame, column, *, replicates, seed):
    """Mean per window, resampling customers with all their windows together."""
    grouped = frame.groupby('user_id', sort=True)[column].agg(['sum', 'count']).to_numpy(float)
    if len(grouped) < 2:
        raise ValueError('customer bootstrap requires at least two supported holdout users')
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(replicates):
        sample = grouped[rng.integers(len(grouped), size=len(grouped))]
        values.append(sample[:, 0].sum() / sample[:, 1].sum())
    return np.quantile(values, [.025, .975]).tolist()


def teacher_score(frame, model, protocol, phase):
    required = {'user_id', 'as_of_at', 'outcome_end_at', 'first_start_at', 'prior_count', 'future_count'}
    if (phase not in ('internal', 'final') or not required <= set(frame)
            or frame[list(required)].isna().any().any() or frame.duplicated(['user_id', 'as_of_at']).any()):
        raise ValueError('teacher rows need complete unique strict-past source windows')
    frame = frame.copy()
    frame['user_id'] = frame.user_id.astype(str)
    for column in ('as_of_at', 'outcome_end_at', 'first_start_at'):
        if any(pd.Timestamp(value).tzinfo is None for value in frame[column]):
            raise ValueError('source observation clocks must retain their explicit timezone')
        frame[column] = pd.to_datetime(frame[column], utc=True, errors='raise')
    cutoff = pd.Timestamp(protocol['source_training_cutoff_at'])
    heldout = frame.user_id.map(lambda uid: hashlib.sha256(f'42:{uid}'.encode()).digest()[0] >= 205)
    legal = heldout & frame.first_start_at.lt(frame.as_of_at)
    legal &= frame.outcome_end_at.eq(frame.as_of_at + pd.Timedelta(weeks=4))
    legal &= frame.outcome_end_at.lt(cutoff) if phase == 'internal' else frame.as_of_at.eq(cutoff)
    if not legal.all():
        raise ValueError('teacher source split, maturity or previously-observed rule changed')
    for name in ('prior_count', 'future_count'):
        frame[name] = [integer_count(value) for value in frame[name]]
    inactive = int(frame.future_count.eq(0).sum())
    frame = frame.loc[frame.future_count.gt(0)].copy()
    if frame.empty:
        raise ValueError('no supported positive source outcomes to evaluate')
    prior_classes = sorted({count_class(value) for value in frame.prior_count})
    candidate_probabilities = {key: candidate_pmf(model, int(PRIOR_LOWER[key])) for key in prior_classes}
    ablation_probabilities = {flag: ablation_pmf(model, flag) for flag in (0, 1)}
    losses, failures = [], Counter()
    for row in frame.itertuples(index=False):
        outcome = count_class(row.future_count, positive=True)
        p = candidate_probabilities[count_class(row.prior_count)][outcome]
        q = ablation_probabilities[int(row.prior_count > 0)][outcome]
        if p <= 0 or q <= 0:
            failures[f'prior_class{count_class(row.prior_count)}_outcome_class{outcome}'] += 1
            losses.append((None, None))
        else:
            losses.append((-float(np.log(p)), -float(np.log(q))))
    if failures:
        return {'passed': False, 'support_failures': dict(failures), 'positive_windows': len(frame),
                'inactive_windows_excluded': inactive, 'epsilon_used': False}
    frame[['candidate_nll', 'ablation_nll']] = losses
    frame['delta'] = frame.candidate_nll - frame.ablation_nll
    design = protocol['generation_validation']
    interval = cluster_interval(frame, 'delta', replicates=design['bootstrap_replicates'], seed=design['bootstrap_seed'])
    return {'passed': interval[1] < 0., 'positive_windows': len(frame), 'users': int(frame.user_id.nunique()),
            'inactive_windows_excluded': inactive, 'candidate_nll': float(frame.candidate_nll.mean()),
            'ablation_nll': float(frame.ablation_nll.mean()), 'delta': float(frame.delta.mean()), 'delta_ci95': interval,
            'aggregation': 'equal positive-window weight; customer-cluster bootstrap preserves all windows', 'epsilon_used': False}


def cohort_from_dataset(directory, *, seed, customers):
    from simulate.v4.data.loader import load_tables
    from simulate.v4.validation import audit_sidecars
    directory = Path(directory)
    tables = load_tables(directory)
    meta = tables['_metadata']
    if (meta['seed'] != seed or meta.get('weeks') != 104 or meta['coupon_assignment']['mode'] != 'none'
            or meta.get('cart_expiry_weeks') != 4 or len(tables['customers']) != customers
            or meta.get('generation_window_days') != 28 or meta.get('min_customer_history_days', 0) < 91):
        raise ValueError('generated dataset differs from the frozen 104w coupon-free design')
    if not tables['coupons'].empty or tables['order_items'].quantity.max() > 2:
        raise ValueError('coupon-free or fixed quantity-support contract changed')
    sidecars = audit_sidecars(tables, meta, tables['labels'], tables['treatments'],
        pd.read_parquet(directory / 'lifecycle.parquet'), pd.read_parquet(directory / 'diagnostics.parquet'))
    if not sidecars['passed']:
        raise ValueError('generated labels, lifecycle or probability diagnostics do not reconcile with raw records')
    for name in ('gross_minor', 'paid_minor', 'discount_minor'):
        if not np.isfinite(tables['orders'][name]).all() or tables['orders'][name].lt(0).any():
            raise ValueError('nonfinite or negative monetary outcome')
    start = pd.Timestamp(meta['as_of_at'])
    if (start - pd.Timestamp(meta['observation_start_at']) != pd.Timedelta(weeks=52)
            or pd.Timestamp(meta['observation_end_at']) - start != pd.Timedelta(weeks=52)):
        raise ValueError('source-unsupported rollout still requires its exact 52w/52w clock')
    frame = tables['customers'].set_index('customer_id').copy()
    sessions, events = tables['sessions'], tables['events']
    purchases = events.loc[events.event_type.eq('purchase')]
    first = sessions.groupby('customer_id').started_at.min()
    frame['age_weeks'] = (start - first).dt.total_seconds() / (7 * 86400)
    shopping = events.loc[events.event_type.isin(['view', 'cart', 'remove_from_cart', 'purchase'])]
    first_shopping = shopping.groupby('customer_id').event_at.min().reindex(frame.index)
    if first_shopping.isna().any() or first_shopping.gt(start - pd.Timedelta(weeks=13)).any():
        raise ValueError('generated customers do not have the declared strictly past thirteen-week history')
    for prefix, lower, upper in (('pre', start - pd.Timedelta(weeks=4), start),
                                 ('post', start, start + pd.Timedelta(weeks=4)),
                                 ('pre52', start - pd.Timedelta(weeks=52), start),
                                 ('post52', start, start + pd.Timedelta(weeks=52))):
        for suffix, table, clock in (('count', sessions, 'started_at'), ('orders', purchases, 'event_at')):
            counts = table.loc[table[clock].ge(lower) & table[clock].lt(upper)].groupby('customer_id').size()
            frame[prefix + '_' + suffix] = counts.reindex(frame.index, fill_value=0)
    if frame.pre_count.lt(1).any() or (frame.post_orders.gt(0) & frame.post_count.eq(0)).any():
        raise ValueError('activity eligibility or purchase/START linkage changed')
    frame['seed'] = seed
    gap = sessions.sort_values(['customer_id', 'started_at'], kind='stable').groupby('customer_id').started_at.diff().dt.total_seconds().dropna() / (7 * 86400)
    persistence = frame.pre_count.corr(frame.post_count, method='spearman') if frame.pre_count.nunique() > 1 and frame.post_count.nunique() > 1 else None
    future_tokens = set(purchases.loc[purchases.event_at.ge(start), 'event_id'])
    future_orders = tables['orders'].loc[tables['orders'].purchase_event_id.isin(future_tokens)]
    owners = purchases.set_index('event_id').customer_id
    payments = future_orders.assign(customer_id=future_orders.purchase_event_id.map(owners))
    clv = payments.groupby('customer_id').paid_minor.agg(lambda values: sum(map(int, values))).reindex(frame.index, fill_value=0)
    if not np.isfinite(clv.to_numpy(float)).all() or clv.lt(0).any():
        raise ValueError('annual extrapolated CLV overflowed or became nonfinite/negative')
    if sum(map(int, clv)) != sum(map(int, future_orders.paid_minor)):
        raise ValueError('annual extrapolated CLV does not reconcile with linked payments')
    frame.index = str(seed) + ':' + frame.index.astype(str)
    return frame, {'dataset_id': meta['dataset_id'], 'raw_sha256': meta['raw_database_sha256'],
                   'manifest_sha256': sha(directory / 'manifest.json'), 'exact_raw_checks_passed': True,
                   'sidecars_passed': True, 'summary_4w': {
                        'activity_rate': float(frame.post_count.gt(0).mean()),
                        'sessions_per_active': float(frame.post_count.sum() / frame.post_count.gt(0).sum()),
                        'orders_per_session': float(frame.post_orders.sum() / frame.post_count.sum()),
                        'buyer_rate': float(frame.post_orders.gt(0).mean()),
                        'pre4w_buyer_repeat_rate': float((frame.pre_orders.gt(0) & frame.post_orders.gt(0)).sum() / frame.pre_orders.gt(0).sum()),
                        'spearman_prior_to_future_count': float(persistence) if persistence is not None else None,
                        'session_gap_weeks_quantiles': {str(q): float(gap.quantile(q)) for q in (.5, .9, .99)}},
                   'summary_52w': {'pre_sessions': int(frame.pre52_count.sum()), 'post_sessions': int(frame.post52_count.sum()),
                        'pre_orders': int(frame.pre52_orders.sum()), 'post_orders': int(frame.post52_orders.sum()),
                        'pre_buyers': int(frame.pre52_orders.gt(0).sum()),
                        'repeat_buyers': int((frame.pre52_orders.gt(0) & frame.post52_orders.gt(0)).sum()),
                        'post_clv_max_minor': int(clv.max()), 'post_clv_p99_minor': float(clv.quantile(.99)),
                        'scope': 'structural stability and extrapolation; not a source-validated annual target'}}


def source_cohort(path):
    source = pd.read_parquet(path).rename(columns={'tenure_weeks': 'age_weeks', 'pre4w_sessions': 'pre_count',
        'post4w_sessions': 'post_count', 'pre4w_checkouts': 'pre_orders', 'post4w_checkouts': 'post_orders'})
    if len(source) != 294 or source[['age_weeks', 'pre_count', 'post_count', 'pre_orders', 'post_orders']].isna().any().any():
        raise ValueError('closed-loop source reference must remain the declared historical 294 customers')
    bins = np.searchsorted(AGE_EDGES, source.age_weeks, side='right') - 1
    if (bins < 0).any() or (bins > 2).any() or np.bincount(bins, minlength=3).tolist() != [110, 162, 22]:
        raise ValueError('source age support/weights differ from the frozen reference')
    for column in ('pre_count', 'post_count', 'pre_orders', 'post_orders'):
        source[column] = [integer_count(value) for value in source[column]]
    return source


def age_strata(frame):
    common = frame.loc[frame.age_weeks.between(13, 120 / 7, inclusive='both')]
    bins = np.searchsorted(AGE_EDGES, common.age_weeks, side='right') - 1
    arrays = [common.loc[bins == i, ['pre_count', 'post_count', 'pre_orders', 'post_orders']].to_numpy(int) for i in range(3)]
    if any(not len(array) for array in arrays):
        raise ValueError('generated age stratum has no support; do not silently renormalize it away')
    return common, arrays


def weighted_metrics(strata, *, maximum_count):
    histogram = np.zeros(maximum_count + 1)
    buyer, repeat, previous_buyers = 0., 0., 0.
    for weight, array in zip(AGE_WEIGHTS, strata):
        prior_count, count, pre, post = array.T
        histogram += weight * np.bincount(count, minlength=maximum_count + 1) / len(array)
        buyer += weight * np.mean(post > 0)
        repeat += weight * np.mean((pre > 0) & (post > 0))
        previous_buyers += weight * np.mean(pre > 0)
    if not histogram[1:].sum() or not previous_buyers:
        raise ValueError('positive counts or prior buyers have no support')
    return histogram[1:] / histogram[1:].sum(), {'buyer_rate': float(buyer), 'repeat_rate': float(repeat / previous_buyers),
        'activity_rate': float(1 - histogram[0]), 'sessions_per_active': float(np.arange(len(histogram)) @ histogram / (1 - histogram[0]))}


def log_wasserstein(left, right):
    """Exact W1 on the shared positive integer support transformed by log1p."""
    if (len(left) != len(right) or not len(left) or not np.isfinite(left).all() or not np.isfinite(right).all()
            or (np.asarray(left) < 0).any() or (np.asarray(right) < 0).any()
            or not np.isclose(sum(left), 1.) or not np.isclose(sum(right), 1.)):
        raise ValueError('normalized count histograms on one support are required')
    return float(np.abs(np.cumsum(left - right)[:-1]) @ np.diff(np.log1p(np.arange(1, len(left) + 1))))


def closed_loop_score(source, baseline, candidate, protocol):
    source_x = source[['pre_count', 'post_count', 'pre_orders', 'post_orders']].to_numpy(int)
    baseline_common, base = age_strata(baseline)
    candidate_common, proposed = age_strata(candidate)
    maximum = max(int(source.post_count.max()), int(baseline_common.post_count.max()), int(candidate_common.post_count.max()))

    def source_values(array):
        positive = array[:, 1][array[:, 1] > 0]
        histogram = np.bincount(positive, minlength=maximum + 1)[1:] / len(positive)
        prior = array[:, 2] > 0
        return histogram, {'buyer_rate': float(np.mean(array[:, 3] > 0)),
                           'repeat_rate': float(np.mean(array[prior, 3] > 0))}

    reference, observed = source_values(source_x)
    bp, bm = weighted_metrics(base, maximum_count=maximum)
    cp, cm = weighted_metrics(proposed, maximum_count=maximum)
    baseline_distance, candidate_distance = log_wasserstein(bp, reference), log_wasserstein(cp, reference)
    design = protocol['generation_validation']
    rng = np.random.default_rng(design['bootstrap_seed'])
    differences = []
    for _ in range(design['bootstrap_replicates']):
        ref, _ = source_values(source_x[rng.integers(len(source_x), size=len(source_x))])
        b, _ = weighted_metrics([array[rng.integers(len(array), size=len(array))] for array in base], maximum_count=maximum)
        c, _ = weighted_metrics([array[rng.integers(len(array), size=len(array))] for array in proposed], maximum_count=maximum)
        differences.append(log_wasserstein(c, ref) - log_wasserstein(b, ref))
    interval = np.quantile(differences, [.025, .975]).tolist()
    secondary = {key: {'baseline_absolute_error': abs(bm[key] - observed[key]),
                       'candidate_absolute_error': abs(cm[key] - observed[key]), 'margin': .02,
                       'passed': abs(cm[key] - observed[key]) <= abs(bm[key] - observed[key]) + .02}
                 for key in ('buyer_rate', 'repeat_rate')}
    return {'passed': interval[1] < 0 and all(row['passed'] for row in secondary.values()),
            'baseline_common_n': len(baseline_common), 'candidate_common_n': len(candidate_common),
            'source_n': len(source), 'source_age_weights': AGE_WEIGHTS.tolist(),
            'baseline_log_count_w1': baseline_distance, 'candidate_log_count_w1': candidate_distance,
            'delta_w1_ci95': interval, 'primary_passed': interval[1] < 0, 'secondary': secondary,
            'baseline': bm, 'candidate': cm, 'source': observed,
            'bootstrap': 'customers; all their outcomes together; generated cohorts resampled within age strata; fixed historical source-age weights',
            'pairing': design['pairing']}


def fingerprint(root):
    simulator = Path(root) / 'simulator'
    assets = simulator / 'src/simulate/v4/config'
    paths = sorted((simulator / 'src').rglob('*.py')) + sorted(assets.glob('*.json')) + sorted(assets.glob('*.yaml'))
    return {str(path.relative_to(simulator)): sha(path) for path in paths}


def frozen_inputs(protocol_path, inputs_path, inputs):
    simulator = Path(inputs['candidate_root']) / 'simulator'
    tests = set()
    for target in inputs.get('required_pytest_targets', []):
        path = simulator / target.split('::')[0]
        if path.is_dir():
            tests.update(path.rglob('*.py'))
        else:
            tests.add(path)
    return {'protocol_sha256': sha(protocol_path), 'inputs_sha256': sha(inputs_path), 'validator_sha256': sha(__file__),
            'baseline': fingerprint(inputs['baseline_root']), 'candidate': fingerprint(inputs['candidate_root']),
            'files': {name: sha(inputs[name]) for name in ('native_model', 'source_prepared', 'source_reference')},
            'required_test_sha256': {str(path.relative_to(simulator)): sha(path) for path in sorted(tests)},
            'native_bundle_link': check_native_bundle_files(inputs, protocol_path),
            'environment': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__}}


def check_unchanged_assets(inputs):
    base = Path(inputs['baseline_root']) / 'simulator/src/simulate/v4/config'
    candidate = Path(inputs['candidate_root']) / 'simulator/src/simulate/v4/config'
    names = ['population_shopping.json', 'population_return.json', 'population_gmm.json', 'population_canonical.json',
             'population_coupon.json', 'population_review.json']
    if any(sha(base / name) != sha(candidate / name) for name in names):
        raise ValueError('frozen GLM/IRL/GMM/W, checkout or coupon assets changed')
    return {name: sha(candidate / name) for name in names}


def junit_passed(path):
    cases = list(ET.parse(path).getroot().iter('testcase')) if Path(path).exists() else []
    return bool(cases) and not any(case.find(tag) is not None for case in cases for tag in ('skipped', 'failure', 'error'))


def run_required_tests(inputs, output):
    targets = inputs.get('required_pytest_targets')
    if not isinstance(targets, list) or not targets or not all(isinstance(value, str) for value in targets):
        raise ValueError('declare the required existing and affected pytest targets before freezing')
    root = Path(inputs['candidate_root']) / 'simulator'
    junit = output / 'final.tests.xml'
    command = [sys.executable, '-m', 'pytest', *targets, '-q', '--junitxml', str(junit)]
    environment = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (root, root / 'src', root / 'tests', root.parent))),
                       OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    with (output / 'final.tests.log').open('x') as log:
        result = subprocess.run(command, cwd=root, env=environment, stdout=log, stderr=subprocess.STDOUT)
    cases = list(ET.parse(junit).getroot().iter('testcase')) if junit.exists() else []
    passed = result.returncode == 0 and junit_passed(junit)
    if not passed:
        raise ValueError('required tests failed, skipped or did not run; final outcomes remain unopened')
    return {'passed': True, 'command': command, 'testcases': len(cases), 'junit_sha256': sha(junit)}


def evaluate_phase(protocol, inputs, phase):
    from simulate.v4.irl.fit_visit_timing import validate_model
    model = json.loads(Path(inputs['native_model']).read_text())
    validate_model(model)
    if model['schema_version'] != 3:
        raise ValueError('evaluate the one declared schema3 count-conditioned candidate')
    if pd.Timestamp(model['cutoff_at']) != pd.Timestamp(protocol['source_training_cutoff_at']):
        raise ValueError('native model training cutoff differs from the frozen source contract')
    filters = [('at', '<', pd.Timestamp(protocol['source_training_cutoff_at']))] if phase == 'internal' else None
    source_rows = pd.read_parquet(inputs['source_prepared'], columns=['user_id', 'session', 'at'], filters=filters)
    teacher = teacher_score(teacher_windows(source_rows, model, protocol, phase), model, protocol, phase)
    del source_rows
    design = protocol['generation_validation']
    seeds = design[phase + '_seeds']
    count = design[phase + '_customers_per_seed']
    rows = {'baseline': [], 'candidate': []}
    datasets = {}
    for world in rows:
        datasets[world] = {}
        for seed in seeds:
            directory = Path(inputs[world + '_runs'][str(seed)])
            run = json.loads(directory.with_suffix('.run.json').read_text())
            run_hashes = run.get('code_assets_sha256', run.get('source_assets_sha256'))
            if (run_hashes != fingerprint(inputs[world + '_root']) or run.get('unchanged_during_run') is not True
                    or run.get('returncode') != 0):
                raise ValueError('generation was not completed against the exact frozen code/assets')
            actual_seed = inputs.get(world + '_seed_map', {}).get(str(seed), seed)
            if type(actual_seed) is not int or actual_seed < 0:
                raise ValueError('cached validation seeds must be explicit nonnegative integers')
            frame, evidence = cohort_from_dataset(directory, seed=actual_seed, customers=count)
            evidence['execution_seed'] = actual_seed
            rows[world].append(frame)
            datasets[world][str(seed)] = evidence
    source = source_cohort(inputs['source_reference'])
    pooled = closed_loop_score(source, pd.concat(rows['baseline']), pd.concat(rows['candidate']), protocol)
    return {'phase': phase, 'passed': teacher['passed'] and pooled['passed'], 'teacher': teacher,
            'closed_loop': pooled, 'datasets': datasets,
            'limits': protocol['limits'], 'publication_authorized': False}


def claim_final(output, freeze_sha256, exact):
    write(Path(output) / 'final.started.json', {'freeze_sha256': freeze_sha256,
          'started_at': datetime.now(timezone.utc).isoformat(), 'exact_tests': exact})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--protocol', type=Path, required=True)
    parser.add_argument('--inputs', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--stage', choices=('internal', 'freeze', 'final'), required=True)
    args = parser.parse_args()
    protocol, inputs = json.loads(args.protocol.read_text()), json.loads(args.inputs.read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    check_unchanged_assets(inputs)
    baseline_head = subprocess.check_output(['git', 'rev-parse', 'HEAD'], cwd=inputs['baseline_root'], text=True).strip()
    if baseline_head != protocol['baseline_commit']:
        raise ValueError('baseline checkout is not the preregistered actual-main commit')
    if sha(inputs['source_prepared']) != protocol['source_prepared_sha256']:
        raise ValueError('prepared source bytes differ from the preregistered source')
    if args.stage == 'freeze':
        write(args.output / 'freeze.json', frozen_inputs(args.protocol, args.inputs, inputs))
        return
    if args.stage == 'internal':
        report = evaluate_phase(protocol, inputs, 'internal')
        write(args.output / 'internal.report.json', report)
    else:
        freeze = json.loads((args.output / 'freeze.json').read_text())
        if freeze != frozen_inputs(args.protocol, args.inputs, inputs):
            raise ValueError('final code/config/model/input fingerprint changed after freeze')
        if (args.output / 'final.started.json').exists():
            raise ValueError('final outcomes were already opened; preserve results and do not retune/retry')
        exact = run_required_tests(inputs, args.output)
        if freeze != frozen_inputs(args.protocol, args.inputs, inputs):
            raise ValueError('required tests changed the frozen world')
        claim_final(args.output, sha(args.output / 'freeze.json'), exact)
        try:
            report = evaluate_phase(protocol, inputs, 'final')
            if freeze != frozen_inputs(args.protocol, args.inputs, inputs):
                raise ValueError('world changed while final outcomes were being evaluated')
            report['exact_tests'] = exact
            write(args.output / 'final.report.json', report)
        except Exception as error:
            write(args.output / 'final.failure.json', {'passed': False, 'error_type': type(error).__name__, 'error': str(error)})
            raise
    print(json.dumps({'phase': args.stage, 'passed': report['passed'], 'publication_authorized': False}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
