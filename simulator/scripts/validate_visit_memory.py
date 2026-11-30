"""One-shot validation of the frozen two-window visit-memory candidate.

--inputs names candidate_root, baseline_root, native_model, comparator_model,
softmax_comparator_model, source_prepared, candidate_run and required_pytest_targets.
Freeze before opening the newly excluded73-fold outcomes; final never refits.
"""
from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import sqlite3
import sys

import numpy as np
import pandas as pd
import scipy
from scipy.special import softmax

_spec = importlib.util.spec_from_file_location('visit_persistence_validation', Path(__file__).with_name('validate_visit_persistence.py'))
previous = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(previous)

CLASSES = ('inactive', '1', '2', '3-4', '5-8', '9-16', '17+')
GRID_RECENT = (0, 1, 2, 3, 5, 9, 17, 32, 100)
GRID_OLDER = (0, 1, 2, 5, 17, 100)
TAIL_ALPHA = .05 / (2 * 49)


def memory_probabilities(head, recent, older):
    """Independent evaluation of the declared standardized linear softmax."""
    recent, older = previous.integer_count(recent), previous.integer_count(older)
    mean, scale = np.asarray(head['feature_mean'], float), np.asarray(head['feature_scale'], float)
    coefficient, intercept = np.asarray(head['coef'], float), np.asarray(head['intercept'], float)
    if (mean.shape != (2,) or scale.shape != (2,)
            or coefficient.shape != (6, 2) or intercept.shape != (6,)
            or not all(np.isfinite(value).all() for value in (mean, scale, coefficient, intercept))
            or (scale <= 0).any()):
        raise ValueError('memory head requires finite6-class coefficients and positive train scales')
    features = np.log1p([recent, older])[:len(mean)]
    probabilities = softmax(coefficient @ ((features - mean) / scale) + intercept)
    if not np.isfinite(probabilities).all() or not np.isclose(probabilities.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError('invalid memory softmax probability vector')
    return probabilities


def full_count_probabilities(model, recent, older):
    """Full positive integer law: class probability times its empirical count law."""
    probabilities = memory_probabilities(model['count_memory'], recent, older)
    law = Counter()
    for index, probability in enumerate(probabilities):
        bank = model['regular_class_banks'][str(index)]
        for count, mass in previous.integer_count_probabilities(bank).items():
            if previous.count_class(count, positive=True) != index:
                raise ValueError('an empirical class bank contains another output class')
            law[count] += probability * float(mass)
    if not law or not np.isclose(sum(law.values()), 1., rtol=0, atol=1e-12):
        raise ValueError('memory count mixture is not normalized')
    return dict(law)


def compare_count_laws(native, runtime, contexts):
    from simulate.v4.irl.fit_visit_timing import _bank
    maximum_pmf_error = maximum_cdf_error = 0.
    contexts = sorted(set((int(recent), int(older)) for recent, older in contexts))
    for recent, older in contexts:
        expected = full_count_probabilities(native, recent, older)
        bank, scope = _bank(runtime, '__validation__', False, recent > 0,
                            prior_session_count=recent, older_session_count=older)
        if scope != 'regular_count_memory':
            raise ValueError('complete8w contexts must select the runtime memory bank')
        actual = Counter()
        for offsets, frequency in zip(bank['offsets_seconds'], bank['frequencies']):
            actual[len(offsets)] += frequency / bank['observed_windows']
        if set(expected) != set(actual):
            raise ValueError('native/runtime integer count support differs')
        support = sorted(expected)
        errors = np.asarray([actual[count] - expected[count] for count in support])
        pmf_error, cdf_error = float(np.abs(errors).max()), float(np.abs(errors.cumsum()).max())
        if pmf_error > 1e-12 or cdf_error > 1e-12:
            raise ValueError('native/runtime full integer count PMF/CDF differs')
        maximum_pmf_error, maximum_cdf_error = max(maximum_pmf_error, pmf_error), max(maximum_cdf_error, cdf_error)
    return {'passed': True, 'contexts': len(contexts), 'atol': 1e-12,
            'maximum_pmf_error': maximum_pmf_error, 'maximum_cdf_error': maximum_cdf_error}


def poisson_binomial(probabilities):
    """Deterministic dynamic programming, without additional sampled customers."""
    probabilities = np.asarray(probabilities, float)
    if probabilities.ndim != 1 or not np.isfinite(probabilities).all() or ((probabilities < 0) | (probabilities > 1)).any():
        raise ValueError('Poisson-binomial probabilities must be finite in[0,1]')
    mass = np.zeros(len(probabilities) + 1)
    mass[0] = 1.
    for size, probability in enumerate(probabilities, 1):
        old = mass[:size].copy()
        mass[:size] = old * (1 - probability)
        mass[1:size + 1] += old * probability
    if not np.isclose(mass.sum(), 1., rtol=0, atol=1e-12) or (mass < 0).any():
        raise ValueError('Poisson-binomial DP lost probability mass')
    return mass


def sampling_conformance(recent, observed, probabilities):
    recent, observed, probabilities = np.asarray(recent), np.asarray(observed), np.asarray(probabilities, float)
    if (probabilities.shape != (len(recent), 7) or len(observed) != len(recent)
            or not np.isfinite(probabilities).all() or (probabilities < 0).any()
            or not np.allclose(probabilities.sum(axis=1), 1., rtol=0, atol=1e-12)):
        raise ValueError('sampling conformance requires one seven-class law per customer')
    bins = np.asarray([previous.count_class(value) for value in recent])
    outcomes = np.asarray([0 if value == 0 else previous.count_class(value, positive=True) + 1 for value in observed])
    groups = [('overall', np.ones(len(recent), bool))] + [(CLASSES[index], bins == index) for index in range(1, 7)]
    cells = []
    for name, mask in groups:
        for output, label in enumerate(CLASSES):
            mass = poisson_binomial(probabilities[mask, output])
            count = int(np.sum(outcomes[mask] == output))
            lower, upper = float(mass[:count + 1].sum()), float(mass[count:].sum())
            cdf = mass.cumsum()
            cells.append({'group': name, 'class': label, 'customers': int(mask.sum()), 'observed': count,
                          'expected': float(probabilities[mask, output].sum()),
                          'central_interval': [int(np.searchsorted(cdf, TAIL_ALPHA)),
                                               int(np.searchsorted(cdf, 1 - TAIL_ALPHA))],
                          'lower_tail': lower, 'upper_tail': upper, 'passed': lower >= TAIL_ALPHA and upper >= TAIL_ALPHA})
    return {'passed': all(row['passed'] for row in cells), 'method': 'exact Poisson-binomial DP; no resampling',
            'familywise_alpha': .05, 'cells_count': len(cells), 'tail_alpha': TAIL_ALPHA, 'cells': cells}


def teacher_windows(rows, native, protocol):
    if not {'user_id', 'session', 'at'} <= set(rows) or rows[['user_id', 'session', 'at']].isna().any().any():
        raise ValueError('source START identities/clocks must be complete')
    if not isinstance(rows['at'].dtype, pd.DatetimeTZDtype):
        raise ValueError('source clocks must retain their timezone')
    sessions = rows.groupby(['user_id', 'session'], sort=False)['at'].min().reset_index()
    start, cutoff = pd.Timestamp(native['observation_start_at']), pd.Timestamp(protocol['cutoff_at'])
    anchors = [pd.Timestamp(value) for value in native['regular_anchors']]
    anchors = [value for value in anchors if value - pd.Timedelta(weeks=8) >= start and value + pd.Timedelta(weeks=4) < cutoff]
    if len(anchors) < 2 or any(right - left != pd.Timedelta(weeks=4) for left, right in zip(anchors, anchors[1:])):
        raise ValueError('memory validation requires consecutive complete8w-history anchors')
    records = []
    for uid, user in sessions.groupby('user_id', sort=True):
        uid = str(uid)
        if hashlib.sha256(f'42:{uid}'.encode()).digest()[0] >= 205 or hashlib.sha256(f'73:{uid}'.encode()).digest()[0] < 205:
            continue
        starts = user['at'].sort_values()
        for anchor in anchors:
            if starts.iloc[0] >= anchor:
                continue
            older, recent, end = anchor - pd.Timedelta(weeks=8), anchor - pd.Timedelta(weeks=4), anchor + pd.Timedelta(weeks=4)
            records.append({'user_id': uid, 'as_of_at': anchor,
                            'recent': int((starts.ge(recent) & starts.lt(anchor)).sum()),
                            'older': int((starts.ge(older) & starts.lt(recent)).sum()),
                            'outcome': int((starts.ge(anchor) & starts.lt(end)).sum())})
    return pd.DataFrame(records)


def teacher_score(frame, native, comparator, softmax_comparator, protocol):
    inactive = int(frame.outcome.eq(0).sum())
    positive = frame.loc[frame.outcome.gt(0)].copy()
    if positive.empty:
        raise ValueError('heldout count outcomes have no positive support')
    candidate, baseline, single = [], [], []
    for row in positive.itertuples():
        candidate.append(memory_probabilities(native['count_memory'], row.recent, row.older))
        baseline.append(previous.candidate_pmf(comparator, int(row.recent)))
        head = softmax_comparator.get('count_memory', softmax_comparator)
        single.append(memory_probabilities(head, row.recent, 0))
    candidate, baseline, single = map(np.asarray, (candidate, baseline, single))
    outcome = np.asarray([previous.count_class(value, positive=True) for value in positive.outcome])
    target = np.eye(6)[outcome]
    selected = np.arange(len(positive))
    if any((value[selected, outcome] <= 0).any() for value in (candidate, baseline, single)):
        return {'passed': False, 'support_failure': True, 'epsilon_used': False}
    losses = [-np.log(value[selected, outcome]) for value in (candidate, baseline, single)]
    positive['delta'] = losses[0] - losses[1]
    positive['single_delta'] = losses[0] - losses[2]
    design = protocol['source_validation']
    interval = previous.cluster_interval(positive, 'delta', replicates=design['bootstrap_replicates'], seed=design['bootstrap_seed'])
    single_interval = previous.cluster_interval(positive, 'single_delta', replicates=design['bootstrap_replicates'], seed=design['bootstrap_seed'])
    brier = [float(np.mean(np.sum((value - target)**2, axis=1))) for value in (candidate, baseline)]
    rps = [float(np.mean(np.sum((value.cumsum(axis=1)[:, :-1] - target.cumsum(axis=1)[:, :-1])**2, axis=1))) for value in (candidate, baseline)]
    grouped = {}
    positive['prior_bin'] = [previous.count_class(value) for value in positive.recent]
    for index, subset in positive.groupby('prior_bin', sort=True):
        positions = positive.index.get_indexer(subset.index)
        grouped[str(index)] = {'positive_windows': len(subset), 'supported': len(subset) >= 30,
                              'observed': target[positions].mean(axis=0).tolist(),
                              'predicted': candidate[positions].mean(axis=0).tolist()}
    return {'passed': interval[1] < 0 and brier[0] <= brier[1] and rps[0] <= rps[1] and float(positive.single_delta.mean()) < 0,
            'positive_windows': len(positive), 'users': int(positive.user_id.nunique()), 'inactive_windows_excluded': inactive,
            'candidate_nll': float(losses[0].mean()), 'comparator_nll': float(losses[1].mean()),
            'delta_nll': float(positive.delta.mean()), 'delta_nll_ci95': interval,
            'brier_candidate_comparator': brier, 'rps_candidate_comparator': rps,
            'four_week_only_softmax_nll': float(losses[2].mean()),
            'delta_vs_four_week_softmax': float(positive.single_delta.mean()), 'delta_vs_four_week_softmax_ci95': single_interval,
            'supported_stratum_diagnostics': grouped, 'epsilon_used': False,
            'scope': 'conditional positive counts; newly excluded users previously used by old timing fits'}


def bundle_link(inputs):
    from simulate.v4.irl.fit_visit_timing import validate_model
    from simulate.v4.simulator.population_timing import aggregate_visit_timing, materialize_visit_timing
    native = json.loads(Path(inputs['native_model']).read_text())
    validate_model(native)
    config = Path(inputs['candidate_root']) / 'simulator/src/simulate/v4/config'
    bundle_path = config / 'population_visit_timing.json'
    bundle = json.loads(bundle_path.read_text())
    if (native.get('schema_version') != 4 or bundle.get('schema_version') != 4
            or native['count_memory'] != bundle.get('count_memory')
            or native['count_conditioning'] != bundle.get('count_conditioning')
            or any(native.get(key) != bundle.get(key) for key in
                   ('type', 'horizon_days', 'horizon_weeks', 'cutoff_at', 'fit_available_rule',
                    'regular_anchor_hour_utc', 'observation_start_at', 'observation_end_at', 'seed'))):
        raise ValueError('the executable bundle does not contain the frozen memory head/support')
    source = json.loads((config / 'population_shopping.json').read_text())['source']
    expected = aggregate_visit_timing(native)
    expected['source_sample_sha256'] = source['sample_sha256']
    if json.loads(json.dumps(expected)) != bundle:
        raise ValueError('the executable bundle differs from the full native aggregate including clock histograms')
    runtime = materialize_visit_timing(bundle, source)
    grid = compare_count_laws(native, runtime, [(recent, older) for recent in GRID_RECENT for older in GRID_OLDER])
    return native, runtime, {'passed': True, 'fixed_grid': grid, 'native_sha256': previous.sha(inputs['native_model']),
                             'bundle_sha256': previous.sha(bundle_path)}


def snapshot(inputs, protocol_path, inputs_path):
    native, runtime, link = bundle_link(inputs)
    simulator = Path(inputs['candidate_root']) / 'simulator'
    expected_provenance = {'protocol_sha256': previous.sha(protocol_path),
                           'source_prepared_sha256': previous.sha(inputs['source_prepared']),
                           'heldout_scored': False}
    models = [native] + [json.loads(Path(inputs[key]).read_text()) for key in ('comparator_model', 'softmax_comparator_model')]
    from simulate.v4.irl.fit_visit_timing import validate_model
    for model in models:
        validate_model(model)
        if (any(model.get('provenance', {}).get(key) != value for key, value in expected_provenance.items())
                or model['training'].get('additional_training_fold_seed') != 73
                or 'sha256(73:user_id)' not in model['training']['user_rule']):
            raise ValueError('all candidate/comparator timing fits must exclude the reserved73 fold')
    comparator, single = models[1:]
    for key in ('entry_pool', 'entry_profile_banks', 'regular_pool', 'regular_count_banks', 'count_conditioning'):
        if native[key] != comparator[key] or native[key] != single[key]:
            raise ValueError('candidate/comparators must share identical train-only entry/fallback banks')
    if not np.array_equal(np.asarray(single['count_memory']['coef'])[:, 1], np.zeros(6)):
        raise ValueError('the four-week softmax comparator must have zero older-window coefficients')
    tests = set()
    for target in inputs['required_pytest_targets']:
        path = simulator / target.split('::')[0]
        tests.update(path.rglob('*.py')) if path.is_dir() else tests.add(path)
    return {'protocol_sha256': previous.sha(protocol_path), 'inputs_sha256': previous.sha(inputs_path),
            'validator_sha256': previous.sha(__file__), 'shared_validator_sha256': previous.sha(previous.__file__),
            'candidate': previous.fingerprint(inputs['candidate_root']), 'baseline': previous.fingerprint(inputs['baseline_root']),
            'files': {name: previous.sha(inputs[name]) for name in ('native_model', 'comparator_model', 'softmax_comparator_model', 'source_prepared')},
            'required_test_sha256': {str(path.relative_to(simulator)): previous.sha(path) for path in sorted(tests)},
            'unchanged_assets': previous.check_unchanged_assets(inputs), 'native_bundle_link': link,
            'environment': {'python': sys.version, 'numpy': np.__version__, 'pandas': pd.__version__, 'scipy': scipy.__version__}}


def generated_score(inputs, native, runtime):
    frame, evidence = previous.cohort_from_dataset(inputs['candidate_run'], seed=1042, customers=1000)
    diagnostic = pd.read_parquet(Path(inputs['candidate_run']) / 'diagnostics.parquet').set_index('customer_id')
    diagnostic.index = '1042:' + diagnostic.index.astype(str)
    frame = frame.join(diagnostic, how='left', rsuffix='_diagnostic')
    fields = ('timing_prior_session_count_4w', 'timing_older_session_count_4w', 'timing_history_complete_8w')
    if any(name not in frame or frame[name].isna().any() for name in fields):
        raise ValueError('snapshot diagnostics must expose frozen4w/older4w/complete8w timing context')
    if not np.array_equal(frame.pre_count, frame[fields[0]]) or not frame[fields[2]].eq(True).all():
        raise ValueError('snapshot timing context does not match the past-only eligible ledger')
    metadata = json.loads((Path(inputs['candidate_run']) / 'manifest.json').read_text())
    at = pd.Timestamp(metadata['as_of_at'])
    database = Path(inputs['candidate_run']) / 'raw.sqlite'
    with sqlite3.connect(f'file:{database}?mode=ro', uri=True) as connection:
        starts = pd.read_sql_query('SELECT customer_id,started_at FROM sessions', connection)
        purchases = pd.read_sql_query("SELECT customer_id,event_at FROM events WHERE event_type='purchase'", connection)
    starts['started_at'] = pd.to_datetime(starts.started_at, utc=True)
    older = starts.loc[starts.started_at.ge(at - pd.Timedelta(weeks=8)) & starts.started_at.lt(at - pd.Timedelta(weeks=4))].groupby('customer_id').size()
    older.index = '1042:' + older.index.astype(str)
    if not np.array_equal(frame[fields[1]], older.reindex(frame.index, fill_value=0)):
        raise ValueError('older4w timing context does not match the strictly past raw START ledger')
    contexts = list(zip(frame[fields[0]], frame[fields[1]]))
    agreement = compare_count_laws(native, runtime, contexts)
    probabilities = np.asarray([memory_probabilities(native['count_memory'], int(recent), int(older)) for recent, older in contexts])
    active = frame.no_coupon_return_probability_28d.to_numpy(float)
    seven = np.column_stack((1 - active, active[:, None] * probabilities))
    conformance = sampling_conformance(frame.pre_count.to_numpy(), frame.post_count.to_numpy(), seven)
    class_moments = []
    for index in range(6):
        law = previous.integer_count_probabilities(native['regular_class_banks'][str(index)])
        class_moments.append([sum(count * float(mass) for count, mass in law.items()),
                              sum(count**2 * float(mass) for count, mass in law.items())])
    first, second = np.asarray(class_moments).T
    expected_count = active * (probabilities @ first)
    variance_count = active * (probabilities @ second) - expected_count**2
    if (variance_count < -1e-10).any():
        raise ValueError('conditional raw count variance became negative')
    observed_classes = np.asarray([0 if value == 0 else previous.count_class(value, positive=True) + 1 for value in frame.post_count])

    def describe(positions):
        positions = np.asarray(positions, int)
        observed = frame.post_count.to_numpy()[positions]
        expected, variance = float(expected_count[positions].sum()), float(variance_count[positions].sum())
        return {'customers': len(positions), 'observed_classes': np.bincount(observed_classes[positions], minlength=7).tolist(),
                'expected_classes': seven[positions].sum(axis=0).tolist(), 'observed_sessions': int(observed.sum()),
                'expected_sessions': expected, 'sd_sessions': float(np.sqrt(max(0., variance))),
                'sessions_standardized_residual': (float(observed.sum()) - expected) / np.sqrt(variance) if variance > 0 else None}

    descriptive = {'all1000': describe(np.arange(len(frame)))}
    positions = pd.Series(np.arange(len(frame)), index=frame.index)
    for key in ('home_persona', 'latent_reward_component', 'response_type'):
        if key in frame:
            descriptive[key] = {str(label): describe(positions.loc[group.index].to_numpy()) for label, group in frame.groupby(key, sort=True)}
    purchases['event_at'] = pd.to_datetime(purchases.event_at, utc=True)
    trajectory = []
    for block in range(-13, 13):
        lower, upper = at + pd.Timedelta(weeks=4 * block), at + pd.Timedelta(weeks=4 * (block + 1))
        sessions = starts.loc[starts.started_at.ge(lower) & starts.started_at.lt(upper)]
        orders = purchases.loc[purchases.event_at.ge(lower) & purchases.event_at.lt(upper)]
        active_n = sessions.customer_id.nunique()
        trajectory.append({'relative_start_week': block * 4, 'customers': 1000, 'active': int(active_n),
                           'sessions': len(sessions), 'orders': len(orders), 'buyers': int(orders.customer_id.nunique()),
                           'sessions_per_active': len(sessions) / active_n if active_n else None,
                           'orders_per_session': len(orders) / len(sessions) if len(sessions) else None})
    evidence.update(snapshot_contexts=agreement, sampling_conformance=conformance,
                    conditional_moment_diagnostics=descriptive, trajectory_4w=trajectory,
                    grouping_scope='home_persona is a synthetic home group, not learned P0–P3; learned-persona softweights and GMM replay are a separate audit',
                    trajectory_scope='fixed eligible1000 panel; pre-enrollment absence and52w extrapolation are not source inactivity labels')
    return {'passed': conformance['passed'], 'evidence': evidence}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('protocol', 'inputs', 'output'):
        parser.add_argument('--' + name, type=Path, required=True)
    parser.add_argument('--stage', choices=('freeze', 'final'), required=True)
    args = parser.parse_args()
    protocol, inputs = json.loads(args.protocol.read_text()), json.loads(args.inputs.read_text())
    if previous.sha(inputs['source_prepared']) != protocol['source_sha256']:
        raise ValueError('prepared source differs from the frozen protocol')
    args.output.mkdir(parents=True, exist_ok=True)
    current = snapshot(inputs, args.protocol, args.inputs)
    if args.stage == 'freeze':
        previous.write(args.output / 'freeze.json', current)
        return
    frozen = json.loads((args.output / 'freeze.json').read_text())
    if current != frozen or (args.output / 'final.started.json').exists():
        raise ValueError('final world changed or final outcomes were already opened')
    exact = previous.run_required_tests(inputs, args.output)
    if snapshot(inputs, args.protocol, args.inputs) != frozen:
        raise ValueError('required tests changed the frozen world')
    run = json.loads(Path(inputs['candidate_run']).with_suffix('.run.json').read_text())
    if (run.get('code_assets_sha256', run.get('source_assets_sha256')) != frozen['candidate']
            or run.get('unchanged_during_run') is not True or run.get('returncode') != 0):
        raise ValueError('generation did not use the exact frozen candidate')
    previous.claim_final(args.output, previous.sha(args.output / 'freeze.json'), exact)
    try:
        native, runtime, link = bundle_link(inputs)
        rows = pd.read_parquet(inputs['source_prepared'], columns=['user_id', 'session', 'at'],
                               filters=[('at', '<', pd.Timestamp(protocol['cutoff_at']))])
        teacher = teacher_score(teacher_windows(rows, native, protocol), native,
            json.loads(Path(inputs['comparator_model']).read_text()),
            json.loads(Path(inputs['softmax_comparator_model']).read_text()), protocol)
        generated = generated_score(inputs, native, runtime)
        if snapshot(inputs, args.protocol, args.inputs) != frozen:
            raise ValueError('world changed while evaluating final outcomes')
        report = {'passed': teacher['passed'] and generated['passed'], 'teacher': teacher, 'generated': generated,
                  'exact_tests': exact, 'native_bundle_link': link, 'publication_authorized': False,
                  'previous_failed_report_preserved': protocol['previous_candidate'],
                  'finished_at': datetime.now(timezone.utc).isoformat()}
        previous.write(args.output / 'final.report.json', report)
    except Exception as error:
        previous.write(args.output / 'final.failure.json', {'passed': False, 'error_type': type(error).__name__, 'error': str(error)})
        raise
    print(json.dumps({'passed': report['passed'], 'publication_authorized': False}))
    if not report['passed']:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
