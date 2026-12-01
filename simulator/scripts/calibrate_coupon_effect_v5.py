"""Execute the frozen paper-method coupon calibration on the existing paired bank."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import signal
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd

from simulate.v4.configuration import POPULATION_CONFIG, load_config
from simulate.v4.simulator import persona_effect_calibration as prior
from simulate.v4.simulator import population_response
from simulate.v4.simulator.initial_bank import file_sha as sha

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'artifacts/coupon_effect_v5_paper_20261201'
POSTFIX_OUTPUT = ROOT / 'artifacts/coupon_effect_v5_paper_postfix_20261201'
# Rerun after the next-visit receipt rule (ST/P visit to use the coupon; others claim on their next visit).
NEXT_VISIT_OUTPUT = ROOT / 'artifacts/coupon_effect_v5_paper_nextvisit_20261201'
PROTOCOL_SHA256 = '39b6e9bee6be3a63a1666f8306adfceecd2a73807fdc12948886dd0ba560c665'
LIVE_ASSET = ROOT / 'src/simulate/v4/config/population_canonical.json'
# After the user-approved installation the live asset holds the adopted v5 rows;
# the frozen pre-install baseline is kept byte-for-byte next to the protocol.
ARCHIVED_BASELINE = OUTPUT / 'baseline_population_canonical.json'
BASELINE_SHA256 = '23592aa7077dad883308fa12ab1ccef7276eec0760852d18b594683de7ae8aaf'


def baseline_path():
    for path in (LIVE_ASSET, ARCHIVED_BASELINE):
        if path.is_file() and sha(path) == BASELINE_SHA256:
            return path
    raise ValueError('frozen baseline asset SHA256 differs')
GROUPS = ('G_P1', 'G_P3', 'G_P0P2')
GROUP_ROLES = (('P1',), ('P3',), ('P0', 'P2'))
OUTPUTS = ('calibration_started.json', 'evaluations.jsonl', 'calibration_report.json',
           'candidate_canonical.json', 'calibration_frozen.json')


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def require_absent(output, names=OUTPUTS):
    existing = [name for name in names if (output / name).exists()]
    if existing:
        raise FileExistsError('refusing overwrite/rerun: ' + ', '.join(existing))


def load_protocol(output):
    if sha(output / 'protocol.json') != PROTOCOL_SHA256:
        raise ValueError('frozen v5 protocol SHA256 differs')
    protocol = read(output / 'protocol.json')
    baseline_path()
    for key in ('bank', 'paper'):
        item = protocol[key]
        if sha(ROOT / item['path']) != item['sha256']:
            raise ValueError(f'frozen {key} SHA256 differs')
    return protocol


def candidate_asset(canonical, m, shopping, gmm):
    multipliers = np.asarray(m)
    if (multipliers.dtype.kind not in 'iuf' or multipliers.shape != (3,)
            or not np.isfinite(multipliers).all() or (multipliers < 0).any()
            or (multipliers > 8).any()):
        raise ValueError('m requires three finite multipliers in [0,8]')
    baseline = read(baseline_path())
    if prior.q_payload_bytes(canonical) != prior.q_payload_bytes(baseline):
        raise ValueError('frozen q payload bytes differ from baseline')
    candidate = deepcopy(canonical)
    roles = candidate['persona_transport']['cluster_personas']
    by_role = {role: multipliers[index] for index, group in enumerate(GROUP_ROLES) for role in group}
    # Always scale the frozen paper rows, even after the runtime model has been mutated.
    rows = np.asarray([by_role[role] * np.asarray(baseline['coupon_effects']['persona_logit_offsets'][role])
                       for role in roles])
    counts = np.asarray(candidate['persona_transport']['soft_customer_counts'], float)
    candidate['coupon_effects'].update(
        persona_logit_offsets=dict(zip(roles, rows.tolist())),
        component_logit_offsets=(counts / counts.sum(axis=1, keepdims=True) @ rows).tolist(),
        default_strength=1., strength_status='coupon_effect_v5_paper_calibrated_candidate',
        calibration_protocol_sha256=PROTOCOL_SHA256)
    if prior.q_payload_bytes(candidate) != prior.q_payload_bytes(baseline):
        raise AssertionError('candidate changed frozen q/baseline fields')
    with tempfile.TemporaryDirectory(prefix='coupon-effect-v5-') as directory:
        path = Path(directory) / 'candidate.json'
        path.write_text(json.dumps(candidate, allow_nan=False))
        if population_response.load_response(path, shopping, gmm) != candidate:
            raise AssertionError('candidate differs after runtime loading')
    return candidate


def group_statistics(weights, roles, differences, persona_targets):
    weights, differences = np.asarray(weights, float), np.asarray(differences, float)
    if (weights.ndim != 2 or weights.shape != (len(differences), len(roles))
            or differences.ndim != 1 or not np.isfinite(weights).all()
            or not np.isfinite(differences).all() or (weights < 0).any()):
        raise ValueError('invalid paired soft weights/differences')
    mass = weights.sum(axis=0)
    grouped = np.column_stack([weights[:, [roles.index(role) for role in group]].sum(axis=1)
                               for group in GROUP_ROLES])
    group_mass = grouped.sum(axis=0)
    if (group_mass <= 0).any():
        raise ValueError('every group needs positive soft mass')
    delta = grouped.T @ differences / group_mass
    se = np.sqrt(((grouped * (differences[:, None] - delta)) ** 2).sum(axis=0)) / group_mass
    targets = [sum(mass[roles.index(role)] * persona_targets[role] for role in group)
               / group_mass[index] for index, group in enumerate(GROUP_ROLES)]
    return {'delta': delta.tolist(), 'se': se.tolist(), 'target': targets, 'group_mass': group_mass.tolist()}


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


class PairedEvaluator(prior.PairedEvaluator):
    """Cache natural controls and real ST/LC receipts, including their forced visits."""

    @classmethod
    def from_protocol(cls, protocol, config=None):
        bank = protocol['bank']
        adapter = {'calibration': {'generated': {'customers': bank['customers'], 'seed': bank['seed'],
                   'initial_bank': str(ROOT / bank['path']), 'initial_bank_sha256': bank['sha256']}}}
        if config is None:
            # The bank binds the frozen baseline asset bytes; multipliers m then set every effect row.
            config = load_config(POPULATION_CONFIG)
            config['source_simulation']['canonical_type_model_path'] = str(baseline_path())
        return super().from_protocol(adapter, config)

    @staticmethod
    def _receipt_end(result):
        if 'receipt_session_end_at' in result:
            return result['receipt_session_end_at']
        sid = result.get('received_session_id')
        sessions = [row for row in result['local']['sessions']
                    if sid is not None and row.get('session_id') == sid]
        if sid is not None and len(sessions) != 1:
            raise ValueError('receipt must have exactly one recorded receipt session')
        return sessions[0]['ended_at'] if sessions else result['as_of_at']

    @staticmethod
    def _return(starts, as_of, receipt_end, days):
        return float(any(receipt_end < at < as_of + pd.Timedelta(days=days) for at in starts))

    def _outcomes(self, result):
        at = result['as_of_at']
        purchases = [row for row in result['local']['events'] if row['event_type'] == 'purchase'
                     and at <= row['event_at'] < at + pd.Timedelta(weeks=2)]
        starts = [row['started_at'] for row in result['local']['sessions']]
        return np.asarray([bool(purchases), len(purchases),
                           self._return(starts, at, self._receipt_end(result), 14)], float)

    def _run_arm(self, entry, arm, days=15):
        result = self.continuation(entry, None, arm, days=days)
        at = result['as_of_at']
        return {'outcomes': self._outcomes(result).tolist(),
                'session_start_ns': [(row['started_at'] - at).value
                                   for row in result['local']['sessions'] if row['started_at'] >= at],
                'receipt_end_ns': (self._receipt_end(result) - at).value,
                'caps': sum(row['termination_reason'] == 'max_events' for row in result['session_diagnostics']),
                'gross_path_sha256': self.pairs._sha(self.pairs._gross_path(result['local']))}

    def _set_m(self, m):
        self.canonical['coupon_effects'] = candidate_asset(
            self.canonical, m, self.shopping, self.gmm)['coupon_effects']

    def _prepare(self):
        started = perf_counter()
        self._control = [self._run_arm(entry, 'control') for entry in self.bank]
        self.control_seconds = perf_counter() - started
        self.control_sha256 = _digest(self._control)
        self.shortcut_samples = {kind: 0 for kind in ('ST', 'LC')}

    @staticmethod
    def _return_record(record, receipt, days):
        cutoff = receipt['receipt_end_ns']
        return float(any(cutoff < elapsed < pd.Timedelta(days=days).value
                         for elapsed in record['session_start_ns']))

    def _summarize(self, controls, receipts):
        control = np.asarray([row['outcomes'] for row in controls])
        receipt = np.asarray([row['outcomes'] for row in receipts])
        # Use the same receipt endpoint for both arms; upper bounds remain as_of + horizon.
        control[:, 2] = [self._return_record(row, treated, 14) for row, treated in zip(controls, receipts)]
        receipt[:, 2] = [self._return_record(row, row, 14) for row in receipts]
        differences = receipt[:, 0] - control[:, 0]
        targets = {role: spec['target_probabilities'][1] - spec['target_probabilities'][2]
                   for role, spec in self.canonical['personas'].items()}
        result = group_statistics(self.weights, self.roles, differences, targets)
        kinds = np.asarray([entry['state']['canonical_type_response']['canonical_type'] for entry in self.bank])
        result.update(
            pooled_delta=float(differences.mean()),
            persona_delta=dict(zip(self.roles, (self.weights.T @ differences / self.mass).tolist())),
            persona_mass=dict(zip(self.roles, self.mass.tolist())),
            canonical_type_delta={kind: {'customers': int((kinds == kind).sum()),
                'delta': float(differences[kinds == kind].mean()) if (kinds == kind).any() else None}
                for kind in population_response.TYPES},
            p_type_purchase_events={arm: float(values[kinds == 'P', 1].mean()) if (kinds == 'P').any() else None
                                    for arm, values in (('control', control), ('receipt', receipt))},
            return_any_14d={'control': float(control[:, 2].mean()), 'receipt': float(receipt[:, 2].mean()),
                            'delta': float((receipt[:, 2] - control[:, 2]).mean())},
            return_any_28d=None,
            session_caps={arm: int(sum(row['caps'] for row in records))
                          for arm, records in (('control', controls), ('receipt', receipts))},
            control_purchase_sha256=_digest(control[:, :2].tolist()),
            purchase_difference_sha256=_digest(differences.tolist()),
            customers=len(self.bank))
        return result

    def evaluate(self, m):
        started = perf_counter()
        self._set_m(m)
        first = self._control is None
        if first:
            np.testing.assert_array_equal(m, [4., 4., 4.])
            self._prepare()
        if _digest(self._control) != self.control_sha256:
            raise AssertionError('cached control arm changed')
        receipts = []
        for index, entry in enumerate(self.bank):
            kind = entry['state']['canonical_type_response']['canonical_type']
            if kind in ('ST', 'LC'):
                if index not in self._fixed_receipts:
                    self._fixed_receipts[index] = self._run_arm(entry, 'receipt')
                outcome = self._fixed_receipts[index]
            else:
                outcome = self._run_arm(entry, 'receipt')
            receipts.append(outcome)
        if first:
            self._set_m([0., 0., 0.])
            for index, entry in enumerate(self.bank):
                kind = entry['state']['canonical_type_response']['canonical_type']
                if kind in self.shortcut_samples and self.shortcut_samples[kind] < 2:
                    if self._run_arm(entry, 'receipt') != self._fixed_receipts[index]:
                        raise AssertionError('ST/LC receipt changed between m=4 and m=0')
                    self.shortcut_samples[kind] += 1
            if len(self.bank) == 1000 and self.shortcut_samples != {'ST': 2, 'LC': 2}:
                raise AssertionError('bank must supply two ST and two LC shortcut checks')
            self._set_m(m)
        return {**self._summarize(self._control, receipts), 'seconds': perf_counter() - started,
                'control_seconds': self.control_seconds, 'control_sha256': self.control_sha256,
                'shortcut_samples': self.shortcut_samples.copy(),
                'reuse': '15-day control once; ST/LC receipt once plus two-per-type m=0 checks',
                'purchase_window': '[as_of_at, as_of_at+14d), receipt session included',
                'return_window': '(receipt-arm session ended_at, as_of_at+horizon), common cutoff for both arms'}

    def final_diagnostics(self, m, expected):
        started = perf_counter()
        self._set_m(m)
        controls, receipts = [], []
        for entry in self.bank:
            controls.append(self._run_arm(entry, 'control', days=29))
            receipts.append(self._run_arm(entry, 'receipt', days=29))
        result = self._summarize(controls, receipts)
        for key in ('purchase_difference_sha256', 'control_purchase_sha256'):
            if result[key] != expected[key]:
                raise AssertionError('29-day continuation changed final 14-day purchase outcomes')
        control_return = np.asarray([self._return_record(row, treated, 28)
                                     for row, treated in zip(controls, receipts)])
        receipt_return = np.asarray([self._return_record(row, row, 28) for row in receipts])
        result['return_any_28d'] = {'control': float(control_return.mean()), 'receipt': float(receipt_return.mean()),
                                   'delta': float((receipt_return - control_return).mean())}
        result['seconds'] = perf_counter() - started
        return result


def solve(evaluate, targets, *, progress=None):
    """Frozen three-coordinate Gauss-Seidel bisection; cached points cost no budget."""
    targets = np.asarray(targets, float)
    if targets.shape != (3,) or not np.isfinite(targets).all():
        raise ValueError('solver requires three finite targets')
    m, cache, evaluations, coordinates = np.full(3, 4.), {}, [], []
    started = perf_counter()
    frozen_se = None

    def run(values):
        key = tuple(float(value) for value in values)
        if key not in cache:
            evaluated_at = perf_counter()
            try:
                result = evaluate(np.asarray(key))
                delta = np.asarray(result['delta'], float)
                if delta.shape != (3,) or not np.isfinite(delta).all():
                    raise ValueError('invalid simulated group contrasts')
                if result.get('seconds', 0) > 600 or perf_counter() - evaluated_at > 600:
                    raise TimeoutError('single evaluation exceeded 600 seconds')
                row = {'evaluation': len(evaluations) + 1, 'm': list(key), **result,
                       'groups': list(GROUPS), 'target': targets.tolist()}
                if frozen_se is not None:
                    row['observed_se'] = row['se']
                    row['se'] = frozen_se.tolist()
                cache[key] = row
            except Exception as error:
                row = {'evaluation': len(evaluations) + 1, 'm': list(key), 'status': 'failed',
                       'error': f'{type(error).__name__}: {error}', 'seconds': perf_counter() - evaluated_at}
                evaluations.append(row)
                if progress:
                    progress(row)
                raise
            evaluations.append(row)
            if progress:
                progress(row)
        return np.asarray(cache[key]['delta'], float)

    current = run(m)
    frozen_se = np.asarray(cache[tuple(m)]['se'], float)
    if frozen_se.shape != (3,) or not np.isfinite(frozen_se).all() or (frozen_se < 0).any():
        raise ValueError('first evaluation requires finite nonnegative group SEs')
    tolerance = .25 * frozen_se

    def passed(value):
        return bool((np.abs(value - targets) <= tolerance).all())

    def finish(sweeps):
        return {'status': 'converged' if passed(current) else 'not_converged', 'm': m.tolist(),
                'delta': current.tolist(), 'target': targets.tolist(), 'se': frozen_se.tolist(),
                'tolerance': tolerance.tolist(), 'groups': list(GROUPS), 'evaluations': evaluations,
                'coordinates': coordinates, 'sweeps_used': sweeps,
                'solver_seconds': perf_counter() - started, 'final_paired_evaluation': cache[tuple(m)]}

    if passed(current):
        return finish(0)
    for sweep in range(1, 4):
        for coordinate in range(3):
            first = len(evaluations)
            choices = []
            # Include every previously evaluated point on this coordinate's current slice.
            for key, row in cache.items():
                if all(key[index] == m[index] for index in range(3) if index != coordinate):
                    choices.append((abs(row['delta'][coordinate] - targets[coordinate]),
                                    key[coordinate], np.asarray(row['delta'], float)))

            def trial(value):
                point = m.copy()
                point[coordinate] = value
                delta = run(point)
                choices.append((abs(delta[coordinate] - targets[coordinate]), value, delta))
                return delta

            low, high = 0., 8.
            left, right = trial(low), trial(high)
            bound = None
            if left[coordinate] > targets[coordinate]:
                bound = low
                current = left
            elif right[coordinate] < targets[coordinate]:
                bound = high
                current = right
            else:
                while (min(row[0] for row in choices) > tolerance[coordinate]
                       and len(evaluations) - first < 12):
                    middle = (low + high) / 2
                    if middle in (low, high):
                        break
                    delta = trial(middle)
                    if delta[coordinate] < targets[coordinate]:
                        low, left = middle, delta
                    else:
                        high, right = middle, delta
                _, selected, current = min(choices, key=lambda row: (row[0], row[1]))
                m[coordinate] = selected
            if bound is not None:
                m[coordinate] = bound
            coordinates.append({'sweep': sweep, 'group': GROUPS[coordinate], 'm': m.tolist(),
                                'delta': current.tolist(), 'bound_hit': bound,
                                'new_evaluations': len(evaluations) - first})
            if passed(current):
                return finish(sweep)
    return finish(3)


def versions():
    return {'python': platform.python_version(), **{name: importlib.metadata.version(name)
            for name in ('numpy', 'scipy', 'scikit-learn', 'pandas', 'pyarrow')}}


def input_hashes(output, protocol):
    paths = {path for folder in ('src', 'scripts', 'tests') for path in (ROOT / folder).rglob('*.py')}
    paths.update(path for path in (ROOT / 'src/simulate/v4/config').rglob('*') if path.is_file())
    paths.update(ROOT / protocol[key]['path'] for key in ('bank', 'paper'))
    paths.add(baseline_path())
    paths.add((ROOT / protocol['bank']['path']).parent / 'execution_source/engine.py')
    paths.add(output / 'protocol.json')
    paths.add(ROOT / 'artifacts/retention_decomposition_20261130/amended/report.json')
    for key, value in load_config(POPULATION_CONFIG)['source_simulation'].items():
        if value and key.endswith('_path'):
            paths.add(Path(value))
        elif value and key.endswith('_paths') and isinstance(value, dict):
            paths.update(Path(path) for path in value.values())
    return {str(path.resolve()): sha(path) for path in sorted(paths)}


def timed_evaluation(function):
    def timeout(signum, frame):
        raise TimeoutError('single evaluation exceeded 600 seconds')
    previous = signal.signal(signal.SIGALRM, timeout)
    signal.setitimer(signal.ITIMER_REAL, 600)
    try:
        return function()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, previous)


def run_calibrate(output, protocol):
    require_absent(output)
    started = perf_counter()
    initial_hashes = input_hashes(output, protocol)
    metadata = {'protocol_sha256': PROTOCOL_SHA256, 'bank_sha256': protocol['bank']['sha256'],
                'baseline_asset_sha256': protocol['baseline_asset']['sha256'], 'customers': 1000, 'seed': 1042,
                'versions': versions(), 'file_sha256': initial_hashes,
                'command': 'PYTHONPATH=src:.. artifacts/pr-preparation/clean-runtime/bin/python scripts/calibrate_coupon_effect_v5.py --stage calibrate --output artifacts/coupon_effect_v5_paper_20261201',
                'holdout_opened': False, 'protocol_deviations': [], 'limitations': protocol['limitations'],
                'validation_scope': '14-day calibration; 28-day return reporting; unsupported 52/104-week effects are extrapolation',
                'return_interval_convention': 'Both arms: session started strictly after receipt-arm session ended_at and before as_of_at+14/28d; natural controls cached as raw session starts.'}
    write_new(output / 'calibration_started.json', {**metadata, 'stage': 'calibrate'})
    rows = []
    report = {}
    candidate = None
    with (output / 'evaluations.jsonl').open('x') as log:
        def progress(row):
            rows.append(row)
            log.write(json.dumps(row, allow_nan=False) + '\n')
            log.flush()
            print(json.dumps({key: row[key] for key in ('evaluation', 'm', 'delta', 'seconds', 'status')
                              if key in row}, allow_nan=False), flush=True)

        try:
            evaluator = PairedEvaluator.from_protocol(protocol)
            targets = group_statistics(evaluator.weights, evaluator.roles, np.zeros(len(evaluator.bank)),
                                       protocol['targets']['per_persona'])['target']
            def evaluate(m):
                result = timed_evaluation(lambda: evaluator.evaluate(m))
                if input_hashes(output, protocol) != initial_hashes:
                    raise ValueError('code/config/model/input changed during calibration')
                return result
            report = solve(evaluate, targets, progress=progress)
            final = report['final_paired_evaluation']
            diagnostics_started = perf_counter()
            try:
                diagnostics = timed_evaluation(lambda: evaluator.final_diagnostics(report['m'], final))
                if diagnostics['seconds'] > 600 or perf_counter() - diagnostics_started > 600:
                    raise TimeoutError('single evaluation exceeded 600 seconds')
            except Exception as error:
                progress({'evaluation': len(rows) + 1, 'kind': 'final_28d_diagnostics', 'm': report['m'],
                          'status': 'failed', 'error': f'{type(error).__name__}: {error}',
                          'seconds': perf_counter() - diagnostics_started})
                raise
            progress({'evaluation': len(rows) + 1, 'kind': 'final_28d_diagnostics', 'm': report['m'],
                      **diagnostics, 'groups': list(GROUPS), 'observed_se': diagnostics['se'],
                      'se': report['se'], 'target': targets})
            candidate = candidate_asset(evaluator.canonical, report['m'], evaluator.shopping, evaluator.gmm)
            controls_identical = (len({row['control_sha256'] for row in report['evaluations']}) == 1
                                  and len({row['control_purchase_sha256'] for row in report['evaluations']}) == 1)
            report['gates'] = {
                'solver_converged': report['status'] == 'converged',
                'receipt_session_caps_le_control': final['session_caps']['receipt'] <= final['session_caps']['control'],
                'control_outcomes_identical': controls_identical,
                'candidate_loads_unchanged_and_q_identical': prior.q_payload_bytes(candidate) == prior.q_payload_bytes(read(baseline_path()))}
            external_path = ROOT / 'artifacts/retention_decomposition_20261130/amended/report.json'
            external = read(external_path)['primary']['overlap']['groups']['pooled']['contrasts']['DiD_return']
            report['report_only'] = {key: diagnostics[key] for key in (
                'pooled_delta', 'persona_delta', 'canonical_type_delta', 'p_type_purchase_events',
                'return_any_14d', 'return_any_28d')}
            report['report_only'].update(
                tianchi_amended_did_return={'protocol_comparison': .0226, 'source_estimate': external['estimate'],
                                           'path': str(external_path), 'sha256': sha(external_path)},
                paper_calibration={'target_pp': 9.813, 'achieved_pp': 9.766, 'external_comparison_only': True})
            report['final_28d_diagnostics'] = diagnostics
            report['setup_seconds'] = evaluator.setup_seconds
            if input_hashes(output, protocol) != initial_hashes:
                raise ValueError('code/config/model/input changed during calibration')
        except Exception as error:
            report.update(status='failed', error=f'{type(error).__name__}: {error}', evaluations=rows,
                          gates={**report.get('gates', {}), 'completed_without_error': False})
            candidate = None
    report.update(metadata, seconds_total=perf_counter() - started)
    write_new(output / 'calibration_report.json', report)
    if report['status'] == 'converged' and all(report['gates'].values()):
        write_new(output / 'candidate_canonical.json', candidate)
        write_new(output / 'calibration_frozen.json', {
            **metadata, 'candidate_sha256': sha(output / 'candidate_canonical.json'),
            'file_sha256': {**initial_hashes, **{str((output / name).resolve()): sha(output / name)
                for name in ('calibration_started.json', 'evaluations.jsonl', 'calibration_report.json', 'candidate_canonical.json')}}})
    return report


def run(stage, output):
    output = Path(output).resolve()
    protocol = load_protocol(output)
    # Same frozen protocol rerun after the receipt-window/receipt-clock fixes (2026-12-01 review).
    if output not in (OUTPUT, POSTFIX_OUTPUT, NEXT_VISIT_OUTPUT) or stage != 'calibrate':
        raise ValueError('v5 requires calibrate in artifacts/coupon_effect_v5_paper_20261201 or its postfix rerun')
    return run_calibrate(output, protocol)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('calibrate',), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.stage, args.output)
    print(json.dumps({key: result[key] for key in ('status', 'm', 'delta', 'gates', 'error') if key in result},
                     allow_nan=False), flush=True)
    raise SystemExit(1 if result['status'] == 'failed' else 0)
