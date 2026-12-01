"""Execute the frozen v4 receipt-minus-visit strength calibration and sealed gate."""
from __future__ import annotations

import argparse
from copy import deepcopy
import importlib.metadata
import importlib.util
import json
from pathlib import Path
import platform
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd

from simulate.v4.configuration import POPULATION_CONFIG, load_config
from simulate.v4.simulator import persona_effect_calibration as prior
from simulate.v4.simulator import population_response
from simulate.v4.simulator.initial_bank import file_sha as sha

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / 'artifacts/coupon_effect_v4_20261201'
PROTOCOL_SHA256 = 'e3fc629c9917902ec659063343a997cd121dbf799a6eb97489919fb412f92c9a'
BANK = ROOT / 'artifacts/population_coupon_calibration_20261130/bank_capture_v1/initial_bank.private.pkl'
BANK_SHA256 = '66b5f6279c81f642621a3c5bf1bcbb14815ad94af25a27ecb7f9f2208df0cefb'
OUTCOMES = ('purchase_any', 'return')


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def require_absent(output, names):
    existing = [name for name in names if (output / name).exists()]
    if existing:
        raise FileExistsError('refusing overwrite/rerun: ' + ', '.join(existing))


def load_protocol(output):
    if sha(output / 'protocol.json') != PROTOCOL_SHA256:
        raise ValueError('frozen v4 protocol SHA256 differs')
    protocol = read(output / 'protocol.json')
    source = protocol['source_target']
    if sha(ROOT / source['report']) != source['report_sha256']:
        raise ValueError('frozen source report SHA256 differs')
    return protocol


def candidate_asset(canonical, strengths, shopping, gmm):
    values = np.asarray(strengths)
    if (values.dtype.kind not in 'iuf' or values.shape != (2,)
            or not np.isfinite(values).all() or (values < 0).any()):
        raise ValueError('strengths require two finite nonnegative outcome magnitudes')
    candidate = deepcopy(canonical)
    roles = candidate['persona_transport']['cluster_personas']
    counts = np.asarray(candidate['persona_transport']['soft_customer_counts'], float)
    rows = np.tile(values, (len(roles), 1))
    candidate['coupon_effects'].update(
        persona_logit_offsets=dict(zip(roles, rows.tolist())),
        component_logit_offsets=((counts / counts.sum(axis=1, keepdims=True)) @ rows).tolist(),
        default_strength=1., strength_status='coupon_effect_v4_train_calibrated_candidate',
        calibration_protocol_sha256=PROTOCOL_SHA256)
    if prior.q_payload_bytes(candidate) != prior.q_payload_bytes(canonical):
        raise AssertionError('candidate changed frozen q/baseline fields')
    with tempfile.TemporaryDirectory(prefix='coupon-effect-v4-') as directory:
        path = Path(directory) / 'candidate.json'
        path.write_text(json.dumps(candidate, allow_nan=False))
        if population_response.load_response(path, shopping, gmm) != candidate:
            raise AssertionError('candidate differs after runtime loading')
    return candidate


class PairedEvaluator(prior.PairedEvaluator):
    """One cached visit per bank member; only P/SD receipts depend on strength."""

    @classmethod
    def from_protocol(cls, protocol, config=None):
        if sha(BANK) != BANK_SHA256:
            raise ValueError('frozen v4 initial bank SHA256 differs')
        adapter = {'calibration': {'generated': {'customers': 1000, 'seed': 1042,
                   'initial_bank': str(BANK), 'initial_bank_sha256': BANK_SHA256}}}
        return super().from_protocol(adapter, config)

    def _outcomes(self, result):
        # Source days 1..28 are 28 complete days after the excluded anchor day.
        start = result['as_of_at'] + pd.Timedelta(days=1)
        end = result['as_of_at'] + pd.Timedelta(weeks=4, days=1)
        sid = result.get('received_session_id')
        excluded = {sid} if sid is not None else set()
        excluded.update(row['session_id'] for row in result['local']['sessions']
                        if row.get('session_id') is not None and
                        row['started_at'] <= result['as_of_at'] <= row.get('ended_at', row['started_at']))
        sessions = [row for row in result['local']['sessions']
                    if start <= row['started_at'] < end and row.get('session_id') not in excluded]
        purchases = [row for row in result['local']['events'] if row['event_type'] == 'purchase'
                     and start <= row['event_at'] < end and row.get('session_id') not in excluded]
        return np.asarray([bool(purchases), bool(sessions)], float)

    def _arm_result(self, entry, arm):
        # Continue through day 28; the excluded day 0 makes the cutoff t+29 days.
        return self.continuation(entry, None, arm, days=29)

    def _run_arm(self, entry, arm):
        result = self._arm_result(entry, arm)
        return self._outcomes(result), sum(row['termination_reason'] == 'max_events'
                                          for row in result['session_diagnostics'])

    def _prepare(self):
        started = perf_counter()
        self.canonical['coupon_effects'] = candidate_asset(
            self.canonical, [1., 1.], self.shopping, self.gmm)['coupon_effects']
        self._visit, self._visit_caps = [], []
        sampled = {kind: 0 for kind in ('ST', 'LC')}
        for entry in self.bank:
            kind = entry['state']['canonical_type_response']['canonical_type']
            if kind in sampled and sampled[kind] < 2:
                visit, receipt = [self._arm_result(entry, arm) for arm in ('visit_only', 'receipt')]
                if self.pairs._sha(self.pairs._gross_path(visit['local'])) != self.pairs._sha(self.pairs._gross_path(receipt['local'])):
                    raise AssertionError('ST/LC receipt gross path differs from visit_only at s=1')
                for key in ('source_rng_state', 'review_rng_state'):
                    if visit[key] != receipt[key]:
                        raise AssertionError('ST/LC receipt RNG differs at s=1')
                np.testing.assert_array_equal(self._outcomes(visit), self._outcomes(receipt))
                caps = [sum(row['termination_reason'] == 'max_events' for row in arm['session_diagnostics'])
                        for arm in (visit, receipt)]
                if caps[0] != caps[1]:
                    raise AssertionError('ST/LC receipt caps differ at s=1')
                outcome, cap = self._outcomes(visit), caps[0]
                sampled[kind] += 1
            else:
                outcome, cap = self._run_arm(entry, 'visit_only')
            self._visit.append(outcome)
            self._visit_caps.append(cap)
        self._visit = np.asarray(self._visit)
        self.visit_only_seconds = perf_counter() - started
        self.shortcut_samples = sampled

    def evaluate(self, strengths):
        started = perf_counter()
        if not hasattr(self, '_visit'):
            self._prepare()
        candidate = candidate_asset(self.canonical, strengths, self.shopping, self.gmm)
        self.canonical['coupon_effects'] = candidate['coupon_effects']
        receipts, caps, kinds = [], [], []
        receipt_started = perf_counter()
        for index, entry in enumerate(self.bank):
            kind = entry['state']['canonical_type_response']['canonical_type']
            kinds.append(kind)
            if kind in ('ST', 'LC'):
                outcome, cap = self._visit[index], self._visit_caps[index]
            else:
                outcome, cap = self._run_arm(entry, 'receipt')
            receipts.append(outcome)
            caps.append(cap)
        receipt = np.asarray(receipts)
        differences = receipt - self._visit
        kinds = np.asarray(kinds)
        return {'delta': differences.mean(axis=0).tolist(), 'seconds': perf_counter() - started,
                'receipt_seconds': perf_counter() - receipt_started,
                'visit_only_seconds': self.visit_only_seconds, 'customers': len(self.bank),
                'outcomes': list(OUTCOMES), 'persona_mass': self.mass.tolist(),
                'persona_delta': dict(zip(self.roles, (self.weights.T @ differences / self.mass[:, None]).tolist())),
                'canonical_type_delta': {kind: {'customers': int((kinds == kind).sum()),
                    'delta': differences[kinds == kind].mean(axis=0).tolist() if (kinds == kind).any() else None,
                    'difference_sum': differences[kinds == kind].sum(axis=0).tolist()}
                    for kind in population_response.TYPES},
                'control_rates': self._visit.mean(axis=0).tolist(), 'receipt_rates': receipt.mean(axis=0).tolist(),
                'session_caps': {'visit_only': int(sum(self._visit_caps)), 'receipt': int(sum(caps))},
                'shortcut_samples_at_s1': self.shortcut_samples,
                'reuse': 'visit_only once; ST/LC receipt gross paths equal visits at s=1; zero contribution',
                'outcome_window': '[as_of+1 day, as_of+29 days); receipt/visit session excluded; 28 outcome days'}


def solve(evaluate, targets, ses, *, progress=None):
    """Frozen GS: purchase then return, <=3 sweeps, <=12 new evaluations/coordinate."""
    targets, ses = np.asarray(targets, float), np.asarray(ses, float)
    if (targets.shape != (2,) or ses.shape != (2,) or not np.isfinite([targets, ses]).all()
            or (ses <= 0).any()):
        raise ValueError('solver requires two finite targets and positive SEs')
    strengths, tolerance = np.zeros(2), .25 * ses
    cache, evaluations, sweeps = {}, [], []
    started = perf_counter()

    def run(values):
        key = tuple(values)
        if key not in cache:
            result = evaluate(values.copy())
            delta = np.asarray(result['delta'], float)
            if delta.shape != (2,) or not np.isfinite(delta).all():
                raise ValueError('invalid simulated contrasts')
            cache[key] = result
            evaluations.append({'evaluation': len(evaluations) + 1, 'strengths': list(key), **result})
            if progress:
                progress(evaluations[-1])
        return np.asarray(cache[key]['delta'], float)

    def finish(status, current, unreachable=None):
        return {'status': status, 'strengths': strengths.tolist(), 'delta': current.tolist(),
                'targets': targets.tolist(), 'se': ses.tolist(), 'tolerance': tolerance.tolist(),
                'outcomes': list(OUTCOMES), 'evaluations': evaluations, 'sweeps': sweeps,
                'sweeps_used': len(sweeps), 'seconds_total': perf_counter() - started,
                'unreachable': unreachable, 'final_paired_evaluation': cache[tuple(strengths)],
                'solver_contract': 'GS purchase then return; initial [0,0]; [0,1] doubled through 32; 12 new evaluations per coordinate per sweep, cache hits free; at most 3 sweeps; best absolute-error evaluated point, lower strength breaks ties'}

    current = run(strengths)
    if (np.abs(current - targets) <= tolerance).all():
        return finish('converged', current)
    for sweep in range(1, 4):
        for coordinate in range(2):
            first = len(evaluations)
            choices = []

            def trial(value):
                values = strengths.copy()
                values[coordinate] = value
                result = run(values)
                choices.append((abs(result[coordinate] - targets[coordinate]), value, result))
                return result

            low, high = 0., 1.
            left, right = trial(low), trial(high)
            while right[coordinate] < targets[coordinate] and high < 32:
                high *= 2
                right = trial(high)
            if high == 32 and right[coordinate] < targets[coordinate]:
                strengths[coordinate] = high
                return finish('unreachable', right, {'outcome': OUTCOMES[coordinate],
                              'strength': 32., 'delta': float(right[coordinate]),
                              'target': float(targets[coordinate])})
            while (left[coordinate] <= targets[coordinate] <= right[coordinate]
                   and min(row[0] for row in choices) > tolerance[coordinate]
                   and len(evaluations) - first < 12):
                middle = (low + high) / 2
                if middle == low or middle == high:
                    break
                result = trial(middle)
                if result[coordinate] < targets[coordinate]:
                    low, left = middle, result
                else:
                    high, right = middle, result
            _, strengths[coordinate], current = min(choices, key=lambda row: (row[0], row[1]))
            if (np.abs(current - targets) <= tolerance).all():
                sweeps.append({'sweep': sweep, 'through_outcome': OUTCOMES[coordinate],
                               'strengths': strengths.tolist(), 'delta': current.tolist()})
                return finish('converged', current)
        sweeps.append({'sweep': sweep, 'strengths': strengths.tolist(), 'delta': current.tolist()})
    return finish('not_converged', current)


def versions():
    return {'python': platform.python_version(), **{name: importlib.metadata.version(name)
            for name in ('numpy', 'scipy', 'scikit-learn', 'pandas', 'pyarrow')}}


def freeze_files(output, protocol):
    paths = {path for folder in ('src', 'scripts', 'tests') for path in (ROOT / folder).rglob('*.py')}
    paths.update(path for path in (ROOT / 'src/simulate/v4/config').rglob('*') if path.is_file())
    paths.update((BANK, BANK.parent / 'execution_source/engine.py', output / 'protocol.json',
                  output / 'candidate_canonical.json', output / 'calibration_report.json',
                  ROOT / protocol['source_target']['report'],
                  ROOT / 'artifacts/retention_decomposition_20261130/protocol.json',
                  ROOT / 'artifacts/retention_decomposition_20261130/amendment_1.json',
                  ROOT / 'artifacts/tianchi_effect_head_20261130_v2/bridge.json'))
    config = load_config(POPULATION_CONFIG)
    for key, value in config['source_simulation'].items():
        if value and key.endswith('_path'):
            paths.add(Path(value))
        elif value and key.endswith('_paths') and isinstance(value, dict):
            paths.update(Path(path) for path in value.values())
    return {str(path.resolve()): sha(path) for path in sorted(paths)}


def verify_frozen(output):
    output = Path(output)
    protocol = load_protocol(output)
    frozen = read(output / 'calibration_frozen.json')
    if (frozen['protocol_sha256'] != PROTOCOL_SHA256 or frozen['versions'] != versions()
            or frozen['candidate_sha256'] != sha(output / 'candidate_canonical.json')
            or frozen['bank_sha256'] != BANK_SHA256
            or frozen['file_sha256'] != freeze_files(output, protocol)):
        raise ValueError('candidate/code/protocol/bank/environment changed after calibration freeze')
    return frozen


def run_calibrate(output, protocol):
    require_absent(output, ('calibration_started.json', 'calibration_report.json',
                           'candidate_canonical.json', 'calibration_frozen.json'))
    write_new(output / 'calibration_started.json', {'protocol_sha256': PROTOCOL_SHA256,
              'stage': 'calibrate', 'outcome_window': '[t+1 day,t+29 days), 28 complete outcome days',
              'solver': '12 new evaluations per coordinate/sweep; cached calls free; ties lower strength'})
    initial_hashes = {str(path): sha(path) for folder in ('src', 'scripts', 'tests')
                      for path in (ROOT / folder).rglob('*.py')}
    evaluator = PairedEvaluator.from_protocol(protocol)
    targets = [protocol['source_target']['targets'][outcome]['estimate'] for outcome in OUTCOMES]
    ses = [protocol['source_target']['targets'][outcome]['se'] for outcome in OUTCOMES]
    with (output / 'evaluations.jsonl').open('x') as log:
        def progress(row):
            line = json.dumps(row, allow_nan=False)
            log.write(line + '\n')
            log.flush()
            print(line, flush=True)
        report = solve(evaluator.evaluate, targets, ses, progress=progress)
    if any(sha(path) != expected for path, expected in initial_hashes.items()):
        raise ValueError('code changed during calibration')
    report.update(protocol_sha256=PROTOCOL_SHA256, source_report_sha256=protocol['source_target']['report_sha256'],
                  bank_sha256=BANK_SHA256, bank_customers=1000, seed=1042,
                  setup_seconds=evaluator.setup_seconds, versions=versions(), holdout_opened=False,
                  command='PYTHONPATH=src:.. artifacts/pr-preparation/clean-runtime/bin/python scripts/calibrate_coupon_effect_v4.py --stage calibrate --output artifacts/coupon_effect_v4_20261201',
                  validation_scope='28 outcome days on the existing bank; unsupported 52/104-week effects are extrapolation',
                  protocol_deviations=[])
    write_new(output / 'calibration_report.json', report)
    if report['status'] == 'converged':
        candidate = candidate_asset(evaluator.canonical, report['strengths'], evaluator.shopping, evaluator.gmm)
        write_new(output / 'candidate_canonical.json', candidate)
        write_new(output / 'calibration_frozen.json', {'protocol_sha256': PROTOCOL_SHA256,
                  'candidate_sha256': sha(output / 'candidate_canonical.json'), 'bank_sha256': BANK_SHA256,
                  'file_sha256': freeze_files(output, protocol), 'versions': versions(), 'holdout_opened': False})
    return report


def run_holdout(output, protocol):
    require_absent(output, ('holdout_opened.json', 'holdout_report.json', 'holdout_source'))
    frozen = verify_frozen(output)
    write_new(output / 'holdout_opened.json', {'protocol_sha256': PROTOCOL_SHA256,
              'candidate_sha256': frozen['candidate_sha256'], 'state': 'opened_once_no_tuning_no_rerun'})
    path = ROOT / 'scripts/run_retention_decomposition.py'
    spec = importlib.util.spec_from_file_location('coupon_effect_v4_holdout_source', path)
    source = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(source)
    from analysis.uplift.tianchi_events import _COUPON_EFFECT_V4_HOLDOUT
    source.run_coupon_effect_v4_holdout(output / 'holdout_source', _holdout_token=_COUPON_EFFECT_V4_HOLDOUT)
    held = read(output / 'holdout_source/report.json')
    calibration = read(output / 'calibration_report.json')
    pooled = held['primary']['overlap']['groups']['pooled']['contrasts']
    outcomes = {}
    for index, outcome in enumerate(OUTCOMES):
        row = pooled['DiD_' + ('purchase' if outcome == 'purchase_any' else 'return')]
        estimate, se = row['estimate'], row['bootstrap_se']
        if estimate is None or se is None or not np.isfinite([estimate, se]).all() or se <= 0:
            raise ValueError('holdout gate requires finite pooled DiD and positive bootstrap SE')
        outcomes[outcome] = {'did': estimate, 'se': se, 'delta_sim': calibration['delta'][index],
                             'z': (calibration['delta'][index] - estimate) / se}
    statistic = sum(row['z'] ** 2 for row in outcomes.values())
    report = {'outcomes': outcomes, 'statistic': statistic, 'threshold': 5.991,
              'passed': statistic <= 5.991, 'protocol_sha256': PROTOCOL_SHA256,
              'candidate_sha256': frozen['candidate_sha256'], 'source_report_sha256': sha(output / 'holdout_source/report.json'),
              'rerun_permitted': False, 'user_byte_range': [153, 205], 'B': 2000, 'seed': 107,
              'protocol_deviations': []}
    write_new(output / 'holdout_report.json', report)
    return report


def run(stage, output):
    output = Path(output).resolve()
    if output != OUTPUT:
        raise ValueError('v4 outputs must stay in artifacts/coupon_effect_v4_20261201')
    protocol = load_protocol(output)
    if stage == 'calibrate':
        return run_calibrate(output, protocol)
    if stage == 'holdout':
        return run_holdout(output, protocol)
    raise ValueError('unknown stage')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('calibrate', 'holdout'), required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = run(args.stage, args.output)
    print(json.dumps({key: result[key] for key in ('status', 'strengths', 'delta', 'passed', 'statistic')
                      if key in result}, allow_nan=False), flush=True)
