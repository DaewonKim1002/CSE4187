"""Frozen persona-strength stages; holdout is separate, sealed and one-shot."""
from __future__ import annotations
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import platform
import time

import numpy as np
from scipy.stats import chi2
from analysis.uplift import persona_contrast as source
from simulate.v4.configuration import POPULATION_CONFIG, load_config
from simulate.v4.simulator import persona_effect_calibration as runtime

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL_SHA256 = 'abf01b71b1a11e7d1bfba63568cf052c9f3d757eabec2ec0fb0db24c849b03eb'
BRIDGE = ROOT / 'artifacts/tianchi_effect_head_20261130_v2/bridge.json'
RECORDS = ROOT / 'artifacts/tianchi_effect_head_20261130/records.private.parquet'
OUTCOMES = ('purchase_any', 'return')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def read(path):
    return json.loads(Path(path).read_text())


def write_new(path, value):
    with Path(path).open('x') as stream:
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write('\n')


def require_absent(output, names):
    existing = [name for name in names if (output / name).exists()]
    if existing:
        raise ValueError('preserve stage outputs; refusing overwrite: ' + ', '.join(existing))


def load_protocol(output):
    path = output / 'protocol.json'
    if sha(path) != PROTOCOL_SHA256:
        raise ValueError('protocol SHA256 differs from frozen v3')
    return read(path)


def load_context(spec, phase):
    path = ROOT / spec['path']
    if sha(path) != spec['sha256']:
        raise ValueError('source context SHA256 differs')
    with np.load(path, allow_pickle=False) as saved:
        context = {key: saved[key] for key in saved.files}
    users = context['user_id']
    values = np.array([hashlib.sha256(f'193:{uid}'.encode()).digest()[0] for uid in users])
    lower, upper = (0, 153) if phase == 'train' else (153, 205)
    if len(set(users)) != len(users) or not ((values >= lower) & (values < upper)).all():
        raise ValueError('source context violates frozen user partition')
    return context


def versions():
    return {'python': platform.python_version(), **{name: importlib.metadata.version(name)
            for name in ('numpy', 'scipy', 'scikit-learn', 'pandas', 'pyarrow')}}


def code_hashes():
    return {str(path.resolve()): sha(path) for folder in ('src', 'scripts')
            for path in sorted((ROOT / folder).rglob('*.py'))}


def run_source(output, protocol):
    require_absent(output, ('source_contrasts.json',))
    context = load_context(protocol['source']['train_context'], 'train')
    propensity = source.fit_propensity(context)
    activity = source.anchor_day_activity(RECORDS, context['user_id'], '2016-04-17')
    report = source.analyze_context(context, read(BRIDGE), propensity, anchor_activity=activity, shrink=True)
    report.update(propensity=propensity, protocol_sha256=PROTOCOL_SHA256,
                  input_sha256={str(path.relative_to(ROOT)): sha(path) for path in
                                (BRIDGE, RECORDS, ROOT / protocol['source']['train_context']['path'])},
                  source_code_sha256=code_hashes(), versions=versions(), holdout_opened=False,
                  command='PYTHONPATH=src python scripts/calibrate_persona_effect.py --stage source --output ' + str(output.relative_to(ROOT)))
    write_new(output / 'source_contrasts.json', report)
    print(json.dumps(report, allow_nan=False), flush=True)
    return report


def solve(evaluate, targets, ses, *, max_seconds=None, progress=None):
    """Gauss-Seidel/bisection on [0,20]; finite-bank steps can be unreachable."""
    targets, ses = np.asarray(targets, float), np.asarray(ses, float)
    if targets.shape != (4, 2) or ses.shape != targets.shape or not np.isfinite([targets, ses]).all() or (ses < 0).any():
        raise ValueError('solver requires four personas and two finite targets/SEs')
    strengths = np.zeros_like(targets)
    tolerance = .1 * ses
    evaluations, sweeps, cache = [], [], {}
    start = time.monotonic()

    def run(values):
        key = tuple(values.ravel())
        if key not in cache:
            if max_seconds is not None and time.monotonic() - start >= max_seconds:
                raise TimeoutError('solver time budget exhausted; protocol unchanged')
            result = evaluate(values.copy())
            delta = np.asarray(result['delta'], float)
            if delta.shape != targets.shape or not np.isfinite(delta).all():
                raise ValueError('paired evaluator returned invalid contrasts')
            cache[key] = result
            evaluations.append({'strengths': values.tolist(), 'delta': delta.tolist(),
                                **{name: result[name] for name in ('seconds', 'receipt_seconds', 'control_seconds',
                                   'session_caps', 'control_rates', 'receipt_rates', 'persona_mass') if name in result}})
            if progress is not None:
                progress({'evaluation': len(evaluations), **evaluations[-1]})
        return np.asarray(cache[key]['delta'], float)

    current = run(strengths)
    estimate = evaluations[0]['seconds'] * (1 + 8 * 8 * 34)
    initial_converged = (np.abs(current - targets) <= tolerance).all()
    if not initial_converged and max_seconds is not None and evaluations[0]['seconds'] > max_seconds:
        return {'status': 'stopped_timing', 'reason': 'one paired evaluation already exceeds solver time budget',
                'seconds_per_evaluation': evaluations[0]['seconds'], 'estimated_max_solver_seconds': estimate,
                'budget_seconds': max_seconds, 'evaluations': evaluations, 'sweeps': [], 'sweeps_used': 0}
    for sweep in range(1, 1 if initial_converged else 9):
        for c, m in np.ndindex(targets.shape):
            if targets[c, m] <= 0:
                strengths[c, m] = 0.
                current = run(strengths)
                continue
            low, high = 0., 20.
            left, right = strengths.copy(), strengths.copy()
            left[c, m], right[c, m] = low, high
            dl, dr = run(left), run(right)
            choices = [(abs(dl[c, m] - targets[c, m]), low, dl), (abs(dr[c, m] - targets[c, m]), high, dr)]
            if dl[c, m] <= targets[c, m] <= dr[c, m]:
                # 32 halvings resolve [0,20] below 5e-9; statistical tolerance stays 0.1 SE.
                for _ in range(32):
                    middle = (low + high) / 2
                    trial = strengths.copy()
                    trial[c, m] = middle
                    dm = run(trial)
                    error = abs(dm[c, m] - targets[c, m])
                    choices.append((error, middle, dm))
                    if error <= tolerance[c, m]:
                        break
                    if dm[c, m] < targets[c, m]:
                        low = middle
                    else:
                        high = middle
            _, strengths[c, m], current = min(choices, key=lambda row: row[0])
        current = run(strengths)
        sweeps.append({'sweep': sweep, 'strengths': strengths.tolist(), 'delta': current.tolist(),
                       'absolute_error': np.abs(current - targets).tolist()})
        if progress is not None:
            progress(sweeps[-1])
        if (np.abs(current - targets) <= tolerance).all():
            break
    unreachable = []
    for c, m in np.ndindex(targets.shape):
        reason = ('unreachable_sign_under_frozen_q' if targets[c, m] <= 0 else
                  'outside_tolerance_after_frozen_solver' if abs(current[c, m] - targets[c, m]) > tolerance[c, m] else None)
        if reason:
            unreachable.append({'persona_index': c, 'outcome': OUTCOMES[m], 'reason': reason})
    final = cache[tuple(strengths.ravel())]
    caps = final.get('session_caps', {})
    return {'status': ('unscorable_session_caps' if any(caps.values()) else
                       'converged' if (np.abs(current-targets) <= tolerance).all() else 'not_converged'),
            'strengths': strengths.tolist(), 'delta': current.tolist(), 'targets': targets.tolist(),
            'se': ses.tolist(), 'tolerance': tolerance.tolist(), 'sweeps_used': len(sweeps),
            'sweeps': sweeps, 'evaluations': evaluations, 'unreachable_cells': unreachable,
            'seconds_total': time.monotonic() - start,
            'estimated_max_solver_seconds': estimate,
            'seconds_per_evaluation': float(np.mean([row['seconds'] for row in evaluations])),
            'final_paired_evaluation': final,
            'bisection_numerical_halvings': 32, 'budget_seconds': max_seconds}


def freeze_files(output, protocol):
    """Bind local source and inputs without opening the sealed holdout, even for hashing."""
    paths = {path for folder in ('src', 'scripts') for path in (ROOT / folder).rglob('*.py')}
    paths.update(path for path in (ROOT / 'src/simulate/v4/config').rglob('*') if path.is_file())
    paths.update((Path(__file__), BRIDGE, RECORDS, output / 'protocol.json', output / 'source_contrasts.json',
                  output / 'candidate_canonical.json', output / 'calibration_report.json',
                  ROOT / protocol['source']['train_context']['path'],
                  ROOT / protocol['calibration']['generated']['initial_bank'],
                  (ROOT / protocol['calibration']['generated']['initial_bank']).parent / 'execution_source/engine.py'))
    config = load_config(POPULATION_CONFIG)
    for key, value in config['source_simulation'].items():
        if value and key.endswith('_path'):
            paths.add(Path(value))
        elif value and key.endswith('_paths') and isinstance(value, dict):
            paths.update(Path(path) for path in value.values())
    return {str(path.resolve()): sha(path) for path in sorted(paths)}


def run_calibrate(output, protocol, max_seconds):
    require_absent(output, ('candidate_canonical.json', 'calibration_report.json', 'calibration_frozen.json'))
    report = read(output / 'source_contrasts.json')
    if report['protocol_sha256'] != PROTOCOL_SHA256:
        raise ValueError('source contrasts came from a different protocol')
    if report['source_code_sha256'] != code_hashes() or report['versions'] != versions():
        raise ValueError('source code/environment changed after source stage')
    for name, expected in report['input_sha256'].items():
        if sha(ROOT / name) != expected:
            raise ValueError('source input changed after source stage: ' + name)
    evaluator = runtime.PairedEvaluator.from_protocol(protocol)
    roles = evaluator.canonical['persona_transport']['cluster_personas']
    targets = [[report['outcomes'][outcome]['personas'][role]['target'] for outcome in OUTCOMES] for role in roles]
    ses = [[report['outcomes'][outcome]['personas'][role]['se'] for outcome in OUTCOMES] for role in roles]
    try:
        result = solve(evaluator.evaluate, targets, ses, max_seconds=max_seconds,
                       progress=lambda row: print(json.dumps(row, allow_nan=False), flush=True))
    except TimeoutError as error:
        result = {'status': 'stopped_timing', 'reason': str(error), 'budget_seconds': max_seconds,
                  'evaluation_history': 'calibrate.log; no partial candidate frozen'}
    result.update(personas=roles, outcomes=list(OUTCOMES), protocol_sha256=PROTOCOL_SHA256,
                  generated=protocol['calibration']['generated'], versions=versions(),
                  transport_assumption=protocol['calibration']['transport'], holdout_opened=False,
                  command='PYTHONPATH=src python scripts/calibrate_persona_effect.py --stage calibrate --output ' + str(output.relative_to(ROOT)),
                  validation_scope='Four-week paired continuation of existing 1000/1042 bank; 52/104-week effects remain unvalidated extrapolation.')
    write_new(output / 'calibration_report.json', result)
    if result['status'] == 'stopped_timing':
        print(json.dumps(result), flush=True)
        return result
    candidate = runtime.candidate_asset(evaluator.canonical, result['strengths'], evaluator.shopping, evaluator.gmm)
    write_new(output / 'candidate_canonical.json', candidate)
    write_new(output / 'calibration_frozen.json', {'protocol_sha256': PROTOCOL_SHA256,
              'candidate_sha256': sha(output / 'candidate_canonical.json'),
              'bank_sha256': protocol['calibration']['generated']['initial_bank_sha256'],
              'file_sha256': freeze_files(output, protocol), 'versions': versions(),
              'holdout_expected_sha256': protocol['source']['holdout_context']['sha256'], 'holdout_opened': False})
    print(json.dumps(result, allow_nan=False), flush=True)
    return result


def run_holdout(output, protocol):
    require_absent(output, ('holdout_opened.json', 'holdout_report.json'))
    frozen = read(output / 'calibration_frozen.json')
    if frozen['protocol_sha256'] != PROTOCOL_SHA256 or frozen['versions'] != versions():
        raise ValueError('frozen protocol/environment changed')
    if frozen['file_sha256'] != freeze_files(output, protocol):
        raise ValueError('candidate/code/source inputs changed since calibration freeze')
    if frozen['candidate_sha256'] != sha(output / 'candidate_canonical.json'):
        raise ValueError('candidate differs from calibration freeze')
    # Receipt precedes even the first SHA read: crashes after opening cannot allow a rerun.
    write_new(output / 'holdout_opened.json', {'protocol_sha256': PROTOCOL_SHA256,
              'candidate_sha256': frozen['candidate_sha256'], 'state': 'opened_once_no_tuning_no_rerun'})
    context = load_context(protocol['source']['holdout_context'], 'holdout')
    training = read(output / 'source_contrasts.json')
    held = source.analyze_context(context, read(BRIDGE), training['propensity'], shrink=False)
    calibration = read(output / 'calibration_report.json')
    cells = []
    for c, role in enumerate(calibration['personas']):
        for m, outcome in enumerate(OUTCOMES):
            row = held['outcomes'][outcome]['personas'][role]
            if row['soft_treated_mass'] >= 30:
                if row['se'] <= 0:
                    raise ValueError('holdout gate has zero SE for an included cell')
                cells.append({'persona': role, 'outcome': outcome,
                              'z': (calibration['delta'][c][m] - row['delta']) / row['se'],
                              'z_no_effect': -row['delta'] / row['se']})
    if not cells:
        raise ValueError('holdout gate has no cells with treated soft mass >=30')
    statistic = sum(row['z'] ** 2 for row in cells)
    threshold = float(chi2.ppf(.95, len(cells)))
    result = {'contrasts': held, 'cells': cells, 'df': len(cells), 'statistic': statistic,
              'no_effect_statistic': sum(row['z_no_effect'] ** 2 for row in cells),
              'threshold': threshold, 'passed': statistic <= threshold,
              'protocol_sha256': PROTOCOL_SHA256, 'candidate_sha256': frozen['candidate_sha256'],
              'holdout_sha256': protocol['source']['holdout_context']['sha256'], 'rerun_permitted': False}
    write_new(output / 'holdout_report.json', result)
    return result


def run(stage, output, *, max_seconds=7200):
    output = Path(output).resolve()
    protocol = load_protocol(output)
    if stage == 'source':
        return run_source(output, protocol)
    if stage == 'calibrate':
        return run_calibrate(output, protocol, max_seconds)
    if stage == 'holdout':
        return run_holdout(output, protocol)
    raise ValueError('unknown stage')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('source', 'calibrate', 'holdout'), required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/persona_effect_v3_20261130'))
    parser.add_argument('--max-seconds', type=float, default=7200., help='solver wall-time budget; never changes the frozen solve')
    args = parser.parse_args()
    run(args.stage, args.output, max_seconds=args.max_seconds)
