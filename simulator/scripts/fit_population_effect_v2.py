"""Frozen v2 Tianchi marginal heads; extraction, TRAIN-CV fit, and reserved scoring."""
from pathlib import Path
import argparse
import importlib.util
import json

import numpy as np
import pandas as pd

from analysis.uplift import type_effect_marginal as fit
from simulate.v4.configuration import load_config, POPULATION_CONFIG
from simulate.v4.simulator.population_effect import effect_binding, validate_effect


def read(path):
    return json.loads(Path(path).read_text())


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def load_context(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


def freeze_paths(output):
    return {
        'protocol_sha256': output / 'protocol.json',
        'effect_sha256': output / 'population_effect.json',
        'control_sha256': output / 'control_effect.json',
        'analysis_source_sha256': Path(fit.__file__),
        'base_analysis_source_sha256': Path(fit.base.__file__),
        'producer_sha256': Path(__file__),
        'train_context_sha256': output / 'train_context.private.npz',
        'validation_context_sha256': output / 'validation_context.private.npz',
        'bridge_sha256': output / 'bridge.json',
        'source_audit_sha256': output / 'source_audit.json',
    }


def run(stage, output):
    output = Path(output)
    protocol = read(output / 'protocol.json')
    if protocol['status'] != 'frozen_before_fresh_fold_materialization':
        raise ValueError('v2 requires the frozen pre-materialization protocol')
    config = load_config(POPULATION_CONFIG)['source_simulation']
    canonical, shopping, gmm = [read(config[key]) for key in
        ('canonical_type_model_path', 'model_path', 'reward_gmm_model_path')]
    if effect_binding(canonical, shopping, gmm) != protocol['bindings']:
        raise ValueError('canonical/shopping/GMM bindings differ from the frozen v2 protocol')
    bridge = read(output / 'bridge.json')
    protocol_sha = fit.base.file_sha(output / 'protocol.json')
    if stage == 'extract':
        if any((output / f'{phase}_context.private.npz').exists() for phase in ('train', 'validation')):
            raise ValueError('source contexts already preserved; no implicit re-extraction')
        cache = Path(protocol['raw_cache']['path'])
        if fit.base.file_sha(cache) != protocol['raw_cache']['sha256']:
            raise ValueError('cached source records differ from the frozen protocol')
        if (output / 'bridge.json').read_bytes() != (cache.parent / 'bridge.json').read_bytes():
            raise ValueError('v2 must reuse byte-identical v1 bridge.json')
        audit = read(output / 'source_audit.json')
        records = pd.read_parquet(cache)
        contexts, counts = {}, {}
        for phase in ('train', 'validation'):
            anchor = pd.Timestamp(protocol[f'{"training" if phase == "train" else "validation"}_anchor'])
            context = fit.make_context_v2(records, anchor, phase, bridge, audit)
            users = context['user_id']
            values = np.asarray([fit.byte(uid) for uid in users])
            if (len(set(users)) != len(users) or any(fit.user_phase_v2(uid) != phase for uid in users)
                    or (values >= 205).any()):
                raise ValueError('v2 source users violate their frozen byte partition')
            contexts[phase] = context
            lower, upper = (0, 153) if phase == 'train' else (153, 205)
            counts[phase] = {
                'users': len(users), 'treated': int(context['treated'].sum()),
                'bridge_supported': int(context['support'].sum()),
                'dropped_no_past': int(audit['dropped_no_past'][phase]),
                'byte_range': {'lower_inclusive': lower, 'upper_exclusive': upper,
                               'observed_min': int(values.min()) if len(values) else None,
                               'observed_max': int(values.max()) if len(values) else None},
            }
        if set(contexts['train']['user_id']) & set(contexts['validation']['user_id']):
            raise ValueError('v2 train and validation source users overlap')
        for phase, context in contexts.items():
            np.savez_compressed(output / f'{phase}_context.private.npz', **context)
        counts.update(train_validation_disjoint=True, excluded_bytes205_to255_absent=True,
                      protocol_sha256=protocol_sha, raw_cache_sha256=protocol['raw_cache']['sha256'])
        write(output / 'source_ready.json', counts)
        print(json.dumps(counts), flush=True)
        return
    if stage == 'fit':
        if (output / 'population_effect.json').exists():
            raise ValueError('preserve frozen fit; no implicit overwrite')
        context = load_context(output / 'train_context.private.npz')
        if any(fit.user_phase_v2(uid) != 'train' for uid in context['user_id']):
            raise ValueError('v2 fit may use training-byte users only')
        parameters, nu, report = fit.fit_cv(context, canonical, bridge)
        if (not all(row['optimizer_success'] for row in report['head_cv'])
                or not all(row['success'] for row in report['final_optimizers'].values())):
            raise ValueError('a v2 TRAIN-CV/final head optimizer failed')
        model, control, report = fit.build_models(context, canonical, shopping, gmm, bridge,
            protocol, protocol_sha, parameters, nu, report, Path(__file__))
        validate_effect(model)
        validate_effect(control)
        write(output / 'population_effect.json', model)
        write(output / 'control_effect.json', control)
        write(output / 'fit_report.json', report)
        write(output / 'head_frozen_before_validation.json',
              {key: fit.base.file_sha(path) for key, path in freeze_paths(output).items()})
        print(json.dumps(report), flush=True)
        return
    if stage != 'validate':
        raise ValueError('unknown stage')
    if (output / 'source_validation_rows.parquet').exists():
        raise ValueError('source holdout already opened; do not rerun selection')
    frozen = read(output / 'head_frozen_before_validation.json')
    if any(frozen.get(key) != fit.base.file_sha(path) for key, path in freeze_paths(output).items()):
        raise ValueError('v2 model/code/context/protocol changed after fit freeze')
    model, control = [validate_effect(read(output / name)) for name in
                      ('population_effect.json', 'control_effect.json')]
    context = load_context(output / 'validation_context.private.npz')
    if any(fit.user_phase_v2(uid) != 'validation' for uid in context['user_id']):
        raise ValueError('reserved v2 context contains a non-validation user')
    replay = module(Path(__file__).with_name('replay_population_effect.py'), 'v2_source_rows')
    rows = replay.source_rows(model, context, control)
    # Preserve the original producer's exact column order and observation grain.
    rows = rows[['user_id', 'metric', 'observed', 'purchases', 'clicks', 'probability',
                 'baseline_probability', 'fitted_control_probability', 'weight',
                 'source_context_row', 'source_day']]
    rows.to_parquet(output / 'source_validation_rows.parquet', index=False)
    linked = {
        'effect_model': str((output / 'population_effect.json').resolve()),
        'control_model': str((output / 'control_effect.json').resolve()),
        'context': str((output / 'validation_context.private.npz').resolve()),
        'source_rows': str((output / 'source_validation_rows.parquet').resolve()),
        'effect_sha256': frozen['effect_sha256'],
        'context_sha256': frozen['validation_context_sha256'],
        'source_rows_sha256': fit.base.file_sha(output / 'source_validation_rows.parquet'),
        'protocol_sha256': protocol_sha,
    }
    write(output / 'source_validation_inputs.json', linked)
    proof = fit.verify_existing_source_fit_v2({
        'source_effect_directory': str(output), 'effect_model': str(output / 'population_effect.json'),
        'source_effect_rows': str(output / 'source_validation_rows.parquet')}, protocol)
    write(output / 'source_replay_proof.json', proof)
    scoring = module(Path(__file__).with_name('validate_population_integration.py'), 'v2_source_scoring')
    primary = scoring.source_score_rows(rows, replicates=2000, seed=107)
    diagnostic = rows.copy()
    diagnostic['baseline_probability'] = diagnostic['fitted_control_probability']
    diagnostic = scoring.source_score_rows(diagnostic, replicates=2000, seed=107)
    evidence_names = ('population_effect.json', 'control_effect.json', 'protocol.json',
        'train_context.private.npz', 'validation_context.private.npz', 'source_validation_rows.parquet',
        'head_frozen_before_validation.json', 'fit_report.json', 'source_replay_proof.json',
        'source_validation_inputs.json', 'source_audit.json', 'source_ready.json', 'bridge.json')
    hashes = {name: fit.base.file_sha(output / name) for name in evidence_names}
    training = read(output / 'fit_report.json')
    summary = {key: value for key, value in training.items() if key not in ('baseline_cv', 'head_cv')}
    report = {'passed': primary['passed'], 'primary_noeffect_baseline': primary,
        'fitted_shared_control_diagnostic': diagnostic, 'training_summary': summary,
        'file_sha256': hashes, 'state': 'source_validated' if primary['passed'] else 'source_validation_failed'}
    write(output / 'source_validation_report.json', report)
    hashes['source_validation_report.json'] = fit.base.file_sha(output / 'source_validation_report.json')
    code_hashes = {str(path.resolve()): fit.base.file_sha(path) for path in
                  (Path(fit.__file__), Path(fit.base.__file__), Path(__file__))}
    write(output / 'source_effect_evidence_manifest.json', {
        'schema_version': 1, 'type': 'source_effect_fit_evidence', 'model_file': 'population_effect.json',
        'performance_gate_owner': 'count-aware source_score_rows; primary NOEFFECT nuisance baseline',
        'files': hashes, 'file_sha256': {**hashes, **code_hashes},
        'source_code_sha256': code_hashes, 'source_rows_replayed_from_model': True,
        'private_ids_in_private_artifacts_only': True})
    print(json.dumps(report), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', choices=('extract', 'fit', 'validate'), required=True)
    parser.add_argument('--output', type=Path, default=Path('artifacts/tianchi_effect_head_20261130_v2'))
    args = parser.parse_args()
    run(args.stage, args.output)
