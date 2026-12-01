"""Recompute reserved source probabilities from the actual fitted effect head.

Consumes the frozen source contexts, not a new source split or simulated users.
The fixed prior remains latent and no heldout outcome posterior is used.
"""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd

from analysis.uplift import type_effect as source


def sha(path):
    result = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024*1024), b''):
            result.update(block)
    return result.hexdigest()


def load_context(path):
    with np.load(path, allow_pickle=False) as saved:
        return {key: saved[key] for key in saved.files}


def verify_consumed_effect(settings, artifact_sha):
    if not settings.get('coupon_effect_model_path') or sha(settings['coupon_effect_model_path']) != artifact_sha:
        raise ValueError('the production configuration consumes another or missing source-fitted effect head')


def source_rows(model, context, control):
    """Exactly the source fitter's prior-marginal prediction/observation grain."""
    n = np.asarray(context['total'], float)
    buy = np.asarray(context['buy'], float)
    if (n.ndim != 2 or n.shape[1] != 28 or buy.shape != n.shape
            or not np.isfinite(n).all() or not np.isfinite(buy).all()
            or (buy < 0).any() or (buy > n).any()
            or not np.equal(n, np.floor(n)).all() or not np.equal(buy, np.floor(buy)).all()
            or not np.array_equal(context['return_y'], (n.sum(axis=1) > 0).astype(int))):
        raise ValueError('source counts/recorded-return labels do not share the actual four-week observations')
    prediction, ablation = source.predict_source(model, context), source.predict_source(control, context)
    result = []
    for position, uid in enumerate(context['user_id']):
        if prediction['weight'][position] <= 0:
            continue
        common = {'user_id': str(uid), 'weight': float(prediction['weight'][position]), 'source_context_row': position}
        result.append({**common, 'metric': 'return', 'observed': int(context['return_y'][position]),
            'purchases': 0, 'clicks': 0, 'source_day': -1,
            'probability': float(prediction['return'][position]),
            'baseline_probability': float(prediction['baseline_return'][position]),
            'fitted_control_probability': float(ablation['return'][position])})
        for day in range(28):
            if not n[position, day]:
                continue
            result.append({**common, 'metric': 'purchase', 'observed': None, 'source_day': day,
                'purchases': int(buy[position, day]), 'clicks': int(n[position, day]-buy[position, day]),
                'probability': float(prediction['purchase'][position, day]),
                'baseline_probability': float(prediction['baseline_purchase'][position, day]),
                'fitted_control_probability': float(ablation['purchase'][position, day])})
    return pd.DataFrame(result)


def compare_rows(actual, expected):
    keys = ['metric', 'user_id', 'source_day']
    if set(actual) != set(expected) or actual.duplicated(keys).any() or expected.duplicated(keys).any():
        raise ValueError('source validation row schema/unique grain changed')
    left, right = [frame.sort_values(keys).reset_index(drop=True) for frame in (actual, expected)]
    try:
        pd.testing.assert_frame_equal(left[right.columns], right, check_dtype=False, check_exact=False, rtol=0, atol=1e-12)
    except AssertionError as error:
        raise ValueError('saved source labels/probabilities differ from the actual fitted-model replay') from error


def verify_existing_source_fit(inputs, protocol):
    from simulate.v4.configuration import load_config
    from simulate.v4.simulator.population_effect import load_effect
    from simulate.v4.simulator.population_response import _binding
    root = Path(inputs.get('source_effect_directory', Path(inputs['effect_model']).parent))
    read = lambda path: json.loads(Path(path).read_text())
    linked = read(root/'source_validation_inputs.json')
    frozen = read(root/'head_frozen_before_validation.json')
    plan = read(root/'protocol.json')
    model = read(inputs['effect_model'])
    control = read(root/'control_effect.json')
    artifact_sha = sha(inputs['effect_model'])
    if (artifact_sha != linked['effect_sha256'] or artifact_sha != frozen['effect_sha256']
            or sha(root/'protocol.json') != linked['protocol_sha256']
            or sha(root/'protocol.json') != frozen['protocol_sha256']
            or sha(root/'validation_context.private.npz') != linked['context_sha256']
            or sha(inputs['source_effect_rows']) != linked['source_rows_sha256']
            or sha(root/'control_effect.json') != frozen['control_sha256']
            or sha(source.__file__) != frozen['analysis_source_sha256']
            or sha(Path(__file__).with_name('fit_population_effect.py')) != frozen['producer_sha256']):
        raise ValueError('source model/context/producer/rows/protocol freeze chain changed')
    settings = load_config(inputs['final_config'])['source_simulation']
    verify_consumed_effect(settings, artifact_sha)
    canonical, shopping, gmm = [read(settings[name]) for name in ('canonical_type_model_path', 'model_path', 'reward_gmm_model_path')]
    load_effect(inputs['effect_model'], canonical, shopping, gmm)
    if canonical['coefficient_binding_sha256'] != _binding(shopping, gmm):
        raise ValueError('the source head has another fixed IRL/GMM/type world')
    fit = model['fit']
    report = read(root/'fit_report.json')
    if (fit.get('status') != 'fitted' or fit.get('optimizer_success') is not True
            or report['candidate_optimizer']['success'] is not True or not np.isfinite(fit['objective'])
            or fit['objective'] != report['candidate_optimizer']['objective']
            or fit['protocol_sha256'] != sha(root/'protocol.json')
            or fit['analysis_source_sha256'] != sha(source.__file__)
            or fit['producer_sha256'] != sha(Path(__file__).with_name('fit_population_effect.py'))):
        raise ValueError('the artifact does not have a successful actual source fit')
    training = load_context(root/'train_context.private.npz')
    context = load_context(root/'validation_context.private.npz')
    for phase in (training, context):
        prior, support = source.bridge_prior(model['source_model']['bridge'], phase['features'])
        if not np.allclose(prior, phase['theta_prior'], rtol=0, atol=1e-12) or not np.array_equal(support, phase['support']):
            raise ValueError('latent prior/support does not replay from strictly past source features')
    train_ids, heldout_ids = set(training['user_id']), set(context['user_id'])
    split = plan['user_split']
    upper = split.get('train_byte_upper', 205)
    lower = split.get('validation_byte_lower', upper)
    end = split.get('validation_byte_upper', 256)
    if not (type(upper) is int and type(lower) is int and type(end) is int and 0 < upper <= lower < end <= 256):
        raise ValueError('source fold needs explicit nonoverlapping integer byte ranges')
    byte = lambda uid: hashlib.sha256(f"{split['seed']}:{uid}".encode()).digest()[0]
    if (train_ids & heldout_ids or not all(byte(uid) < upper for uid in train_ids)
            or not all(lower <= byte(uid) < end for uid in heldout_ids)
            or len(train_ids) != len(training['user_id']) or len(heldout_ids) != len(context['user_id'])):
        raise ValueError('source fit/heldout users do not form the declared independent193-fold split')
    bp, br, weights, propensity = source.context_logits(training, model['source_model']['nuisance'])
    if (fit['training_users'] != len(train_ids) or fit['supported_overlap_users'] != int((weights > 0).sum())
            or fit['purchase_records'] != int(training['total'][weights > 0].sum())
            or not np.any((weights > 0) & (training['return_dose'] > 0))
            or not np.any((weights[:, None] > 0) & (training['dose'] > 0) & (training['total'] > 0))):
        raise ValueError('recorded source fit has no matching supported treatment observations')
    bridge = model['source_model']['bridge']
    theta = (np.asarray(bridge['theta_support'])-np.asarray(model['theta_mean']))/np.asarray(model['theta_scale'])
    parameters = np.asarray([[np.r_[model['heads'][outcome][kind]['intercept'], model['heads'][outcome][kind]['weights']]
                             for kind in ('P', 'SD')] for outcome in ('purchase', 'return')])
    if fit.get('objective_replay_function') == 'fitted_objective':
        objective, gradient = source.fitted_objective(model, training)
    elif 'l2_amplitude' in fit:
        raise ValueError('the amplitude-regularized source objective requires an explicit fitted-objective replay API')
    else:
        objective, gradient = source.loss_gradient(parameters.ravel(), training, theta, np.asarray(bridge['q_support']), bp, br, weights,
            l2=fit['l2_slopes'], pool=fit['l2_type_pool'])
    if not np.isclose(objective, fit['objective'], rtol=0, atol=1e-10):
        raise ValueError('saved coefficients do not reproduce the actual regularized source fit objective')
    if pd.Timestamp(plan['training_anchor'])+pd.Timedelta(days=29) >= pd.Timestamp(plan['validation_anchor']):
        raise ValueError('training followup does not mature before the heldout source anchor')
    audit = read(root/'source_audit.json')
    for action in ('0', '1', '2'):
        if pd.Timestamp(audit['maximum'][action]) < pd.Timestamp(plan['validation_anchor'])+pd.Timedelta(weeks=4):
            raise ValueError('source followup/exposure logs are incomplete for a heldout label')
    if sha(plan['source_paths_private']['online']) != plan['raw_online_sha256']:
        raise ValueError('the source corpus changed after its actual source fit')
    expected = source_rows(model, context, control)
    compare_rows(pd.read_parquet(inputs['source_effect_rows']), expected)
    if set(expected.metric) != {'purchase', 'return'}:
        raise ValueError('both fitted heads need supported independent source observations')
    return {'passed': True, 'probabilities_replayed_from_model': True, 'effect_model_sha256': artifact_sha,
        'independent_replay_code_sha256': sha(__file__),
        'source_protocol_sha256': sha(root/'protocol.json'), 'source_rows_sha256': sha(inputs['source_effect_rows']),
        'source_context_sha256': sha(root/'validation_context.private.npz'),
        'training_users': len(train_ids), 'heldout_users': len(heldout_ids), 'scored_rows': len(expected),
        'recomputed_training_objective': float(objective), 'training_gradient_norm': float(np.linalg.norm(gradient)),
        'scope': 'new effect-head conditional holdout; fixed pretrained q/IRL bridge; observational pooled-offer transport, no individual causal identification'}
