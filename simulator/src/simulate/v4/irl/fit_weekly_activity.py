"""Refit four-week activity and timing while preserving the chosen shopping IRL."""
from __future__ import annotations

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import time

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logsumexp

from . import fit_joint_latent_shopping as joint
from . import fit_latent_shopping as shopping
from .fit_return import _fit_prepared_return
from .fit_visit_timing import fit_visit_timing
from .reward_gmm import validate_gmm
from .source_contract import file_sha
from ..simulator.population_timing import aggregate_visit_timing

ACTOR_FIELDS = ('actions', 'discount', 'regularization', 'state_count', 'feature_names', 'encoder', 'action_mask',
                'transition_csr', 'component_count', 'mixture_weights', 'common_reward', 'component_offsets',
                'component_policies', 'component_values')


def _json_bytes(value):
    return json.dumps(value, separators=(',', ':'), allow_nan=False).encode()


def preclock_posteriors(records, activity, policies, mixture_weights):
    """Only completed source-session evidence strictly before each prediction."""
    log_policy = np.log(np.maximum(np.asarray(policies, float), 1e-300))
    prior = np.log(np.maximum(np.asarray(mixture_weights, float), 1e-300))
    result = np.repeat(np.exp(prior)[None], len(activity), axis=0)
    by_user = {str(uid): part.sort_values('known_at', kind='stable') for uid, part in records.groupby('user_id', sort=False)}
    for uid, part in activity.groupby('user_id', sort=False):
        evidence = by_user.get(str(uid))
        if evidence is None:
            continue
        rows = list(evidence.itertuples(index=False))
        posterior = prior.copy()
        cursor = 0
        for index, target in part.sort_values('at', kind='stable').iterrows():
            while cursor < len(rows) and rows[cursor].known_at < target['at']:
                row = rows[cursor]
                posterior += log_policy[:, int(row.state), int(row.action)]
                posterior -= logsumexp(posterior)
                cursor += 1
            result[index] = np.exp(posterior - logsumexp(posterior))
    return result


def fit_offsets(activity, responsibility, penalty=1e-5):
    base = activity.base_logit.to_numpy(float)
    labels = activity.label.to_numpy(float)
    size = responsibility.shape[1]
    def objective(offsets):
        eta = base[:, None] + offsets[None]
        loss = (responsibility * (np.logaddexp(0, eta) - labels[:, None] * eta)).sum() / len(activity)
        loss += penalty * np.square(offsets).sum() / (2 * size)
        gradient = (responsibility * (expit(eta) - labels[:, None])).sum(axis=0) / len(activity) + penalty * offsets / size
        return float(loss), gradient
    result = minimize(objective, np.zeros(size), jac=True, method='L-BFGS-B',
                      options={'maxiter': 200, 'gtol': 1e-9, 'ftol': 1e-13})
    if not result.success:
        raise ValueError(f'weekly fixed-actor return head did not converge: {result.message}')
    return result.x, {'iterations': int(result.nit), 'gradient_max_abs': float(np.abs(result.jac).max()), 'penalty': penalty}


def return_map_moments(activity, responsibility, offsets, *, penalty=1., variance_floor=.0004):
    users, indices = np.unique(activity.user_id.astype(str), return_inverse=True)
    counts = np.bincount(indices)
    weights = np.column_stack([np.bincount(indices, weights=responsibility[:, k]) / counts for k in range(len(offsets))])
    centre = weights @ offsets
    theta = centre.copy()
    base, labels = activity.base_logit.to_numpy(float), activity.label.to_numpy(float)
    for iteration in range(100):
        probability = expit(base + theta[indices])
        gradient = np.bincount(indices, weights=probability - labels) + penalty * (theta - centre)
        hessian = np.bincount(indices, weights=probability * (1 - probability)) + penalty
        delta = gradient / hessian
        theta -= delta
        if np.max(np.abs(delta)) < 1e-9:
            break
    else:
        raise ValueError('weekly per-user return-only MAP did not converge')
    mass = weights.sum(axis=0)
    means, variances = offsets.copy(), np.full(len(offsets), variance_floor)
    for k in range(len(offsets)):
        if mass[k] >= 1.:
            means[k] = weights[:, k] @ theta / mass[k]
            variances[k] = max(float(weights[:, k] @ np.square(theta - means[k]) / mass[k]), variance_floor)
    return means, variances, {'training_users': len(users), 'effective_actor_user_mass': mass.tolist(),
        'supported_return_components': (mass >= 1.).tolist(), 'map_penalty': penalty, 'variance_floor': variance_floor,
        'newton_iterations': iteration + 1, 'max_final_step': float(np.max(np.abs(delta))),
        'method': 'Return-only per-user MAP, centered at the new fixed-actor head; actor weights average strict-preclock action-only posteriors. Weighted MAP moments, not a newly optimized shopping reward.'}


def _metrics(activity, probability):
    if activity.empty:
        return {'records': 0, 'users': 0, 'nll': None, 'brier': None}
    y = activity.label.to_numpy(float)
    p = np.clip(probability, 1e-12, 1 - 1e-12)
    return {'records': len(activity), 'users': int(activity.user_id.nunique()), 'positive': int(y.sum()),
            'nll': float(-(y * np.log(p) + (1 - y) * np.log1p(-p)).mean()),
            'brier': float(np.square(y - p).mean())}


def train(prepared, source_model_path, population_config, output):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    started = time.monotonic()
    descriptor = json.loads(prepared.with_suffix('.json').read_text())
    if file_sha(prepared) != descriptor['prepared_sha256']:
        raise ValueError('weekly fitting requires the immutable prepared source')
    source_model = json.loads(source_model_path.read_text())
    original = json.loads((population_config/'population_shopping.json').read_text())
    block = source_model['latent_shopping']
    if any(block[key] != original['latent_shopping'][key] for key in ACTOR_FIELDS):
        raise ValueError('weekly refit cannot change the chosen shopping actor basis')
    if block.get('cart_inventory_contract') != original['latent_shopping'].get('cart_inventory_contract'):
        raise ValueError('weekly refit requires the same fitted cart inventory contract')
    frozen = {key: deepcopy(original['latent_shopping'][key]) for key in ACTOR_FIELDS}
    rows = pd.read_parquet(prepared)
    cutoff = pd.Timestamp(descriptor['outer_cutoff_at'])
    provenance = {'dataset': 'Cosmetics Shop events', 'prepared_source_sha256': descriptor['prepared_sha256'],
                  'prepared_source_path': str(prepared.resolve()), 'sample_modulus': descriptor['spec']['sample_modulus']}
    returning = _fit_prepared_return(rows, provenance, 42, source_quality={'source_rows': len(rows)},
                                    cutoff_at=cutoff, horizon_weeks=4)
    (output/'return_model.json').write_bytes(_json_bytes(returning))
    print(json.dumps({'stage': 'weekly_base_return_fit', 'elapsed_s': time.monotonic() - started,
                      'validation': returning['validation']['splits']}), flush=True)
    keep = ('schema_version', 'model_type', 'horizon_weeks', 'horizon_days', 'context_version', 'context_names',
            'cold_start_probability', 'cold_start_fit', 'feature_names', 'coef', 'intercept', 'scaler_mean',
            'scaler_scale', 'feature_min', 'feature_max')
    population_return = {name: returning[name] for name in keep if name in returning}
    population_return['calibration_reference_probabilities'] = [float(np.mean(returning['calibration_reference_probabilities']))]
    return_bytes = _json_bytes(population_return)
    (output/'population_return.json').write_bytes(return_bytes)
    activity, panel_audit = joint.build_activity_panel(rows, returning)
    expiry = shopping.validate_cart_inventory_contract(block['cart_inventory_contract']) if 'cart_inventory_contract' in block else None
    data = shopping.build_source(rows, source_model['observation_end'], int(source_model.get('seed', 42)), cart_expiry_weeks=expiry)
    states, fallback = shopping.encode(block['encoder'], data['features'])
    records = data['records'].copy()
    records['state'] = states
    sessions = data['sessions']
    valid = ~sessions.invalid_total_cart & ~sessions.ambiguous_clock_sessions & ~sessions.is_censored
    valid &= sessions.terminal_known_at.le(pd.Timestamp(source_model['observation_end']))
    mask = np.asarray(block['action_mask'], bool)
    unsupported = records.loc[~mask[states, records.action.to_numpy()], ['user_id', 'session']].drop_duplicates()
    selected = sessions.loc[valid].merge(unsupported.assign(unsupported=True), on=['user_id', 'session'], how='left')
    selected = selected.loc[selected.unsupported.isna(), ['user_id', 'session', 'terminal_known_at']]
    records = records.merge(selected, on=['user_id', 'session'], validate='many_to_one').rename(columns={'terminal_known_at': 'known_at'})
    responsibility = preclock_posteriors(records, activity, block['component_policies'], block['mixture_weights'])
    masks = joint.activity_masks(activity, cutoff)
    train_mask = masks['train'].to_numpy()
    training = activity.loc[train_mask].reset_index(drop=True)
    train_weights = responsibility[train_mask]
    offsets, fit = fit_offsets(training, train_weights)
    means, variances, map_fit = return_map_moments(training, train_weights, offsets)
    new_shopping = deepcopy(original)
    new_shopping['latent_shopping']['return_activity'] = {
        'schema_version': 2, 'type': joint.ACTIVITY_TYPE, 'horizon_weeks': 4, 'horizon_days': 28,
        'component_logit_offsets': offsets.tolist(), 'base_model_sha256': hashlib.sha256(return_bytes).hexdigest(),
        'cutoff_at': cutoff.isoformat(), 'fit_label_available_rule': 'window_end < cutoff',
        'posterior_available_rule': 'window_end < decision_clock'}
    if any(new_shopping['latent_shopping'][key] != frozen[key] for key in ACTOR_FIELDS):
        raise ValueError('weekly activity fitting changed a frozen shopping actor')
    shopping_bytes = _json_bytes(new_shopping)
    (output/'population_shopping.json').write_bytes(shopping_bytes)
    covariance = np.repeat((np.eye(5) * .0004)[None], len(offsets), axis=0)
    covariance[:, 4, 4] = variances
    gmm = {'schema_version': 1, 'type': 'source_joint_reward_gmm', 'purpose': 'synthesis_only',
           'parameter_names': ['view', 'cart', 'remove', 'purchase', 'return_logit'], 'component_count': len(offsets),
           'mixture_weights': block['mixture_weights'], 'means': np.column_stack([block['component_offsets'], means]).tolist(),
           'covariances': covariance.tolist(), 'base_model_sha256': hashlib.sha256(shopping_bytes).hexdigest(),
           'return_model_sha256': hashlib.sha256(return_bytes).hexdigest(),
           'fit': {'horizon_weeks': 4, 'horizon_days': 28, 'conditional_return_only': True,
                   'action_covariance': 'Fixed .0004 diagonal numerical floor around unchanged discrete actor coefficients; not refitted action heterogeneity.',
                   **map_fit, 'availability': 'Training users only; activity window_end < cutoff; actor evidence session completion < prediction clock.'}}
    validate_gmm(gmm, gmm['base_model_sha256'], gmm['return_model_sha256'])
    (output/'population_gmm.json').write_bytes(_json_bytes(gmm))
    timing = fit_visit_timing(rows, descriptor['observation_start_at'], descriptor['observation_end_at'], cutoff=cutoff,
                              horizon_weeks=4)
    (output/'visit_timing_model.json').write_bytes(_json_bytes(timing))
    timing_population = aggregate_visit_timing(timing, profiles=source_model['profiles'])
    timing_population['source_sample_sha256'] = original['source']['sample_sha256']
    (output/'population_visit_timing.json').write_bytes(_json_bytes(timing_population))
    base_probability = expit(activity.base_logit.to_numpy(float))
    head_probability = (responsibility * expit(activity.base_logit.to_numpy(float)[:, None] + offsets)).sum(axis=1)
    nodes, quadrature_weights = np.polynomial.hermite.hermgauss(9)
    probabilities = expit(activity.base_logit.to_numpy(float)[:, None, None] + means[None, :, None]
                         + np.sqrt(2 * variances)[None, :, None] * nodes)
    gmm_probability = (responsibility * (probabilities @ (quadrature_weights / np.sqrt(np.pi)))).sum(axis=1)
    validation = {name: {method: _metrics(activity.loc[selected], probability[selected]) for method, probability in
                         (('base_glm', base_probability), ('fixed_actor_head', head_probability), ('return_only_map_gmm', gmm_probability))}
                  for name, selected in masks.items()}
    report = {'schema_version': 1, 'horizon_weeks': 4, 'shopping_actor_parameters_unchanged': True,
              'actor_parameter_sha256': hashlib.sha256(json.dumps(frozen, sort_keys=True, separators=(',', ':')).encode()).hexdigest(),
              'source_model_sha256': file_sha(source_model_path), 'prepared_source_sha256': file_sha(prepared),
              'source_users': int(rows.user_id.nunique()), 'source_rows': len(rows), 'cutoff_at': cutoff.isoformat(),
              'panel': panel_audit, 'train_records': len(training), 'training_actor_mass': train_weights.sum(axis=0).tolist(),
              'head_fit': fit, 'return_only_gmm_fit': map_fit, 'new_offsets': offsets.tolist(), 'gmm_return_means': means.tolist(),
              'gmm_return_variances': variances.tolist(), 'validation': validation,
              'posterior': {'rule': 'Population prior plus only complete supported source-session action/END evidence strictly before each activity prediction; no old donor posterior bank is used.',
                            'encoder_fallback_records': int(fallback.sum()), 'supported_sessions': len(selected), 'unsupported_sessions': len(unsupported)},
              'elapsed_seconds': time.monotonic() - started,
              'runtime_source_sha256': {name: file_sha(Path(__file__).with_name(name)) for name in
                                      ('fit_weekly_activity.py', 'fit_return.py', 'fit_joint_latent_shopping.py', 'fit_visit_timing.py')},
              'limitations': ['Return-only MAP moments are shrunk empirical heterogeneity, not an identified unconstrained random-effects distribution.',
                              'Action covariance is a numerical floor for conditional-return sampling; this candidate is intended for reward_gmm_return_only.',
                              'Sparse actor components use fitted head means and variance floor when actor-weighted user mass is below one.',
                              'Training user effects are empirical-Bayes fitted; heldout probabilities use only the population prior and strict-past observed actions.',
                              'No coupon outcome was used to select activity coefficients or covariance.'],
              'artifacts_sha256': {path.name: file_sha(path) for path in output.glob('*.json')}}
    (output/'training_report.json').write_bytes(_json_bytes(report))
    print(json.dumps(report), flush=True)
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('prepared', 'source-model', 'population-config', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    args = parser.parse_args()
    train(args.prepared, args.source_model, args.population_config, args.output)
