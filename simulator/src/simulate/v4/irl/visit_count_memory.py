"""Source-fitted positive START-count probabilities from two strict-past4w windows."""
from __future__ import annotations

import numbers
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp

FEATURE_NAMES = ['log1p_prior4w', 'log1p_older4w']
CLASS_LOWER = (1, 2, 3, 5, 9, 17)
CLASS_LABELS = ('1', '2', '3-4', '5-8', '9-16', '17+')
L2 = .001
MIN_USERS = 30


def _count(value, name):
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value < 0:
        raise ValueError(f'{name} must be a nonnegative integer START count')
    return int(value)


def count_class(count):
    count = _count(count, 'positive count')
    if not count:
        raise ValueError('positive count class excludes inactive windows')
    return int(np.searchsorted(CLASS_LOWER, count, side='right') - 1)


def validate_count_memory(head):
    if (not isinstance(head, dict) or head.get('schema_version') != 1
            or type(head.get('schema_version')) is not int or head.get('type') != 'two_window_count_softmax'
            or head.get('history_window_weeks') != 8 or head.get('feature_names') != FEATURE_NAMES
            or head.get('class_lower_bounds') != list(CLASS_LOWER) or head.get('class_labels') != list(CLASS_LABELS)
            or head.get('l2') != L2):
        raise ValueError('invalid two-window count-memory contract')
    try:
        mean, scale = np.asarray(head['feature_mean'], float), np.asarray(head['feature_scale'], float)
        coef, intercept = np.asarray(head['coef'], float), np.asarray(head['intercept'], float)
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError('invalid count-memory coefficients') from error
    if (mean.shape != (2,) or scale.shape != (2,) or coef.shape != (6, 2) or intercept.shape != (6,)
            or not all(np.isfinite(a).all() for a in (mean, scale, coef, intercept)) or (scale <= 0).any()
            or not np.allclose(coef.sum(axis=0), 0, atol=1e-8, rtol=0)
            or not np.isclose(intercept.sum(), 0, atol=1e-8, rtol=0)):
        raise ValueError('invalid count-memory coefficient shapes, scales or sum-zero gauge')
    support = head.get('training_support')
    if (not isinstance(support, dict) or type(support.get('positive_windows')) is not int
            or type(support.get('distinct_users')) is not int
            or not 0 < support['distinct_users'] <= support['positive_windows']
            or not isinstance(support.get('classes'), list) or len(support['classes']) != 6):
        raise ValueError('invalid count-memory source support')
    total = 0
    for i, item in enumerate(support['classes']):
        if (not isinstance(item, dict) or item.get('class_index') != i
                or any(type(item.get(k)) is not int for k in ('windows', 'distinct_users'))
                or not MIN_USERS <= item['distinct_users'] <= item['windows']):
            raise ValueError('count-memory classes require at least30 distinct training users')
        total += item['windows']
    if total != support['positive_windows']:
        raise ValueError('count-memory class support disagrees with total windows')
    return head


def fit_count_memory(prior_counts, older_counts, future_counts, user_ids, *, include_older=True):
    """Fixed recipe; caller supplies only mature positive windows from the frozen train split."""
    if type(include_older) is not bool:
        raise ValueError('include_older must be boolean')
    prior = np.asarray([_count(v, 'prior_session_count') for v in prior_counts])
    older = np.asarray([_count(v, 'older_session_count') for v in older_counts])
    future = np.asarray([_count(v, 'future count') for v in future_counts])
    users = np.asarray([str(v) for v in user_ids])
    if not len(prior) or not len(prior) == len(older) == len(future) == len(users) or (future <= 0).any():
        raise ValueError('count-memory fit needs matched nonempty positive-window arrays')
    y = np.array([count_class(v) for v in future]);classes = []
    for k in range(6):
        mask = y == k
        classes.append({'class_index': k, 'windows': int(mask.sum()), 'distinct_users': int(len(set(users[mask])))})
    if any(c['distinct_users'] < MIN_USERS for c in classes):
        raise ValueError('count-memory classes require at least30 distinct training users')
    raw = np.log1p(np.column_stack([prior, older]));mean = raw.mean(axis=0);scale = raw.std(axis=0)
    if not np.isfinite(raw).all() or (scale <= 0).any():
        raise ValueError('count-memory training features need positive finite variation')
    x = (raw - mean) / scale
    if not include_older:
        x = x[:, :1]
    X = np.column_stack([np.ones(len(prior)), x]);width = X.shape[1]
    initial = np.zeros((6, width));initial[:, 0] = np.log(np.bincount(y, minlength=6) / len(y));initial[:, 0] -= initial[:, 0].mean()
    one = np.eye(6)[y]
    def full(flat):
        b = flat.reshape(5, width)
        return np.vstack([b, -b.sum(axis=0)])
    def objective(flat):
        b = full(flat);scores = X @ b.T;logp = scores - logsumexp(scores, axis=1)[:, None]
        loss = -logp[np.arange(len(y)), y].mean() + L2 * np.square(b[:, 1:]).sum()
        gradient = (np.exp(logp) - one).T @ X / len(y);gradient[:, 1:] += 2 * L2 * b[:, 1:]
        return loss, (gradient[:-1] - gradient[-1]).ravel()
    fit = minimize(objective, initial[:-1].ravel(), jac=True, method='L-BFGS-B',
                   options={'maxiter': 500, 'ftol': 1e-12, 'gtol': 1e-8})
    if not fit.success:
        raise ValueError(f'count-memory optimization did not converge: {fit.message}')
    b = full(fit.x);coef = np.zeros((6, 2));coef[:, :width - 1] = b[:, 1:]
    head = {'schema_version': 1, 'type': 'two_window_count_softmax', 'history_window_weeks': 8,
            'feature_names': list(FEATURE_NAMES), 'feature_mean': mean.tolist(), 'feature_scale': scale.tolist(),
            'class_lower_bounds': list(CLASS_LOWER), 'class_labels': list(CLASS_LABELS),
            'coef': coef.tolist(), 'intercept': b[:, 0].tolist(), 'l2': L2,
            'training_support': {'positive_windows': len(prior), 'distinct_users': len(set(users)), 'classes': classes,
                                 'prior_count_min': int(prior.min()), 'prior_count_max': int(prior.max()),
                                 'older_count_min': int(older.min()), 'older_count_max': int(older.max())},
            'fit': {'converged': True, 'iterations': int(fit.nit), 'objective': float(fit.fun),
                    'max_absolute_gradient': float(np.abs(fit.jac).max()), 'uses_older_window': include_older,
                    'standardization': 'population mean/std on training windows only',
                    'initialization': 'centered empirical positive-class log-priors; zero slopes',
                    'gauge': 'sum over six classes equals zero for intercept and each slope',
                    'extrapolation': 'unclipped log1p counts; no identified long-horizon stationarity'}}
    return validate_count_memory(head)


def predict_count_probabilities(head, prior_session_count, older_session_count):
    """Normalized six-class law; all inputs are strictly-past integer START counts."""
    prior = _count(prior_session_count, 'prior_session_count');older = _count(older_session_count, 'older_session_count')
    x = (np.log1p([prior, older]) - np.asarray(head['feature_mean'])) / np.asarray(head['feature_scale'])
    scores = np.asarray(head['intercept']) + np.asarray(head['coef']) @ x
    probabilities = np.exp(scores - logsumexp(scores));probabilities /= probabilities.sum()
    if not np.isfinite(probabilities).all() or (probabilities < 0).any():
        raise ValueError('count-memory probabilities must be finite and normalized')
    return probabilities
