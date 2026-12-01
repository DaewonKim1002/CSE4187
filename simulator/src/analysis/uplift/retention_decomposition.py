"""Frozen strict-past Tianchi coupon retention contrasts."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import logsumexp

from .p1_transport import FEATURES, window_features
from .tianchi_events import _assert_holdout_users


ANCHORS = tuple(pd.date_range("2016-02-07", "2016-04-24", freq="W-SUN", tz="UTC"))
PERSONAS = ("P0", "P1", "P2", "P3")
COVARIATES = (
    "log_clicks", "log_purchases", "log_active_days", "log_recency",
    "purchase_share", "any_purchase", "log_receipts_29_35d",
)
OUTCOMES = (
    "return_early", "return_late", "purchase_early", "purchase_late",
    "active_days_early", "pre_placebo",
)


def bridge_memberships(bridge, features):
    """Expose the persona posterior and radius support used by bridge_prior."""
    if tuple(bridge["features"]) != FEATURES:
        raise ValueError("frozen bridge feature order differs from p1_transport.FEATURES")
    values = np.asarray(features, dtype=float)[:, :len(FEATURES)]
    if not np.isfinite(values).all():
        raise ValueError("bridge features must be finite")
    z = (values - np.asarray(bridge["center"])) / np.asarray(bridge["scale"])
    distance = np.sqrt(np.square(z[:, None] - np.asarray(bridge["centroids"])[None]).mean(axis=2))
    ratio = distance / np.asarray(bridge["radii"])
    logp = -.5 * ratio**2 + np.log(bridge["role_priors"])
    eligible = np.ones(logp.shape, dtype=bool)
    eligible[values[:, FEATURES.index("purchase_share")] > 0, bridge["roles"].index("P1")] = False
    logp = np.where(eligible, logp, -np.inf)
    memberships = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
    supported = np.where(eligible, ratio, np.inf).min(axis=1) <= 1.
    return memberships, supported


def _window_sum(daily, anchor, first, last, columns, users):
    part = daily.loc[daily["at"].between(
        anchor + pd.Timedelta(days=first), anchor + pd.Timedelta(days=last)
    )]
    return part.groupby("user_id", sort=False)[list(columns)].sum().reindex(users, fill_value=0)


def build_rows(behavior, receipts, bridge, anchors=None, unit="original", *, _holdout_token=None):
    """Keep every present user-anchor row; mark primary and bridge eligibility.

    unit="original": present = Action 0/1 on the anchor date (protocol.json).
    unit="amended": present = Action 0/1 OR a corrected receipt on the anchor
    date (amendment_1: a receipt is itself a visit). Controls still need Action 0/1.
    """
    if unit not in ("original", "amended"):
        raise ValueError("unit must be 'original' or 'amended'")
    if _holdout_token is not None:
        if unit != "amended" or anchors is not None:
            raise ValueError("sealed holdout requires the amended unit and frozen twelve anchors")
        _assert_holdout_users(behavior.user_id, _holdout_token)
        _assert_holdout_users(receipts.user_id, _holdout_token)
    anchors = ANCHORS if anchors is None else tuple(pd.to_datetime(anchors, utc=True))
    activity = behavior[["user_id", "at", "action_code"]].copy()
    activity["at"] = activity["at"].dt.floor("D")
    activity["clicks"] = activity.action_code.eq(0).astype("int64")
    activity["purchases"] = activity.action_code.eq(1).astype("int64")
    daily = activity.groupby(["user_id", "at"], sort=False)[["clicks", "purchases"]].sum().reset_index()
    daily["active_days"] = 1
    daily["purchase_days"] = daily.purchases.gt(0).astype("int64")
    del activity
    received = receipts[["user_id", "at", "redeemed", "old_receipt"]].copy()
    received["at"] = received["at"].dt.floor("D")
    received["receipts"] = 1
    received["unredeemed"] = ~received.redeemed
    receipt_daily = received.groupby(["user_id", "at"], sort=False)[
        ["receipts", "redeemed", "unredeemed", "old_receipt"]
    ].sum().reset_index()
    del received
    rows = []
    for anchor in anchors:
        present = daily.loc[daily["at"].eq(anchor), "user_id"].unique()
        if unit == "amended":
            present = pd.unique(np.concatenate([present, receipt_daily.loc[receipt_daily["at"].eq(anchor), "user_id"].unique()]))
        users = pd.Index(present, name="user_id")
        if not len(users):
            continue
        frame = pd.DataFrame(index=users)
        frame["anchor"] = anchor
        past = _window_sum(daily, anchor, -28, -1, ("clicks", "purchases", "active_days"), users)
        for source, target in (("clicks", "log_clicks"), ("purchases", "log_purchases"), ("active_days", "log_active_days")):
            frame[target] = np.log1p(past[source])
        past_activity = daily.loc[daily["at"].ge(anchor - pd.Timedelta(weeks=4)) & daily["at"].lt(anchor)]
        last_at = past_activity.groupby("user_id", sort=False)["at"].max().reindex(users)
        recency = (anchor - last_at).dt.days.fillna(28).clip(upper=28)
        frame["log_recency"] = np.log1p(recency)
        total = past.clicks + past.purchases
        frame["purchase_share"] = past.purchases.div(total.where(total.gt(0))).fillna(0.)
        frame["any_purchase"] = past.purchases.gt(0).astype("int64")
        prior = _window_sum(receipt_daily, anchor, -35, -1, ("receipts", "old_receipt"), users)
        frame["prior_receipts_35d"] = prior.receipts
        frame["old_prior_receipts_35d"] = prior.old_receipt
        frame["primary"] = frame.prior_receipts_35d.eq(0)
        frame["old_primary"] = frame.old_prior_receipts_35d.eq(0)
        distant = _window_sum(receipt_daily, anchor, -35, -29, ("receipts", "old_receipt"), users)
        frame["log_receipts_29_35d"] = np.log1p(distant.receipts)
        frame["old_log_receipts_29_35d"] = np.log1p(distant.old_receipt)
        current = _window_sum(receipt_daily, anchor, 0, 0, ("receipts", "old_receipt", "redeemed", "unredeemed"), users)
        frame["treated"] = current.receipts.gt(0).astype("int64")
        frame["old_treated"] = current.old_receipt.gt(0).astype("int64")
        frame["treated_redeemed"] = current.redeemed.gt(0)
        frame["treated_unredeemed"] = current.unredeemed.gt(0)
        for label, first, last in (("early", 1, 28), ("late", 36, 63)):
            future = _window_sum(daily, anchor, first, last, ("active_days", "purchase_days"), users)
            frame[f"return_{label}"] = future.active_days.gt(0).astype("int64")
            frame[f"purchase_{label}"] = future.purchase_days.gt(0).astype("int64")
            if label == "early":
                frame["active_days_early"] = future.active_days
        placebo = _window_sum(daily, anchor, -35, -29, ("active_days",), users)
        frame["pre_placebo"] = placebo.active_days.gt(0).astype("int64")
        later = _window_sum(receipt_daily, anchor, 1, 28, ("receipts",), users)
        frame["further_receipt_early"] = later.receipts.gt(0)
        frame["bridge_supported"] = False
        frame["bridge_support_reason"] = "no_past_behavior"
        for persona in PERSONAS:
            frame[f"persona_{persona}"] = 0.
        history = behavior.loc[
            behavior["at"].ge(anchor - pd.Timedelta(weeks=4)) & behavior["at"].lt(anchor)
            & behavior.user_id.isin(users), ["user_id", "at", "action"]
        ]
        if len(history):
            members = pd.DataFrame({"user_id": users, "cluster": 0})
            features = window_features(history, members, anchor).set_index("user_id")
            memberships, support = bridge_memberships(bridge, features[list(FEATURES)].to_numpy(float))
            frame.loc[features.index, "bridge_supported"] = support
            frame.loc[features.index, "bridge_support_reason"] = np.where(support, "supported", "outside_bridge_radius")
            for column, persona in enumerate(bridge["roles"]):
                frame.loc[features.index, f"persona_{persona}"] = memberships[:, column]
        rows.append(frame.reset_index())
    if not rows:
        raise ValueError("no present user-anchor rows in the requested anchors")
    return pd.concat(rows, ignore_index=True)


def overlap_weights(treatment, propensity):
    treatment = np.asarray(treatment, dtype=float)
    propensity = np.asarray(propensity, dtype=float)
    if not np.isfinite(propensity).all() or ((propensity < 0) | (propensity > 1)).any():
        raise ValueError('propensity must be finite and in [0, 1]')
    if not np.isin(treatment, [0, 1]).all():
        raise ValueError('treatment must be binary')
    return treatment * (1 - propensity) + (1 - treatment) * propensity


def difference_in_differences(early, late):
    return early - late


def cluster_bootstrap_counts(user_ids, rng):
    """Multiplicity of each unique user, shared by every anchor row of that user."""
    n_users = len(np.unique(user_ids))
    return np.bincount(rng.integers(n_users, size=n_users), minlength=n_users)


def fit_propensity(rows, treatment='treated'):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.exceptions import ConvergenceWarning
    import warnings

    covariates = rows[list(COVARIATES)].to_numpy(float)
    scaled = StandardScaler().fit_transform(covariates)
    dummies = pd.get_dummies(rows.anchor.astype(str), drop_first=True, dtype=float)
    design = np.column_stack([scaled, dummies.to_numpy()])
    a = rows[treatment].to_numpy(int)
    if len(np.unique(a)) != 2:
        raise ValueError('both treatment arms required for propensity estimation')
    with warnings.catch_warnings():
        warnings.simplefilter('error', ConvergenceWarning)
        model = LogisticRegression(C=1., max_iter=1000, solver='lbfgs').fit(design, a)
    e = model.predict_proba(design)[:, 1]
    return e, {'C': 1., 'standardized_covariates': list(COVARIATES),
               'anchor_dummies': list(dummies.columns), 'iterations': int(model.n_iter_[0]),
               'intercept': float(model.intercept_[0]), 'coefficients': model.coef_[0].tolist(),
               'propensity_min': float(e.min()), 'propensity_max': float(e.max()),
               'rows': len(rows), 'treated': int(a.sum())}


def match_propensity(rows, propensity):
    """Nearest logit neighbour within anchor/past-purchase; no replacement."""
    from scipy.special import logit
    scores = logit(np.clip(propensity, np.finfo(float).eps, 1 - np.finfo(float).eps))
    caliper = .2 * scores.std(ddof=1)
    a = rows.treated.to_numpy(bool)
    pairs = []
    for _, indices in rows.groupby(['anchor', 'any_purchase'], sort=True).indices.items():
        treated = indices[a[indices]]
        controls = indices[~a[indices]]
        controls = controls[np.argsort(scores[controls], kind='stable')]
        for row in treated[np.argsort(scores[treated], kind='stable')]:
            if not len(controls):
                break
            position = np.searchsorted(scores[controls], scores[row])
            candidates = [p for p in (position - 1, position) if 0 <= p < len(controls)]
            best = min(candidates, key=lambda p: (abs(scores[controls[p]] - scores[row]), int(controls[p])))
            if abs(scores[controls[best]] - scores[row]) <= caliper:
                pairs.append((int(row), int(controls[best])))
                controls = np.delete(controls, best)
    return np.asarray(pairs, dtype=int).reshape(-1, 2), float(caliper)


def standardized_differences(rows, weights, membership=None):
    """Use the same pre-weight pooled SD before and after weighting."""
    membership = np.ones(len(rows)) if membership is None else np.asarray(membership)
    columns = rows[list(COVARIATES) + ['pre_placebo']].copy()
    dummies = pd.get_dummies(rows.anchor.astype(str), prefix='anchor', dtype=float)
    columns = pd.concat([columns.reset_index(drop=True), dummies.reset_index(drop=True)], axis=1)
    a = rows.treated.to_numpy(bool)
    before, after = {}, {}
    for name, series in columns.items():
        x = series.to_numpy(float)
        means, variances = [], []
        for arm in (a, ~a):
            w = membership * arm
            if w.sum() == 0:
                means.append(None)
                variances.append(None)
            else:
                mean = float(w @ x / w.sum())
                means.append(mean)
                variances.append(float(w @ np.square(x - mean) / w.sum()))
        if any(value is None for value in variances):
            before[name] = after[name] = None
            continue
        sd = np.sqrt(sum(variances) / 2)
        def smd(w):
            denominators = [float((w * arm).sum()) for arm in (a, ~a)]
            if min(denominators) == 0:
                return None
            delta = float((w * a) @ x / denominators[0] - (w * ~a) @ x / denominators[1])
            return float(delta / sd) if sd else (0. if delta == 0 else None)
        before[name] = smd(membership)
        after[name] = smd(membership * weights)
    return {'smd_before': before, 'smd_after': after,
            'max_abs_after': max((abs(v) for v in after.values() if v is not None), default=None),
            'denominator': 'pre-weight pooled within-arm SD; population weighted variances'}


def _interval(value, replicates, *, include_se=False):
    valid = np.asarray(replicates)[np.isfinite(replicates)]
    result = {'estimate': float(value) if np.isfinite(value) else None,
              'ci95': np.quantile(valid, [.025, .975]).tolist() if len(valid) else [None, None],
              'bootstrap_valid': len(valid)}
    if include_se:
        result['bootstrap_se'] = float(np.std(valid, ddof=1)) if len(valid) > 1 else None
    return result


def _bootstrap_contrasts(rows, methods, rng, repeats=2000, *, include_se=False):
    """Aggregate user sufficient statistics, then exactly resample user clusters."""
    metrics = (*OUTCOMES, 'further_receipt_early', 'treated_redeemed', 'treated_unredeemed')
    users, inverse = np.unique(rows.user_id.to_numpy(), return_inverse=True)
    outcomes = np.column_stack([np.ones(len(rows)), rows[list(metrics)].to_numpy(float)])
    groups = ('pooled', *PERSONAS)
    pieces = []
    for _, (a, weight) in methods.items():
        for persona in groups:
            membership = np.ones(len(rows)) if persona == 'pooled' else rows[f'persona_{persona}'].to_numpy()
            for arm in (1, 0):
                w = weight * membership * (a == arm)
                pieces.append(np.column_stack([
                    np.bincount(inverse, weights=w * outcomes[:, j], minlength=len(users))
                    for j in range(outcomes.shape[1])]))
    sufficient = np.column_stack(pieces)
    point = sufficient.sum(axis=0).reshape(len(methods), len(groups), 2, len(metrics) + 1)
    draws = np.empty((repeats, sufficient.shape[1]))
    for first in range(0, repeats, 25):
        stop = min(first + 25, repeats)
        counts = np.stack([cluster_bootstrap_counts(users, rng) for _ in range(first, stop)])
        draws[first:stop] = counts @ sufficient
    draws = draws.reshape(repeats, len(methods), len(groups), 2, len(metrics) + 1)
    with np.errstate(invalid='ignore', divide='ignore'):
        means = point[..., 1:] / point[..., :1]
        bootstrap_means = draws[..., 1:] / draws[..., :1]
    del draws, sufficient, pieces
    results, contrast_draws = {}, {}
    for method_index, (method, (a, weight)) in enumerate(methods.items()):
        result = {'groups': {}}
        for group_index, persona in enumerate(groups):
            membership = np.ones(len(rows)) if persona == 'pooled' else rows[f'persona_{persona}'].to_numpy()
            selected = (weight > 0) & (membership > 0)
            delta = means[method_index, group_index, 0] - means[method_index, group_index, 1]
            replicates = (bootstrap_means[:, method_index, group_index, 0]
                          - bootstrap_means[:, method_index, group_index, 1])
            contrasts = {}
            for metric_index, metric in enumerate(metrics):
                item = _interval(delta[metric_index], replicates[:, metric_index], include_se=include_se)
                for arm_index, arm_name in ((0, 'treated'), (1, 'control')):
                    item[arm_name + '_mean'] = _interval(
                        means[method_index, group_index, arm_index, metric_index],
                        bootstrap_means[:, method_index, group_index, arm_index, metric_index], include_se=include_se)
                    item[arm_name + '_weight_sum'] = float(point[method_index, group_index, arm_index, 0])
                contrasts[metric] = item
                contrast_draws[method, persona, metric] = replicates[:, metric_index]
            for outcome in ('return', 'purchase'):
                early, late = metrics.index(outcome + '_early'), metrics.index(outcome + '_late')
                name = 'DiD_' + outcome
                values = difference_in_differences(replicates[:, early], replicates[:, late])
                contrasts[name] = _interval(difference_in_differences(delta[early], delta[late]), values,
                                             include_se=include_se)
                contrast_draws[method, persona, name] = values
            mass = float((membership * (a == 1) * selected).sum())
            lower = contrasts['DiD_return']['ci95'][0]
            verdict = ('처치 soft mass 30 미만' if persona != 'pooled' and mass < 30 else
                       '기간 한정 재방문 효과 지지' if lower is not None and lower > 0 else
                       '기간 한정 재방문 효과 미지지')
            result['groups'][persona] = {
                'rows': int(selected.sum()), 'users': int(rows.loc[selected, 'user_id'].nunique()),
                'treated_rows': int((selected & (a == 1)).sum()), 'treated_soft_mass': mass,
                'control_soft_mass': float((membership * (a == 0) * selected).sum()),
                'supported_for_reporting': bool(persona == 'pooled' or mass >= 30),
                'verdict': verdict, 'contrasts': contrasts,
            }
        results[method] = result
    if 'old_definition' in methods:
        comparison = {'groups': {}}
        for persona in groups:
            items = {}
            for metric in (*metrics, 'DiD_return', 'DiD_purchase'):
                old = results['old_definition']['groups'][persona]['contrasts'][metric]['estimate']
                corrected = results['overlap']['groups'][persona]['contrasts'][metric]['estimate']
                items[metric] = _interval(
                    old - corrected if old is not None and corrected is not None else np.nan,
                    contrast_draws['old_definition', persona, metric] - contrast_draws['overlap', persona, metric],
                    include_se=include_se)
            comparison['groups'][persona] = {'contrasts': items}
        results['old_minus_corrected'] = comparison
    return results


def _analyze_stratum(rows, rng, primary, *, include_se=False):
    rows = rows.sort_values(['anchor', 'user_id'], kind='stable').reset_index(drop=True).copy()
    a = rows.treated.to_numpy(int)
    e, fit = fit_propensity(rows)
    w = overlap_weights(a, e)
    rows['propensity'] = e
    rows['overlap_weight'] = w
    methods = {'overlap': (a, w), 'unweighted': (a, np.ones(len(rows)))}
    diagnostic = {'propensity_fit': fit, 'balance': standardized_differences(rows, w),
                  'persona_balance': {p: standardized_differences(rows, w, rows[f'persona_{p}'].to_numpy())
                                      for p in PERSONAS}}
    if primary:
        pairs, caliper = match_propensity(rows, e)
        match_weight = np.zeros(len(rows))
        match_weight[pairs.ravel()] = 1.
        rows['matching_weight'] = match_weight
        rows['matching_pair'] = -1
        for pair_index, (treated, control) in enumerate(pairs):
            rows.loc[[treated, control], 'matching_pair'] = pair_index
        methods['matching'] = (a, match_weight)
        old_a = rows.old_treated.to_numpy(int)
        old_e, old_fit = fit_propensity(rows, treatment='old_treated')
        old_w = overlap_weights(old_a, old_e)
        rows['old_propensity'] = old_e
        rows['old_overlap_weight'] = old_w
        methods['old_definition'] = (old_a, old_w)
        diagnostic['matching'] = {'pairs': len(pairs), 'caliper_logit': caliper,
                                  'treated_matched_fraction': len(pairs) / int(a.sum()),
                                  'balance': standardized_differences(rows, match_weight)}
        diagnostic['old_definition'] = {
            'same_primary_rows': len(rows), 'corrected_treated': int(a.sum()),
            'old_treated': int(old_a.sum()), 'redeemed_only_misclassified_rows': int(((a == 1) & (old_a == 0)).sum()),
            'propensity_fit': old_fit,
            'rule': 'same corrected-primary supported rows and covariates; refit propensity using Action-2-only treatment'}
    result = _bootstrap_contrasts(rows, methods, rng, include_se=include_se)
    diagnostic['redeemed_share'] = result['unweighted']['groups']['pooled']['contrasts']['treated_redeemed']['treated_mean']
    diagnostic['unredeemed_share'] = result['unweighted']['groups']['pooled']['contrasts']['treated_unredeemed']['treated_mean']
    diagnostic['co_intervention'] = {
        arm: result['unweighted']['groups']['pooled']['contrasts']['further_receipt_early'][arm + '_mean']
        for arm in ('treated', 'control')}
    diagnostic['pre_placebo'] = result['overlap']['groups']['pooled']['contrasts']['pre_placebo']
    result['diagnostics'] = diagnostic
    return result, rows


def run_analysis(rows, *, _holdout_token=None):
    """Frozen estimator, diagnostics and 2,000 user-cluster replicates."""
    if rows.duplicated(['user_id', 'anchor']).any():
        raise ValueError('duplicate user-anchor rows')
    if _holdout_token is not None:
        _assert_holdout_users(rows.user_id, _holdout_token)
        if tuple(sorted(rows.anchor.unique())) != ANCHORS:
            raise ValueError('sealed holdout requires the frozen twelve anchors')
    anchors = []
    for at, part in rows.groupby('anchor', sort=True):
        primary = part.loc[part.primary]
        supported = primary.loc[primary.bridge_supported]
        anchors.append({'anchor': at.strftime('%Y-%m-%d'), 'rows': len(part), 'users': part.user_id.nunique(),
                        'treated': int(part.treated.sum()), 'primary_rows': len(primary),
                        'primary_users': primary.user_id.nunique(), 'primary_treated': int(primary.treated.sum()),
                        'supported_primary_rows': len(supported), 'supported_primary_users': supported.user_id.nunique(),
                        'supported_primary_treated': int(supported.treated.sum()),
                        'personas_supported_primary': {
                            p: {'rows': int(supported[f'persona_{p}'].gt(0).sum()),
                                'users': supported.loc[supported[f'persona_{p}'].gt(0), 'user_id'].nunique(),
                                'treated_rows': int((supported[f'persona_{p}'].gt(0) & supported.treated.eq(1)).sum()),
                                'soft_mass': float(supported[f'persona_{p}'].sum()),
                                'treated_soft_mass': float((supported[f'persona_{p}'] * supported.treated).sum())}
                            for p in PERSONAS}})
    counts = {'rows': len(rows), 'users': rows.user_id.nunique(), 'treated_rows': int(rows.treated.sum()),
              'anchors': anchors, 'unsupported_rows': int((~rows.bridge_supported).sum()),
              'unsupported_users': rows.loc[~rows.bridge_supported, 'user_id'].nunique(),
              'primary_rows': int(rows.primary.sum()),
              'primary_users': rows.loc[rows.primary, 'user_id'].nunique(),
              'primary_treated': int(rows.loc[rows.primary, 'treated'].sum()),
              'unsupported_reasons': {str(k): int(v) for k, v in
                                      rows.loc[~rows.bridge_supported, 'bridge_support_reason'].value_counts().items()}}
    rng = np.random.default_rng(107)
    primary, fitted_primary = _analyze_stratum(rows.loc[rows.primary & rows.bridge_supported], rng, True,
                                              include_se=_holdout_token is not None)
    secondary, fitted_secondary = _analyze_stratum(rows.loc[~rows.primary & rows.bridge_supported], rng, False,
                                                  include_se=_holdout_token is not None)
    fits = pd.concat([fitted_primary, fitted_secondary], ignore_index=True)
    fit_columns = ['user_id', 'anchor', 'propensity', 'overlap_weight', 'matching_weight',
                   'matching_pair', 'old_propensity', 'old_overlap_weight']
    rows = rows.merge(fits[fit_columns], on=['user_id', 'anchor'], how='left', validate='one_to_one')
    report = {'counts': counts, 'primary': primary, 'secondary_prior_receipts': secondary,
              'uncertainty': {'B': 2000, 'seed': 107, 'rng': 'numpy.default_rng',
                              'cluster': 'user, all anchor rows jointly', 'interval': '95% percentile',
                              'nuisance': 'fitted propensity, overlap weights, bridge and matching fixed',
                              'sequence': 'primary then secondary; identical primary draws across methods'},
              'implementation_details': {
                  'propensity': 'StandardScaler on seven numeric covariates, drop-first anchor indicators unscaled; C=1 lbfgs',
                  'matching': 'global sample-SD logit caliper; ascending treated logits, stable user-key order for ties; exact anchor/past-purchase',
                  'no_past_behavior': 'window_features supplies no row; retain candidate as unsupported with zero memberships',
                  'smd': 'fixed pre-weight pooled within-arm population SD; anchor indicators included',
                  'redeemed_share': 'any redeemed receipt on anchor among treated rows; mixed redeemed/unredeemed rows count in both shares',
                  'old_definition': 'identical corrected-primary supported rows, covariates and outcomes; old treatment only, propensity refitted',
                  'bootstrap': 'conditional on original fitted propensity/matches; resample unique users with replacement, preserving all rows',
              }}
    return report, rows
