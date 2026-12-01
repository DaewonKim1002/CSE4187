"""Evaluate the fitted checkout intent law on newly excluded source customers."""
from collections import Counter
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

UNIT_LOWER = np.array([1, 2, 3, 5, 9, 17])
PRICE_LOWER = np.array([1, 100, 250, 500, 1000, 2500, 5000, 10000])


def joint_class(units, prices):
    units, prices = np.asarray(units, float), np.asarray(prices, float)
    if not np.isfinite(units).all() or not np.isfinite(prices).all() or (units < 1).any() or (prices < 1).any():
        raise ValueError('checkout classes require positive finite source units/prices')
    return (np.searchsorted(UNIT_LOWER, units, side='right') - 1) * 8 + np.searchsorted(PRICE_LOWER, prices, side='right') - 1


def conditional_pool(model, rows, order=9):
    """Apply runtime density ratios to the nominal training-shape proxy pool."""
    from simulate.v4.irl.fit_checkout_spending import spending_pool_weights, validate_spending_model
    validate_spending_model(model)
    rows = np.asarray(rows, float)
    if rows.ndim != 2 or rows.shape[1] != 4 or not len(rows) or not np.isfinite(rows).all() or (rows <= 0).any():
        raise ValueError('checkout pool must contain positive units, SKU counts, prices and frequencies')
    nodes, weights = np.polynomial.hermite.hermgauss(order)
    grid = np.array([(x, y) for x in nodes for y in nodes])
    prior = np.array([x * y for x in weights for y in weights]) / np.pi
    prior /= prior.sum()
    values, vectors = np.linalg.eigh(np.asarray(model['between_covariance']))
    root = (vectors * np.sqrt(np.maximum(values, 0))) @ vectors.T
    preferences = np.asarray(model['mean']) + np.sqrt(2) * grid @ root.T
    classes = joint_class(rows[:, 0], rows[:, 2])
    law = np.array([np.bincount(classes, weights=spending_pool_weights(model, rows[:, 3], rows[:, 0], rows[:, 2], theta), minlength=48)
                    for theta in preferences])
    baseline = np.bincount(classes, weights=rows[:, 3], minlength=48)
    baseline /= baseline.sum()
    if not np.allclose(law.sum(axis=1), 1., rtol=0, atol=1e-12):
        raise ValueError('conditional checkout pool is not normalized')
    return prior, law, baseline


def predictive_scores(episodes, prior, law, baseline):
    """Tied purchases cannot predict each other; compare only the shared finite pool."""
    scores, audit = [], Counter()
    for uid, user in episodes.sort_values(['user_id', 'at', 'episode_id'], kind='stable').groupby('user_id'):
        posterior = prior.copy()
        previous = 0
        for _, tied in user.groupby('at', sort=True):
            prediction = posterior @ law
            observations = []
            for row in tied.itertuples():
                if not row.catalog_supported:
                    audit['outside_training_catalog_checkouts'] += 1
                    continue
                label = int(joint_class(row.unit_count, row.unit_mean_price_minor))
                if baseline[label] == 0:
                    audit['outside_training_joint_class_checkouts'] += 1
                    continue
                observations.append(label)
                if previous:
                    target = np.eye(48)[label]
                    scores.append({'user_id': str(uid), 'candidate_brier': float(np.square(prediction-target).sum()),
                                   'independent_pool_brier': float(np.square(baseline-target).sum())})
                else:
                    audit['initial_supported_checkouts_not_scored'] += 1
            if observations:
                # Log update avoids underflow over a customer's long history; never adds epsilon.
                with np.errstate(divide='ignore'):
                    logweight = np.log(posterior) + np.log(law[:, observations]).sum(axis=1)
                if not np.isfinite(logweight).any():
                    raise ValueError('past supported checkouts have zero latent likelihood')
                posterior = np.exp(logweight - np.max(logweight))
                posterior /= posterior.sum()
                previous += len(observations)
    if not scores:
        raise ValueError('no supported heldout repeat checkout forecasts')
    frame = pd.DataFrame(scores)
    macro = frame.groupby('user_id')[['candidate_brier', 'independent_pool_brier']].mean()
    candidate, comparator = macro.mean()
    return {'passed': bool(candidate <= comparator), 'scored_checkouts': len(frame), 'scored_users': len(macro),
            'customer_macro_brier': float(candidate), 'independent_pool_brier': float(comparator),
            'difference': float(candidate-comparator), 'support_audit': dict(audit),
            'aggregation': 'equal customer weight; equal scored checkout weight within customer; strictly earlier timestamps only'}


def evaluate_checkout(inputs, protocol):
    from simulate.v4.irl.fit_checkout_transition import build_checkout_episodes
    root = Path(inputs['candidate_root']) / 'simulator'
    shopping_path = root / 'src/simulate/v4/config/population_shopping.json'
    shopping = json.loads(shopping_path.read_text())
    base = json.loads(Path(inputs['source_base_model']).read_text())
    cutoff = pd.Timestamp(protocol['cutoff_at'])
    rows = pd.read_parquet(inputs['source_prepared'])
    selected = rows.user_id.map(lambda uid: hashlib.sha256(f'42:{uid}'.encode()).digest()[0] < 205
                               and hashlib.sha256(f'97:{uid}'.encode()).digest()[0] >= 205)
    rows = rows.loc[selected & rows['at'].lt(cutoff)]
    episodes = build_checkout_episodes(rows, base['catalog'])
    prior, law, baseline = conditional_pool(shopping['population']['checkout_spending'], shopping['population']['checkout_counts'])
    report = predictive_scores(episodes, prior, law, baseline)
    report.update(source_users=int(rows.user_id.nunique()), source_checkouts=len(episodes),
                  quadrature_order=9, fixed_joint_classes=48,
                  source_prepared_sha256=hashlib.sha256(Path(inputs['source_prepared']).read_bytes()).hexdigest(),
                  shopping_asset_sha256=hashlib.sha256(shopping_path.read_bytes()).hexdigest(),
                  scope='Supported nominal training-shape intent proxy, using runtime density ratios; excludes randomized materialized basket means and realized cart-selected SKU prices.')
    return report
