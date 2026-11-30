"""Compare frozen P1 to Tianchi on strict-past four-week behavioral evidence."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.preprocessing import RobustScaler

from analysis.persona.cluster import ALIGNMENT_FEATURES, _shared_behavior_features
from analysis.uplift.model import maximum_entropy_types
from analysis.uplift.observed import _propensity_pairs
from simulate.v4.irl.source_contract import file_sha
from simulate.v4.irl.source_personas import load_frozen_assignments

FEATURE_VERSION = "common_behavior_13_week_gap_v1"
FEATURES = tuple("log_median_gap_weeks" if name == "log_median_gap" else name for name in ALIGNMENT_FEATURES)
COVARIATES = (*FEATURES, "log_prior_receipts")
ANCHOR = pd.Timestamp("2016-05-15", tz="UTC")
WEEKLY_ANCHORS = tuple(pd.Timestamp(day, tz='UTC') for day in ('2016-05-01', '2016-05-08', '2016-05-15', '2016-05-22'))
REFERENCE_AT = pd.Timestamp("2020-01-29", tz="UTC")


def window_features(events, members, at):
    """Keep sparse observed histories; a single event is valid reference evidence."""
    at = pd.Timestamp(at)
    past = events.loc[events['at'].ge(at - pd.Timedelta(weeks=4)) & events['at'].lt(at)
                      & events.action.isin(["view", "purchase", "explore"]), ["user_id", "at", "action"]].copy()
    past = past.rename(columns={"user_id": "user"})
    past['action'] = past.action.replace({"view": "explore"})
    frame = _shared_behavior_features(past, members)
    frame['log_median_gap_weeks'] = np.log1p(np.expm1(frame.pop('log_median_gap')) / 7.)
    return frame


def classify(reference, frame):
    values = (frame[list(FEATURES)].to_numpy(float) - reference['center']) / reference['scale']
    distance = np.sqrt(np.square(values[:, None] - np.asarray(reference['centroids'])[None]).mean(axis=2))
    order = distance.argsort(axis=1)
    closest = np.asarray(reference['personas'])[order[:, 0]]
    best = distance[np.arange(len(frame)), order[:, 0]]
    margin = distance[np.arange(len(frame)), order[:, 1]] - best
    rms_support = (closest == 'P1') & (best <= reference['p1_radius']) & (margin > 0)
    history_support = reference.get('purchase_history_support', {}).get('allowed_pre_purchase_any', [0, 1])
    return pd.DataFrame({'nearest_persona': closest, 'distance': best, 'margin': margin,
                         'rms_supported_p1': rms_support,
                         'supported_p1': rms_support & frame.purchase_share.gt(0).astype(int).isin(history_support)}, index=frame.index)


def fit_reference(events, assignments):
    features = window_features(events, assignments[['user_id', 'cluster']], REFERENCE_AT)
    features = features.merge(assignments[['user_id', 'persona', 'split']], on='user_id', validate='one_to_one')
    train = features.loc[features.split.eq('train')]
    if set(train.persona) != {'P0', 'P1', 'P2', 'P3'}:
        raise ValueError('all four frozen training personas need observed common-window evidence')
    scaler = RobustScaler().fit(train[list(FEATURES)])
    scaled = train[['persona']].copy()
    scaled[list(FEATURES)] = scaler.transform(train[list(FEATURES)])
    centroids = scaled.groupby('persona')[list(FEATURES)].median().sort_index()
    p1 = scaled.loc[scaled.persona.eq('P1'), list(FEATURES)].to_numpy()
    radius = float(np.quantile(np.sqrt(np.square(p1 - centroids.loc['P1'].to_numpy()).mean(axis=1)), .95))
    reference = {'feature_version': FEATURE_VERSION, 'features': list(FEATURES), 'center': scaler.center_.tolist(),
                 'scale': scaler.scale_.tolist(), 'personas': centroids.index.tolist(), 'centroids': centroids.to_numpy().tolist(),
                 'p1_radius': radius, 'radius_rule': '95th percentile of frozen-P1 training RMS distance; nearest P1 and strictly positive margin'}
    classified = features.join(classify(reference, features))
    active_p1 = classified.loc[classified.split.eq('train') & classified.persona.eq('P1')]
    supported_p1 = active_p1.loc[active_p1.supported_p1]
    purchase_counts = supported_p1.purchase_share.gt(0).astype(int).value_counts().to_dict()
    reference['purchase_history_support'] = {
        'allowed_pre_purchase_any': sorted(purchase_counts),
        'supported_train_counts': {str(key): int(purchase_counts.get(key, 0)) for key in (0, 1)},
        'active_train_p1_counts': {str(key): int(active_p1.purchase_share.gt(0).eq(bool(key)).sum()) for key in (0, 1)},
        'active_train_p1_users': len(active_p1), 'supported_train_p1_users': len(supported_p1),
        'rule': 'The prior-purchase flag must occur among actual frozen train P1 users passing the same RMS support; observed compatibility, not an assumed new persona.'}
    classified['supported_p1'] &= classified.purchase_share.gt(0).astype(int).isin(reference['purchase_history_support']['allowed_pre_purchase_any'])
    recovery = {}
    for split, part in classified.groupby('split'):
        roles = {}
        for persona, group in part.groupby('persona'):
            roles[persona] = {'users': len(group), 'nearest_p1': int(group.nearest_persona.eq('P1').sum()),
                              'supported_p1': int(group.supported_p1.sum()), 'supported_p1_fraction': float(group.supported_p1.mean())}
        all_members = assignments.loc[assignments.split.eq(split)]
        recovery[split] = {'labeled_users': len(all_members), 'common_window_users': len(part),
                           'missing_common_window_users': len(all_members) - len(part), 'personas': roles}
    reference['coverage'] = recovery
    reference['fit_rule'] = 'Only frozen outer-assignment train users fit scaler, medians and radius; holdouts evaluate recovery only.'
    return reference


def matched_outcomes(frame, pairs):
    table = pd.DataFrame({'treated_user_id': frame.iloc[pairs[:, 0]].user_id.to_numpy(),
                          'control_user_id': frame.iloc[pairs[:, 1]].user_id.to_numpy()})
    for arm, index in (('treated', 0), ('control', 1)):
        for column in ('pre_purchase_any', 'purchase_2w', 'purchase_4w', 'active_2w', 'active_4w', 'later_receipts_2w', 'later_receipts_4w'):
            table[f'{arm}_{column}'] = frame.iloc[pairs[:, index]][column].to_numpy()
    return table


def reference_comparison(reference, frame, pairs=None):
    result = {}
    for name in FEATURES:
        values = reference[name].to_numpy(float)
        row = {'reference_mean': float(values.mean()), 'reference_quantiles_25_50_75_95': np.quantile(values, [.25, .5, .75, .95]).tolist()}
        for arm, index in (('treated', 0), ('control', 1)):
            selected = frame.loc[frame.treated.eq(1 - index)] if pairs is None else frame.iloc[pairs[:, index]]
            observed = selected[name].to_numpy(float)
            row[arm] = {'mean': float(observed.mean()) if len(observed) else None,
                        'quantiles_25_50_75_95': np.quantile(observed, [.25, .5, .75, .95]).tolist() if len(observed) else None,
                        'smd': _smd(observed, values)}
        result[name] = row
    return result


def _read_source(path):
    return pd.read_csv(path, usecols=['User_id', 'Action', 'Date', 'Date_received'],
                       dtype={'User_id': 'int64', 'Action': 'int8', 'Date': 'string', 'Date_received': 'string'}, chunksize=1_000_000)


def _source_dates(chunk):
    if not chunk.Action.isin([0, 1, 2]).all():
        raise ValueError('unknown Tianchi action')
    dates = pd.to_datetime(chunk.Date, format='%Y%m%d', errors='coerce', utc=True)
    receipt = chunk.Action.eq(2)
    dates.loc[receipt] = pd.to_datetime(chunk.loc[receipt, 'Date_received'], format='%Y%m%d', errors='coerce', utc=True)
    if dates.isna().any():
        raise ValueError('Tianchi behavior/receipt lacks a valid action-specific date')
    return dates


def source_cohort(path, reference, *, anchor=ANCHOR):
    """First pass freezes receipts/control sample; second reads their full windows."""
    original_stat = (path.stat().st_size, path.stat().st_mtime_ns)
    recipients, sampled = set(), set()
    rows, minimum, maximum = 0, {}, {}
    for chunk in _read_source(path):
        dates = _source_dates(chunk)
        rows += len(chunk)
        recipients.update(chunk.loc[chunk.Action.eq(2) & dates.eq(anchor), 'User_id'].tolist())
        sampled.update(chunk.loc[chunk.User_id.mod(100).eq(0), 'User_id'].tolist())
        for action in (0, 1, 2):
            observed = dates.loc[chunk.Action.eq(action)]
            if len(observed):
                minimum[action] = min(minimum.get(action, observed.min()), observed.min())
                maximum[action] = max(maximum.get(action, observed.max()), observed.max())
    print(json.dumps({'pass1_rows': rows, 'all_anchor_recipients': len(recipients), 'deterministic_control_candidates': len(sampled - recipients)}), flush=True)
    candidates = recipients | sampled
    behavior, pieces = [], []
    for chunk in _read_source(path):
        chunk = chunk.loc[chunk.User_id.isin(candidates)].copy()
        if chunk.empty:
            continue
        dates = _source_dates(chunk)
        delta = (dates - anchor).dt.days
        period = np.select([delta.between(-28, -1), delta.eq(0), delta.between(1, 14), delta.between(15, 28)],
                           ['pre', 'anchor', 'post_2w', 'post_weeks3to4'], default='outside')
        keep = period != 'outside'
        selected = chunk.loc[keep, ['User_id', 'Action']].assign(period=period[keep])
        pieces.append(selected.groupby(['User_id', 'period', 'Action']).size())
        pre = delta.between(-28, -1) & chunk.Action.isin([0, 1])
        behavior.append(pd.DataFrame({'user_id': chunk.loc[pre, 'User_id'], 'at': dates[pre],
                                      'action': chunk.loc[pre, 'Action'].map({0: 'view', 1: 'purchase'})}))
    if original_stat != (path.stat().st_size, path.stat().st_mtime_ns):
        raise ValueError('online source changed between streaming passes')
    events = pd.concat(behavior, ignore_index=True)
    members = pd.DataFrame({'user_id': sorted(candidates), 'cluster': 0})
    cohort = window_features(events, members, anchor)
    cohort = cohort.join(classify(reference, cohort))
    counts = pd.concat(pieces).groupby(level=[0, 1, 2]).sum().unstack([1, 2], fill_value=0)
    counts.columns = [f'{period}_{action}' for period, action in counts.columns]
    for period in ('pre', 'anchor', 'post_2w', 'post_weeks3to4'):
        for action in (0, 1, 2):
            if f'{period}_{action}' not in counts:
                counts[f'{period}_{action}'] = 0
    cohort = cohort.merge(counts, left_on='user_id', right_index=True, validate='one_to_one')
    cohort['treated'] = cohort.user_id.isin(recipients).astype(int)
    cohort['pre_purchase_any'] = cohort.pre_1.gt(0).astype(int)
    cohort['log_prior_receipts'] = np.log1p(cohort.pre_2)
    coverage = {}
    for weeks in (2, 4):
        end = anchor + pd.Timedelta(weeks=weeks)
        complete = all(maximum[action] >= end and minimum[action] <= anchor - pd.Timedelta(weeks=4) for action in (0, 1))
        coverage[str(weeks)] = {'global_behavior_window_available': bool(complete), 'last_outcome_date': end.isoformat(),
                                'later_receipt_window_available': bool(maximum[2] >= end), 'individual_capture_flags_available': False}
        periods = ['post_2w'] if weeks == 2 else ['post_2w', 'post_weeks3to4']
        cohort[f'purchase_{weeks}w'] = sum(cohort[f'{period}_1'] for period in periods).gt(0).astype('Int64') if complete else pd.NA
        cohort[f'active_{weeks}w'] = sum(cohort[f'{period}_{action}'] for period in periods for action in (0, 1)).gt(0).astype('Int64') if complete else pd.NA
        cohort[f'later_receipts_{weeks}w'] = (sum(cohort[f'{period}_2'] for period in periods).astype('Int64')
                                               if maximum[2] >= end else pd.NA)
    audit = {'rows': rows, 'all_anchor_recipients': len(recipients), 'sampled_no_anchor_receipt_candidates': len(sampled - recipients),
             'date_min_by_action': {str(k): v.isoformat() for k, v in minimum.items()},
             'date_max_by_action': {str(k): v.isoformat() for k, v in maximum.items()}, 'followup': coverage,
             'control_sampling': 'All anchor-day receipt users plus User_id%100==0 no-anchor-receipt users; controls have deterministic 1/100 inclusion.',
             'eligibility': 'At least one recorded view/purchase in strict-past four weeks; no future-activity eligibility filter.',
             'outcome_interpretation': 'Recorded purchase/activity presence under global corpus ascertainment; absent records are not verified individual inactivity.',
             'duplicates': 'Rows retained; no unique action/receipt ID establishes whether repeated identical rows are duplicates.'}
    return cohort, audit


def balance(frame, pairs=None):
    arms = [frame.loc[frame.treated.eq(1)], frame.loc[frame.treated.eq(0)]] if pairs is None else [frame.iloc[pairs[:, 0]], frame.iloc[pairs[:, 1]]]
    result = {}
    for name in COVARIATES:
        first, second = (part[name].to_numpy(float) for part in arms)
        result[name] = _smd(first, second)
    return result


def _smd(first, second):
    if min(len(first), len(second)) < 2:
        return None
    difference = float(first.mean() - second.mean())
    scale = np.sqrt((first.var(ddof=1) + second.var(ddof=1)) / 2)
    if scale <= 1e-12:
        return 0. if abs(difference) <= 1e-12 else None
    return float(difference / scale)


def pair_summary(pair_outcomes, outcome, *, seed=42, bootstrap_replicates=2000, clusters=None):
    if pair_outcomes.empty:
        return None
    first, second = (pd.to_numeric(pair_outcomes[f'{arm}_{outcome}'], errors='coerce').to_numpy(dtype=float, na_value=np.nan)
                     for arm in ('treated', 'control'))
    if not np.isfinite(first).all() or not np.isfinite(second).all():
        return None
    rng = np.random.default_rng(seed)
    if clusters is None:
        draws = np.asarray([[first[index].mean(), second[index].mean()]
                            for index in (rng.integers(len(first), size=len(first)) for _ in range(bootstrap_replicates))])
    else:
        labels, names = pd.factorize(clusters)
        if len(labels) != len(first) or (labels < 0).any() or len(names) < 2:
            return None
        statistics = np.column_stack([np.bincount(labels), np.bincount(labels, weights=first), np.bincount(labels, weights=second)])
        sampled = statistics[rng.integers(len(names), size=(bootstrap_replicates, len(names)))].sum(axis=1)
        draws = sampled[:, 1:] / sampled[:, [0]]
    p1, p0 = float(first.mean()), float(second.mean())
    interval = lambda values: np.quantile(values, [.025, .975]).tolist()
    canonical = maximum_entropy_types(p0, p1)
    canonical_draws = {key: [] for key in canonical}
    for treated, control in draws:
        for key, value in maximum_entropy_types(float(control), float(treated)).items():
            canonical_draws[key].append(value)
    return {'pairs': len(first), 'treated_successes': int(first.sum()), 'control_successes': int(second.sum()),
            'treated_rate': p1, 'matched_control_rate': p0, 'difference': p1 - p0,
            'treated_rate_ci95': interval(draws[:, 0]), 'control_rate_ci95': interval(draws[:, 1]),
            'difference_ci95': interval(draws[:, 0] - draws[:, 1]),
            'canonical_type_probabilities': canonical,
            'canonical_type_ci95': {key: interval(values) for key, values in canonical_draws.items()},
            'bootstrap': {'seed': seed, 'replicates': bootstrap_replicates,
                          'unit': 'matched-user graph connected component with replacement' if clusters is not None else 'matched pair with replacement'},
            'canonical_assumption': 'Independent Bernoulli potential outcomes (maximum entropy) for matched observed arm rates; not identified joint causal types.'}


def investigate(source, prepared, assignments_path, manifest, output, reuse_cohort=None, *, anchor=ANCHOR):
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    descriptor = json.loads(prepared.with_suffix('.json').read_text())
    if file_sha(prepared) != descriptor['prepared_sha256']:
        raise ValueError('prepared Cosmetics source SHA changed')
    assignments, assignment_provenance = load_frozen_assignments(assignments_path, domain='cosmetics', cutoff_at=REFERENCE_AT,
        expected_sha256=file_sha(assignments_path), source_sha256=descriptor['prepared_sha256'], persona_manifest_path=manifest)
    events = pd.read_parquet(prepared)
    events['user_id'] = events.user_id.astype(str)
    reference = fit_reference(events, assignments)
    print(json.dumps({'reference_coverage': reference['coverage'], 'p1_radius': reference['p1_radius']}), flush=True)
    reuse_provenance = None
    if reuse_cohort is None:
        cohort, source_audit = source_cohort(source, reference, anchor=anchor)
    else:
        previous = json.loads((reuse_cohort/'summary.json').read_text())
        if (previous['anchor_at'] != anchor.isoformat() or previous['provenance']['raw_online_source']['sha256'] != file_sha(source)
                or previous['provenance']['prepared_reference']['sha256'] != descriptor['prepared_sha256']
                or previous['provenance']['assignments']['input_sha256'] != assignment_provenance['input_sha256']):
            raise ValueError('cached cohort must retain exact raw, prepared and frozen-assignment evidence')
        cohort = pd.read_parquet(reuse_cohort/'cohort.parquet')
        new_labels = classify(reference, cohort)
        cohort = cohort.drop(columns=list(new_labels.columns), errors='ignore').join(new_labels)
        source_audit = previous['source_audit']
        reuse_provenance = {name: file_sha(reuse_cohort/name) for name in ('summary.json', 'cohort.parquet', 'matched_pair_outcomes.parquet')}
    broad = cohort.loc[cohort.rms_supported_p1].copy().sort_values('user_id').reset_index(drop=True)
    broad_pairs, _ = _propensity_pairs(broad, COVARIATES)
    broad_outcomes = matched_outcomes(broad, broad_pairs)
    supported = cohort.loc[cohort.supported_p1].copy().sort_values('user_id').reset_index(drop=True)
    pairs, _ = _propensity_pairs(supported, COVARIATES)
    pair_outcomes = matched_outcomes(supported, pairs)
    outcomes = {column: pair_summary(pair_outcomes, column) for column in ('purchase_2w', 'purchase_4w', 'active_2w', 'active_4w')}
    reference_features = window_features(events, assignments[['user_id', 'cluster']], REFERENCE_AT).merge(
        assignments[['user_id', 'persona', 'split']], on='user_id', validate='one_to_one')
    reference_features = reference_features.join(classify(reference, reference_features))
    reference_p1 = reference_features.loc[reference_features.persona.eq('P1') & reference_features.split.eq('train') & reference_features.supported_p1]
    cross_domain = reference_comparison(reference_p1, supported, pairs)
    counts = {}
    for arm, part in cohort.groupby('treated'):
        counts[str(arm)] = {'eligible': len(part), 'nearest_persona': part.nearest_persona.value_counts().to_dict(),
                            'rms_supported_p1': int(part.rms_supported_p1.sum()), 'supported_p1': int(part.supported_p1.sum()),
                            'supported_p1_fraction': float(part.supported_p1.mean())}
    before, after = balance(supported), balance(supported, pairs)
    max_smd = max((abs(value) for value in after.values() if value is not None), default=None)
    treated_n = int(supported.treated.sum())
    matched_fraction = len(pairs) / treated_n if treated_n else 0.
    primary = outcomes['purchase_2w']
    quality = {'matched_pairs_at_least100': len(pairs) >= 100, 'matched_treated_fraction_at_least0.25': matched_fraction >= .25,
               'all_matched_smd_available_and_at_most0.1': all(value is not None and abs(value) <= .1 for value in after.values()),
               'both_arms_at_least10_recorded_2w_purchasers': bool(primary and min(primary['treated_successes'], primary['control_successes']) >= 10)}
    summary = {'schema_version': 1, 'analysis': 'strict_past_frozen_P1_to_Tianchi_behavior_transport', 'reference': reference,
               'reference_at': REFERENCE_AT.isoformat(), 'anchor_at': anchor.isoformat(), 'feature_windows_weeks': 4,
               'outcome_windows_weeks': [2, 4], 'source_audit': source_audit, 'candidates': counts,
               'matching': {'supported_treated': treated_n, 'supported_controls': int(supported.treated.eq(0).sum()),
                            'pairs': len(pairs), 'effective_sample_size': len(pairs), 'matched_treated_fraction': matched_fraction, 'smd_before': before, 'smd_after': after,
                            'max_abs_matched_smd': max_smd, 'covariates': list(COVARIATES),
                            'rule': 'Existing logistic propensity matching without replacement; exact pre_purchase_any; 0.2-SD propensity-logit caliper.'},
               'outcomes': outcomes, 'quality_gates': quality, 'usable_for_p1_scenario_target': all(quality.values()),
               'transport': {'method': 'observed_supported_reference_purchase_history_compatibility',
                             **reference['purchase_history_support'], 'scope': 'Supported sparse browsing P1 only; no identified response for remaining P1.'},
               'cross_domain_reference_smd': {'before_matching': reference_comparison(reference_p1, supported), 'after_matching': cross_domain},
               'broad_rms_sensitivity': {'pairs': len(broad_pairs), 'prior_buyer_pairs': int(broad_outcomes.treated_pre_purchase_any.sum()),
                                         'purchase_2w': pair_summary(broad_outcomes, 'purchase_2w'),
                                         'scope': 'RMS-only historical audit includes prior buyers unsupported by reference phenotype; not the P1 calibration target.'},
               'recommendation': 'Use only as an explicitly observational maximum-entropy scenario target if all quality gates pass; otherwise retain P1 extrapolation and report insufficient support.',
               'limitations': ['Reference heldout recovery is within-Cosmetics P1 recovery, not Tianchi classification accuracy.',
                               'Cart/removal/session boundaries are unavailable in Tianchi; common descriptors do not establish persona identity.',
                               'Receipt is observational and later receipts are retained; matching does not remove unmeasured confounding.',
                               'No per-customer capture or exit flags verify individual followup; windows have complete global source dates.',
                               'Deterministic 1/100 control inclusion is assumed representative conditional on observed covariates.',
                               'Matching-unit bootstrap conditions on estimated prototypes, support and selected pairs; it does not include all transport uncertainty.',
                               'Observed purchase-history compatibility restricts calibration to supported sparse browsing P1; it does not identify the response of all frozen P1 customers.'],
               'provenance': {'raw_online_source': {'path': str(source.resolve()), 'sha256': file_sha(source)},
                              'prepared_reference': {'path': str(prepared.resolve()), 'sha256': file_sha(prepared)},
                              'assignments': assignment_provenance, 'reused_cohort_sha256': reuse_provenance,
                              'analysis_code_sha256': file_sha(Path(__file__))}}
    cohort.to_parquet(output/'cohort.parquet', index=False)
    pair_outcomes.to_parquet(output/'matched_pair_outcomes.parquet', index=False)
    canonical_rows = []
    for weeks in (2, 4):
        result = outcomes[f'purchase_{weeks}w']
        if result:
            for kind, value in result['canonical_type_probabilities'].items():
                canonical_rows.append({'persona': 'P1', 'outcome_weeks': weeks, 'canonical_type': kind, 'probability': value,
                                       'ci95_low': result['canonical_type_ci95'][kind][0], 'ci95_high': result['canonical_type_ci95'][kind][1],
                                       'assumption': 'observational matched marginals plus independent potential outcomes'})
    pd.DataFrame(canonical_rows).to_csv(output/'canonical_type_proxies.csv', index=False)
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    if primary:
        kinds = ('sure_thing', 'persuadable', 'sleeping_dog', 'lost_cause')
        target = {'schema_version': 1, 'type': 'tianchi_matched_p1_canonical_target', 'persona': 'P1',
                  'types': ['ST', 'P', 'SD', 'LC'], 'purchase_probability_control': primary['matched_control_rate'],
                  'purchase_probability_receipt': primary['treated_rate'],
                  'return_probability_control': outcomes['active_2w']['matched_control_rate'] if outcomes['active_2w'] else None,
                  'return_probability_receipt': outcomes['active_2w']['treated_rate'] if outcomes['active_2w'] else None,
                  'return_outcome_weeks': 2, 'return_uncertainty': outcomes['active_2w'],
                  'target_probabilities': [primary['canonical_type_probabilities'][kind] for kind in kinds],
                  'matched_pairs': len(pairs), 'max_abs_matched_smd': max_smd,
                  'quality_gates': quality, 'usable_for_p1_scenario_target': summary['usable_for_p1_scenario_target'],
                  'evidence_scope': 'Supported sparse browsing P1 with observed reference-compatible prior purchase history; partial observational transport, not all-P1 identity or causal effect.',
                  'transport': summary['transport'], 'cross_domain_reference_smd': summary['cross_domain_reference_smd'],
                  'matching': summary['matching'], 'outcome': {'anchor_at': anchor.isoformat(), 'weeks': 2, 'anchor_day_excluded': True},
                  'uncertainty': primary, 'provenance': {
                      'cosmetics_assignments_sha256': file_sha(assignments_path), 'cosmetics_source_sha256': file_sha(prepared),
                      'tianchi_source_sha256': summary['provenance']['raw_online_source']['sha256'],
                      'analysis_source_sha256': summary['provenance']['analysis_code_sha256']}}
        (output/'p1_target.json').write_text(json.dumps(target, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    report = ['# Tianchi에서 관측한 P1 유사 고객', '',
              f"고정 P1 참조와 가까운 고객 중 처치 {treated_n:,}명과 대조 {summary['matching']['supported_controls']:,}명을 확인했고, {len(pairs):,}쌍을 매칭했다. 처치 매칭 비율은 {matched_fraction:.1%}, 매칭 후 최대 절대 SMD는 {max_smd if max_smd is not None else '산출 불가'}다.", '',
              '| 구매 기록 창 | 매칭 처치 | 매칭 대조 | 차이 | 95% pair bootstrap CI |', '|---|---:|---:|---:|---|']
    for weeks in (2, 4):
        result = outcomes[f'purchase_{weeks}w']
        if result:
            lo, hi = result['difference_ci95']
            report.append(f"| {weeks}주 | {result['treated_rate']:.2%} | {result['matched_control_rate']:.2%} | {result['difference']*100:+.2f}%p | [{lo*100:+.2f}, {hi*100:+.2f}]%p |")
    report += ['', f"품질 기준 충족: {summary['usable_for_p1_scenario_target']}. 이 결과는 무작위 실험 효과나 개인별 canonical 정답이 아니라, 기록상 구매율에 독립 잠재 결과 가정을 더한 시나리오다.", '',
               f"전체 RMS 유사군 {len(broad_pairs)}쌍에는 사전 구매자가 {int(broad_outcomes.treated_pre_purchase_any.sum())}쌍 포함되어 있었다. 실제 참조에서 지원되는 P1 {len(reference_p1)}명은 모두 사전 미구매자였으므로 같은 사전 구매 이력 지원을 충족하는 고객만 남기고 새로 매칭했다. 이전 RMS-only 결과는 summary의 broad_rms_sensitivity에 보존했으며 최종 타깃으로 사용하지 않는다.", '',
               '현재 고정 Cosmetics outer persona를 유지하고, 학습 고객의 사전 4주 탐색·구매 13개 특성으로 참조를 만들었다. P1 학습 거리의 95백분위 이내이며 가장 가까운 persona가 P1이고 거리 차이가 양수인 고객 중, 실제 지원 참조에서 관측된 사전 구매 여부와 호환되는 고객만 포함했다. 날짜 간격은 주 단위로 새 버전에서 정의했다.', '',
               f"지원되는 학습 P1은 사전 4주 행동이 있는 실제 P1 {reference['purchase_history_support']['active_train_p1_users']}명 중 {len(reference_p1)}명이다. 별도 고객 보류군의 활성 P1 회수율과 전체 라벨 대비 관측 범위는 reference.coverage에 구분해 기록했다. Tianchi 분류 정확도나 나머지 P1의 반응을 식별했다는 뜻이 아니다. 도메인 간 13개 특성의 평균·분위수·SMD를 cross_domain_reference_smd에 남겼으며, 모든 특성이 일치한다는 주장은 하지 않는다.", '',
               f'Tianchi의 {anchor.date()} 수령자 전원과 ID의 1/100 규칙으로 뽑은 미수령자를 비교했다. 당일 행동은 제외했고, 이후 수령자는 제거하지 않았다. 원천의 전역 날짜는 두 결과 창을 덮지만 고객별 관측 중단은 알 수 없다.', '',
               f"매칭 후 이후 2주 추가 수령자는 처치 {int(pair_outcomes.treated_later_receipts_2w.gt(0).sum())}명과 대조 {int(pair_outcomes.control_later_receipts_2w.gt(0).sum())}명이다. 구매율 차이는 단일 쿠폰의 고립된 인과효과가 아니다.", '',
               '[원본 paper.pdf](/Users/kimdaewon/Desktop/캡스톤디자인/paper.pdf) §3.2는 P1을 기본 페르소나에서 제외한다. 이번 분석은 지원되는 탐색 P1에 대한 명시적 확장이다. §3.4의 사전 구매 여부를 맞춘 중복 없는 1:1 성향점수 매칭과 14일 구매율, 식 (3)의 독립 잠재 결과 결합을 따랐다. 사전 4주 창·거리 반경·관측 구매 이력 호환성과 대조군 표집은 이번 확장의 정의다.', '',
               '근거와 계산: [summary.json](summary.json), [전체 코호트](cohort.parquet), [쌍별 결과](matched_pair_outcomes.parquet), [canonical 시나리오 비율](canonical_type_proxies.csv).']
    (output/'report.md').write_text('\n'.join(report)+'\n')
    print(json.dumps({'candidates': counts, 'matching': summary['matching'], 'outcomes': outcomes,
                      'quality_gates': quality, 'usable': summary['usable_for_p1_scenario_target']}, ensure_ascii=False), flush=True)
    return summary


def matched_user_components(pairs):
    """Keep every repeated customer's pairs together, including indirect links."""
    parents = {}
    def root(uid):
        parents.setdefault(uid, uid)
        while parents[uid] != uid:
            parents[uid] = parents[parents[uid]]
            uid = parents[uid]
        return uid
    for treated, control in pairs[['treated_user_id', 'control_user_id']].itertuples(index=False, name=None):
        parents[root(treated)] = root(control)
    labels = np.asarray([root(uid) for uid in pairs.treated_user_id])
    sizes = pd.Series(labels).value_counts()
    users = pd.Series([root(uid) for uid in list(parents)]).value_counts()
    return labels, {'components': len(sizes), 'unique_users': len(parents), 'pairs': len(pairs),
                    'max_component_pairs': int(sizes.max()) if len(sizes) else 0,
                    'max_component_users': int(users.max()) if len(users) else 0,
                    'pair_weighted_component_ess': float(len(pairs)**2 / np.square(sizes).sum()) if len(sizes) else 0.}


def investigate_pooled(source, prepared, assignments_path, manifest, output, reuse_cohort=None):
    """All four calendar anchors are fixed before any pooled outcome is inspected."""
    if output.exists():
        raise FileExistsError(output)
    output.mkdir(parents=True)
    summaries, tables, matched_features, candidate_tables = {}, [], [], []
    for anchor in WEEKLY_ANCHORS:
        name = str(anchor.date())
        folder = output/name
        summary = investigate(source, prepared, assignments_path, manifest, folder,
                              reuse_cohort=reuse_cohort if anchor == ANCHOR else None, anchor=anchor)
        summaries[name] = summary
        table = pd.read_parquet(folder/'matched_pair_outcomes.parquet').assign(anchor_at=anchor)
        tables.append(table)
        cohort = pd.read_parquet(folder/'cohort.parquet')
        candidate_tables.append(cohort.assign(anchor_at=anchor))
        indexed = cohort.set_index('user_id')
        matched_features.extend([indexed.loc[table[f'{arm}_user_id']].reset_index().assign(treated=value, anchor_at=anchor)
                                 for arm, value in (('treated', 1), ('control', 0))])
        print(json.dumps({'anchor_complete': name, 'pairs': len(table), 'purchase_treated': int(table.treated_purchase_2w.sum()),
                          'purchase_control': int(table.control_purchase_2w.sum()), 'max_smd': summary['matching']['max_abs_matched_smd']}), flush=True)
    pairs = pd.concat(tables, ignore_index=True)
    all_matched = pd.concat(matched_features, ignore_index=True)
    cohort = pd.concat(candidate_tables, ignore_index=True)
    clusters, graph = matched_user_components(pairs)
    pairs['bootstrap_component'] = clusters
    outcomes = {name: pair_summary(pairs, name, clusters=clusters) for name in ('purchase_2w', 'purchase_4w', 'active_2w', 'active_4w')}
    after = balance(all_matched)
    max_smd = max((abs(value) for value in after.values() if value is not None), default=None)
    supported = cohort.loc[cohort.supported_p1]
    matched_fraction = len(pairs) / int(supported.treated.sum()) if supported.treated.sum() else 0.
    primary = outcomes['purchase_2w']
    quality = {'matched_pairs_at_least100': len(pairs) >= 100, 'matched_treated_fraction_at_least0.25': matched_fraction >= .25,
               'all_matched_smd_available_and_at_most0.1': all(value is not None and abs(value) <= .1 for value in after.values()),
               'both_arms_at_least10_recorded_2w_purchasers': bool(primary and min(primary['treated_successes'], primary['control_successes']) >= 10),
               'at_least_two_connected_components': graph['components'] >= 2}
    summary = dict(summaries[str(ANCHOR.date())])
    summary.pop('anchor_at')
    summary['anchor_ats'] = [anchor.isoformat() for anchor in WEEKLY_ANCHORS]
    summary['unit'] = 'user-week; every fixed anchor retained, including repeated users'
    summary['per_anchor'] = {name: {'candidates': item['candidates'], 'matching': item['matching'], 'outcomes': item['outcomes'],
                                    'quality_gates': item['quality_gates'], 'source_audit': item['source_audit']}
                             for name, item in summaries.items()}
    summary['primary_single_anchor_sensitivity'] = summaries[str(ANCHOR.date())]['outcomes']
    summary['outcomes'], summary['quality_gates'] = outcomes, quality
    summary['usable_for_p1_scenario_target'] = all(quality.values())
    summary['matching'] = {'supported_treated': int(supported.treated.sum()), 'supported_controls': int(supported.treated.eq(0).sum()),
                           'pairs': len(pairs), 'effective_sample_size': len(pairs), 'matched_treated_fraction': matched_fraction,
                           'smd_before': balance(supported), 'smd_after': after, 'max_abs_matched_smd': max_smd,
                           'covariates': list(COVARIATES), 'rule': 'Separate propensity fit and no-replacement pairing within every fixed calendar anchor; users may repeat across anchors.',
                           'user_graph': graph}
    assignments = pd.read_parquet(assignments_path)
    assignments['user_id'] = assignments.user_id.astype(str)
    events = pd.read_parquet(prepared)
    events['user_id'] = events.user_id.astype(str)
    features = window_features(events, assignments[['user_id', 'cluster']], REFERENCE_AT).merge(
        assignments[['user_id', 'persona', 'split']], on='user_id', validate='one_to_one')
    features = features.join(classify(summary['reference'], features))
    reference_p1 = features.loc[features.persona.eq('P1') & features.split.eq('train') & features.supported_p1]
    both = np.column_stack([np.flatnonzero(all_matched.treated.eq(1)), np.flatnonzero(all_matched.treated.eq(0))])
    summary['cross_domain_reference_smd'] = {'before_matching': reference_comparison(reference_p1, supported),
                                           'after_matching': reference_comparison(reference_p1, all_matched, both)}
    summary['candidates'] = {str(arm): {'eligible_user_weeks': len(part), 'rms_supported_p1': int(part.rms_supported_p1.sum()),
                                       'supported_p1': int(part.supported_p1.sum())} for arm, part in cohort.groupby('treated')}
    summary['source_audit'] = {'per_anchor': {name: item['source_audit'] for name, item in summaries.items()},
                               'anchor_selection': 'Four fixed weekly anchors May01/08/15/22; none removed based on outcomes or precision gates.',
                               'outcome_interpretation': 'Observed record presence; global coverage does not verify individual capture.'}
    summary['broad_rms_sensitivity'] = {name: item['broad_rms_sensitivity'] for name, item in summaries.items()}
    summary['limitations'] = [*summary['limitations'],
        'Pooled counts are user-week observations, not distinct customers; connected-component bootstrap preserves repeated-user and matched-pair dependence.',
        'Calendar expansion is a fixed four-week design after the original May15 precision check; May15 remains reported without changing its result.']
    summary['provenance'] = {**summary['provenance'], 'analysis_code_sha256': file_sha(Path(__file__)),
                              'per_anchor_summary_sha256': {name: file_sha(output/name/'summary.json') for name in summaries}}
    cohort.to_parquet(output/'cohort.parquet', index=False)
    pairs.to_parquet(output/'matched_pair_outcomes.parquet', index=False)
    (output/'summary.json').write_text(json.dumps(summary, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    if primary:
        target = json.loads((output/str(ANCHOR.date())/'p1_target.json').read_text())
        target.update(purchase_probability_control=primary['matched_control_rate'], purchase_probability_receipt=primary['treated_rate'],
            return_probability_control=outcomes['active_2w']['matched_control_rate'], return_probability_receipt=outcomes['active_2w']['treated_rate'],
            return_uncertainty=outcomes['active_2w'], target_probabilities=list(primary['canonical_type_probabilities'].values()),
            matched_pairs=len(pairs), max_abs_matched_smd=max_smd, quality_gates=quality,
            usable_for_p1_scenario_target=summary['usable_for_p1_scenario_target'], matching=summary['matching'], uncertainty=primary,
            cross_domain_reference_smd=summary['cross_domain_reference_smd'],
            outcome={'anchor_ats': summary['anchor_ats'], 'weeks': 2, 'anchor_day_excluded': True,
                     'unit': 'user-week with connected-component bootstrap'},
            provenance={**target['provenance'], 'analysis_source_sha256': file_sha(Path(__file__))})
        (output/'p1_target.json').write_text(json.dumps(target, indent=2, ensure_ascii=False, allow_nan=False)+'\n')
    pd.DataFrame([{'persona': 'P1', 'outcome_weeks': weeks, 'canonical_type': key, 'probability': value,
                   'ci95_low': outcomes[f'purchase_{weeks}w']['canonical_type_ci95'][key][0],
                   'ci95_high': outcomes[f'purchase_{weeks}w']['canonical_type_ci95'][key][1]}
                  for weeks in (2, 4) if outcomes[f'purchase_{weeks}w']
                  for key, value in outcomes[f'purchase_{weeks}w']['canonical_type_probabilities'].items()]).to_csv(output/'canonical_type_proxies.csv', index=False)
    report = ['# 고정 네 주차에서 관측한 탐색 P1 반응', '',
              '2016-05-01·08·15·22를 모두 포함했다. 각 주차에서 같은 고정 P1 참조·사전 미구매 호환성·1:1 매칭을 적용했다. 결과에 따라 주차를 제외하지 않았다.', '',
              '| 기준일 | 쌍 | 수령 구매 | 미수령 구매 | 구매율 차이 |', '|---|---:|---:|---:|---:|']
    for name, item in summaries.items():
        result = item['outcomes']['purchase_2w']
        if result:
            report.append(f"| {name} | {result['pairs']} | {result['treated_successes']} | {result['control_successes']} | {result['difference']*100:+.2f}%p |")
    if primary:
        lo, hi = primary['difference_ci95']
        report += ['', f"합계 {len(pairs)} user-week 쌍: 수령 {primary['treated_rate']:.2%}, 미수령 {primary['matched_control_rate']:.2%}, 차이 {primary['difference']*100:+.2f}%p (연결성분 bootstrap 95% CI [{lo*100:+.2f}, {hi*100:+.2f}]%p).",
                   f"고유 사용자는 {graph['unique_users']}명이며, 연결성분 {graph['components']}개 중 가장 큰 성분은 {graph['max_component_pairs']}쌍/{graph['max_component_users']}명이다. 같은 사용자가 여러 주차에 등장하는 의존성을 bootstrap에 유지했다.",
                   f"최대 처치·대조 SMD {max_smd}; 정한 품질 기준 충족: {all(quality.values())}."]
    heldout = summary['reference']['coverage']['user_holdout']['personas']['P1']
    all_p1 = len(assignments.loc[assignments.persona.eq('P1') & assignments.split.eq('user_holdout')])
    report += ['', f"지원 참조는 활성 학습 P1 1,831명 중 1,191명이며 모두 사전 미구매자다. 별도 고객 보류군에서 활성 P1 {heldout['users']}명 중 {heldout['supported_p1']}명({heldout['supported_p1_fraction']:.1%})이며, 전체 P1 {all_p1}명 대비 {heldout['supported_p1']/all_p1:.1%}다. 이는 부분 대응이며 Tianchi 분류 정확도나 나머지 P1의 반응을 식별하지 않는다.",
               '이후 쿠폰 수령을 제거하지 않았고, 원천에는 고객별 관측 중단 정보가 없다. 단일 쿠폰의 인과효과로 해석하지 않는다. 도메인 간 잔여 SMD와 주차별 추정·불확실성은 summary.json에 보존했다.', '',
               '[원본 paper.pdf](/Users/kimdaewon/Desktop/캡스톤디자인/paper.pdf) §3.2에서 제외한 P1을 확장한 관측 분석이다. §3.4의 사전 구매 여부를 맞춘 매칭·2주 구매율과 식 (3)의 독립 잠재 결과 결합을 사용했다.', '',
               '근거: [summary.json](summary.json), [쌍별 결과](matched_pair_outcomes.parquet), [타깃과 불확실성](p1_target.json), [canonical 비율](canonical_type_proxies.csv).']
    (output/'report.md').write_text('\n'.join(report)+'\n')
    print(json.dumps({'pooled_matching': summary['matching'], 'pooled_outcomes': outcomes, 'quality_gates': quality}, ensure_ascii=False), flush=True)
    return summary


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ('source', 'prepared', 'assignments', 'manifest', 'output'):
        parser.add_argument('--'+name, type=Path, required=True)
    parser.add_argument('--reuse-cohort', type=Path, help='Reuse a SHA-bound prior execution cohort; refit phenotype support and matching.')
    parser.add_argument('--pooled-weekly', action='store_true', help='Use all four fixed weekly anchors; reuse applies only to May15.')
    args = parser.parse_args()
    (investigate_pooled if args.pooled_weekly else investigate)(
        args.source, args.prepared, args.assignments, args.manifest, args.output, reuse_cohort=args.reuse_cohort)
