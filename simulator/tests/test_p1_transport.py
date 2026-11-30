import numpy as np
import pandas as pd
import pytest

from analysis.uplift.p1_transport import (
    FEATURES, REFERENCE_AT, WEEKLY_ANCHORS, _smd, classify, fit_reference,
    matched_user_components, pair_summary, source_cohort, window_features,
)


def test_four_week_features_keep_one_event_and_exclude_anchor_future_and_old_events():
    at = REFERENCE_AT
    frame = pd.DataFrame({'user_id': ['a'] * 5 + ['b'],
        'at': [at - pd.Timedelta(weeks=5), at - pd.Timedelta(weeks=4), at - pd.Timedelta(weeks=3),
               at, at + pd.Timedelta(weeks=1), at - pd.Timedelta(days=1)],
        'action': ['purchase', 'view', 'view', 'purchase', 'purchase', 'view']})
    features = window_features(frame, pd.DataFrame({'user_id': ['a', 'b'], 'cluster': 0}), at).set_index('user_id')
    assert features.loc['a', 'purchase_share'] == 0
    assert features.loc['a', 'log_total_events'] == np.log1p(2)
    np.testing.assert_allclose(features.loc['a', 'log_median_gap_weeks'], np.log1p(1), rtol=0, atol=1e-15)
    assert features.loc['b', 'log_total_events'] == np.log1p(1)
    assert 'log_median_gap' not in features


def test_reference_uses_train_only_and_reports_heldout_recovery():
    assignments, events = [], []
    for role, count, purchase in [('P1', 1, False), ('P3', 8, False), ('P0', 4, True), ('P2', 12, True)]:
        for split in ('train', 'user_holdout'):
            uid = role + split
            assignments.append({'user_id': uid, 'cluster': int(role[1]), 'persona': role, 'split': split})
            for index in range(count):
                events.append({'user_id': uid, 'at': REFERENCE_AT - pd.Timedelta(days=index + 1),
                               'action': 'purchase' if purchase and index % 2 == 0 else 'view'})
    frame, labels = pd.DataFrame(events), pd.DataFrame(assignments)
    expected = fit_reference(frame, labels)
    changed = frame.copy()
    changed.loc[changed.user_id.str.contains('user_holdout'), 'action'] = 'purchase'
    actual = fit_reference(changed, labels)
    for key in ('center', 'scale', 'centroids', 'p1_radius'):
        assert actual[key] == expected[key]
    assert expected['coverage']['user_holdout']['personas']['P1']['supported_p1'] == 1
    one = window_features(frame, labels, REFERENCE_AT)
    result = classify(expected, one)
    assert result.supported_p1.sum() == 2
    assert set(FEATURES) <= set(one)


def test_pair_bootstrap_and_maxentropy_use_the_same_pairs_reproducibly():
    pairs = pd.DataFrame({'treated_purchase_2w': [1, 0, 1, 0], 'control_purchase_2w': [0, 0, 1, 0]})
    actual = pair_summary(pairs, 'purchase_2w', bootstrap_replicates=100)
    assert actual == pair_summary(pairs, 'purchase_2w', bootstrap_replicates=100)
    assert actual['treated_rate'] == .5 and actual['matched_control_rate'] == .25
    assert actual['difference'] == .25
    assert actual['canonical_type_probabilities'] == {
        'sure_thing': .125, 'persuadable': .375, 'sleeping_dog': .125, 'lost_cause': .375}
    assert sum(actual['canonical_type_probabilities'].values()) == 1
    assert pair_summary(pairs.iloc[:0], 'purchase_2w') is None


@pytest.mark.parametrize('missing', [pd.NA, np.nan, np.inf, -np.inf])
@pytest.mark.parametrize('arm', ['treated', 'control'])
def test_incomplete_paired_followup_has_no_estimate_instead_of_a_false_zero(missing, arm):
    pairs = pd.DataFrame({'treated_purchase_2w': [1, 0], 'control_purchase_2w': [0, 0]}, dtype=object)
    pairs.loc[0, f'{arm}_purchase_2w'] = missing
    assert pair_summary(pairs, 'purchase_2w', bootstrap_replicates=10) is None


def test_rms_match_cannot_add_prior_buyers_absent_from_supported_p1_reference():
    frame = pd.DataFrame(np.zeros((2, len(FEATURES))), columns=FEATURES)
    frame.loc[1, 'purchase_share'] = 1.
    reference = {'center': [0.] * len(FEATURES), 'scale': [1.] * len(FEATURES),
                 'centroids': [[0.] * len(FEATURES), [5.] * len(FEATURES)],
                 'personas': ['P1', 'P0'], 'p1_radius': 1.,
                 'purchase_history_support': {'allowed_pre_purchase_any': [0]}}
    result = classify(reference, frame)
    assert result.rms_supported_p1.tolist() == [True, True]
    assert result.supported_p1.tolist() == [True, False]


def test_identical_constant_features_do_not_turn_roundoff_into_large_smd():
    assert _smd(np.full(179, np.log(2)), np.full(1191, np.log(2))) == 0.
    assert _smd(np.ones(179), np.zeros(1191)) is None


def test_repeated_users_and_indirect_links_stay_in_one_bootstrap_component():
    pairs = pd.DataFrame({'treated_user_id': [1, 3, 2, 5], 'control_user_id': [2, 4, 3, 6],
                          'treated_purchase_2w': [1, 1, 0, 0], 'control_purchase_2w': [0, 0, 0, 1]})
    clusters, graph = matched_user_components(pairs)
    assert clusters[0] == clusters[1] == clusters[2] and clusters[3] != clusters[0]
    assert graph['components'] == 2 and graph['unique_users'] == 6
    assert graph['max_component_pairs'] == 3 and graph['max_component_users'] == 4
    actual = pair_summary(pairs, 'purchase_2w', clusters=clusters, bootstrap_replicates=100)
    assert actual == pair_summary(pairs, 'purchase_2w', clusters=clusters, bootstrap_replicates=100)
    assert actual['treated_rate'] == .5 and actual['matched_control_rate'] == .25
    assert actual['difference_ci95'] == [-1., 2 / 3]
    assert pair_summary(pairs.iloc[:3], 'purchase_2w', clusters=clusters[:3], bootstrap_replicates=10) is None
    assert [str(at.date()) for at in WEEKLY_ANCHORS] == ['2016-05-01', '2016-05-08', '2016-05-15', '2016-05-22']


def test_right_censored_receipt_window_stays_missing_while_purchase_followup_is_available(tmp_path):
    source = tmp_path / 'online.csv'
    pd.DataFrame([
        [100, 0, '20160401', None], [100, 1, '20160401', None],
        [1, 0, '20160424', None], [1, 2, None, '20160522'],
        [1, 1, '20160610', None], [100, 0, '20160630', None],
        [100, 1, '20160630', None], [100, 2, None, '20160615'],
    ], columns=['User_id', 'Action', 'Date', 'Date_received']).to_csv(source, index=False)
    reference = {'center': [0.] * len(FEATURES), 'scale': [1.] * len(FEATURES),
                 'centroids': [[0.] * len(FEATURES), [5.] * len(FEATURES)],
                 'personas': ['P1', 'P0'], 'p1_radius': 10.,
                 'purchase_history_support': {'allowed_pre_purchase_any': [0]}}
    cohort, audit = source_cohort(source, reference, anchor=WEEKLY_ANCHORS[-1])
    assert len(cohort) == 1
    assert cohort.iloc[0].purchase_2w == 0 and cohort.iloc[0].purchase_4w == 1
    assert cohort.later_receipts_2w.notna().all() and cohort.later_receipts_4w.isna().all()
    assert audit['followup']['4']['global_behavior_window_available']
    assert not audit['followup']['4']['later_receipt_window_available']
