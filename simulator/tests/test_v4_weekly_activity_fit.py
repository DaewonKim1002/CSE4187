import numpy as np
import pandas as pd

from simulate.v4.irl import fit_joint_latent_shopping as joint
from simulate.v4.irl.fit_weekly_activity import fit_offsets, preclock_posteriors, return_map_moments


def test_actor_weights_wait_for_complete_past_sessions_and_ignore_future_evidence():
    at = pd.Timestamp('2020-01-01', tz='UTC')
    records = pd.DataFrame({'user_id': ['u'] * 3, 'known_at': [at, at + pd.Timedelta(days=1), at + pd.Timedelta(days=3)],
                             'state': 0, 'action': [0, 3, 0]})
    panel = pd.DataFrame({'user_id': ['u'] * 3, 'at': [at, at + pd.Timedelta(days=1), at + pd.Timedelta(days=2)]})
    policies = np.array([[[.9, 0., 0., .1, 0.]], [[.1, 0., 0., .9, 0.]]])
    actual = preclock_posteriors(records, panel, policies, [.5, .5])
    np.testing.assert_allclose(actual, [[.5, .5], [.9, .1], [.5, .5]])
    records.loc[2, 'action'] = 3
    np.testing.assert_array_equal(preclock_posteriors(records, panel, policies, [.5, .5]), actual)


def test_return_only_head_and_map_have_finite_source_fitted_variance_and_sparse_fallback():
    panel = pd.DataFrame({'user_id': ['a', 'a', 'b', 'b'], 'base_logit': 0., 'label': [0, 0, 1, 1]})
    posterior = np.array([[1., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 1., 0.]])
    offsets, fit = fit_offsets(panel, posterior)
    assert offsets[0] < -1. and offsets[1] > 1. and abs(offsets[2]) < 1e-8
    means, variances, report = return_map_moments(panel, posterior, offsets)
    assert np.isfinite(means).all() and (variances >= .0004).all()
    assert report['supported_return_components'] == [True, True, False]
    assert means[2] == offsets[2] and variances[2] == .0004


def test_four_week_activity_panel_keeps_an_explicit_complete_cutoff_holdout(monkeypatch):
    rows = pd.DataFrame({'user_id': ['u'] * 3, 'session': [1, 2, 3], 'event_type': 'view', 'price_minor': 100,
                         'at': pd.to_datetime(['2019-10-01', '2020-01-30', '2020-02-29'], utc=True)})
    model = {'schema_version': 2, 'horizon_weeks': 4, 'horizon_days': 28,
             'validation': {'temporal_cutoff': '2020-01-29T00:00:00+00:00'}}
    monkeypatch.setattr(joint, 'return_probability', lambda *_: .5)
    panel, audit = joint.build_activity_panel(rows, model)
    at = pd.Timestamp('2020-01-29', tz='UTC')
    test = panel.loc[panel['at'].eq(at)]
    assert len(test) == 1 and test.iloc[0].target_at == at + pd.Timedelta(weeks=4)
    assert test.iloc[0].label == 1
    assert (panel.target_at - panel['at']).eq(pd.Timedelta(weeks=4)).all()
    assert 'active4w' in panel and 'active30d' not in panel
    assert audit['horizon_weeks'] == 4 and audit['horizon_days'] == 28
