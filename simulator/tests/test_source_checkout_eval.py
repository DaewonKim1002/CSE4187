"""Checkout inference respects the runtime pool, repeated users, and tied clocks."""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location('checkout_eval', Path(__file__).parents[1]/'scripts/source_checkout_eval.py')
v = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v)


def test_fixed_bins_and_zero_between_covariance_give_independent_pool():
    from simulate.v4.irl.fit_checkout_spending import TYPE
    np.testing.assert_array_equal(v.joint_class([1, 2, 3, 5, 9, 17], [1, 100, 250, 500, 1000, 10000]), [0, 9, 18, 27, 36, 47])
    model = {'schema_version': 1, 'type': TYPE, 'mean': [1., 5.],
             'between_covariance': np.zeros((2, 2)).tolist(), 'within_covariance': np.eye(2).tolist()}
    prior, law, baseline = v.conditional_pool(model, [[1, 1, 100, 3], [3, 2, 500, 1]])
    np.testing.assert_allclose(law, np.tile(baseline, (81, 1)), rtol=0, atol=1e-14)
    assert prior.sum() == pytest.approx(1.)


def test_tied_targets_share_prior_and_past_updates_predict_repeat_prices():
    a, b = 1, 11
    law = np.zeros((2, 48));law[0, [a,b]] = [.9,.1];law[1,[a,b]] = [.1,.9]
    baseline = np.zeros(48);baseline[[a,b]] = .5
    rows = pd.DataFrame({'user_id':['a','a','b','b'], 'episode_id':[1,2,3,4],
        'at':pd.to_datetime(['2020-01-01','2020-01-02']*2, utc=True), 'unit_count':[1,1,2,2],
        'unit_mean_price_minor':[100,100,500,500], 'catalog_supported':True})
    result = v.predictive_scores(rows, np.array([.5,.5]), law, baseline)
    assert result['passed'] and result['scored_users']==2 and result['scored_checkouts']==2
    assert result['difference'] < 0
    rows['at'] = pd.Timestamp('2020-01-01', tz='UTC')
    with pytest.raises(ValueError, match='no supported'):
        v.predictive_scores(rows, np.array([.5,.5]), law, baseline)
