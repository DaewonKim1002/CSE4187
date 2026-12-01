import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from test_v4_features_sqlite import dataset, T0
from simulate.v4.data.loader import load_tables
from simulate.v4.weekly_features import WEEKLY_FEATURES


PATH = Path(__file__).parents[1]/'scripts/check_population_features.py'
SPEC = importlib.util.spec_from_file_location('population_feature_comparison', PATH)
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


@pytest.mark.parametrize('offset', [0, 1])
def test_all39_equal_on_same_raw_clock_with_future_exclusion(dataset, offset):
    tables = load_tables(dataset)
    tables['_metadata'].update(time_spec='weekly_104w_v1', cart_expiry_weeks=4)
    public, report = v.compare_common_clock(tables, T0+pd.Timedelta(nanoseconds=offset))
    assert report['passed'] and report['customers'] == 2
    assert report['strict_future_exclusion'] and report['integer_raw_cart_equal']
    assert list(public.loc[:, list(WEEKLY_FEATURES)]) == list(WEEKLY_FEATURES)
    assert np.isnan(public.loc[public.customer_id.eq('v'), 'purchase_recency_weeks']).all()


def test_no_silent_missing_imputation_or_predictor_reordering():
    with pytest.raises(ValueError, match='missing-value'):
        v.assert_equal([np.nan, 1], [0, 1], 'sameclock')
    with pytest.raises(ValueError, match='numeric'):
        v.assert_equal([1, 2], [2, 1], 'sameclock')


def test_materialized_parquet_sqlite_and_existing_consumer_equal_raw39(dataset, tmp_path, monkeypatch):
    from simulate.v4 import storage
    from simulate.v4.features import build_features
    tables = load_tables(dataset)
    tables['_metadata'].update(time_spec='weekly_104w_v1', cart_expiry_weeks=4,
        model_sha256='a'*64, outcome_window_days=28, eligibility_window_days=28)
    keys = build_features(tables, as_of_at=T0)[['customer_id', 'as_of_at', 'snapshot_id']]
    tables['labels'] = keys.assign(outcome_end_at=T0+pd.Timedelta(weeks=4), churn=1,
        definition_id='future_no_session_28d_active28d', outcome_window_days=28,
        eligibility_window_days=28, is_censored=False,
        observation_end_at=pd.Timestamp(tables['_metadata']['observation_end_at']), policy_id='unit-fixture')
    monkeypatch.setattr(v, 'load_tables', lambda _: tables)
    monkeypatch.setattr(storage, 'load_tables', lambda _: tables)
    result = v.verify_exports_from_raw({'candidate_run': str(dataset), 'feature_output': str(tmp_path/'features')},
        tables['_metadata'], expected_customers=2)
    assert result['passed'] and result['predictor_count'] == 39 and result['feature_rows'] == 2
    assert result['sqlite_and_existing_consumer_verified']
