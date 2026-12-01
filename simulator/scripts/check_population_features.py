"""Compare offline KIT39 with Main's real feature entry point on identical raw prefixes.

Consumes an existing final1000 dataset. No environment reset, cohort generation,
source fitting or target labels enter the comparison.
"""
import hashlib
import json
from pathlib import Path
import sqlite3
from types import SimpleNamespace

import numpy as np
import pandas as pd

from simulate.v4.data.loader import load_tables
from simulate.v4.features import build_features
from simulate.v4.simulator.main_campaign import MainCampaignEnv
from simulate.v4.simulator.raw_store import cart_at
from simulate.v4.time_spec import WEEKLY_FEATURE_VERSION, feature_window_days, is_weekly
from simulate.v4.weekly_features import WEEKLY_FEATURES, legacy_model_feature_frame, LEGACY_FEATURES
from simulate.v4.simulator.online_features import observed_model_snapshot


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def assert_equal(left, right, name):
    left, right = np.asarray(left, float), np.asarray(right, float)
    if left.shape != right.shape or not np.array_equal(np.isnan(left), np.isnan(right)):
        raise ValueError(name + ': shape or missing-value masks differ')
    if np.isinf(left).any() or np.isinf(right).any() or not np.allclose(left, right, rtol=0, atol=1e-10, equal_nan=True):
        raise ValueError(name + ': numeric KIT39 values differ')


def customer_tables(tables, uid):
    result = {'_metadata': tables['_metadata'], 'products': tables['products']}
    for name in ('customers', 'events', 'sessions', 'coupons'):
        result[name] = tables[name].loc[tables[name].customer_id.eq(uid)]
    result['orders'] = tables['orders'].loc[tables['orders'].purchase_event_id.isin(result['events'].event_id)]
    result['order_items'] = tables['order_items'].loc[tables['order_items'].order_id.isin(result['orders'].order_id)]
    if 'session_diagnostics' in tables:
        result['session_diagnostics'] = tables['session_diagnostics'].loc[tables['session_diagnostics'].customer_id.eq(uid)]
    return result


def strict_prefix(tables, clock):
    result = dict(tables)
    result['events'] = tables['events'].loc[pd.to_datetime(tables['events'].event_at, utc=True).lt(clock)]
    result['sessions'] = tables['sessions'].loc[pd.to_datetime(tables['sessions'].started_at, utc=True).lt(clock)]
    result['coupons'] = tables['coupons'].loc[pd.to_datetime(tables['coupons'].sent_at, utc=True).lt(clock)]
    result['orders'] = tables['orders'].loc[tables['orders'].purchase_event_id.isin(result['events'].event_id)]
    result['order_items'] = tables['order_items'].loc[tables['order_items'].order_id.isin(result['orders'].order_id)]
    return result


def main_values(tables, clock, prices):
    records = {name: value.to_dict('records') if isinstance(value, pd.DataFrame) else value for name, value in tables.items()}
    # Call Main's actual entry point without constructing/resetting a world.
    view = SimpleNamespace(feature_builder=None, records=records, now=clock, product_prices=prices)
    return MainCampaignEnv._features(view)


def compare_common_clock(tables, clock, offline_features=None):
    clock = pd.Timestamp(clock)
    if clock.tzinfo is None or not is_weekly(tables['_metadata']) or feature_window_days(tables['_metadata']) != (28, 56, 91):
        raise ValueError('comparison requires an aware common clock and actual4/8/13-week feature windows')
    offline = (build_features(tables, as_of_at=clock) if offline_features is None else offline_features).set_index('customer_id')
    ids = tables['customers'].customer_id.tolist()
    if len(set(ids)) != len(ids) or set(offline.index) != set(ids):
        raise ValueError('offline feature customer keys differ from raw customers')
    prices = tables['products'].set_index('product_id').unit_price_minor.to_dict()
    legacy = legacy_model_feature_frame(offline)
    online = []
    for uid in ids:
        local = customer_tables(tables, uid)
        actual = main_values(local, clock, prices)
        prefix = main_values(strict_prefix(local, clock), clock, prices)
        expected = offline.loc[uid, list(WEEKLY_FEATURES)].to_numpy(float)
        assert_equal(expected, actual, 'offline/Main ' + str(uid))
        assert_equal(actual, prefix, 'future exclusion ' + str(uid))
        records = {name: value.to_dict('records') if isinstance(value, pd.DataFrame) else value for name, value in local.items()}
        model_units = observed_model_snapshot(records, clock, product_prices=prices)
        assert_equal(legacy.loc[uid, list(LEGACY_FEATURES)], model_units, 'explicit weekly/model conversion ' + str(uid))
        cart = cart_at(local, uid, clock)
        if any(type(value) is not int or value <= 0 for value in cart.values()):
            raise ValueError('raw cart replay did not preserve positive integer stock')
        for column, value in (('cart_qty_current', sum(cart.values())), ('cart_sku_current', len(cart)),
                              ('cart_gross_value_current', sum(quantity * prices[pid] for pid, quantity in cart.items()))):
            if not np.isclose(offline.loc[uid, column], value, rtol=0, atol=0):
                raise ValueError('KIT39 cart does not match integer raw replay: ' + column)
        online.append(actual)
    matrix = np.asarray(online)
    public = offline.loc[ids, ['as_of_at', 'snapshot_id', 'reference_week', *WEEKLY_FEATURES]].reset_index()
    if len(WEEKLY_FEATURES) != 39 or np.isinf(matrix).any():
        raise ValueError('public KIT39 order/count/finite-value contract changed')
    return public, {'passed': True, 'customers': len(ids), 'clock': clock.isoformat(),
        'feature_names': list(WEEKLY_FEATURES), 'feature_version': WEEKLY_FEATURE_VERSION,
        'windows_weeks': [4, 8, 13], 'units': 'weeks', 'atol': 1e-10, 'rtol': 0,
        'all39_offline_main_equal': True, 'missing_masks_equal': True,
        'strict_future_exclusion': True, 'integer_raw_cart_equal': True,
        'explicit_legacy_model_conversion_equal': True,
        'missing_counts': dict(zip(WEEKLY_FEATURES, np.isnan(matrix).sum(axis=0).astype(int).tolist()))}


def verify_exports_from_raw(inputs, metadata, *, expected_customers=1000):
    from simulate.v4.storage import materialize_features, FEATURE_KEYS
    from simulate.v4.data.loader import load_retention_inputs
    directory = Path(inputs['candidate_run'])
    tables = load_tables(directory)
    if len(tables['customers']) != expected_customers or tables['_metadata']['raw_database_sha256'] != metadata['raw_database_sha256']:
        raise ValueError('feature comparison must reuse the exact final1000 raw dataset')
    output = Path(inputs['feature_output'])
    manifest = materialize_features(directory, output, as_of_at=pd.Timestamp(metadata['as_of_at']))
    path = output / 'feature_store.parquet'
    exported = pd.read_parquet(path)
    if set(exported) != set(FEATURE_KEYS) | set(WEEKLY_FEATURES) or manifest['predictors'] != list(WEEKLY_FEATURES):
        raise ValueError('feature export contains a changed predictor order or forbidden extra columns')
    public, report = compare_common_clock(tables, pd.Timestamp(metadata['as_of_at']), exported)
    loaded = exported.set_index('customer_id').loc[public.customer_id]
    assert_equal(public[list(WEEKLY_FEATURES)], loaded[list(WEEKLY_FEATURES)], 'feature export reload')
    with sqlite3.connect(f'file:{output / "features.sqlite"}?mode=ro', uri=True) as connection:
        sql = pd.read_sql_query('SELECT * FROM features', connection).set_index('customer_id').loc[public.customer_id]
        registry = [row[0] for row in connection.execute('SELECT feature_name FROM feature_registry ORDER BY ordinal')]
        if registry != list(WEEKLY_FEATURES) or connection.execute('PRAGMA integrity_check').fetchone()[0] != 'ok':
            raise ValueError('feature SQLite registry/order/integrity changed')
    assert_equal(public[list(WEEKLY_FEATURES)], sql[list(WEEKLY_FEATURES)], 'feature SQLite reload')
    keys, learner, labels = load_retention_inputs(output)
    if len(keys) != expected_customers or list(learner) != list(WEEKLY_FEATURES) or len(labels) != expected_customers:
        raise ValueError('existing retention consumer did not load the same mature1000KIT39 rows')
    assert_equal(public.set_index('customer_id').loc[keys.customer_id, list(WEEKLY_FEATURES)], learner, 'existing consumer reload')
    report.update(raw_database_sha256=metadata['raw_database_sha256'],
                  dataset_id=metadata['dataset_id'], source_helper_sha256=sha(__file__),
                  feature_rows=len(public), predictor_count=39, file_sha256=manifest['file_sha256'],
                  feature_manifest_sha256=sha(output / 'manifest.json'), sqlite_and_existing_consumer_verified=True,
                  scope='same raw history/common clock; Main._features called without reset or new customers')
    (output / 'comparison_report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    return report
