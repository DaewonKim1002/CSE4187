import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest


SCRIPTS = Path(__file__).parents[1]/'scripts'


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS/(name+'.py'))
    result = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(result)
    return result


v = load('validate_population_integration')
memory = load('validate_visit_memory')


def trace(intent=0, price=0, held=False):
    return {'intent': {'probabilities48': np.eye(48)[intent].tolist(), 'chosen_class': intent},
            'first_unit_price_probabilities': np.eye(8)[price].tolist(), 'first_unit_price_class': price,
            'first_unit_held_probability': float(held), 'first_unit_was_held': held}


def test_checkout_family_preserves_impossible_cells_and_rejects_impossible_draw():
    traces = [trace(), trace(47, 7, True)]
    report = v.checkout_cells(traces, memory.poisson_binomial)
    assert report['passed'] and len(report['cells']) == 57
    traces[0]['intent']['chosen_class'] = 1
    report = v.checkout_cells(traces, memory.poisson_binomial)
    assert not report['passed'] and not report['cells'][1]['passed']


@pytest.mark.parametrize('value', [float('nan'), -1e-6, 1.1])
def test_checkout_probabilities_cannot_be_clipped_or_imputed(value):
    row = trace()
    row['first_unit_held_probability'] = value
    with pytest.raises(ValueError, match='normalized'):
        v.checkout_cells([row], memory.poisson_binomial)


def test_source_scores_cluster_repeated_observations_by_customer():
    # One heavy source customer must have the same total score weight as one
    # sparse customer; a receipt-row bootstrap would give a different estimate.
    rows = pd.DataFrame({'user_id': ['a']*10+['b'], 'metric': 'purchase', 'observed': [1]*10+[0],
        'probability': [.8]*10+[.1], 'baseline_probability': .5, 'weight': [3]*10+[1]})
    result = v.source_score_rows(rows, replicates=200, seed=109)
    score = result['metrics']['purchase']
    assert result['passed'] and score['users'] == 2
    assert score['candidate_nll'] == pytest.approx((-np.log(.8)-np.log(.9))/2)
    assert score['candidate_brier'] == pytest.approx((.2**2+.1**2)/2)
    assert result == v.source_score_rows(rows, replicates=200, seed=109)
    assert json.loads(json.dumps(result)) == result


def test_source_scoring_rejects_zero_likelihood_instead_of_epsilon():
    rows = pd.DataFrame({'user_id': ['u'], 'metric': ['return'], 'observed': [1],
        'probability': [0.], 'baseline_probability': [.5], 'weight': [1.]})
    with pytest.raises(ValueError, match='zero observed-target'):
        v.source_score_rows(rows, replicates=100, seed=1)


def test_count_likelihood_equals_actual_binary_records_and_rejects_fractional_labels():
    counts = pd.DataFrame({'user_id': ['a', 'b'], 'metric': 'purchase', 'purchases': [3, 1], 'clicks': [2, 5],
        'probability': [.6, .2], 'baseline_probability': .5, 'weight': [1., 2.]})
    records = []
    for row in counts.itertuples():
        for observed in [1]*row.purchases+[0]*row.clicks:
            records.append({'user_id': row.user_id, 'metric': row.metric, 'observed': observed,
                'probability': row.probability, 'baseline_probability': row.baseline_probability, 'weight': row.weight})
    a = v.source_score_rows(counts, replicates=100, seed=1)['metrics']['purchase']
    b = v.source_score_rows(pd.DataFrame(records), replicates=100, seed=1)['metrics']['purchase']
    for name in ('candidate_nll', 'baseline_nll', 'candidate_brier', 'baseline_brier', 'delta_nll'):
        assert a[name] == pytest.approx(b[name], abs=1e-14)
    np.testing.assert_allclose(a['delta_nll_ci95'], b['delta_nll_ci95'], rtol=0, atol=1e-14)
    counts['purchases'] = counts.purchases.astype(float)
    counts.loc[0, 'purchases'] = .6
    with pytest.raises(ValueError, match='integer action'):
        v.source_score_rows(counts, replicates=100, seed=1)


def test_evidence_manifest_checks_actual_bytes(tmp_path):
    evidence = tmp_path/'raw.json'
    evidence.write_text('{"value":1}')
    manifest = tmp_path/'manifest.json'
    manifest.write_text(json.dumps({'file_sha256': {'raw.json': v.shared().sha(evidence)}}))
    assert str(evidence.resolve()) in v.bound_manifest(manifest)
    evidence.write_text('{"value":2}')
    with pytest.raises(ValueError, match='evidence bytes changed'):
        v.bound_manifest(manifest)


def test_generation_output_and_world_are_independently_bound(tmp_path):
    directory = tmp_path/'final1000'
    directory.mkdir()
    (directory/'manifest.json').write_text('{}')
    (directory/'raw.sqlite').write_bytes(b'fixture')
    world = {'runtime': 'frozen'}
    run = {'code_assets_sha256': world, 'unchanged_during_run': True, 'returncode': 0,
           'output_manifest_sha256': v.shared().sha(directory/'manifest.json'),
           'raw_database_sha256': v.shared().sha(directory/'raw.sqlite')}
    directory.with_suffix('.run.json').write_text(json.dumps(run))
    at = pd.Timestamp('2024-01-01T00:00:00Z')
    metadata = {'seed': 1042, 'generation_time_spec': 'native_4w_v1', 'generation_window_days': 28,
                'as_of_at': str(at), 'observation_start_at': str(at-pd.Timedelta(weeks=52)),
                'observation_end_at': str(at+pd.Timedelta(weeks=52))}
    assert v.verify_generation({'candidate_run': str(directory)}, metadata, world)['passed']
    (directory/'raw.sqlite').write_bytes(b'changed')
    with pytest.raises(ValueError, match='exact world/output'):
        v.verify_generation({'candidate_run': str(directory)}, metadata, world)


def test_test_stamp_requires_exact_world_targets_and_non_skipped_junit(tmp_path, monkeypatch):
    inputs = {'required_pytest_targets': ['tests/test_fixture.py']}
    frozen = {'world': {'code': 'frozen'}}
    (tmp_path/'freeze.json').write_text(json.dumps(frozen))
    monkeypatch.setattr(v, 'snapshot', lambda *args: frozen)
    junit = tmp_path/'final.tests.xml'
    junit.write_text('<testsuites><testsuite><testcase name="real_contract"/></testsuite></testsuites>')
    exact = {'passed': True, 'testcases': 1, 'junit_sha256': v.shared().sha(junit),
        'command': [sys.executable, '-m', 'pytest', *inputs['required_pytest_targets'], '-q', '--junitxml', str(junit)]}
    stamp = {'freeze_sha256': v.shared().sha(tmp_path/'freeze.json'), 'exact_tests': exact}
    (tmp_path/'tests.passed.json').write_text(json.dumps(stamp))
    assert v.verify_test_stamp(inputs, None, None, tmp_path)['passed']
    junit.write_text('<testsuites><testsuite><testcase><skipped/></testcase></testsuite></testsuites>')
    exact['junit_sha256'] = v.shared().sha(junit)
    (tmp_path/'tests.passed.json').write_text(json.dumps(stamp))
    with pytest.raises(ValueError, match='skipped'):
        v.verify_test_stamp(inputs, None, None, tmp_path)
    monkeypatch.setattr(v, 'snapshot', lambda *args: {'world': {'code': 'changed'}})
    with pytest.raises(ValueError, match='world'):
        v.verify_test_stamp(inputs, None, None, tmp_path)


def test_all_order_lines_keep_source_quantity_support_not_only_first_trace():
    lines = pd.DataFrame({'quantity': [1., 2., 1.]})
    assert v.line_quantity_contract(lines)['maximum_quantity'] == 2
    for unsupported in (3, 10, 1.5, 0):
        lines.loc[2, 'quantity'] = unsupported
        with pytest.raises(ValueError, match='every actual order line'):
            v.line_quantity_contract(lines)
