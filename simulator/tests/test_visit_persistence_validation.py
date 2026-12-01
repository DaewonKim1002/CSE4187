"""The frozen validation contract must fail honestly and use the real count law."""
import hashlib
import importlib.util
import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import wasserstein_distance

PATH = Path(__file__).parents[1] / 'scripts/validate_visit_persistence.py'
SPEC = importlib.util.spec_from_file_location('visit_validation', PATH)
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


def bank(counts, frequencies):
    return {'offsets_seconds': [list(range(count)) for count in counts], 'frequencies': frequencies,
            'observed_windows': sum(frequencies)}


def protocol():
    return {'source_training_cutoff_at': '2020-01-29T00:00:00+00:00',
            'generation_validation': {'bootstrap_replicates': 100, 'bootstrap_seed': 42,
                                      'pairing': 'separate regenerated customers'}}


def heldout_ids():
    return [str(i) for i in range(100) if hashlib.sha256(f'42:{i}'.encode()).digest()[0] >= 205][:2]


def test_exact_declared_count_classes_and_no_unknown_as_zero():
    assert [v.count_class(x) for x in (0, 1, 2, 3, 4, 5, 8, 9, 16, 17, 999)] == [0, 1, 2, 3, 3, 4, 4, 5, 5, 6, 6]
    assert [v.count_class(x, positive=True) for x in (1, 2, 3, 8, 16, 17)] == [0, 1, 2, 3, 4, 5]
    for value in (None, True, -1, .5, 1.):
        with pytest.raises(ValueError):
            v.integer_count(value)
    with pytest.raises(ValueError, match='inactive'):
        v.count_class(0, positive=True)


def test_same_alpha_one_binary_ablation_and_probability_normalization():
    model = {'regular_pool': bank([1, 3], [2, 2]), 'regular_stratum_banks': {'1': bank([1], [1])}}
    expected = np.array([.75, 0, .25, 0, 0, 0])
    np.testing.assert_array_equal(v.ablation_pmf(model, 4), expected)
    np.testing.assert_array_equal(v.ablation_pmf(model, 0), v.bank_pmf(model['regular_pool']))
    with pytest.raises(ValueError, match='positive'):
        v.bank_pmf(bank([0], [1]))
    with pytest.raises(ValueError):
        v.bank_pmf(bank([1], [-1]))


def test_native_bundle_link_rejects_a_changed_integer_count_law():
    from simulate.v4.irl.fit_visit_timing import fit_visit_timing
    from simulate.v4.simulator.population_timing import aggregate_visit_timing

    users = [str(i) for i in range(1000) if hashlib.sha256(f'42:{i}'.encode()).digest()[0] < 205][:32]
    dates = ['2019-10-01', '2019-10-15', '2019-11-01', '2019-11-05', '2019-11-07',
             '2019-11-28', '2019-12-01', '2019-12-06', '2019-12-10', '2019-12-15', '2019-12-27', '2020-01-02']
    rows = pd.DataFrame([{'user_id': uid, 'session': f'{uid}:{i}', 'at': pd.Timestamp(date+'T10:00:00Z')}
                         for uid in users for i, date in enumerate(dates)])
    arguments = (rows, '2019-10-01T00:00:00Z', '2020-03-01T00:00:00Z')
    native = fit_visit_timing(*arguments, horizon_weeks=4, condition_on_count=True)
    baseline = aggregate_visit_timing(fit_visit_timing(*arguments, horizon_weeks=4))
    bundle = aggregate_visit_timing(native)
    assert v.native_bundle_link(native, bundle, baseline, {'dataset':'fixture'})['passed']
    changed = deepcopy(bundle)
    key = next(iter(changed['regular_count']))
    count, frequency = changed['regular_count'][key][0]['count'][0]
    changed['regular_count'][key][0]['count'][0] = (count + 1, frequency)
    with pytest.raises(ValueError, match='full integer count probability law'):
        v.native_bundle_link(native, changed, baseline, {'dataset':'fixture'})


def test_teacher_windows_use_only_strict_past_and_preserve_inactive_labels():
    uid = heldout_ids()[0]
    at = pd.Timestamp('2020-01-29', tz='UTC')
    times = [at - pd.Timedelta(weeks=5), at - pd.Timedelta(weeks=4), at - pd.Timedelta(seconds=1),
             at, at + pd.Timedelta(weeks=4)]
    rows = pd.DataFrame({'user_id': [uid]*len(times), 'session': list(range(len(times))), 'at': times})
    model = {'regular_anchors': [(at-pd.Timedelta(weeks=8)).isoformat()]}
    frame = v.teacher_windows(rows, model, protocol(), 'final')
    assert frame.iloc[0].prior_count == 2 and frame.iloc[0].future_count == 1
    rows = rows.iloc[:3]
    frame = v.teacher_windows(rows, model, protocol(), 'final')
    assert frame.iloc[0].future_count == 0


def test_teacher_score_has_no_hidden_epsilon_or_final_tuning(monkeypatch):
    ids = heldout_ids()
    at = pd.Timestamp('2020-01-29', tz='UTC')
    frame = pd.DataFrame([{'user_id': uid, 'as_of_at': at, 'outcome_end_at': at+pd.Timedelta(weeks=4),
        'first_start_at': at-pd.Timedelta(weeks=8), 'prior_count': 3, 'future_count': 3} for uid in ids])
    model = {'regular_pool': bank([1,3], [1,1]), 'regular_stratum_banks': {}}
    monkeypatch.setattr(v, 'candidate_pmf', lambda model, previous: np.array([0,0,1.,0,0,0]))
    report = v.teacher_score(frame, model, protocol(), 'final')
    assert report['passed'] and report['delta_ci95'][1] < 0 and report['epsilon_used'] is False
    monkeypatch.setattr(v, 'candidate_pmf', lambda model, previous: np.array([1.,0,0,0,0,0]))
    report = v.teacher_score(frame, model, protocol(), 'final')
    assert not report['passed'] and report['support_failures']
    json.dumps(report, allow_nan=False)
    with pytest.raises(ValueError, match='split'):
        v.teacher_score(frame, model, protocol(), 'internal')


def test_log_count_wasserstein_matches_standard_definition():
    x, y = np.array([.2,.5,.3]), np.array([.8,.1,.1])
    support = np.log1p([1,2,3])
    assert v.log_wasserstein(x,y) == pytest.approx(wasserstein_distance(support,support,x,y))
    with pytest.raises(ValueError):
        v.log_wasserstein(np.array([-1.,2.]), np.array([.5,.5]))


def test_closed_loop_gate_improvement_and_buyer_noninferiority():
    source = pd.DataFrame({'age_weeks': [14.]*110+[16.]*162+[17.1]*22,
                          'pre_count': 1, 'post_count': 4, 'pre_orders': 1, 'post_orders': 1})
    baseline = pd.DataFrame({'age_weeks': [14.]*12+[16.]*12+[17.1]*12,
                            'pre_count': 1, 'post_count': 1, 'pre_orders': 1, 'post_orders': 1})
    candidate = baseline.assign(post_count=4)
    result = v.closed_loop_score(source, baseline, candidate, protocol())
    assert result['passed'] and result['candidate_log_count_w1'] == 0 and result['delta_w1_ci95'][1] < 0
    result = v.closed_loop_score(source, baseline, candidate.assign(post_orders=0), protocol())
    assert not result['passed'] and not result['secondary']['buyer_rate']['passed']
    assert not v.closed_loop_score(source, baseline, baseline, protocol())['passed']


def test_missing_age_support_is_not_silently_renormalized():
    frame = pd.DataFrame({'age_weeks': [14.], 'pre_count':[1], 'post_count':[1], 'pre_orders':[1], 'post_orders':[1]})
    with pytest.raises(ValueError, match='no support'):
        v.age_strata(frame)


@pytest.mark.parametrize('tag', ['skipped', 'failure', 'error'])
def test_skipped_failed_or_empty_checks_are_not_a_pass(tmp_path, tag):
    path = tmp_path/'tests.xml'
    path.write_text(f'<testsuite><testcase><{tag}/></testcase></testsuite>')
    assert not v.junit_passed(path)
    path.write_text('<testsuite/>')
    assert not v.junit_passed(path)
    path.write_text('<testsuite><testcase/></testsuite>')
    assert v.junit_passed(path)


def test_final_attempt_is_immutable_even_if_outcomes_fail(tmp_path):
    v.claim_final(tmp_path, 'a'*64, {'passed':True})
    initial = (tmp_path/'final.started.json').read_bytes()
    v.write(tmp_path/'final.failure.json', {'passed':False})
    with pytest.raises(FileExistsError):
        v.claim_final(tmp_path, 'a'*64, {'passed':True})
    assert (tmp_path/'final.started.json').read_bytes() == initial


def test_fingerprint_uses_working_code_and_models_not_only_head(tmp_path):
    root = tmp_path/'worktree';src=root/'simulator/src';config=src/'simulate/v4/config';config.mkdir(parents=True)
    (src/'example.py').write_text('value=1\n');(config/'asset.json').write_text('{}')
    before=v.fingerprint(root)
    (root/'AGENTS.md').write_text('Documentation only')
    assert v.fingerprint(root)==before
    (src/'example.py').write_text('value=2\n')
    assert v.fingerprint(root)!=before


def test_user_validation_budget_change_preserves_the_actual_training_provenance(tmp_path):
    training = {'training': {'alpha':1}, 'source_prepared_sha256':'a'*64,
                'source_training_cutoff_at':'2020-01-29T00:00:00Z', 'customers':6000}
    original, evaluation = tmp_path/'fit.json', tmp_path/'evaluation.json'
    original.write_text(json.dumps(training))
    amended = deepcopy(training)
    amended.update(customers=1000, user_amendment={'previous_protocol_sha256':v.sha(original)})
    evaluation.write_text(json.dumps(amended))
    inputs = {'training_protocol_path':str(original)}
    assert v.training_protocol_hash(inputs, evaluation) == v.sha(original)
    amended['training']['alpha'] = 2
    evaluation.write_text(json.dumps(amended))
    with pytest.raises(ValueError, match='training contract'):
        v.training_protocol_hash(inputs, evaluation)
    amended['training']['alpha'] = 1
    amended['user_amendment']['previous_protocol_sha256'] = 'b'*64
    evaluation.write_text(json.dumps(amended))
    with pytest.raises(ValueError, match='original training protocol hash'):
        v.training_protocol_hash(inputs, evaluation)
