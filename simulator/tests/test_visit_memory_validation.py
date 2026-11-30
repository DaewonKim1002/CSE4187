"""Independent score, exact sampling tails and frozen memory-law integrity."""
from collections import Counter
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from scipy.stats import binom
from test_visit_memory_runtime import memory_timing, count_timing, timing

PATH = Path(__file__).parents[1] / 'scripts/validate_visit_memory.py'
SPEC = importlib.util.spec_from_file_location('memory_validation', PATH)
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


def head():
    return {'feature_mean': [0., 0.], 'feature_scale': [1., 1.],
            'coef': [[0., 0.]] * 6, 'intercept': [0.] * 6}


def model():
    from simulate.v4.irl.fit_visit_timing import _pack
    banks = {str(index): _pack(Counter({tuple(range(count)): 1}))
             for index, count in enumerate((1, 2, 3, 5, 9, 17))}
    return {'schema_version': 4, 'count_memory': head(), 'regular_class_banks': banks}


def test_independent_softmax_and_full_integer_law_match_actual_runtime_bank():
    native = model()
    np.testing.assert_allclose(v.memory_probabilities(native['count_memory'], 3, 17), np.ones(6) / 6, rtol=0, atol=1e-15)
    result = v.compare_count_laws(native, deepcopy(native), [(0, 0), (3, 17), (100, 100)])
    assert result['passed'] and result['maximum_cdf_error'] < 1e-12
    broken = deepcopy(native)
    broken['count_memory']['intercept'][0] = 1e-5
    with pytest.raises(ValueError, match='PMF/CDF'):
        v.compare_count_laws(native, broken, [(3, 17)])
    broken = deepcopy(native)
    broken['regular_class_banks']['5']['offsets_seconds'][0].append(18)
    with pytest.raises(ValueError, match='support'):
        v.compare_count_laws(native, broken, [(3, 17)])
    for value in (None, True, -1, 1.):
        with pytest.raises(ValueError):
            v.memory_probabilities(head(), value, 1)


def test_full_native_aggregate_binding_rejects_clock_only_tampering(memory_timing, tmp_path):
    from simulate.v4.simulator.population_timing import aggregate_visit_timing
    config = tmp_path / 'simulator/src/simulate/v4/config'
    config.mkdir(parents=True)
    native = tmp_path / 'native.json'
    native.write_text(json.dumps(memory_timing))
    source = {'sample_sha256': 'a' * 64}
    (config / 'population_shopping.json').write_text(json.dumps({'source': source}))
    bundle = aggregate_visit_timing(memory_timing)
    bundle['source_sample_sha256'] = source['sample_sha256']
    path = config / 'population_visit_timing.json'
    path.write_text(json.dumps(bundle))
    inputs = {'candidate_root': str(tmp_path), 'native_model': str(native)}
    assert v.bundle_link(inputs)[2]['passed']
    bundle['regular_classes']['0'][0]['clocks'][0] = [1, 30]
    path.write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match='full native aggregate'):
        v.bundle_link(inputs)


def test_poisson_binomial_matches_enumeration_binomial_and_degenerate_cells():
    np.testing.assert_allclose(v.poisson_binomial([.2, .5, .8]), [.08, .42, .42, .08], atol=1e-15, rtol=0)
    np.testing.assert_allclose(v.poisson_binomial([.3] * 30), binom.pmf(np.arange(31), 30, .3), atol=1e-15, rtol=0)
    np.testing.assert_array_equal(v.poisson_binomial([]), [1.])
    np.testing.assert_array_equal(v.poisson_binomial([0., 1., 1.]), [0., 0., 1., 0.])
    with pytest.raises(ValueError):
        v.poisson_binomial([np.nan])


def test_sampling_conformance_has49_fixed_cells_and_rejects_a_real_mismatch():
    recent = np.array([1, 2, 3, 5, 9, 17])
    observed = np.array([0, 1, 2, 3, 5, 9])
    laws = np.eye(7)[[0, 1, 2, 3, 4, 5]]
    result = v.sampling_conformance(recent, observed, laws)
    assert result['passed'] and result['cells_count'] == 49
    assert result['tail_alpha'] == .05 / 98
    result = v.sampling_conformance(recent, observed + 1, laws)
    assert not result['passed']
    assert any(row['lower_tail'] == 0 or row['upper_tail'] == 0 for row in result['cells'])


def test_teacher_fold_and_two_complete_history_windows_never_use_future_counts():
    ids = [str(i) for i in range(1000) if hashlib.sha256(f'42:{i}'.encode()).digest()[0] < 205
           and hashlib.sha256(f'73:{i}'.encode()).digest()[0] >= 205]
    uid = ids[0]
    train = next(str(i) for i in range(1000) if hashlib.sha256(f'42:{i}'.encode()).digest()[0] < 205
                 and hashlib.sha256(f'73:{i}'.encode()).digest()[0] < 205)
    anchor = pd.Timestamp('2019-11-26T15:00Z')
    clocks = [anchor - pd.Timedelta(weeks=8), anchor - pd.Timedelta(weeks=4),
              anchor - pd.Timedelta(seconds=1), anchor, anchor + pd.Timedelta(weeks=4)]
    rows = pd.DataFrame([{'user_id': user, 'session': f'{user}:{index}', 'at': at}
                         for user in (uid, train) for index, at in enumerate(clocks)])
    native = {'observation_start_at': '2019-10-01T00:00Z',
              'regular_anchors': ['2019-10-29T15:00Z', anchor.isoformat(), '2019-12-24T15:00Z']}
    result = v.teacher_windows(rows, native, {'cutoff_at': '2020-01-29T00:00Z'})
    assert result.user_id.tolist() == [uid, uid]
    assert result.recent.tolist() == [2, 1]
    assert result.older.tolist() == [1, 2]
    assert result.outcome.tolist() == [1, 1]


def test_teacher_scores_proper_losses_and_does_not_accept_a_tie():
    from simulate.v4.irl.fit_visit_timing import _pack
    native = model()
    comparator = {'schema_version': 3, 'count_conditioning': {'bin_lower_bounds': [0, 1, 2, 3, 5, 9, 17]},
                  'regular_count_banks': {}, 'regular_pool': _pack(Counter({tuple(range(k)): 1 for k in (1, 2, 3, 5, 9, 17)})),
                  'regular_profile_banks': {}, 'regular_stratum_banks': {}}
    frame = pd.DataFrame({'user_id': ['a', 'b'] * 6, 'recent': [1] * 12, 'older': [2] * 12,
                          'outcome': [1, 2, 3, 5, 9, 17] * 2})
    protocol = {'source_validation': {'bootstrap_replicates': 100, 'bootstrap_seed': 42}}
    result = v.teacher_score(frame, native, comparator, {'count_memory': head()}, protocol)
    assert not result['passed'] and result['positive_windows'] == 12
    assert result['candidate_nll'] == pytest.approx(np.log(6))
    assert result['brier_candidate_comparator'][0] == pytest.approx(5 / 6)
    assert result['delta_nll'] == pytest.approx(0, abs=1e-15)


def test_freeze_never_opens_source_holdout_scores_or_generated_records(tmp_path, monkeypatch):
    source = tmp_path / 'source.parquet'
    source.write_bytes(b'fingerprinted bytes; intentionally not a readable parquet')
    protocol = tmp_path / 'protocol.json'
    protocol.write_text(json.dumps({'source_sha256': v.previous.sha(source)}))
    inputs = tmp_path / 'inputs.json'
    inputs.write_text(json.dumps({'source_prepared': str(source)}))
    output = tmp_path / 'evaluation'
    monkeypatch.setattr(v, 'snapshot', lambda *args: {'frozen': True})
    def unopened(*args, **kwargs):
        raise AssertionError('outcomes must remain unopened during freeze')
    monkeypatch.setattr(v, 'teacher_score', unopened)
    monkeypatch.setattr(v, 'generated_score', unopened)
    monkeypatch.setattr(v.pd, 'read_parquet', unopened)
    monkeypatch.setattr(v.sys, 'argv', ['validate', '--protocol', str(protocol), '--inputs', str(inputs),
                                      '--output', str(output), '--stage', 'freeze'])
    v.main()
    assert json.loads((output / 'freeze.json').read_text()) == {'frozen': True}
    assert not (output / 'final.started.json').exists()
