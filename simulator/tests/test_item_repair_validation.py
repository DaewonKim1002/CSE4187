"""Fresh-fold isolation, fixed nuisance integrity and internal-only selection."""
from copy import deepcopy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

PATH = Path(__file__).parents[1] / 'scripts/validate_item_repair.py'
SPEC = importlib.util.spec_from_file_location('item_repair_validation', PATH)
v = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(v)


def test_fresh101_roster_respects_both_existing_training_folds():
    selected = [str(value) for value in range(1000) if v.reserved101(str(value))]
    assert selected
    for uid in selected:
        assert all(v.v.hashlib.sha256(f'{seed}:{uid}'.encode()).digest()[0] < 205 for seed in (42, 97))
        assert v.v.hashlib.sha256(f'101:{uid}'.encode()).digest()[0] >= 205


def test_fixed_nuisance_check_allows_only_item_kernel_replacement():
    old = {'population': {'item_choice': {'schema_version': 2}, 'checkout_spending': {'mean': [1, 2]}},
           'latent_shopping': {'component_policies': [[.5, .5]]}}
    new = deepcopy(old);new['population']['item_choice'] = {'schema_version': 3}
    v.fixed_parameters(old, new)
    new['population']['checkout_spending']['mean'][0] += .001
    with pytest.raises(ValueError, match='nuisance'):
        v.fixed_parameters(old, new)


def test_grid_selection_recomputes_minimum_and_conservative_tie_break():
    protocol = {'fitting': {'lambda_grid': [1, 4, 16]}, '_sha256': 'protocol',
                'source': {'anchor_at': '2020-01-01T00:00Z', 'cutoff_at': '2020-01-29T00:00Z'}}
    selection = {'trials': [{'lambda': 1, 'customer_macro_nll': 2.}, {'lambda': 4, 'customer_macro_nll': 1.},
                            {'lambda': 16, 'customer_macro_nll': 1.}], 'selected': {'lambda': 16},
                 'source_holdout101_labels_read': False, 'source_holdout101_used_for_selection': False,
                 'protocol_sha256': 'protocol', 'anchor_at': '2020-01-01T00:00Z', 'cutoff_at': '2020-01-29T00:00Z'}
    kernel = {'schema_version': 3, 'source': {'selection_report_sha256': 'report', 'protocol_sha256': 'protocol'},
        'joint_shrinkage': {'concentration': 16}, 'selection': {'selected_lambda': 16, 'report_sha256': 'report',
        'lambda_grid': [1, 4, 16], 'holdout101_used': False},
        'fit': {'training_user_seeds': [42, 97, 101], 'profile_anchor_at': '2020-01-01T00:00Z',
                'target_start_at': '2020-01-01T00:00Z', 'cutoff_at': '2020-01-29T00:00Z'}}
    v.verify_selection(selection, kernel, protocol, 'report')
    selection['selected']['lambda'] = 4
    with pytest.raises(ValueError, match='internal103'):
        v.verify_selection(selection, kernel, protocol, 'report')
    selection['selected']['lambda'] = 16;selection['source_holdout101_labels_read'] = True
    with pytest.raises(ValueError, match='internal103'):
        v.verify_selection(selection, kernel, protocol, 'report')
    selection['source_holdout101_labels_read'] = False
    kernel['joint_shrinkage']['concentration'] = 4
    with pytest.raises(ValueError, match='actual kernel'):
        v.verify_selection(selection, kernel, protocol, 'report')


def test_internal_grid_losses_are_recomputed_from_only103_probability_cache(tmp_path):
    ids = [str(value) for value in range(10000)
           if all(v.v.hashlib.sha256(f'{seed}:{value}'.encode()).digest()[0] < 205 for seed in (42, 97, 101))
           and v.v.hashlib.sha256(f'103:{value}'.encode()).digest()[0] >= 205][:2]
    rows = pd.DataFrame({'user_id': ids, 'local_count': [1, 2], 'local_probability': [.6, .7], 'global_probability': [.5, .5]})
    path = tmp_path / 'internal103_target_probabilities.parquet';rows.to_parquet(path, index=False)
    trials = []
    for value in (1, 4):
        weight = rows.local_count / (rows.local_count + value)
        trials.append({'lambda': value, 'customer_macro_nll': float(-np.log(weight * rows.local_probability + (1-weight) * rows.global_probability).mean())})
    selection = {'target_probabilities_sha256': v.v.sha(path), 'records': 2, 'users': 2, 'trials': trials}
    fit = {'training_user_seeds': [42, 97, 101, 103], 'profile_anchor_at': '2020-01-01T00:00Z',
           'target_start_at': '2020-01-01T00:00Z', 'cutoff_at': '2020-01-29T00:00Z'}
    (tmp_path / 'internal103_kernel.json').write_text(json.dumps({'fit': fit}))
    protocol = {'source': {'anchor_at': '2020-01-01T00:00Z', 'cutoff_at': '2020-01-29T00:00Z'}}
    v.verify_internal_targets(tmp_path, selection, protocol)
    selection['trials'][0]['customer_macro_nll'] += .0001
    with pytest.raises(ValueError, match='grid loss'):
        v.verify_internal_targets(tmp_path, selection, protocol)


def test_freeze_does_not_read_fresh101_targets(tmp_path, monkeypatch):
    protocol, inputs, output = tmp_path / 'protocol.json', tmp_path / 'inputs.json', tmp_path / 'evaluation'
    protocol.write_text('{}');inputs.write_text('{}')
    monkeypatch.setattr(v, 'snapshot', lambda *args: {'frozen': True})
    def unopened(*args, **kwargs):
        raise AssertionError('fresh101 outcomes opened during freeze')
    monkeypatch.setattr(v.pd, 'read_parquet', unopened)
    import sys
    monkeypatch.setattr(sys, 'argv', ['validate', '--protocol', str(protocol), '--inputs', str(inputs),
                                    '--output', str(output), '--stage', 'freeze'])
    v.main()
    assert json.loads((output / 'freeze.json').read_text()) == {'frozen': True}
    assert not (output / 'final.started.json').exists()
