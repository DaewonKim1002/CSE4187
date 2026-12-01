"""A private capture can change future coupon magnitudes, never its accepted past."""
from copy import deepcopy
import pickle

import numpy as np
import pandas as pd
import pytest

from simulate.v4.simulator import initial_bank as module
from simulate.v4.simulator import population_calibration, population_response


@pytest.fixture
def capture(tmp_path, monkeypatch):
    at = pd.Timestamp('2020-01-29T00:00:00Z')
    original = tmp_path / 'execution_source' / 'engine.py'
    original.parent.mkdir()
    original.write_text('capture execution source')
    world = {'configuration_sha256': 'configuration',
             'runtime_sha256': {'simulator/engine.py': module.file_sha(original), 'irl/fit_return.py': 'fixed'}}
    monkeypatch.setattr(population_calibration, 'calibration_world', lambda config: deepcopy(world))
    monkeypatch.setattr(module, 'past_kernel_sha', lambda path: 'unchanged-past')
    monkeypatch.setattr(population_response, 'response_probabilities', lambda *args: np.array([.1, .4, .2, .3]))
    model = {'latent_shopping': {'component_offsets': [[1., 2., 3., 4.]]}, 'home_groups': {'same': {'template': 'fixed'}}}
    products = {'A': {'unit_price_minor': 100}}
    private = {'canonical_type': 'P', 'canonical_probabilities': [.1, .4, .2, .3],
               'latent_coefficients': [1., 2., 3., 4., .5]}
    state = {'latent_reward_component': 0, 'conditional_return_offset': .5, 'canonical_type_response': private,
             'purchases': 3}
    entry = {'index': 0, 'customer_id': 'U1', 'actor': 0, 'canonical_type': 'P',
             'profile_index': None, 'profile': {'home_group': 'same'}, 'signed_up_at': at-pd.Timedelta(weeks=4),
             'as_of_at': at, 'state': state, 'local': {'sessions': [], 'events': [], 'orders': [], 'order_items': []}}
    context = {'initial_bank_schema_version': 1, 'seed': 1042, 'as_of_at': at,
               'observation_start_at': at-pd.Timedelta(weeks=52), 'calibration_world': world,
               'source_model': model, 'products': products, 'prefix_session_diagnostics': [{'past': True}],
               'accepted_candidate_count': 19, 'outer_rng_state': {'opaque': 'exact'}}
    path = tmp_path / 'initial_bank.private.pkl'
    path.write_bytes(pickle.dumps({'bank': [entry], 'context': context}, protocol=5))
    descriptor = {'path': str(path), 'sha256': module.file_sha(path)}
    kwargs = dict(config={'source_simulation': {'coupon_effect_model_path': 'future-only.json'}},
                  seed=1042, customers=1, mode='small', start=context['observation_start_at'], t0=at,
                  model=deepcopy(model), products=deepcopy(products), canonical={}, engine_path=__file__, tracing=True)
    return descriptor, kwargs, world


def test_reuse_preserves_prefix_and_draws_but_allows_future_trace_and_head(capture):
    descriptor, kwargs, _ = capture
    donors, diagnostics, candidates, rng, receipt = module.load_initial_bank(descriptor, **kwargs)
    assert candidates == 19 and rng == {'opaque': 'exact'} and diagnostics == [{'past': True}]
    assert donors[0][4]['canonical_type_response']['latent_coefficients'] == [1., 2., 3., 4., .5]
    assert receipt['private_first_checkout_trace'] is True
    assert pd.Timestamp(receipt['checkout_preference_check_scope_start_at']) == kwargs['t0']
    assert donors[0][4]['purchases'] == 3 and donors[0][4].get('checkout_preference_checks', 0) == 0
    donors[0][4]['conditional_return_offset'] = 999
    again = module.load_initial_bank(descriptor, **kwargs)[0]
    assert again[0][4]['conditional_return_offset'] == .5


def test_reuse_rejects_wrong_sha_seed_source_asset_and_past_code(capture, monkeypatch):
    descriptor, kwargs, world = capture
    with pytest.raises(ValueError, match='SHA256'):
        module.load_initial_bank({**descriptor, 'sha256': '0'*64}, **kwargs)
    with pytest.raises(ValueError, match='source configuration'):
        module.load_initial_bank(descriptor, **{**kwargs, 'seed': 1})
    monkeypatch.setattr(population_calibration, 'calibration_world',
                        lambda config: {**world, 'runtime_sha256': {**world['runtime_sha256'], 'irl/fit_return.py': 'changed'}})
    with pytest.raises(ValueError, match='upstream/past'):
        module.load_initial_bank(descriptor, **kwargs)
    monkeypatch.setattr(population_calibration, 'calibration_world', lambda config: deepcopy(world))
    monkeypatch.setattr(module, 'past_kernel_sha', lambda path: 'old' if 'execution_source' in str(path) else 'new')
    with pytest.raises(ValueError, match='past physics'):
        module.load_initial_bank(descriptor, **kwargs)


def test_past_signature_ignores_only_effect_magnitude_update(tmp_path):
    names = ('sample', 'offered', 'selected_item', 'checkout_basket', 'source_return_logit',
             'flush_reviews', 'schedule_review', 'timing_context_at', 'user_segment', 'auxiliary_rng', '_logit', '_sigmoid')
    code = '\n'.join(f'def {name}():\n    return 1' for name in names)
    code += '\nwhile len(donors) < n_customers and candidates < max_candidates:\n    state["canonical_type_response"].update(population_response.effect_response(old_head))\n    candidates += 1\n'
    a, b = tmp_path/'before.py', tmp_path/'after.py'
    a.write_text(code)
    b.write_text(code.replace('effect_response(old_head)', 'effect_response(new_head, coefficients=theta)'))
    assert module.past_kernel_sha(a) == module.past_kernel_sha(b)
    b.write_text(b.read_text().replace('candidates += 1', 'candidates += 2'))
    assert module.past_kernel_sha(a) != module.past_kernel_sha(b)
