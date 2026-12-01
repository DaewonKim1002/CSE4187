"""Aggregate Main profiles and opt-in coupon logit shifts preserve the IRL baseline."""
import copy
import json

import numpy as np
import pandas as pd
import pytest

from simulate.v4.simulator import main_campaign as main
from simulate.v4.simulator import population_profiles, population_timing
from test_v4_main_campaign import factory


def population_edit(model):
    model.pop('profiles'); model.pop('catalog')
    model['latent_shopping']['profile_posteriors']={}
    model['source']={'sample_sha256':None}
    group={'customers':10,'component_probabilities':[.25,.75], 'visit_probability_30d':.8,
        'preferred_price_counts':[[1000,1]],'assortment_size_counts':[[1,1]],'leading_preference_share':1.,
        'checkout_preference_share':0.,'choice_gap_counts':[[0,1]]}
    model['population']={'schema_version':1,'catalog_bands':[[[1000,1,3]]],
        'home_groups':{'buyer':group},'checkout_counts':[[2,1,1000,5]]}


def test_first_planned_action_trace_is_private_and_does_not_change_main_rollout(factory,monkeypatch):
    env = factory(horizon_days=14)
    env.reset(73)
    env.advance(0, 14)
    trace = env.state['first_planned_action_trace']
    assert env.decision_start <= trace['first_planning_at'] < env.decision_start + pd.Timedelta(weeks=4)
    assert sum(trace[f'first_action_probability_{a}'] for a in main.shopping.ACTIONS) == pytest.approx(1)
    assert trace[f"first_action_probability_{trace['first_planned_action']}"] > 0
    assert json.loads(trace['first_planned_context'])['session_decision_count'] >= 0
    monkeypatch.setattr(main, 'record_first_planned_action', lambda *args: None)
    control = factory(horizon_days=14)
    control.reset(73)
    control.advance(0, 14)
    for name in ('customers', 'sessions', 'events', 'orders', 'order_items'):
        pd.testing.assert_frame_equal(env.tables[name], control.tables[name])
    assert env.rng.bit_generator.state == control.rng.bit_generator.state
    np.testing.assert_array_equal(env._features(), control._features())


def test_anonymous_source_contract_uses_exact_head_and_sample_bindings(factory,monkeypatch):
    def timing(value, source):
        return {**value, 'cutoff_at':'2020-01-29T00:00:00Z'}
    monkeypatch.setattr(population_timing, 'materialize_visit_timing', timing)
    checked = []
    monkeypatch.setattr(main, 'validate_joint', lambda model, **kw: checked.append(kw))
    def edit(model):
        population_edit(model)
        model['source_contract'].update(prepared_sha256='a'*64, clock_resolution='second',
            training_cutoff_at='2020-01-29T00:00:00Z')
    env = factory(edit=edit, horizon_days=7)
    assert env.population is not None
    assert checked == [{'return_model_sha256': env.model_shas['return_model_path']}]
    monkeypatch.setattr(population_timing, 'materialize_visit_timing',
        lambda value,source: {**value, 'cutoff_at':'2020-02-01T00:00:00Z'})
    with pytest.raises(ValueError, match='training cutoff differs'):
        main.MainCampaignEnv(env.config, warmup_days=28, min_history_days=0, horizon_days=7)
    monkeypatch.setattr(population_timing, 'materialize_visit_timing', timing)
    # The anonymous sample guard still runs before materialization.
    env.model['source']['sample_sha256'] = 'b'*64
    from pathlib import Path
    Path(env.settings['model_path']).write_text(json.dumps(env.model))
    with pytest.raises(ValueError, match='exact source sample'):
        main.MainCampaignEnv(env.config, warmup_days=28, min_history_days=0, horizon_days=7)


def test_native_prepared_source_still_rejects_cross_domain_return_head(factory):
    from pathlib import Path
    env = factory(horizon_days=7)
    contract = {'domain':'cosmetics', 'prepared_sha256':'a'*64, 'clock_resolution':'second',
                'training_cutoff_at':'2020-01-29T00:00:00Z'}
    env.model['source_contract'] = contract
    env.return_model['source_contract'] = {**contract, 'domain':'electronics'}
    Path(env.settings['model_path']).write_text(json.dumps(env.model))
    Path(env.settings['return_model_path']).write_text(json.dumps(env.return_model))
    with pytest.raises(ValueError, match='return source binding differs at domain'):
        main.MainCampaignEnv(env.config, warmup_days=28, min_history_days=0, horizon_days=7)


def test_compiled_catalog_keeps_all_draws_and_reuses_only_deterministic_bounds(factory,monkeypatch):
    monkeypatch.setattr(population_timing,'materialize_visit_timing',lambda value,source:value)
    env=factory(edit=population_edit,horizon_days=14)
    index=population_profiles.compile_population_catalog(env.product_rows)
    for seed in (17,29,42):
        a,b=np.random.default_rng(seed),np.random.default_rng(seed)
        left,draw_left=population_profiles.prepare_population(env.population,env.product_rows,a)
        right,draw_right=population_profiles.prepare_population(env.population,env.product_rows,b,catalog_index=index)
        assert left==right
        assert [draw_left(n) for n in range(5)]==[draw_right(n) for n in range(5)]
        assert a.bit_generator.state==b.bit_generator.state
    assert index[2] and not index[0].flags.writeable and not index[1].flags.writeable
    env.reset(7)
    cloned=copy.deepcopy(env)
    assert cloned.population_catalog_index is env.population_catalog_index
    assert cloned.home_groups is not env.home_groups


@pytest.mark.parametrize('spending', [None, 'omitted'])
def test_population_catalog_profile_stream_copy_reset_and_timing_key(factory,monkeypatch,spending):
    monkeypatch.setattr(population_timing,'materialize_visit_timing',lambda value,source:value)
    calls=[]
    def offsets(model,key,entry,prior,rng):
        calls.append((key,entry));return [86400.,8*86400.,15*86400.,22*86400.],'fixture'
    monkeypatch.setattr(main,'sample_session_offsets',offsets)
    def edit(model):
        population_edit(model)
        if spending is None:model['population']['checkout_spending'] = None
    env=factory(edit=edit,horizon_days=14)
    products=copy.deepcopy(env.product_rows)
    env.reset(7);profile=copy.deepcopy(env.profile);groups=copy.deepcopy(env.home_groups)
    assert calls and all(key=='buyer' for key,_ in calls)
    assert env.component_scope=='synthetic_population_group'
    assert set(profile['product_weights'])<=env.available_products
    # Synthetic baskets are sampled with replacement, rather than a source customer's finite bank.
    for _ in range(7):assert sum(env._basket().values())==2
    env.reset(7)
    assert env.profile==profile and env.home_groups==groups and env.product_rows==products
    assert env._basket_banks=={}
    left,right=copy.deepcopy(env),copy.copy(env)
    assert left.home_groups is not right.home_groups
    assert left.profile_rng is not right.profile_rng
    left.advance(0,7);right.advance(0,7)
    pd.testing.assert_frame_equal(left.tables['events'],right.tables['events'])
    assert left.rng.bit_generator.state==right.rng.bit_generator.state


def test_population_spending_preference_survives_purchases_and_clone(factory, monkeypatch):
    from simulate.v4.irl.fit_checkout_spending import TYPE
    monkeypatch.setattr(population_timing, 'materialize_visit_timing', lambda value, source: value)
    def edit(model):
        population_edit(model)
        model['population']['checkout_spending'] = {'schema_version': 1, 'type': TYPE,
            'mean': [0., 6.], 'between_covariance': [[.5, 0.], [0., .5]],
            'within_covariance': [[1., 0.], [0., 1.]]}
    env = factory(edit=edit, horizon_days=14)
    env.reset(7)
    preference = env.profile['checkout_spending_preference'].copy()
    cloned = copy.deepcopy(env)
    assert [env._basket() for _ in range(10)] == [cloned._basket() for _ in range(10)]
    assert env.profile['checkout_spending_preference'] == preference
    tables = env.tables
    assert all('checkout_spending_preference' not in tables[name].columns for name in main.RAW_COLUMNS)
    env.reset(7)
    assert env.profile['checkout_spending_preference'] == preference


def test_personal_price_draw_reaches_actual_online_baskets(factory, monkeypatch):
    from simulate.v4.irl.fit_checkout_spending import TYPE
    monkeypatch.setattr(population_timing, 'materialize_visit_timing', lambda value, source: value)
    def edit(model):
        population_edit(model)
        model['population'].update(catalog_bands=[[[100,1,3],[1000,1,3]]],
            checkout_counts=[[1,1,100,1],[1,1,1000,1]],
            checkout_spending={'schema_version':1,'type':TYPE,'mean':[0.,np.log(316.)],
                'between_covariance':[[.1,0.],[0.,1.]],'within_covariance':[[.05,0.],[0.,.05]]})
    env = factory(edit=edit, horizon_days=14)
    env.reset(7)
    low, high = copy.deepcopy(env), copy.deepcopy(env)
    for customer, price in ((low,100),(high,1000)):
        customer.profile = copy.deepcopy(customer.profile)
        customer.profile['checkout_spending_preference'] = [0.,np.log(price)]
        customer.state['checkout_spending_weights'] = {}
    def prices(customer):
        return [sum(customer.product_prices[pid]*q for pid,q in customer._basket().items()) for _ in range(30)]
    assert max(prices(low)) < min(prices(high))
    assert low.product_prices == high.product_prices == env.product_prices


def test_fixed_critic_keeps_default_policy_and_only_shifts_purchase_odds(factory):
    native=factory(horizon_days=14)
    config=copy.deepcopy(native.config);config['source_simulation']['choice_model']='fixed_irl_critic'
    env=main.MainCampaignEnv(config,warmup_days=30,min_history_days=0,horizon_days=14)
    env.reset(3)
    np.testing.assert_array_equal(env._policy,env.latent['component_policies'][env.component])
    np.testing.assert_array_equal(env.theta[:4],np.zeros(4))
    assert env.choice_space and env.solve_policy is None and env.gmm is None
    base=np.asarray([[.2,.1,0.,.3,.4],[0.,0.,0.,0.,1.]])
    env._policy=base;env._shifted_policies={0.:base}
    env.runtime_reward_offsets=lambda *_:{'purchase_choice_logit_shift':2.}
    # Use a complete action distribution just to inspect the policy compilation.
    env._active={'decisions':0,'last_at':env.now,'window_upper':env.episode_end,'next_start':None}
    env._context=lambda session:{}
    original=main.shopping.policy
    try:
        main.shopping.policy=lambda model,ctx,comp,probabilities=None:dict(zip(main.shopping.ACTIONS,[0,0,0,0,1]))
        env._close_session=lambda reason:None
        env._plan()
    finally:main.shopping.policy=original
    expected=base.copy();expected[:,3]*=np.exp(2.);expected/=expected.sum(axis=1,keepdims=True)
    np.testing.assert_allclose(env._shifted_policies[2.],expected,atol=1e-15)
    np.testing.assert_array_equal(env._shifted_policies[0.],base)
    assert env._shifted_policies[2.][0,2]==0. and env.solve_policy is None


def test_conditioned_first_observed_entry_reanchors_without_resampling(factory,monkeypatch):
    native=factory(horizon_days=14)
    config=copy.deepcopy(native.config)
    config['source_simulation'].update(choice_model='fixed_irl_critic',source_observation_mode='first_observed_entry_conditioned')
    monkeypatch.setattr(main,'sample_session_offsets',lambda *args:([86400.,3*86400.],'fixture'))
    env=main.MainCampaignEnv(config,warmup_days=0,min_history_days=0,horizon_days=14)
    env._reset_candidate(5,0)
    assert env._window['potential']==[env.origin,env.origin+pd.Timedelta(days=2)]


def test_private_conditioning_matches_joint_home_actor_given_role(factory,monkeypatch):
    monkeypatch.setattr(population_timing,'materialize_visit_timing',lambda value,source:value)
    def edit(model):
        population_edit(model)
        a=model['population']['home_groups']['buyer'];a.update(customers=3,component_probabilities=[.2,.8])
        b=copy.deepcopy(a);b.update(customers=1,component_probabilities=[.8,.2])
        model['population']['home_groups']['other']=b
    native=factory(edit=edit,warmup_days=0,horizon_days=14)
    conditioned=main.MainCampaignEnv(native.config,warmup_days=0,min_history_days=0,horizon_days=14,
        component_conditioning=[.1,.9])
    # P(G,K|R) is proportional to original P(G)P(K|G)P(R|K).
    expected=np.array([[.75*.2*.1,.75*.8*.9],[.25*.8*.1,.25*.2*.9]])
    expected/=expected.sum()
    counts=np.zeros((2,2))
    for seed in range(1000):
        conditioned._reset_candidate(seed,0)
        g=0 if conditioned.profile['home_group']=='buyer' else 1
        counts[g,conditioned.component]+=1
        p=np.array([.2,.8]) if g==0 else np.array([.8,.2])
        np.testing.assert_allclose(conditioned.profile['component_probabilities'],p*np.array([.1,.9])/(p@np.array([.1,.9])))
    np.testing.assert_allclose(counts/counts.sum(),expected,atol=.03,rtol=0)
    explicit=main.MainCampaignEnv(native.config,warmup_days=0,min_history_days=0,horizon_days=14,component_conditioning=None)
    native._reset_candidate(21,0);explicit._reset_candidate(21,0)
    assert native.profile==explicit.profile and native.component==explicit.component
    assert native.rng.bit_generator.state==explicit.rng.bit_generator.state


def _canonical_env(factory, tmp_path, monkeypatch, kind="P"):
    monkeypatch.setattr(population_timing, 'materialize_visit_timing', lambda value, source: value)
    def edit(model):
        population_edit(model)
        model['latent_shopping']['component_offsets'] = [[1., 2., 3., 4.], [5., 6., 7., 8.]]
    native = factory(edit=edit, horizon_days=28)
    config = copy.deepcopy(native.config)
    artifact = tmp_path / 'canonical.json'
    artifact.write_text('{}')
    receipt = tmp_path / 'receipt.json'
    group = {'receipts': 1, 'redeemed': 1, 'response_probability': 1., 'redemption_delay_days': [0]}
    receipt.write_text(json.dumps({'schema_version': 1, 'type': 'tianchi_o2o_descriptive_response',
        'discount_rate': .1, 'window_days': 30, 'inactivity_days': 28,
        'groups': {name: group for name in ('pooled', 'no_observed_purchase', 'purchased_within_28d', 'lapsed_purchase')}}))
    config['source_simulation'].update(choice_model='fixed_irl_critic', canonical_type_model_path=str(artifact),
        coupon_response_model_path=str(receipt), coupon_effect_calibration={'contact_days': 14,
            'contact_visit_lift': .06, 'induced_purchase_log_odds': -.12, 'price_days': 12,
            'price_purchase_log_odds': .25, 'redemption_odds_multiplier': 1.})
    monkeypatch.setattr(main.population_response, 'load_response', lambda *args: {'fixture': True})
    calls = []
    def sample(model, coefficients, persona, rng):
        calls.append((coefficients.copy(), persona, float(rng.random())))
        return {'canonical_type': kind, 'canonical_probabilities': [.1, .4, .2, .3],
                'latent_coefficients': coefficients.tolist()}
    monkeypatch.setattr(main.population_response, 'sample_response', sample)
    def effect(model, kind, component):
        sign = main.population_response.effect_sign(kind)
        return {'purchase_offset': sign * .25, 'return_offset': sign * .5, 'strength': 4.}
    monkeypatch.setattr(main.population_response, 'effect_response', effect)
    env = main.MainCampaignEnv(config, warmup_days=30, min_history_days=0, horizon_days=28)
    return env, native, calls


def test_learned_effect_head_uses_fixed_actual_theta_without_resampling_type(factory, tmp_path, monkeypatch):
    import sys
    from types import SimpleNamespace
    original_effect = main.population_response.effect_response
    template, _, draws = _canonical_env(factory, tmp_path, monkeypatch)
    asset = tmp_path / 'learned_effect.json'
    asset.write_text('{}')
    head = {'type': 'synthetic_effect_head'}
    seen = []
    def offsets(model, kind, coefficients):
        assert model is head
        seen.append((kind, np.asarray(coefficients).copy()))
        sign = main.population_response.effect_sign(kind)
        return {'purchase_offset': sign * float(np.logaddexp(0, coefficients[-1])),
                'return_offset': sign * float(np.logaddexp(0, coefficients[0])), 'strength': 1.}
    monkeypatch.setitem(sys.modules, 'simulate.v4.simulator.population_effect',
        SimpleNamespace(load_effect=lambda *args: head, effect_offsets=offsets))
    monkeypatch.setattr(main.population_response, 'effect_response', original_effect)
    config = copy.deepcopy(template.config)
    config['source_simulation']['coupon_effect_model_path'] = str(asset)
    env = main.MainCampaignEnv(config, warmup_days=30, min_history_days=0, horizon_days=28)
    env.reset(13)
    private = copy.deepcopy(env.state['canonical_type_response'])
    assert private['strength'] == 1.
    np.testing.assert_array_equal(seen[-1][1], private['latent_coefficients'])
    np.testing.assert_array_equal(seen[-1][1][:4], env.latent['component_offsets'][env.component])
    assert env.records['_metadata']['coupon_effect_head']['q_and_birth_type_unchanged'] is True
    draw_count = len(draws)
    env.advance(1, 7)
    assert len(draws) == draw_count
    assert env.state['canonical_type_response'] == private
    clone = copy.deepcopy(env)
    assert clone.population_effect_model is env.population_effect_model
    assert clone.state is not env.state


def test_canonical_irl_type_precedes_warmup_persists_and_stays_private(factory, tmp_path, monkeypatch):
    env, native, calls = _canonical_env(factory, tmp_path, monkeypatch)
    original_run = env._run_until
    def run(until):
        assert 'canonical_type_response' in env.state
        original_run(until)
    monkeypatch.setattr(env, '_run_until', run)
    native.reset(7)
    env.reset(7)
    assert len(calls) == 1 and calls[0][1] == 'buyer'
    np.testing.assert_array_equal(calls[0][0][:4], env.latent['component_offsets'][env.component])
    np.testing.assert_array_equal(env.theta[:4], np.zeros(4))
    for name in main.RAW_COLUMNS:
        pd.testing.assert_frame_equal(env.tables[name], native.tables[name])
    private = copy.deepcopy(env.state['canonical_type_response'])
    clone = copy.deepcopy(env)
    assert clone.state['canonical_type_response'] is not env.state['canonical_type_response']
    clone.state['canonical_type_response']['latent_coefficients'][0] = 999.
    assert env.state['canonical_type_response'] == private
    env.advance(1, 7)
    assert env.state['canonical_type_response'] == private and len(calls) == 1
    assert env.tables['orders'].empty  # A selected redemption never manufactures a purchase.
    assert env._features().shape == (39,)
    assert all(not {'canonical_type', 'latent_coefficients', 'canonical_probabilities', 'purchase_offset', 'return_offset', 'strength'} & set(env.tables[name])
               for name in main.RAW_COLUMNS)
    monkeypatch.setattr(env, '_run_until', original_run)
    env.reset(7)
    assert len(calls) == 2 and calls[0][2] == calls[1][2]
    assert env.state['canonical_type_response'] == private
    with pytest.raises(ValueError, match='explicit coupon hooks'):
        main.MainCampaignEnv(env.config, warmup_days=30, min_history_days=0,
            response_sampler=lambda *_: {})


@pytest.mark.parametrize('kind, sign', [('P', 1), ('SD', -1), ('ST', 0), ('LC', 0)])
def test_canonical_types_control_native_purchase_and_return_signs(factory, tmp_path, monkeypatch, kind, sign):
    env, _, _ = _canonical_env(factory, tmp_path, monkeypatch, kind)
    env.reset(7)
    at = env.now
    assert env._offsets(at) == {env.purchase_shift_name: 0., 'return_logit_shift': 0.}
    env.advance(1, 1)
    env._window['logit'] = 0.
    shifts = env._offsets(at + pd.Timedelta(days=1))
    assert shifts[env.purchase_shift_name] == pytest.approx(sign)
    assert np.sign(shifts['return_logit_shift']) == sign
    assert env._offsets(at + pd.Timedelta(days=35)) == {env.purchase_shift_name: 0., 'return_logit_shift': 0.}
    # The default hook reaches the actual fixed-critic action distribution.
    env._policy = np.array([[.5, 0., 0., .5, 0.], [0., 0., 0., 0., 1.]])
    env._shifted_policies = {0.: env._policy}
    env._active = {'decisions': 0, 'last_at': env.now, 'window_upper': env.episode_end, 'next_start': None}
    monkeypatch.setattr(env, '_context', lambda session: {})
    monkeypatch.setattr(main.shopping, 'policy', lambda *args, **kwargs: dict(zip(main.shopping.ACTIONS, [0., 0., 0., 0., 1.])))
    monkeypatch.setattr(env, '_close_session', lambda reason: None)
    env._plan()
    shifted = env._shifted_policies[float(sign)][0, 3]
    assert np.sign(shifted - .5) == sign


def test_paper_kernel_decays_by_receipt_week_and_keeps_used_expired_receipt_memory(factory, tmp_path, monkeypatch):
    env, _, _ = _canonical_env(factory, tmp_path, monkeypatch)
    env.reset(7)
    at = env.now
    env.advance(1, 1)
    for day, exposure in ((0, 1.), (7, .8), (14, .6), (21, .4), (28, .2), (35, 0.), (42, 0.)):
        offsets = env._offsets(at + pd.Timedelta(days=day))
        assert offsets[env.purchase_shift_name] == pytest.approx(exposure)
        assert offsets['return_logit_shift'] == pytest.approx(2 * exposure)
    env._receipts[0]['used'] = True
    env._receipts[0]['expires_at'] = at
    assert env._offsets(at + pd.Timedelta(days=28))[env.purchase_shift_name] == pytest.approx(.2)
    env._receipts.append({**env._receipts[0], 'sent_at': at + pd.Timedelta(days=7)})
    assert env._offsets(at)[env.purchase_shift_name] == pytest.approx(1.)  # Future sending is unavailable.
    assert env._offsets(at + pd.Timedelta(days=7))[env.purchase_shift_name] == pytest.approx(np.sqrt(.8**2 + 1.))
    env.state['canonical_type_response']['strength'] = 0.
    assert env._offsets(at + pd.Timedelta(days=7)) == {env.purchase_shift_name: 0., 'return_logit_shift': 0.}


def test_receipt_decay_refreshes_cached_gate_at_actual_start_without_new_noise(factory, tmp_path, monkeypatch):
    env, _, _ = _canonical_env(factory, tmp_path, monkeypatch)
    env.reset(7)
    at = env.now
    env.advance(1, 1)
    env._active = None
    candidates = [at + pd.Timedelta(days=day) for day in (7, 14, 21, 28)]
    env._window = {'lower': at, 'upper': at + pd.Timedelta(days=30), 'potential': candidates,
        'index': 0, 'logit': 0., 'draw': .65, 'entry': False, 'scope': 'fixture'}
    env._next_window = env._window['upper']
    env._last_start = at
    started = []
    monkeypatch.setattr(env, '_start_session', lambda when, next_start: started.append(when))
    visit_noise = copy.deepcopy(env.visit_rng.bit_generator.state)
    for day in (7, 14, 21, 28):
        env._run_until(at + pd.Timedelta(days=day, seconds=1))
    assert started == candidates[:3]  # The decayed effect fails the same .65 draw in week 5.
    assert env._window['draw'] == .65 and env.visit_rng.bit_generator.state == visit_noise
