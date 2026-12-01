from collections import Counter
from copy import deepcopy
import hashlib
import json

import numpy as np
import pandas as pd
import pytest

from simulate.v4.simulator.item_choice import (
    ACTIONS, ITEM_RELATIONS, POPULATION_ITEM_TYPE, PURCHASE_ITEM_FEATURES,
    compile_population_items, fit_population_item_choice, population_item_probabilities,
    population_purchase_item_weights, sample_population_item, validate_population_item_choice,
)
from simulate.v4.simulator.population_profiles import align_checkout_basket


def kernel(counts=(2, 3, 4, 1)):
    block = {"count": sum(counts), "relation_counts": dict(zip(ITEM_RELATIONS, counts)),
        "price_log_ratio": {r: {"count": n, "mean": 0., "std": 1., "min": -10., "max": 10.}
                            for r, n in zip(ITEM_RELATIONS, counts) if n},
        "same_category": {r: {"same": 0, "total": 0} for r, n in zip(ITEM_RELATIONS, counts) if n}}
    group = {"actions": {action: deepcopy(block) for action in ACTIONS}, "transitions": {}}
    return {"schema_version": 1, "type": POPULATION_ITEM_TYPE, "actions": list(ACTIONS),
        "relations": list(ITEM_RELATIONS), "global": group, "home_groups": {"buyer": deepcopy(group)},
        "purchase_selection": {"features": list(PURCHASE_ITEM_FEATURES), "coefficients": [0., 0., -10.]},
        "fit": {"cutoff_at": "2020-01-29T00:00:00Z", "seed": 42, "cart_expiry_weeks": 4,
                "training_rows": 10, "training_users": 1, "positive_catalog_products": 5}}


def products():
    return {pid: {"product_id": pid, "category_id": "SC1", "unit_price_minor": 100} for pid in "ABCDE"}


def test_disjoint_source_relations_retain_masses_and_offer_unseen_synthetic_skus():
    catalog = products()
    probability, detail = population_item_probabilities(kernel(),
        {"home_group": "buyer", "preferred_price_minor": 100, "product_weights": {"A": 1}},
        "cart", "view", "A", catalog, held={"A": 1, "B": 2}, exposures={"A": 1, "B": 2, "C": 3})
    assert probability == {"A": .2, "B": .3, "C": .4, "D": .05, "E": .05}
    assert detail["effective_relation_probabilities"] == dict(zip(ITEM_RELATIONS, (.2, .3, .4, .1)))


def test_unseen_price_support_comes_from_source_ratio_not_favorite_list():
    model = kernel((0, 0, 0, 1))
    for scope in (model["global"], model["home_groups"]["buyer"]):
        scope["actions"]["cart"]["price_log_ratio"]["unseen"].update(min=np.log(.9), max=np.log(1.1))
    catalog = products()
    for pid, price in zip("ABCDE", (20, 95, 100, 105, 500)):
        catalog[pid]["unit_price_minor"] = price
    probability, _ = population_item_probabilities(model, {"home_group": "buyer", "preferred_price_minor": 100},
        "cart", "start", None, catalog)
    assert set(probability) == {"B", "C", "D"}
    assert sum(probability.values()) == pytest.approx(1)


@pytest.mark.parametrize('action', ['view', 'cart'])
def test_personal_price_preference_moves_item_support_without_changing_catalog_prices(action):
    model = kernel((0, 0, 0, 1))
    for scope in (model['global'], model['home_groups']['buyer']):
        scope['actions'][action]['price_log_ratio']['unseen'].update(min=np.log(.9), max=np.log(1.1))
    catalog = {pid: {'unit_price_minor': price, 'category_id': 'SC1'}
               for pid, price in (('lowA',95),('lowB',105),('highA',950),('highB',1050))}
    original = deepcopy(catalog)
    def probability(price):
        return population_item_probabilities(model, {'home_group':'buyer','preferred_price_minor':price},
            action, 'start', None, catalog)[0]
    assert set(probability(100)) == {'lowA','lowB'}
    assert set(probability(1000)) == {'highA','highB'}
    assert catalog == original


def test_removal_never_invents_inventory_and_empty_inventory_has_no_choice():
    profile = {"home_group": "buyer", "preferred_price_minor": 100}
    assert population_item_probabilities(kernel(), profile, "remove", "start", None, products(), held={"B": 2})[0] == {"B": 1}
    assert population_item_probabilities(kernel(), profile, "remove", "start", None, products(), held={})[0] == {}


def test_category_mixture_stays_finite_when_price_likelihoods_have_different_scales():
    model = kernel((0, 0, 0, 2))
    for scope in (model["global"], model["home_groups"]["buyer"]):
        block = scope["actions"]["view"]
        block["price_log_ratio"]["unseen"]["std"] = .001
        block["same_category"]["unseen"] = {"same": 1, "total": 2}
    catalog = {pid: {"unit_price_minor": price, "category_id": category} for pid, price, category in
               (("previous", 100, "X"), ("A", 100, "X"), ("B", 200, "Y"))}
    probability, _ = population_item_probabilities(model, {"home_group": "buyer", "preferred_price_minor": 100},
        "view", "cart", "previous", catalog, exposures={"previous": 1})
    assert probability == {"A": .5, "B": .5}


def test_sampler_matches_probability_api_and_is_reproducible_without_mutating_private_state():
    catalog, held, exposures = products(), {"A": 1, "B": 2}, Counter(A=1, B=2, C=3)
    original = deepcopy((catalog, held, exposures))
    profile = {"home_group": "buyer", "preferred_price_minor": 100}
    index = compile_population_items(catalog)
    def sample():
        rng = np.random.default_rng(42)
        return Counter(sample_population_item(kernel(), profile, "cart", "view", "A", catalog, rng,
            held=held, exposures=exposures, catalog_index=index)[0] for _ in range(1500))
    drawn = sample()
    assert drawn == sample()
    assert max(abs(drawn[pid]/1500-target) for pid, target in {"A": .2, "B": .3, "C": .4, "D": .05, "E": .05}.items()) < .035
    assert (catalog, held, exposures) == original


def test_purchase_head_preserves_template_units_and_partial_cart_quantity():
    catalog = products()
    catalog["B"]["unit_price_minor"] = 500
    model = kernel()
    weights = population_purchase_item_weights(model, ["A", "B"], {"A": 240, "B": 1}, {}, catalog, 100)
    assert weights[0] > .999
    basket, held = {"C": 1, "D": 1}, {"A": 240, "B": 1}
    result = align_checkout_basket(basket, {}, catalog, np.random.default_rng(42), cart=held, item_choice=model)
    assert sum(result.values()) == 2 and result["A"] == 1 and max(result.values()) == 1
    assert held == {"A": 240, "B": 1} and basket == {"C": 1, "D": 1}


def source_rows():
    uid = next(i for i in range(100) if hashlib.sha256(f"42:{i}".encode()).digest()[0] < 205)
    actions = [("view", "donor-A"), ("cart", "donor-A"), ("view", "donor-B"), ("cart", "donor-B"),
               ("purchase", "donor-B"), ("remove", "donor-A"), ("cart", "donor-A")]
    return pd.DataFrame([{"user_id": uid, "product_id": pid, "action": action, "session": "donor-session",
        "source_event_id": i, "at": pd.Timestamp("2020-01-01", tz="UTC")+pd.Timedelta(minutes=i),
        "price_minor": 100 if pid == "donor-A" else 120} for i, (action, pid) in enumerate(actions)])


def test_fit_excludes_future_targets_and_heldout_users_and_serializes_no_individual_ids():
    rows = source_rows()
    catalog = [{"product_id": "donor-A", "unit_price_minor": 100, "category_id": "real-category"},
               {"product_id": "donor-B", "unit_price_minor": 120, "category_id": "real-category"}]
    before = fit_population_item_choice(rows, catalog, "2020-01-29T00:00:00Z")
    excluded = rows.copy()
    excluded["at"] += pd.Timedelta(weeks=8)
    heldout = rows.copy()
    heldout["user_id"] = next(i for i in range(100) if hashlib.sha256(f"42:{i}".encode()).digest()[0] >= 205)
    after = fit_population_item_choice(pd.concat([rows, excluded, heldout]), catalog, "2020-01-29T00:00:00Z")
    assert before == after
    assert "donor-" not in json.dumps(before) and "real-category" not in json.dumps(before)
    assert before["source_audit"]["cart_rows_already_held"] == 0
    assert before["fit"]["cart_expiry_weeks"] == 4


def test_fitted_readd_relation_replays_four_week_expiry_boundary():
    rows = source_rows().iloc[:2].copy()
    later = rows.iloc[1:].copy()
    later["at"] += pd.Timedelta(weeks=4)
    later["source_event_id"] += 10
    data = pd.concat([rows, later])
    catalog = [{"product_id": "donor-A", "unit_price_minor": 100}]
    model = fit_population_item_choice(data, catalog, "2020-02-10T00:00:00Z")
    assert model["source_audit"]["cart_rows_already_held"] == 0
    later["at"] -= pd.Timedelta(seconds=1)
    model = fit_population_item_choice(pd.concat([rows, later]), catalog, "2020-02-10T00:00:00Z")
    assert model["source_audit"]["cart_rows_already_held"] == 1


@pytest.mark.parametrize("mutate", [
    lambda m: m["purchase_selection"].update(coefficients=[0, float("nan"), 0]),
    lambda m: m["global"]["actions"]["view"]["relation_counts"].update(held=-1),
    lambda m: m["fit"].update(cutoff_at="2020-01-29"),
    lambda m: m["fit"].update(cart_expiry_weeks=True),
    lambda m: m["global"].pop("actions"),
    lambda m: m["global"]["actions"]["view"].pop("price_log_ratio"),
])
def test_invalid_aggregate_models_fail_at_validation(mutate):
    model = kernel()
    mutate(model)
    with pytest.raises(ValueError):
        validate_population_item_choice(model)


def test_schema2_price_mass_is_invariant_to_duplicate_catalog_density():
    model = kernel((0, 0, 0, 2))
    model['schema_version'] = 2
    for scope in (model['global'], model['home_groups']['buyer']):
        scope['actions']['view']['price_log_ratio']['unseen'].update(mean=0., std=1., min=-2., max=2.)
    profile = {'home_group': 'buyer', 'preferred_price_minor': 100}
    catalog = {'low': {'unit_price_minor': 50}, 'high': {'unit_price_minor': 200}}
    def probabilities(products):
        return population_item_probabilities(model, profile, 'view', 'start', None, products)[0]
    before = probabilities(catalog)
    catalog.update({f'low{i}': {'unit_price_minor': 50} for i in range(99)})
    after = probabilities(catalog)
    assert before == pytest.approx({'low': .5, 'high': .5})
    assert after['high'] == pytest.approx(before['high'])
    assert sum(p for pid, p in after.items() if pid != 'high') == pytest.approx(.5)
    assert after['low'] == pytest.approx(.005)


def test_schema2_price_cells_integrate_observed_gaussian_and_degenerate_support():
    from scipy.special import ndtr
    from simulate.v4.simulator.item_choice import _price_grid_weights
    prices = np.array([-1., 0., 1.])
    weights = _price_grid_weights(prices, {'mean': 0., 'std': 1., 'min': -2., 'max': 2.})
    expected = np.diff(ndtr([-np.inf, -.5, .5, np.inf]))
    assert weights == pytest.approx(expected)
    assert _price_grid_weights(prices, {'mean': .1, 'std': 0., 'min': .1, 'max': .1}) == pytest.approx([0., 1., 0.])


def test_schema2_unmatched_remove_audited_but_never_fitted_as_feasible_target():
    rows = source_rows()
    unmatched = rows.iloc[:1].copy()
    unmatched['action'] = 'remove'
    unmatched['at'] -= pd.Timedelta(minutes=1)
    unmatched['source_event_id'] = -1
    catalog = [{'product_id': 'donor-A', 'unit_price_minor': 100}, {'product_id': 'donor-B', 'unit_price_minor': 120}]
    model = fit_population_item_choice(pd.concat([unmatched, rows]), catalog, '2020-01-29T00:00:00Z')
    assert model['schema_version'] == 2
    assert model['source_audit']['remove_rows'] == 2
    assert model['source_audit']['remove_fitted_rows'] == 1
    assert model['source_audit']['unmatched_remove_rows_excluded_from_item_fit'] == 1
    assert model['global']['actions']['remove']['relation_counts']['unseen'] == 0


def test_reserved97_users_excluded_before_item_summaries_or_purchase_fit():
    rows = source_rows()
    train_uid = next(i for i in range(1000) if all(hashlib.sha256(f'{seed}:{i}'.encode()).digest()[0] < 205 for seed in (42, 97)))
    rows['user_id'] = train_uid
    excluded = rows.copy()
    excluded['user_id'] = next(i for i in range(1000) if hashlib.sha256(f'42:{i}'.encode()).digest()[0] < 205
        and hashlib.sha256(f'97:{i}'.encode()).digest()[0] >= 205)
    excluded['price_minor'] = 999999
    catalog = [{'product_id': 'donor-A', 'unit_price_minor': 100}, {'product_id': 'donor-B', 'unit_price_minor': 120}]
    def fit(data):
        return fit_population_item_choice(data, catalog, '2020-01-29T00:00:00Z', training_fold_seed=97)
    assert fit(rows) == fit(pd.concat([rows, excluded]))


def test_schema2_extrema_do_not_exclude_positive_catalog_prices():
    model = kernel((0, 0, 0, 2))
    model['schema_version'] = 2
    for scope in (model['global'], model['home_groups']['buyer']):
        scope['actions']['view']['price_log_ratio']['unseen'].update(min=-.1, max=.1)
    catalog = {'low': {'unit_price_minor': 25}, 'mid': {'unit_price_minor': 100}, 'high': {'unit_price_minor': 400}}
    p, _ = population_item_probabilities(model, {'home_group': 'buyer', 'preferred_price_minor': 100},
        'view', 'start', None, catalog)
    assert set(p) == set(catalog) and min(p.values()) > 0
    assert sum(p.values()) == pytest.approx(1)


def test_schema2_sparse_relation_and_category_use_one_global_empirical_observation():
    model = kernel((0, 1, 1, 2))
    model['schema_version'] = 2
    local = deepcopy(model['home_groups']['buyer']['actions']['view'])
    local.update(count=1, relation_counts=dict(zip(ITEM_RELATIONS, (0, 0, 0, 1))))
    local['price_log_ratio'] = {'unseen': {'count': 1, 'mean': 0., 'std': 0., 'min': 0., 'max': 0.}}
    local['same_category'] = {'unseen': {'same': 0, 'total': 1}}
    model['home_groups']['buyer']['transitions']['view:unheld'] = {'view': local}
    for row in model['global']['actions']['view']['same_category'].values():
        row.update(same=1, total=2)
    catalog = {'prev': {'unit_price_minor': 100, 'category_id': 'X'},
               'held': {'unit_price_minor': 90, 'category_id': 'Y'},
               'exposed': {'unit_price_minor': 110, 'category_id': 'Y'},
               'new_same': {'unit_price_minor': 120, 'category_id': 'X'},
               'new_other': {'unit_price_minor': 80, 'category_id': 'Y'}}
    p, detail = population_item_probabilities(model, {'home_group': 'buyer', 'preferred_price_minor': 100},
        'view', 'view', 'prev', catalog, held={'held': 1}, exposures={'exposed': 1, 'prev': 1})
    assert detail['posterior_relation_probabilities'] == dict(zip(ITEM_RELATIONS, (0., .125, .125, .75)))
    assert p['held'] == pytest.approx(.125) and p['exposed'] == pytest.approx(.125)
    assert p['new_same'] == pytest.approx(.75 * .25)
    assert p['new_other'] == pytest.approx(.75 * .75)


def test_schema3_whole_sku_mixture_sums_overlapping_branch_support_with_two_draws():
    model = kernel((2, 3, 4, 1))
    model['schema_version'] = 2
    local = deepcopy(model['home_groups']['buyer']['actions']['view'])
    local.update(count=1, relation_counts=dict(zip(ITEM_RELATIONS, (0, 0, 0, 1))))
    local['price_log_ratio'] = {'unseen': {'count':1,'mean':0.,'std':1.,'min':-1.,'max':1.}}
    local['same_category'] = {'unseen': {'same':0,'total':0}}
    model['home_groups']['buyer']['transitions']['view:held'] = {'view':local}
    profile = {'home_group':'buyer','preferred_price_minor':100}
    kwargs = {'held':{'A':1,'B':1},'exposures':{'A':1,'B':1,'C':1}}
    args = (profile, 'view', 'view', 'A', products())
    p = population_item_probabilities(model, *args, **kwargs)[0]
    global_model = deepcopy(model); global_model['home_groups']={}; global_model['global']['transitions']={}
    q = population_item_probabilities(global_model, *args, **kwargs)[0]
    mixed = deepcopy(model); mixed['schema_version']=3; mixed['joint_shrinkage']={'concentration':4.,'parent':'global_action'}
    actual, detail = population_item_probabilities(mixed, *args, **kwargs)
    assert actual == pytest.approx({pid:.2*p[pid]+.8*q[pid] for pid in p}, rel=0, abs=1e-14)
    assert sum(actual.values()) == pytest.approx(1)
    assert detail['effective_relation_probabilities'] == pytest.approx({
        'previous':actual['A'],'held':actual['B'],'exposed':actual['C'],'unseen':actual['D']+actual['E']})
    first, second = np.random.default_rng(73), np.random.default_rng(73)
    sample_population_item(mixed, *args, first, **kwargs)
    second.random(2)
    assert first.bit_generator.state == second.bit_generator.state


def test_schema3_anchor_preserves_prior_inventory_without_fitting_prior_or_future_profile():
    from simulate.v4.simulator.item_choice import _population_item_records
    rows = source_rows().iloc[:3].copy()
    before = rows.iloc[:2].copy()
    before['at'] -= pd.Timedelta(weeks=1)
    before['session'] = 'prior';before['source_event_id'] -= 10
    rows['action'] = ['remove','view','purchase']
    rows['price_minor'] = [999999,999999,999999]
    data = pd.concat([before,rows])
    catalog = [{'product_id':'donor-A','unit_price_minor':100},{'product_id':'donor-B','unit_price_minor':120}]
    records = list(_population_item_records(data,catalog,pd.Timestamp('2020-01-29T00:00:00Z'),
        cart_expiry_weeks=4,profile_anchor_at=pd.Timestamp('2020-01-01T00:00:00Z')))
    assert len(records) == len(rows)
    assert records[0]['held_before'] is True
    assert all(record['home_group']=='cart_without_purchase' for record in records)
    assert records[0]['price_log_ratio'] == 0.


def test_schema3_fitter_excludes101_labels_and_serializes_explicit_anchor_and_mixture():
    rows = source_rows()
    rows['user_id'] = next(i for i in range(1000) if all(hashlib.sha256(f'{s}:{i}'.encode()).digest()[0]<205 for s in (42,97,101)))
    prior = rows.iloc[:1].copy();prior['at']-=pd.Timedelta(weeks=1);prior['source_event_id']-=10
    source = pd.concat([prior,rows])
    excluded = source.copy()
    excluded['user_id'] = next(i for i in range(1000) if all(hashlib.sha256(f'{s}:{i}'.encode()).digest()[0]<205 for s in (42,97))
        and hashlib.sha256(f'101:{i}'.encode()).digest()[0]>=205)
    excluded['price_minor'] = 999999
    catalog = [{'product_id':'donor-A','unit_price_minor':100},{'product_id':'donor-B','unit_price_minor':120}]
    def fit(data):
        return fit_population_item_choice(data,catalog,'2020-01-29T00:00:00Z',training_fold_seed=97,
            additional_training_seeds=(101,),profile_anchor_at='2020-01-01T00:00:00Z',joint_shrinkage=16.)
    model = fit(source)
    assert model == fit(pd.concat([source,excluded]))
    assert model['schema_version'] == 3 and model['joint_shrinkage']['concentration'] == 16.
    assert model['fit']['training_user_seeds'] == [42,97,101]
    assert model['source_audit']['view_rows'] == int(rows.action.eq('view').sum())
    validate_population_item_choice(model)
    model['joint_shrinkage']['concentration'] = True
    with pytest.raises(ValueError,match='shrinkage'):
        validate_population_item_choice(model)
