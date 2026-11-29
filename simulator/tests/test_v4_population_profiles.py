import json

import numpy as np
import pytest

from simulate.v4.simulator.population_profiles import (
    aggregate_population, align_checkout_basket, make_catalog, prepare_population,
)


def test_population_generates_reproducible_profiles_and_baskets_without_source_ids():
    products = [{"product_id": "original-sku", "category_id": "original-category", "unit_price_minor": 1000}]
    profiles = [{"profile_id": "original-customer", "home_group": "buyer", "preferred_price_minor": 1000,
                 "product_weights": {"original-sku": 3}, "visit_probability_30d": 0.4, "choice_gap_seconds": [30]}]
    basket = {"items": [{"product_id": "original-sku", "quantity": 3}], "observed_count": 8}
    profiles[0]["checkout_templates"] = [basket]
    latent = {"mixture_weights": [0.5, 0.5], "profile_posteriors": {"original-customer": [0.2, 0.8]}}
    calibration = aggregate_population({"catalog": products, "profiles": profiles, "latent_shopping": latent,
                                        "distributions": {"checkout_templates": [basket]}})
    assert "original-" not in json.dumps(calibration)

    def generated():
        rng = np.random.default_rng(42)
        catalog = make_catalog(calibration, rng)
        groups, sample = prepare_population(calibration, catalog, rng)
        return catalog, groups, [sample(i) for i in range(2)]

    catalog, groups, profiles = generated()
    assert (catalog, groups, profiles) == generated()
    sku = catalog[0]["product_id"]
    assert {profile["profile_id"] for profile in profiles} == {"SYN000000000", "SYN000000001"}
    assert all(profile["component_probabilities"] == [0.2, 0.8] and profile["product_weights"] == {sku: 1}
               and profile["checkout_preference_share"] == 1.0 for profile in profiles)
    templates = groups["buyer"]["checkout_templates"]
    assert all(template["items"] == [{"product_id": sku, "quantity": 3}] for template in templates)
    assert sum(template["observed_count"] for template in templates) == 8


def test_population_checkout_reuses_favorites_at_the_selected_price():
    products = {sku: {"unit_price_minor": price}
                for sku, price in {"A": 100, "B": 100, "C": 100, "D": 500, "E": 505}.items()}
    profile = {"product_weights": {"B": 3, "C": 2, "E": 1}, "checkout_preference_share": 1.0}
    basket = {"A": 2, "B": 4, "D": 1}
    aligned = align_checkout_basket(basket, profile, products, np.random.default_rng(42), cart={})
    assert aligned == {"C": 2, "B": 4, "D": 1}
    assert basket == {"A": 2, "B": 4, "D": 1}


def test_checkout_selects_template_variety_from_cart_without_mutating_inputs():
    products = {sku: {"unit_price_minor": price} for sku, price in
                {"template-a": 100, "template-b": 100, "held-a": 102, "held-b": 105, "other": 500}.items()}
    basket, cart = {"template-a": 2, "template-b": 2}, {"held-a": 3, "held-b": 1, "other": 5}
    result = align_checkout_basket(basket, {"checkout_preference_share": 0}, products,
                                    np.random.default_rng(42), cart=cart)
    assert result == {"held-a": 3, "held-b": 1}
    assert cart == {"held-a": 3, "held-b": 1, "other": 5}
    assert basket == {"template-a": 2, "template-b": 2}


def test_checkout_compares_full_sku_cost_before_unit_price():
    products = {sku: {"unit_price_minor": price} for sku, price in
                {"target": 100, "close": 100, "other": 105}.items()}
    assert align_checkout_basket({"target": 1}, {}, products, np.random.default_rng(42),
                                  cart={"close": 100, "other": 1}) == {"other": 1}


def test_cart_checkout_buys_one_sku_if_every_full_line_exceeds_target():
    products = {sku: {"unit_price_minor": price} for sku, price in
                {"target": 100, "A": 100, "B": 500}.items()}
    assert align_checkout_basket({"target": 1}, {}, products, np.random.default_rng(42),
                                  cart={"A": 5, "B": 2}) == {"A": 5}


def test_cart_checkout_prefers_affordable_full_sku_over_closer_overspend():
    products = {sku: {"unit_price_minor": price} for sku, price in
                {"target": 100, "affordable": 60, "overspend": 105}.items()}
    assert align_checkout_basket({"target": 1}, {}, products, np.random.default_rng(42),
                                  cart={"affordable": 1, "overspend": 1}) == {"affordable": 1}


def test_checkout_combines_fitting_cart_skus_and_leaves_expensive_other_goods():
    products = {sku: {"unit_price_minor": price} for sku, price in
                {"target-a": 100, "target-b": 100, "A": 100, "B": 100, "C": 1000}.items()}
    assert align_checkout_basket({"target-a": 2, "target-b": 2}, {}, products, np.random.default_rng(42),
                                  cart={"A": 2, "B": 2, "C": 1}) == {"A": 2, "B": 2}


def test_checkout_does_not_fill_template_variety_with_poorly_fitting_cart_goods():
    products = {pid: {"unit_price_minor": 100} for pid in ("target-a", "target-b", "A", "B")}
    assert align_checkout_basket({"target-a": 2, "target-b": 1}, {}, products, np.random.default_rng(42),
                                  cart={"A": 2, "B": 20}) == {"A": 2}


@pytest.mark.parametrize("template_quantity", [1, 8])
def test_selected_cart_sku_buys_all_held_units_without_buying_other_skus(template_quantity):
    products = {pid: {"unit_price_minor": price} for pid, price in (("A", 100), ("B", 500), ("direct", 100))}
    basket, cart = {"direct": template_quantity}, {"A": 5, "B": 2}
    result = align_checkout_basket(basket, {}, products, np.random.default_rng(42), cart=cart)
    assert result == {"A": 5}
    assert cart == {"A": 5, "B": 2} and basket == {"direct": template_quantity}


def test_checkout_buys_available_cart_skus_without_filling_with_direct_items():
    products = {pid: {"unit_price_minor": 100} for pid in ("A", "B", "held", "empty")}
    assert align_checkout_basket({"A": 3, "B": 2}, {}, products, np.random.default_rng(42),
                                  cart={"held": 7, "empty": 0}) == {"held": 7}


@pytest.mark.parametrize("basket,expected", [({"B": 1}, {"B": 2}), ({"direct": 1}, {"A": 2})])
def test_equal_price_cart_ties_prefer_template_sku_then_stable_id(basket, expected):
    products = {pid: {"unit_price_minor": 100} for pid in ("A", "B", "direct")}
    assert align_checkout_basket(basket, {}, products, np.random.default_rng(42),
                                  cart={"B": 2, "A": 2}) == expected


def test_equal_cost_and_quantity_cart_ties_prefer_customer_favorites():
    products = {pid: {"unit_price_minor": 100} for pid in ("A", "B")}
    profile = {"product_weights": {"A": 1, "B": 3}, "checkout_preference_share": 1}
    assert align_checkout_basket({"A": 1}, profile, products, np.random.default_rng(42),
                                  cart={"A": 2, "B": 2}) == {"B": 2}


def test_empty_cart_preserves_direct_checkout():
    products = {pid: {"unit_price_minor": 100} for pid in ("A", "B")}
    basket = {"A": 3, "B": 2}
    result = align_checkout_basket(basket, {}, products, np.random.default_rng(42), cart={"A": 0})
    assert result == basket == {"A": 3, "B": 2}
