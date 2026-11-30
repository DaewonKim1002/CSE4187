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
    assert result == {"held-a": 2, "held-b": 1, "template-b": 1}
    assert cart == {"held-a": 3, "held-b": 1, "other": 5}
    assert basket == {"template-a": 2, "template-b": 2}


def test_checkout_matches_unit_price_without_buying_the_whole_held_quantity():
    products = {sku: {"unit_price_minor": price} for sku, price in
                {"target": 100, "close": 100, "other": 105}.items()}
    assert align_checkout_basket({"target": 1}, {}, products, np.random.default_rng(42),
                                  cart={"close": 100, "other": 1}) == {"close": 1}


def test_cart_checkout_takes_only_the_sampled_units_from_large_held_lines():
    products = {sku: {"unit_price_minor": price} for sku, price in
                {"target": 100, "A": 100, "B": 500}.items()}
    assert align_checkout_basket({"target": 1}, {}, products, np.random.default_rng(42),
                                  cart={"A": 5, "B": 2}) == {"A": 1}


def test_cart_checkout_prefers_the_closer_sampled_unit_price():
    products = {sku: {"unit_price_minor": price} for sku, price in
                {"target": 100, "affordable": 60, "overspend": 105}.items()}
    assert align_checkout_basket({"target": 1}, {}, products, np.random.default_rng(42),
                                  cart={"affordable": 1, "overspend": 1}) == {"overspend": 1}


def test_checkout_combines_fitting_cart_skus_and_leaves_expensive_other_goods():
    products = {sku: {"unit_price_minor": price} for sku, price in
                {"target-a": 100, "target-b": 100, "A": 100, "B": 100, "C": 1000}.items()}
    assert align_checkout_basket({"target-a": 2, "target-b": 2}, {}, products, np.random.default_rng(42),
                                  cart={"A": 2, "B": 2, "C": 1}) == {"A": 2, "B": 2}


def test_checkout_bounds_each_selected_cart_sku_by_its_assigned_template_line():
    products = {pid: {"unit_price_minor": 100} for pid in ("target-a", "target-b", "A", "B")}
    assert align_checkout_basket({"target-a": 2, "target-b": 1}, {}, products, np.random.default_rng(42),
                                  cart={"A": 2, "B": 20}) == {"A": 2, "B": 1}


@pytest.mark.parametrize("template_quantity,expected", [(1, {"A": 1}), (8, {"A": 5, "direct": 3})])
def test_selected_cart_sku_is_partial_and_unfilled_units_keep_the_direct_target(template_quantity, expected):
    products = {pid: {"unit_price_minor": price} for pid, price in (("A", 100), ("B", 500), ("direct", 100))}
    basket, cart = {"direct": template_quantity}, {"A": 5, "B": 2}
    result = align_checkout_basket(basket, {}, products, np.random.default_rng(42), cart=cart)
    assert result == expected and sum(result.values()) == template_quantity
    assert cart == {"A": 5, "B": 2} and basket == {"direct": template_quantity}


def test_checkout_preserves_sampled_size_with_direct_remainder_when_cart_variety_is_insufficient():
    products = {pid: {"unit_price_minor": 100} for pid in ("A", "B", "held", "empty")}
    assert align_checkout_basket({"A": 3, "B": 2}, {}, products, np.random.default_rng(42),
                                  cart={"held": 7, "empty": 0}) == {"held": 3, "B": 2}


@pytest.mark.parametrize("basket,expected", [({"B": 1}, {"B": 1}), ({"direct": 1}, {"A": 1})])
def test_equal_price_cart_ties_prefer_template_sku_then_stable_id(basket, expected):
    products = {pid: {"unit_price_minor": 100} for pid in ("A", "B", "direct")}
    assert align_checkout_basket(basket, {}, products, np.random.default_rng(42),
                                  cart={"B": 2, "A": 2}) == expected


def test_equal_cost_and_quantity_cart_ties_prefer_customer_favorites():
    products = {pid: {"unit_price_minor": 100} for pid in ("A", "B")}
    profile = {"product_weights": {"A": 1, "B": 3}, "checkout_preference_share": 1}
    assert align_checkout_basket({"A": 1}, profile, products, np.random.default_rng(42),
                                  cart={"A": 2, "B": 2}) == {"B": 1}


def test_empty_cart_preserves_direct_checkout():
    products = {pid: {"unit_price_minor": 100} for pid in ("A", "B")}
    basket = {"A": 3, "B": 2}
    result = align_checkout_basket(basket, {}, products, np.random.default_rng(42), cart={"A": 0})
    assert result == basket == {"A": 3, "B": 2}


def _fulfillment(rows):
    return {"type": "source_observed_checkout_cart_fraction", "fraction_counts": rows}


@pytest.mark.parametrize("fraction,expected", [
    ([0, 1, 1], {"target": 4}),
    ([1, 2, 1], {"held": 2, "target": 2}),
    ([1, 1, 1], {"held": 4}),
])
def test_observed_fraction_controls_partial_cart_allocation_and_preserves_target_size(fraction, expected):
    products = {sku: {"unit_price_minor": 100} for sku in ("target", "held")}
    basket, cart = {"target": 4}, {"held": 240}
    first = align_checkout_basket(basket, {}, products, np.random.default_rng(42), cart=cart,
                                  cart_fulfillment=_fulfillment([fraction]))
    again = align_checkout_basket(basket, {}, products, np.random.default_rng(42), cart=cart,
                                  cart_fulfillment=_fulfillment([fraction]))
    assert first == again == expected
    assert sum(first.values()) == 4 and sum(products[sku]["unit_price_minor"] * qty for sku, qty in first.items()) == 400
    assert cart == {"held": 240} and basket == {"target": 4}


def test_fractional_unit_rounding_preserves_observed_mean_instead_of_always_rounding_down():
    products = {sku: {"unit_price_minor": 100} for sku in ("target", "held")}
    rng = np.random.default_rng(42)
    fractions = _fulfillment([[1, 3, 1]])
    quantities = [align_checkout_basket({"target": 1}, {}, products, rng,
        cart={"held": 240}, cart_fulfillment=fractions).get("held", 0) for _ in range(3000)]
    assert set(quantities) == {0, 1}
    assert np.mean(quantities) == pytest.approx(1 / 3, abs=.03)


def test_selected_cart_sku_cannot_collide_with_another_original_direct_line():
    products = {sku: {"unit_price_minor": 100} for sku in ("A", "B")}
    cart = {"B": 240}
    result = align_checkout_basket({"A": 1, "B": 1}, {}, products, np.random.default_rng(42), cart=cart)
    assert result == {"A": 1, "B": 1} and cart == {"B": 240}


def test_same_sku_direct_remainder_is_bounded_by_its_original_target_line():
    products = {sku: {"unit_price_minor": 100} for sku in ("A", "B")}
    result = align_checkout_basket({"A": 3, "B": 2}, {}, products, np.random.default_rng(42),
        cart={"A": 240}, cart_fulfillment=_fulfillment([[1, 5, 1]]))
    # At SKU grain the direct A remainder consumes real held A too; no fictitious inventory is created.
    assert result == {"A": 3, "B": 2}


@pytest.mark.parametrize("rows", [[], [[1, 0, 1]], [[2, 1, 1]], [[1, 1, 0]], [[True, 1, 1]]])
def test_invalid_fulfillment_fractions_are_rejected(rows):
    products = {"A": {"unit_price_minor": 100}}
    with pytest.raises(ValueError, match="capacity fractions"):
        align_checkout_basket({"A": 1}, {}, products, np.random.default_rng(42),
            cart={"A": 240}, cart_fulfillment=_fulfillment(rows))
