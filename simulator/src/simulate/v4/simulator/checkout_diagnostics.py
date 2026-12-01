"""Private RNG-free recording and exact replay of one actual checkout per customer."""
from copy import deepcopy
from fractions import Fraction
import hashlib
import json

import numpy as np

PRICE_LOWER = (1, 100, 250, 500, 1000, 2500, 5000, 10000)
UNIT_LOWER = (1, 2, 3, 5, 9, 17)


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False,
        default=lambda item: item.tolist() if isinstance(item, np.ndarray) else item.item()).encode()).hexdigest()


def replay_rng(state):
    if state.get('bit_generator') != 'PCG64':
        raise ValueError('checkout replay requires its recorded PCG64 generator')
    generator = np.random.Generator(np.random.PCG64(0))
    generator.bit_generator.state = deepcopy(state)
    return generator


def record_intent(trace, units, means, baseweights, personalweights, chosen_index,
                  preference, rng_before, rng_after):
    """Call after the real choice; recording draws nothing and uses the materialized bank."""
    units, means, base, personal = map(np.asarray, (units, means, baseweights, personalweights))
    if (units.ndim != 1 or not len(units) or any(value.shape != units.shape for value in (means, base, personal))
            or not all(np.isfinite(value).all() for value in (units, means, base, personal))
            or (units < 1).any() or (means < 1).any() or (base < 0).any() or (personal < 0).any()
            or not np.isclose(personal.sum(), 1., rtol=0, atol=1e-12)
            or not 0 <= chosen_index < len(units)):
        raise ValueError('checkout trace needs its finite actual materialized choice bank')
    labels = (np.searchsorted(UNIT_LOWER, units, side='right') - 1) * 8 + np.searchsorted(PRICE_LOWER, means, side='right') - 1
    trace['intent'] = {'units': units.tolist(), 'means': means.tolist(), 'baseweights': base.tolist(),
        'personalweights': personal.tolist(), 'chosen_index': int(chosen_index), 'preference': list(preference),
        'probabilities48': np.bincount(labels, weights=personal, minlength=48).tolist(),
        'chosen_class': int(labels[chosen_index]), 'rng_before': deepcopy(rng_before), 'rng_after': deepcopy(rng_after)}


def first_unit_law(basket, profile, products, cart, fulfillment, item_choice, exposures):
    """Exact first purchased unit, including coincident direct-SKU cart consumption."""
    target = next(iter(basket))
    held = {pid: int(quantity) for pid, quantity in (cart or {}).items() if quantity > 0}
    law = {target: 1.}
    if held:
        capacity = min(sum(held.values()), sum(basket.values()))
        if fulfillment is None:
            positive = 1.
        else:
            rows = fulfillment['fraction_counts']
            total = sum(row[2] for row in rows)
            positive = float(sum((min(Fraction(capacity * numerator, denominator), 1) * count
                                  for numerator, denominator, count in rows), Fraction(0)) / total)
        candidates = [pid for pid in held if pid == target or pid not in basket]
        if candidates and positive:
            if item_choice is not None:
                from .item_choice import population_purchase_item_weights
                weights = population_purchase_item_weights(item_choice, candidates, held, exposures or {}, products,
                                                            products[target]['unit_price_minor'])
            else:
                preferred = profile.get('product_weights', {})
                selected = min(candidates, key=lambda pid: (abs(products[pid]['unit_price_minor'] - products[target]['unit_price_minor']),
                               -preferred.get(pid, 0), pid != target, pid))
                weights = [float(pid == selected) for pid in candidates]
            law = {target: 1 - positive}
            for pid, weight in zip(candidates, weights):
                law[pid] = law.get(pid, 0.) + positive * float(weight)
    prices = np.zeros(8)
    for pid, probability in law.items():
        prices[np.searchsorted(PRICE_LOWER, products[pid]['unit_price_minor'], side='right') - 1] += probability
    if not np.isclose(prices.sum(), 1., rtol=0, atol=1e-12):
        raise ValueError('first purchased-unit probability law is not normalized')
    return prices.tolist(), float(sum(probability for pid, probability in law.items() if held.get(pid, 0) > 0))


def trace_alignment(trace, align, basket, profile, products, rng, *, cart=None,
                    cart_fulfillment=None, item_choice=None, item_exposures=None):
    """Wrap the real alignment once; preserve ordered inputs and the exact RNG path."""
    trace['alignment'] = {'basket': [[pid, int(quantity)] for pid, quantity in basket.items()],
        'cart': [[pid, int(quantity)] for pid, quantity in (cart or {}).items()],
        'exposures': [[pid, int(quantity)] for pid, quantity in (item_exposures or {}).items()],
        'profile': {'product_weights': [[pid, float(weight)] for pid, weight in profile.get('product_weights', {}).items()],
                    'checkout_preference_share': profile.get('checkout_preference_share', 0)},
        'rng_before': deepcopy(rng.bit_generator.state),
        'fulfillment_sha256': digest(cart_fulfillment), 'item_choice_sha256': digest(item_choice)}
    price_law, held_law = first_unit_law(basket, profile, products, cart, cart_fulfillment, item_choice, item_exposures)
    result = align(basket, profile, products, rng, cart=cart, cart_fulfillment=cart_fulfillment,
                   item_choice=item_choice, item_exposures=item_exposures)
    first = next(iter(result))
    trace.update(first_unit_price_probabilities=price_law, first_unit_held_probability=held_law,
                 first_unit_price_class=int(np.searchsorted(PRICE_LOWER, products[first]['unit_price_minor'], side='right') - 1),
                 first_unit_was_held=bool((cart or {}).get(first, 0) > 0))
    trace['alignment'].update(output_basket=[[pid, int(quantity)] for pid, quantity in result.items()], rng_after=deepcopy(rng.bit_generator.state))
    return result


def finish_checkout_trace(trace, *, cart_after, order_id, gross_minor):
    trace['emission'] = {'cart_after': [[pid, int(quantity)] for pid, quantity in cart_after.items() if quantity > 0],
                         'order_id': str(order_id), 'gross_minor': int(gross_minor)}


def check_persistent_preference(state, preference):
    value = digest(list(preference))
    if state.setdefault('checkout_preference_sha256', value) != value:
        raise ValueError('a persistent checkout preference changed within the customer lifetime')
    state['checkout_preference_checks'] = state.get('checkout_preference_checks', 0) + 1


def verify_checkout_trace(trace, products, spending_model, fulfillment, item_choice, *, align=None):
    from ..irl.fit_checkout_spending import spending_pool_weights
    if align is None:
        from .population_profiles import align_checkout_basket as align
    intent, snapshot = trace['intent'], trace['alignment']
    probabilities = spending_pool_weights(spending_model, intent['baseweights'], intent['units'], intent['means'], intent['preference'])
    if not np.allclose(probabilities, intent['personalweights'], rtol=0, atol=1e-12):
        raise ValueError('recorded actual-bank spending probabilities do not match the runtime model')
    labels = (np.searchsorted(UNIT_LOWER, intent['units'], side='right') - 1) * 8 + np.searchsorted(PRICE_LOWER, intent['means'], side='right') - 1
    classes = np.bincount(labels, weights=probabilities, minlength=48)
    if (np.asarray(intent['probabilities48']).shape != (48,)
            or not np.allclose(classes, intent['probabilities48'], rtol=0, atol=1e-12)
            or intent['chosen_class'] != int(labels[intent['chosen_index']])):
        raise ValueError('recorded intent48 probabilities or selected class differ from the actual bank')
    rng = replay_rng(intent['rng_before'])
    if int(rng.choice(len(probabilities), p=probabilities)) != intent['chosen_index'] or digest(rng.bit_generator.state) != digest(intent['rng_after']):
        raise ValueError('materialized checkout-bank choice or RNG replay differs')
    if digest(intent['rng_after']) != digest(snapshot['rng_before']):
        raise ValueError('the intent-to-alignment RNG path contains unrecorded draws')
    if digest(fulfillment) != snapshot['fulfillment_sha256'] or digest(item_choice) != snapshot['item_choice_sha256']:
        raise ValueError('checkout trace model binding changed')
    basket, cart, exposures = dict(snapshot['basket']), dict(snapshot['cart']), dict(snapshot['exposures'])
    units = sum(basket.values())
    mean = sum(quantity * products[pid]['unit_price_minor'] for pid, quantity in basket.items()) / units
    selected = intent['chosen_index']
    if units != intent['units'][selected] or not np.isclose(mean, intent['means'][selected], rtol=0, atol=1e-12):
        raise ValueError('the actual materialized template differs from the alignment input')
    profile = deepcopy(snapshot['profile'])
    profile['product_weights'] = dict(profile['product_weights'])
    replay = {}
    result = trace_alignment(replay, align, basket, profile, products, replay_rng(snapshot['rng_before']),
        cart=cart, cart_fulfillment=fulfillment, item_choice=item_choice, item_exposures=exposures)
    if replay['alignment']['output_basket'] != snapshot['output_basket'] or digest(replay['alignment']['rng_after']) != digest(snapshot['rng_after']):
        raise ValueError('whole checkout basket or alignment RNG replay differs')
    for name in ('first_unit_price_probabilities', 'first_unit_held_probability', 'first_unit_price_class', 'first_unit_was_held'):
        if not np.allclose(replay[name], trace[name], rtol=0, atol=1e-12):
            raise ValueError('first realized purchased-unit law differs: ' + name)
    remaining = {pid: int(quantity) - min(int(quantity), result.get(pid, 0)) for pid, quantity in cart.items()}
    remaining = {pid: quantity for pid, quantity in remaining.items() if quantity > 0}
    emission = trace['emission']
    if remaining != dict(emission['cart_after']) or sum(result.values()) != sum(basket.values()):
        raise ValueError('actual cart decrement or checkout-size preservation differs')
    if max(result.values()) > 2:
        raise ValueError('realized checkout exceeded the declared source line-quantity support')
    gross = sum(quantity * products[pid]['unit_price_minor'] for pid, quantity in result.items())
    if gross != emission['gross_minor']:
        raise ValueError('actual checkout gross does not match realized SKU quantities/prices')
    return {'passed': True, 'order_id': emission['order_id'], 'whole_basket_and_rng_replayed': True,
            'first_unit_price_class': trace['first_unit_price_class'], 'first_unit_was_held': trace['first_unit_was_held']}
