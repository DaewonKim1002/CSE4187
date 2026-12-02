"""Exact equivalence of the generation fast paths with their reference recipes.

Every test compares a fast path with the scalar or eager computation it replaces. Probabilities,
draws and generator states must match bit for bit, so a seeded dataset cannot change.
"""
from bisect import bisect_right
from collections import Counter
from copy import deepcopy
from itertools import accumulate
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulate.v4.irl import fit_causal_shopping, fit_latent_shopping, fit_return, fit_visit_timing, shopping_history
from simulate.v4.irl.visit_count_memory import predict_count_probabilities
from simulate.v4.simulator import item_choice, outcomes, population_profiles, population_timing
from simulate.v4.simulator.canonical_response import response_offsets
from simulate.v4.simulator.cart_expiry import expire_cart
from simulate.v4.simulator.item_choice import ACTIONS, ITEM_RELATIONS, POPULATION_ITEM_TYPE

CONFIG = Path(item_choice.__file__).parents[1] / "config"


@pytest.fixture(scope="module")
def shopping():
    return json.loads((CONFIG / "population_shopping.json").read_text())


@pytest.fixture(scope="module")
def timing(shopping):
    model = population_timing.materialize_visit_timing(
        json.loads((CONFIG / "population_visit_timing.json").read_text()), shopping["source"])
    fit_visit_timing.validate_model(model)
    return model


def reference_item_draw(kernel, profile, action, previous_action, previous_product, catalog, rng, held, exposures, index):
    """The eager sampler: every relation's weights first, then two generator choices."""
    ids, parts, masses, diagnostics = item_choice._population_item_parts(
        kernel, profile, action, previous_action, previous_product, catalog, held, exposures, index)
    if not parts:
        return None, diagnostics
    relation, candidates, weights = parts[int(rng.choice(len(parts), p=masses))]
    diagnostics["selected_relation"] = relation
    return str(ids[candidates[int(rng.choice(len(candidates), p=weights))]]), diagnostics


def outcome(function, *args, **kwargs):
    try:
        return function(*args, **kwargs)
    except Exception as exc:  # the same rejection is part of the contract
        return type(exc), str(exc)


def assert_same_item_draws(kernel, catalog, index, scenes, seed):
    for number, (profile, action, previous_action, previous_product, held, exposures) in enumerate(scenes):
        first, second = np.random.default_rng(seed + number), np.random.default_rng(seed + number)
        before = deepcopy((held, exposures))
        expected = outcome(reference_item_draw, kernel, profile, action, previous_action, previous_product,
                           catalog, first, held, exposures, index)
        actual = outcome(item_choice.sample_population_item, kernel, profile, action, previous_action,
                         previous_product, catalog, second, held=held, exposures=exposures, catalog_index=index)
        assert actual == expected, (number, action, previous_action, previous_product)
        assert first.bit_generator.state == second.bit_generator.state
        assert (held, exposures) == before


def item_scenes(gen, ids, groups, count, *, exposure_limit):
    scenes = []
    for _ in range(count):
        profile = {"home_group": groups[gen.integers(len(groups))],
                   "preferred_price_minor": int(np.exp(gen.uniform(np.log(40), np.log(30000))))}
        exposures = Counter({ids[i]: int(gen.integers(0, 4))
                             for i in gen.integers(len(ids), size=gen.integers(0, exposure_limit))})
        held = Counter({pid: int(gen.integers(0, 3)) for pid in list(exposures)[:int(gen.integers(0, 6))]})
        if gen.random() < .15:
            held[ids[gen.integers(len(ids))]] = 1
        if gen.random() < .1:
            exposures["not-in-catalog"] = 2
        previous = [None, "not-in-catalog", ids[gen.integers(len(ids))], *list(exposures)[:3], *list(held)[:2]]
        scenes.append((profile, ACTIONS[gen.integers(len(ACTIONS))],
                       ("start", "view", "cart", "remove", "purchase")[gen.integers(5)],
                       previous[gen.integers(len(previous))], held, exposures))
    return scenes


def test_bundled_item_sampler_matches_eager_reference_on_the_generated_catalog(shopping):
    population = shopping["population"]
    kernel = population["item_choice"]
    rows = population_profiles.make_catalog(population, np.random.default_rng(np.random.SeedSequence(42, spawn_key=(1,))))
    catalog = {row["product_id"]: row for row in rows}
    index = item_choice.compile_population_items(catalog, price_order=True)
    gen = np.random.default_rng(20261202)
    groups = [*kernel["home_groups"], "unseen_home_group"]
    scenes = item_scenes(gen, list(catalog), groups, 160, exposure_limit=500)
    assert_same_item_draws(kernel, catalog, index, scenes, seed=1)
    assert_same_item_draws({**kernel, "schema_version": 2}, catalog, index, scenes[:60], seed=7)


def synthetic_item_kernel(gen, version):
    def block():
        counts = [int(gen.integers(0, 5)) for _ in ITEM_RELATIONS]
        counts[int(gen.integers(len(counts)))] += 1
        price, same = {}, {}
        for relation, n in zip(ITEM_RELATIONS, counts):
            if n and gen.random() < .85:
                # Missing and zero-spread summaries fall back to the pooled price.
                price[relation] = {"count": n, "mean": float(gen.normal(0, .7)), "min": -9., "max": 9.,
                                   "std": float(gen.choice([0., .05 + abs(gen.normal(0, 1))]))}
            if n and gen.random() < .9:
                total = int(gen.integers(0, n + 1))
                same[relation] = {"same": int(gen.integers(0, total + 1)), "total": total}
        if not price:
            price["unseen"] = {"count": 1, "mean": 0., "std": 1., "min": -9., "max": 9.}
        return {"count": sum(counts), "relation_counts": dict(zip(ITEM_RELATIONS, counts)),
                "price_log_ratio": price, "same_category": same}

    def scope(share):
        heads = [f"{previous}:{state}" for previous in ("start", "view", "cart", "remove", "purchase")
                 for state in ("held", "unheld")]
        return {"actions": {action: block() for action in ACTIONS},
                "transitions": {head: {action: block() for action in ACTIONS if gen.random() < .6}
                                for head in heads if gen.random() < share}}

    kernel = {"schema_version": version, "type": POPULATION_ITEM_TYPE, "actions": list(ACTIONS),
              "relations": list(ITEM_RELATIONS), "global": scope(.6),
              "home_groups": {"buyer": scope(.7), "browser": scope(.3)}}
    if version == 3:
        kernel["joint_shrinkage"] = {"concentration": float(gen.choice([.5, 4., 64.])), "parent": "global_action"}
    return kernel


@pytest.mark.parametrize("version", [2, 3])
@pytest.mark.parametrize("catalog_kind", ["price_ordered", "unordered", "writable"])
def test_item_sampler_matches_eager_reference_on_synthetic_kernels(version, catalog_kind):
    gen = np.random.default_rng(100 * version + len(catalog_kind))
    for _ in range(12):
        prices = gen.choice([90, 100, 100, 120, 250, 250, 250, 999, 1500], size=int(gen.integers(2, 45)))
        categories = [None, "", "SC1", "SC1", "SC2", "SC3"]
        catalog = {f"P{i:03d}": {"product_id": f"P{i:03d}", "unit_price_minor": int(price),
                                 "category_id": categories[gen.integers(len(categories))]}
                   for i, price in enumerate(prices)}
        index = item_choice.compile_population_items(catalog, price_order=catalog_kind != "unordered")
        if catalog_kind == "writable":
            index = (*(values.copy() for values in index[:3]), index[3])
        kernel = synthetic_item_kernel(gen, version)
        scenes = item_scenes(gen, list(catalog), ["buyer", "browser", "other"], 45, exposure_limit=30)
        assert_same_item_draws(kernel, catalog, index, scenes, seed=int(gen.integers(2 ** 31)))


def test_single_uniform_draw_matches_generator_choice_including_rejections():
    gen = np.random.default_rng(5)
    for trial in range(4000):
        size = int(gen.choice([1, 2, 3, 5, 8, 40, 700, 18077], p=[.2, .2, .15, .15, .1, .1, .07, .03]))
        weights = gen.random(size) ** int(gen.integers(1, 6))
        kind = int(gen.integers(10))
        if kind == 0:
            weights[gen.integers(size)] = 0.
        with np.errstate(invalid="ignore"):
            probabilities = weights / weights.sum()  # a lone zero weight is one of the rejected vectors
        if kind == 1:
            probabilities = probabilities * (1 + 10. ** -int(gen.integers(6, 14)))
        elif kind == 2:
            probabilities[gen.integers(size)] = np.nan
        elif kind == 3:
            probabilities[gen.integers(size)] *= -1
        elif kind == 4:
            probabilities[gen.integers(size)] = -0.
        seed = int(gen.integers(2 ** 31))
        first, second = np.random.default_rng(seed), np.random.default_rng(seed)
        expected = outcome(lambda: int(first.choice(size, p=probabilities)))
        assert outcome(item_choice._draw_index, second, probabilities) == expected, (trial, kind)
        assert first.bit_generator.state == second.bit_generator.state


def reference_memory_bank(model, prior, older):
    probabilities = predict_count_probabilities(model["count_memory"], prior, older)
    offsets, frequencies = [], []
    for i, probability in enumerate(probabilities):
        bank = model["regular_class_banks"][str(i)]
        offsets.extend(bank["offsets_seconds"])
        frequencies.extend(probability * n / bank["observed_windows"] for n in bank["frequencies"])
    total = float(sum(frequencies))
    frequencies = [float(n / total) for n in frequencies]
    cumulative = list(accumulate(frequencies))
    cumulative[-1] = math.fsum(frequencies)
    return {"offsets_seconds": offsets, "frequencies": frequencies, "cumulative_frequencies": cumulative,
            "observed_windows": cumulative[-1], "dynamic_probability_bank": True}


def reference_first_share(bank, outcome_days):
    weights = (n for offsets, n in zip(bank["offsets_seconds"], bank["frequencies"]) if offsets[0] < outcome_days * 86400)
    return (math.fsum(weights) if bank.get("dynamic_probability_bank") else sum(weights)) / bank["observed_windows"]


def exact(values):
    return [(type(value), float(value).hex()) for value in values]


def test_memory_bank_mixture_matches_the_scalar_recipe_and_is_reused(timing):
    pairs = [(0, 0), (1, 0), (0, 1), (3, 2), (7, 19), (40, 3), (88, 131)]
    for prior, older in pairs:
        expected = reference_memory_bank(timing, prior, older)
        for _ in range(2):  # built, then served from the bounded cache
            bank, scope = fit_visit_timing._bank(timing, "any", False, prior > 0,
                                                 prior_session_count=prior, older_session_count=older)
            assert scope == "regular_count_memory" and bank.keys() == expected.keys()
            assert bank["offsets_seconds"] == expected["offsets_seconds"]
            assert exact(bank["frequencies"]) == exact(expected["frequencies"])
            assert exact(bank["cumulative_frequencies"]) == exact(expected["cumulative_frequencies"])
            assert exact([bank["observed_windows"]]) == exact([expected["observed_windows"]])
        for days in (0, 1, 7, 28):
            share = fit_visit_timing.first_session_share(timing, "any", True, days,
                                                         prior_session_count=prior, older_session_count=older)
            assert exact([share]) == exact([reference_first_share(expected, days)])
        first, second = np.random.default_rng(prior + older), np.random.default_rng(prior + older)
        for _ in range(20):
            index = bisect_right(expected["cumulative_frequencies"], first.random() * expected["observed_windows"])
            assert fit_visit_timing.sample_session_offsets(
                timing, "any", False, prior > 0, second, prior_session_count=prior,
                older_session_count=older)[0] == list(expected["offsets_seconds"][index])
        assert first.bit_generator.state == second.bit_generator.state
    # Count-bin banks are static model blocks and keep their integer frequency sums.
    static, _ = fit_visit_timing._bank(timing, "any", False, True, prior_session_count=3, older_session_count=None)
    for days in (0, 7, 28):
        share = fit_visit_timing.first_session_share(timing, "any", True, days, prior_session_count=3)
        assert exact([share]) == exact([reference_first_share(static, days)])


def test_memory_bank_cache_is_bounded_and_keeps_recent_pairs(timing):
    limit = fit_visit_timing._MEMORY_BANK_LIMIT
    keep, _ = fit_visit_timing._bank(timing, "any", False, True, prior_session_count=5, older_session_count=6)
    for older in range(limit + 5):
        fit_visit_timing._bank(timing, "any", False, True, prior_session_count=200, older_session_count=older)
        assert fit_visit_timing._bank(timing, "any", False, True, prior_session_count=5, older_session_count=6)[0] is keep
    banks = fit_visit_timing._MEMORY_BANKS[id(timing)][3]
    assert len(banks) <= limit and (5, 6) in banks and (200, 0) not in banks


def reference_paper_return(baseline, return_offset, strength, model, key, outcome_days, **context):
    share = fit_visit_timing.first_session_share(model, key, True, outcome_days, **context)
    probability = float(baseline * share)
    if baseline in (0., 1.) or return_offset == 0 or strength == 0:
        return probability
    response = {"return_offset": return_offset, "purchase_offset": 0., "strength": strength}
    bank, _ = fit_visit_timing._bank(model, key, False, True, **context)
    probability = 0.
    for offsets, frequency in zip(bank["offsets_seconds"], bank["frequencies"]):
        eligible = [offset for offset in offsets if offset < outcome_days * 86400]
        if not eligible:
            continue
        age = (eligible[0] if return_offset > 0 else eligible[-1]) / 86400
        shift = response_offsets(response, [age])["return"]
        probability += frequency * outcomes.shift_return_probability(baseline, shift)
    probability /= bank["observed_windows"]
    return min(1., max(0., probability))


def test_paper_return_probability_matches_the_template_loop(timing):
    gen = np.random.default_rng(31)
    for trial in range(120):
        baseline = float(gen.choice([0., 1., gen.random(), gen.random() ** 5, 1 - gen.random() ** 7]))
        offset = float(gen.choice([0., gen.normal(), -abs(gen.normal()), 3 * abs(gen.normal())]))
        strength = float(gen.choice([0., 1., 4., 6 * gen.random()]))
        context = {"prior_session_count": int(gen.integers(0, 25)),
                   "older_session_count": [None, int(gen.integers(0, 25))][int(gen.integers(2))]}
        days = int(gen.choice([1, 7, 13, 14, 21, 28]))
        expected = reference_paper_return(baseline, offset, strength, timing, "any", days, **context)
        actual = outcomes.paper_return_probability(baseline, offset, strength, timing, "any", days, **context)
        assert exact([actual]) == exact([expected]), trial
    with pytest.raises(ValueError, match="nonnegative strength"):
        outcomes.paper_return_probability(.4, 1., -1., timing, "any", 28, prior_session_count=1, older_session_count=1)


def reference_context_vector(context):
    """The latent-shopping context vector as originally assembled from NumPy scalars."""
    core = fit_causal_shopping.context_vector(context)
    run, progress = float(context.get("previous_action_run_length", 0)), float(context.get("session_decision_count", 0))
    if not np.isfinite(run) or run < 0 or not run.is_integer() or (progress == 0) != (run == 0):
        raise ValueError("previous_action_run_length must describe the observed current session")
    bucket = int(np.searchsorted(fit_latent_shopping.PROGRESS_EDGES, progress, side="left"))
    history = []
    for index, name in enumerate(shopping_history.SHOPPING_HISTORY_FEATURES):
        value = context.get(name)
        if value is None or pd.isna(value):
            history.extend([0.0, 0.0])
            continue
        number = float(value)
        if not np.isfinite(number) or number < 0 or index == 3 and number > 1:
            raise ValueError(f"invalid observed completed-history feature: {name}")
        history.extend([number if index == 3 else np.log1p(number), 1.0])
    quantity = float(context.get("cart_total_quantity", 0))
    return np.concatenate([core, [np.log1p(run)], np.eye(10)[bucket],
                           np.eye(4)[fit_latent_shopping.cart_bucket(quantity)], history])


def reference_policy(block, context, component):
    encoder = block["encoder"]
    tree = {name: np.asarray(encoder["tree"][name]) for name in ("left", "right", "feature", "threshold")}
    x = reference_context_vector(context)
    xf, node = x.astype(np.float32), 0
    while tree["left"][node] >= 0:
        node = (tree["left"][node] if xf[tree["feature"][node]] <= tree["threshold"][node] else tree["right"][node])
    keys = np.asarray(encoder["state_keys"])
    group = (fit_latent_shopping.cart_bucket(context.get("cart_total_quantity", 0)) * 2
             + int(context.get("session_decision_count", 0) == 0))
    state = {tuple(key): i for i, key in enumerate(keys)}.get((int(node), group))
    if state is None:
        candidates = np.flatnonzero(keys[:, 1] == group)
        distance = np.square((np.asarray(encoder["context_means"])[candidates] - x) / np.asarray(encoder["feature_scale"]))
        state = int(candidates[np.argmin(distance.sum(axis=1))])
    values = np.asarray(block["component_policies"])[component, state].copy()
    values[~np.asarray(block["action_mask"], dtype=bool)[state]] = 0.
    if context.get("session_decision_count", 0) == 0:
        values[4] = 0
    if context.get("cart_total_quantity", 0) == 0:
        values[2] = 0
    values /= values.sum()
    return dict(zip(fit_latent_shopping.ACTIONS, values.tolist()))


def shopping_contexts(gen, count):
    names = shopping_history.SHOPPING_HISTORY_FEATURES
    contexts = []
    for _ in range(count):
        decision = int(gen.choice([0, 0, 1, 2, 3, 5, 6, 11, 21, 60]))
        purchased = gen.random() < .5
        completed = int(gen.integers(0, 6))
        contexts.append({
            "previous_action": "start" if decision == 0 else ("view", "cart", "remove", "purchase")[gen.integers(4)],
            "previous_action_run_length": 0 if decision == 0 else int(gen.integers(1, decision + 1)),
            "session_decision_count": decision, "cart_total_quantity": int(gen.choice([0, 0, 1, 2, 4, 5, 30])),
            "unit_price_minor": [None, int(gen.integers(50, 9000))][int(gen.integers(2))],
            "days_since_first_observed": float(gen.exponential(60)),
            "days_since_purchase": float(gen.exponential(20)) if purchased else None,
            "purchase_count": int(gen.integers(1, 9)) if purchased else 0,
            "purchase_in_current_session": bool(purchased and gen.random() < .3),
            "prior_gap_seconds": 0. if decision == 0 else float(gen.exponential(90)),
            names[0]: float(gen.exponential(1)) if completed else None,
            names[1]: [None, float("nan"), float(gen.exponential(1))][int(gen.integers(3))],
            names[2]: completed, names[3]: float(gen.random()) if completed else None,
            names[4]: [None, float(gen.uniform(50, 9000))][int(gen.integers(2))]})
    return contexts


def test_latent_policy_and_context_vector_match_their_numpy_scalar_form(shopping):
    block = shopping["latent_shopping"]
    assert block["encoder"].get("lifecycle_memory") is None and block["encoder"].get("available_actions") is None
    gen = np.random.default_rng(8)
    contexts = shopping_contexts(gen, 400)
    for number, context in enumerate(contexts):
        assert fit_latent_shopping.context_vector(context).tobytes() == reference_context_vector(context).tobytes()
        component = number % len(block["mixture_weights"])
        expected = reference_policy(block, context, component)
        for _ in range(2):  # the second call reads the stored masked policy
            actual = fit_latent_shopping.policy(shopping, context, component)
            assert list(actual) == list(expected) and exact(actual.values()) == exact(expected.values())
            actual["remove"] = -1.  # callers edit their own copy
    for patch in ({"previous_action_run_length": 0 if contexts[5]["session_decision_count"] else 2},
                  {shopping_history.SHOPPING_HISTORY_FEATURES[3]: 1.5},
                  {shopping_history.SHOPPING_HISTORY_FEATURES[2]: float("inf")},
                  {"cart_total_quantity": float("nan")}, {"prior_gap_seconds": float("inf")}):
        broken = {**contexts[5], **patch}
        expected = outcome(reference_context_vector, broken)
        assert isinstance(expected, tuple) and outcome(fit_latent_shopping.context_vector, broken) == expected


def test_return_context_median_and_clock_shortcuts_keep_their_values():
    gen = np.random.default_rng(3)
    for _ in range(600):
        values = [float(value) for value in gen.choice([199., 250., 999., 1e-3, 1e12], size=int(gen.integers(1, 12)))
                  * gen.uniform(.5, 2, size=1)]
        assert exact([fit_return._median(values)]) == exact([float(np.median(values))])
    utc = pd.Timestamp("2024-06-03T10:00:00Z")
    seoul = utc.tz_convert("Asia/Seoul")
    assert fit_return._aware(seoul) is seoul and fit_return._aware(utc.isoformat()) == utc
    for invalid in (pd.NaT, pd.Timestamp("2024-06-03T10:00:00")):
        with pytest.raises(ValueError, match="timezone-aware"):
            fit_return._aware(invalid)

    def events(zone):
        rows = []
        for index, (kind, minutes, session) in enumerate([("view", 0, "S1"), ("cart", 1, "S1"), ("purchase", 3, "S1"),
                                                           ("review", 600, None), ("view", 9000, "S2"), ("view", 9001, "S2")]):
            rows.append({"event_id": index, "event_type": kind, "session_id": session,
                         "event_at": (utc + pd.Timedelta(minutes=minutes)).tz_convert(zone),
                         "unit_price_minor": 700 + index if kind == "view" else None})
        return rows

    model = {"schema_version": 2, "horizon_weeks": 4, "horizon_days": 28}
    contexts = [fit_return.return_context([events(zone)[0]["event_at"], events(zone)[4]["event_at"]],
                                          events(zone), utc + pd.Timedelta(days=9), {2: 3}, model=model)
                for zone in ("UTC", "Asia/Seoul")]
    assert contexts[0] == contexts[1]
    assert contexts[0]["last_session_viewed_price_minor"] == np.median([704., 705.])
    assert contexts[0]["session_count_4w"] == 2 and contexts[0]["last_session_event_count"] == 2


def test_history_clock_and_cart_expiry_shortcuts_are_exact():
    utc = pd.Timestamp("2024-06-03T10:00:00Z")
    assert shopping_history._utc(utc) is utc
    assert shopping_history._utc(utc.tz_convert("Asia/Seoul")) == utc
    assert shopping_history._utc(utc.tz_convert("Asia/Seoul")).tzinfo is utc.tzinfo
    with pytest.raises(ValueError):
        shopping_history._utc(pd.Timestamp("2024-06-03T10:00:00"))

    def reference_expire(cart, last_added, at, period):
        expired = []
        if period is None:
            return expired
        cutoff = at - period
        for product, added_at in list(last_added.items()):
            if cart.get(product, 0) <= 0:
                last_added.pop(product)
            elif added_at <= cutoff:
                cart.pop(product)
                last_added.pop(product)
                expired.append(product)
        return expired

    gen = np.random.default_rng(4)
    period = pd.Timedelta(weeks=4)
    for _ in range(300):
        cart = Counter({f"P{i}": int(gen.integers(0, 3)) for i in range(int(gen.integers(0, 5)))})
        added = {product: utc - pd.Timedelta(days=float(gen.uniform(0, 60))) for product in list(cart)[:int(gen.integers(0, 5))]}
        copies = deepcopy((cart, added)), deepcopy((cart, added))
        for used in (period, None):
            assert expire_cart(*copies[0], utc, used) == reference_expire(*copies[1], utc, used)
            assert copies[0] == copies[1]
    # A clock that cannot be differenced is rejected even when nothing is tracked.
    assert outcome(expire_cart, Counter(), {}, "2024-06-03", period) == outcome(reference_expire, Counter(), {}, "2024-06-03", period)
    assert outcome(expire_cart, Counter(), {}, "2024-06-03", period)[0] is TypeError
