"""Observed action-specific item frequencies and within-session repeat mixtures."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import hashlib
import json
import numbers
from pathlib import Path

import numpy as np
import pandas as pd


ACTIONS = ("view", "cart", "remove")


def _profile_id(user_id):
    return hashlib.sha256(f"cosmetics:{user_id}".encode()).hexdigest()[:16]


def _pool():
    return {action: Counter() for action in ACTIONS}


def _serial_pool(pool):
    return {action: dict(sorted(pool[action].items())) for action in ACTIONS}


def _serial_pairs(pairs):
    result = {}
    for (previous, action), counts in sorted(pairs.items()):
        result.setdefault(previous, {})[action] = {"same": counts["same"], "total": counts["total"]}
    return result


def fit_item_choice(rows: pd.DataFrame, base_model: dict) -> dict:
    """Aggregate prepared source rows; never changes a source row or base-model field."""
    required = {"user_id", "product_id", "action", "session", "at", "source_event_id", "price_minor"}
    if not required <= set(rows) or rows.empty:
        raise ValueError("item choice requires nonempty prepared source rows")
    if rows[list(required - {"price_minor"})].isna().any().any():
        raise ValueError("item source identity, action, session and clock must be known")
    if not isinstance(rows["at"].dtype, pd.DatetimeTZDtype) or not rows.action.isin((*ACTIONS, "purchase")).all():
        raise ValueError("item source requires UTC-aware time and recognized actions")
    catalog = {}
    for product in base_model["catalog"]:
        pid, price = product["product_id"], product["unit_price_minor"]
        if not isinstance(pid, str) or not pid or pid in catalog or isinstance(price, bool) or not isinstance(price, numbers.Integral) or price < 1:
            raise ValueError("item base catalog requires unique observed IDs with positive integer prices")
        catalog[pid] = product
    positive = rows.loc[rows.price_minor.notna() & rows.price_minor.gt(0), "product_id"]
    if not set(positive) <= catalog.keys():
        raise ValueError("positive-price source product is absent from the base catalog")
    profiles = {profile["profile_id"]: profile for profile in base_model["profiles"]}
    if len(profiles) != len(base_model["profiles"]):
        raise ValueError("duplicate base profile identity")
    source_profiles = {_profile_id(uid) for uid in rows.user_id.unique()}
    if source_profiles != profiles.keys():
        raise ValueError("source users and base hashed profile identities must match exactly")
    profile_pools, group_pools, global_pool = {}, defaultdict(_pool), _pool()
    group_pairs, global_pairs = defaultdict(lambda: defaultdict(Counter)), defaultdict(Counter)
    raw_counts, excluded_counts, audit = Counter(), Counter(), Counter()
    excluded_products = set()
    ordered = rows.sort_values(["user_id", "at", "source_event_id"], kind="stable")
    for uid, history in ordered.groupby("user_id", sort=True):
        profile_id = _profile_id(uid)
        profile = profiles[profile_id]
        purchases = history.loc[history.action.eq("purchase"), "session"].nunique()
        expected_group = ("repeat_buyer" if purchases >= 2 else "observed_buyer" if purchases else
                          "cart_remover_without_purchase" if history.action.eq("remove").any() else
                          "cart_without_purchase" if history.action.eq("cart").any() else "browse_only")
        group = profile["home_group"]
        if group != expected_group or group not in base_model["home_groups"]:
            raise ValueError("source behavior and base profile home_group do not match")
        pool = _pool()
        previous = None
        for event in history.itertuples(index=False):
            supported = event.product_id in catalog
            if not supported:
                excluded_products.add(event.product_id)
                audit["outside_positive_catalog_rows"] += 1
            if event.action in ACTIONS:
                raw_counts[event.action] += 1
                if supported:
                    pool[event.action][event.product_id] += 1
                    group_pools[group][event.action][event.product_id] += 1
                    global_pool[event.action][event.product_id] += 1
                else:
                    excluded_counts[event.action] += 1
                if previous is not None and previous.session == event.session:
                    audit["raw_within_session_pairs"] += 1
                    if supported and previous.product_id in catalog:
                        key = previous.action, event.action
                        same = int(previous.product_id == event.product_id)
                        for target in (group_pairs[group][key], global_pairs[key]):
                            target["same"] += same
                            target["total"] += 1
                    else:
                        audit["outside_positive_catalog_pairs"] += 1
            previous = event
        profile_pools[profile_id] = {"home_group": group, "action_product_counts": _serial_pool(pool)}
        group_pools[group]  # Preserve source groups with no supported action pool.
    return {
        "schema_version": 1, "type": "empirical_action_item_frequency_and_repeat_mixture",
        "actions": list(ACTIONS), "profiles": profile_pools,
        "home_groups": {group: {"action_product_counts": _serial_pool(pool),
                                "repeat_pairs": _serial_pairs(group_pairs[group])}
                        for group, pool in sorted(group_pools.items())},
        "global": {"action_product_counts": _serial_pool(global_pool), "repeat_pairs": _serial_pairs(global_pairs)},
        "source_audit": {"rows": len(rows), "users": len(profile_pools), "positive_catalog_products": len(catalog),
                         "outside_positive_catalog_products": len(excluded_products), **dict(audit),
                         "raw_action_rows": dict(raw_counts), "excluded_action_rows": dict(excluded_counts),
                         "supported_action_rows": {action: sum(global_pool[action].values()) for action in ACTIONS}},
        "interpretation": [
            "All supported observed product counts are retained; no top-N preference truncation or coefficient fitting.",
            "Repeat rates condition on home_group and consecutive actual actions in the same observed session; after checkout the previous product is the final source item.",
            "Full-history donor pools describe retrospective source users, not prospectively inferred personas or causal product effects.",
            "Products outside the positive base catalog are audited and excluded, never assigned fabricated prices or IDs.",
            "Unavailable repeat/other components are conditioned on feasible support. A zero-mass repeat rule falls back to observed action frequencies with a diagnostic.",
            "View/cart without source-supported available products returns no choice. Remove may use positive held-quantity weights as an explicit structural inventory fallback."]}


def item_probabilities(kernel, profileid, homegroup, action, previous_action, previous_product, available_ids, held=None):
    """Return (probabilities, diagnostics); callers may reuse a set for available_ids."""
    if kernel.get("schema_version") != 1 or action not in ACTIONS:
        raise ValueError("incompatible item kernel or unrecognized action")
    profile = kernel["profiles"].get(profileid)
    if profile is None or profile["home_group"] != homegroup or homegroup not in kernel["home_groups"]:
        raise ValueError("item profile and home_group must match the fitted source")
    available = available_ids if isinstance(available_ids, (set, frozenset)) else set(available_ids)
    inventory = {}
    if action == "remove":
        for pid, quantity in (held or {}).items():
            if isinstance(quantity, bool) or not isinstance(quantity, numbers.Integral) or quantity < 0:
                raise ValueError("held quantities must be nonnegative integers")
            if quantity > 0 and pid in available:
                inventory[pid] = int(quantity)
        available = inventory.keys()
    diagnostics = {"preference_scope": None, "repeat_pair_scope": None,
                   "observed_repeat_probability": None, "effective_repeat_probability": None,
                   "support_size": 0, "fallback_reason": None}
    sources = (("profile", profile), ("home_group", kernel["home_groups"][homegroup]), ("source_pool", kernel["global"]))
    def preferences(exclude=None):
        for scope, block in sources:
            weights = {pid: count for pid, count in block["action_product_counts"][action].items()
                       if pid in available and pid != exclude}
            if weights:
                total = sum(weights.values())
                return {pid: count / total for pid, count in weights.items()}, scope
        return {}, None
    def finish(probabilities, scope, reason=None):
        diagnostics.update(preference_scope=scope, support_size=len(probabilities), fallback_reason=reason,
                           effective_repeat_probability=probabilities.get(previous_product, 0.) if previous_product is not None else None)
        return probabilities, diagnostics
    base, base_scope = preferences()
    if not base:
        if inventory:
            total = sum(inventory.values())
            return finish({pid: quantity / total for pid, quantity in inventory.items()}, "held_inventory",
                          "no_observed_remove_support_for_held_products")
        return finish({}, None, "empty_held_inventory" if action == "remove" else "no_source_supported_available_products")
    if previous_action in (None, "start") or previous_product is None:
        return finish(base, base_scope)
    pair, pair_scope = None, None
    for scope, block in (("home_group", kernel["home_groups"][homegroup]), ("source_pool", kernel["global"])):
        candidate = block["repeat_pairs"].get(previous_action, {}).get(action)
        if candidate and candidate["total"]:
            pair, pair_scope = candidate, scope
            break
    if pair is None:
        return finish(base, base_scope, "no_observed_action_pair")
    repeat = pair["same"] / pair["total"]
    diagnostics.update(repeat_pair_scope=pair_scope, observed_repeat_probability=repeat)
    other, other_scope = preferences(exclude=previous_product)
    repeat_supported = previous_product in available and previous_product in kernel["global"]["action_product_counts"][action]
    repeated_mass, other_mass = (repeat if repeat_supported else 0.), (1 - repeat if other else 0.)
    total = repeated_mass + other_mass
    if not total:
        return finish(base, base_scope, "repeat_rule_has_no_feasible_mass")
    result = {pid: probability * other_mass / total for pid, probability in other.items() if other_mass}
    if repeated_mass:
        result[previous_product] = repeated_mass / total
    reason = None if repeat_supported and other else "repeat_mixture_conditioned_on_available_support"
    return finish(result, other_scope or base_scope, reason)


POPULATION_ITEM_TYPE = "aggregate_action_item_relation_price_mixture"
ITEM_RELATIONS = ("previous", "held", "exposed", "unseen")
PURCHASE_ITEM_FEATURES = ("log_held_units", "log_exposures", "absolute_log_price_distance")


def _item_head(previous_action, previous_product, held):
    return f"{previous_action or 'start'}:{'held' if held.get(previous_product, 0) else 'unheld'}"


def _item_group(history):
    purchases = history.loc[history.action.eq("purchase"), "session"].nunique()
    return ("repeat_buyer" if purchases >= 2 else "observed_buyer" if purchases else
            "cart_remover_without_purchase" if history.action.eq("remove").any() else
            "cart_without_purchase" if history.action.eq("cart").any() else "browse_only")


def _population_item_records(rows, catalog, cutoff, *, cart_expiry_weeks, profile_anchor_at=None):
    """Replay source unit proxies; observations retain IDs only in memory."""
    from .cart_expiry import expire_cart
    prices = {str(p["product_id"]): p["unit_price_minor"] for p in catalog}
    categories = {str(p["product_id"]): p.get("category_id") for p in catalog}
    period = pd.Timedelta(weeks=cart_expiry_weeks)
    ordered = rows.sort_values(["user_id", "at", "source_event_id"], kind="stable").copy()
    ordered["item_price"] = ordered.product_id.astype(str).map(prices)
    purchase_prices = ordered.loc[ordered.action.eq("purchase") & ordered.item_price.notna()]
    means = purchase_prices.groupby(["user_id", "session", "at"]).item_price.mean().to_dict()
    for uid, history in ordered.groupby("user_id", sort=False):
        prefix = history.loc[history["at"].lt(cutoff if profile_anchor_at is None else profile_anchor_at)]
        if prefix.empty:
            continue
        group = _item_group(prefix)
        positive = prefix.loc[prefix.price_minor.gt(0), "price_minor"]
        if positive.empty:
            continue
        preferred_prices = prefix.loc[prefix.action.eq("purchase") & prefix.price_minor.gt(0), "price_minor"]
        if preferred_prices.empty:
            preferred_prices = prefix.loc[prefix.action.eq("view") & prefix.price_minor.gt(0), "price_minor"]
        if preferred_prices.empty and profile_anchor_at is not None:
            continue
        values = np.sort((preferred_prices if len(preferred_prices) else positive).to_numpy(float))
        preferred = float(values[(len(values)-1)//2])
        held, exposures, last_added = Counter(), Counter(), {}
        previous_action, previous_product, previous_session = None, None, None
        for row in history.itertuples(index=False):
            expire_cart(held, last_added, row.at, period)
            if row.session != previous_session:
                previous_action, previous_product = "start", None
            product = str(row.product_id)
            supported = product in prices
            relation = ("previous" if product == previous_product else "held" if held[product] else
                        "exposed" if exposures[product] else "unseen")
            record = {"at": row.at, "home_group": group, "action": row.action,
                      "head": _item_head(previous_action, previous_product, held), "relation": relation,
                      "supported": supported, "held_before": bool(held[product]),
                      "price_log_ratio": float(np.log(prices[product] / preferred)) if supported else None,
                      "same_category": (int(categories[product] == categories[previous_product])
                          if supported and previous_product in categories and categories[product] is not None
                          and categories[previous_product] is not None else None),
                      "purchase_features": None, "purchase_selected": None}
            if row.action == "purchase" and supported and held[product]:
                candidates = [pid for pid, qty in held.items() if qty > 0 and pid in prices]
                reference = means[(uid, row.session, row.at)]
                record["purchase_features"] = np.array([[np.log1p(held[pid]), np.log1p(exposures[pid]),
                    abs(np.log(prices[pid] / reference))] for pid in candidates])
                record["purchase_selected"] = candidates.index(product)
            if profile_anchor_at is None or row.at >= profile_anchor_at:
                yield record
            if row.action == "cart":
                held[product] += 1
                last_added[product] = row.at
            elif row.action in ("remove", "purchase"):
                held[product] -= min(held[product], 1)
            exposures[product] += 1
            previous_action, previous_product, previous_session = row.action, product, row.session


def fit_population_item_choice(rows, catalog, cutoff, seed=42, *, cart_expiry_weeks=4, training_fold_seed=None,
                               additional_training_seeds=(), profile_anchor_at=None, joint_shrinkage=None):
    """Fit anonymous action recurrence and held-item choice on the strict source prefix."""
    from scipy.optimize import minimize
    from scipy.special import logsumexp
    cutoff = pd.Timestamp(cutoff)
    anchor = None if profile_anchor_at is None else pd.Timestamp(profile_anchor_at)
    if (not isinstance(additional_training_seeds, (tuple, list))
            or any(type(value) is not int for value in additional_training_seeds)
            or len(set(additional_training_seeds)) != len(additional_training_seeds)
            or (anchor is None) != (joint_shrinkage is None)
            or anchor is not None and (pd.isna(anchor) or anchor.tzinfo is None
                or cutoff - anchor != pd.Timedelta(weeks=4)
                or isinstance(joint_shrinkage, (bool, np.bool_))
                or not isinstance(joint_shrinkage, numbers.Real) or not np.isfinite(joint_shrinkage) or joint_shrinkage <= 0)):
        raise ValueError("schema3 item fitting requires a four-week strict-past anchor and positive joint shrinkage")
    required = {"user_id", "product_id", "action", "session", "at", "source_event_id", "price_minor"}
    if (not required <= set(rows) or pd.isna(cutoff) or cutoff.tzinfo is None
            or type(seed) is not int or type(cart_expiry_weeks) is not int or cart_expiry_weeks <= 0
            or training_fold_seed is not None and type(training_fold_seed) is not int):
        raise ValueError("population item fitting requires prepared rows, an aware cutoff, seed and week-based TTL")
    selected = rows.loc[rows["at"].lt(cutoff) & rows.user_id.map(
        lambda uid: hashlib.sha256(f"{seed}:{uid}".encode()).digest()[0] < 205)].copy()
    if training_fold_seed is not None:
        selected = selected.loc[selected.user_id.map(
            lambda uid: hashlib.sha256(f"{training_fold_seed}:{uid}".encode()).digest()[0] < 205)]
    for extra_seed in additional_training_seeds:
        selected = selected.loc[selected.user_id.map(
            lambda uid: hashlib.sha256(f"{extra_seed}:{uid}".encode()).digest()[0] < 205)]
    ends = selected.groupby(["user_id", "session"])["at"].transform("max")
    selected = selected.loc[ends.add(pd.Timedelta(minutes=30)).lt(cutoff)]
    if selected.empty:
        raise ValueError("population item fit has no complete training-prefix sessions")
    observed = set(selected.loc[selected.price_minor.gt(0), "product_id"].astype(str))
    catalog = list(catalog) if anchor is not None else [p for p in catalog if str(p["product_id"]) in observed]
    compile_population_items({str(p["product_id"]): p for p in catalog})
    blocks, purchase, audit = defaultdict(list), [], Counter()
    for record in _population_item_records(selected, catalog, cutoff, cart_expiry_weeks=cart_expiry_weeks,
                                           profile_anchor_at=anchor):
        audit[f"{record['action']}_rows"] += 1
        if not record["supported"]:
            audit["outside_training_positive_catalog_rows"] += 1
            continue
        action, group = record["action"], record["home_group"]
        if action in ACTIONS:
            if action == "remove" and not record["held_before"]:
                audit["unmatched_remove_rows_excluded_from_item_fit"] += 1
                continue
            audit[f"{action}_fitted_rows"] += 1
            for key in (("global", action), (group, action), ("global", record["head"], action),
                        (group, record["head"], action)):
                blocks[key].append(record)
            if action == "cart":
                audit["cart_rows_already_held"] += record["held_before"]
        if record["purchase_features"] is not None:
            audit["purchase_rows_matched_cart"] += 1
            if len(record["purchase_features"]) > 1:
                purchase.append((record["purchase_features"], record["purchase_selected"]))
    def summarize(records):
        result = {"count": len(records), "relation_counts": {}, "price_log_ratio": {}, "same_category": {}}
        for relation in ITEM_RELATIONS:
            subset = [r for r in records if r["relation"] == relation]
            result["relation_counts"][relation] = len(subset)
            if subset:
                values = np.array([r["price_log_ratio"] for r in subset])
                result["price_log_ratio"][relation] = {"count": len(values), "mean": float(values.mean()),
                    "std": float(values.std()), "min": float(values.min()), "max": float(values.max())}
                known = [r["same_category"] for r in subset if r["same_category"] is not None]
                result["same_category"][relation] = {"same": sum(known), "total": len(known)}
        return result
    global_block, groups = {"actions": {}, "transitions": {}}, {}
    for key, records in sorted(blocks.items()):
        scope = global_block if key[0] == "global" else groups.setdefault(key[0], {"actions": {}, "transitions": {}})
        if len(key) == 2:
            scope["actions"][key[1]] = summarize(records)
        else:
            scope["transitions"].setdefault(key[1], {})[key[2]] = summarize(records)
    def objective(beta):
        loss, gradient = .5 * float(beta @ beta), beta.copy()
        for features, chosen in purchase:
            scores = features @ beta
            normalizer = logsumexp(scores)
            loss += normalizer - scores[chosen]
            gradient += np.exp(scores - normalizer) @ features - features[chosen]
        return loss, gradient
    fit = minimize(objective, np.zeros(3), jac=True, method="BFGS", options={"gtol": 1e-6}) if purchase else None
    if fit is not None and (not np.isfinite(fit.fun) or not np.isfinite(fit.x).all() or np.linalg.norm(fit.jac) > 1e-3):
        raise ValueError("population held-item conditional likelihood did not converge")
    result = {"schema_version": 2, "type": POPULATION_ITEM_TYPE, "actions": list(ACTIONS),
        "relations": list(ITEM_RELATIONS), "home_groups": groups, "global": global_block,
        "purchase_selection": {"features": list(PURCHASE_ITEM_FEATURES),
            "coefficients": fit.x.tolist() if fit is not None else [0., 0., 0.], "l2": 1.,
            "choice_observations": len(purchase), "converged": fit is None or bool(fit.success or np.linalg.norm(fit.jac) < 1e-3)},
        "fit": {"cutoff_at": cutoff.isoformat(), "seed": seed, "cart_expiry_weeks": cart_expiry_weeks,
            "training_rows": len(selected), "training_users": int(selected.user_id.nunique()),
            "user_rule": "SHA256(seed:user_id) first byte <205" + (f" AND SHA256({training_fold_seed}:user_id) first byte <205" if training_fold_seed is not None else ""),
            "training_fold_seed": training_fold_seed, "targets": "strictly before cutoff",
            "session_rule": "last observed event plus 30 minutes strictly before cutoff",
            "positive_catalog_products": len(catalog)}, "source_audit": dict(audit),
        "preferred_price_contract": "Lower median of positive purchase prices, else viewed prices, matching source profile summaries.",
        "price_sampling_contract": "relative log-price Gaussian CDF on full positive feasible price grid with infinite outer cells; extrema audit only; equal-price SKU mass divided equally",
        "sparse_head_prior": {"alpha": 1., "relation": "one global-action empirical observation",
            "category": "one global-action pooled Bernoulli observation",
            "price": "missing or degenerate relation Gaussian uses global-action pooled empirical moments"},
        "scope": "Anonymous source-prefix item recurrence/price scenario; no individual IDs or causal item effects.",
        "quantity_contract": "One source action row is a unit proxy; additions stay +1 and checkout template units remain bounded."}
    validate_population_item_choice(result)
    if anchor is not None:
        result["schema_version"] = 3
        result["fit"].update(profile_anchor_at=anchor.isoformat(), target_start_at=anchor.isoformat(),
            training_replay_rows=len(selected), training_user_seeds=[seed, *([training_fold_seed] if training_fold_seed is not None else []), *additional_training_seeds],
            training_rows=int(selected["at"].ge(anchor).sum()),
            user_rule=" AND ".join(f"SHA256({s}:user_id) first byte <205" for s in
                [seed, *([training_fold_seed] if training_fold_seed is not None else []), *additional_training_seeds]),
            catalog_scope="fixed transductive positive catalog; not re-estimated from conditional item fit users")
        result["joint_shrinkage"] = {"concentration": float(joint_shrinkage),
            "formula": "w=n_local/(n_local+concentration); p=w*p_local+(1-w)*p_global_action",
            "count": "supported target count in selected local action head", "parent": "global_action"}
        result["preferred_price_contract"] = "Strictly before profile_anchor_at: lower median positive purchase price, else view price; no such history unsupported. Prior inventory/exposures replayed; only next four-week targets fitted."
        validate_population_item_choice(result)
    return result


def validate_population_item_choice(kernel):
    if (not isinstance(kernel, dict) or type(kernel.get("schema_version")) is not int
            or kernel["schema_version"] not in (1, 2, 3) or kernel.get("type") != POPULATION_ITEM_TYPE
            or kernel.get("actions") != list(ACTIONS) or kernel.get("relations") != list(ITEM_RELATIONS)):
        raise ValueError("incompatible aggregate population item kernel")
    selection = kernel.get("purchase_selection", {})
    if (selection.get("features") != list(PURCHASE_ITEM_FEATURES)
            or np.asarray(selection.get("coefficients", [])).shape != (3,)
            or not np.isfinite(selection["coefficients"]).all()):
        raise ValueError("population purchase item coefficients must be finite and ordered")
    try:
        fit = kernel["fit"]
        cutoff = pd.Timestamp(fit["cutoff_at"])
        if (pd.isna(cutoff) or cutoff.tzinfo is None or type(fit["seed"]) is not int
                or fit.get("training_fold_seed") is not None and type(fit["training_fold_seed"]) is not int
                or any(type(fit[k]) is not int or fit[k] <= 0 for k in
                    ("cart_expiry_weeks", "training_rows", "training_users", "positive_catalog_products"))):
            raise ValueError("invalid source cutoff, seed, week-based TTL or training support")
        global_actions = kernel["global"]["actions"]
        if kernel["schema_version"] == 3:
            anchor = pd.Timestamp(fit["profile_anchor_at"])
            concentration = kernel["joint_shrinkage"]["concentration"]
            if (pd.isna(anchor) or anchor.tzinfo is None or cutoff-anchor != pd.Timedelta(weeks=4)
                    or fit["target_start_at"] != fit["profile_anchor_at"]
                    or isinstance(concentration, (bool, np.bool_)) or not isinstance(concentration, numbers.Real)
                    or not np.isfinite(concentration) or concentration <= 0
                    or kernel["joint_shrinkage"].get("parent") != "global_action"):
                raise ValueError("schema3 requires strict-past four-week targets and positive global-action shrinkage")
        suffix = "fitted_rows" if kernel["schema_version"] >= 2 else "rows"
        if not global_actions or any(action not in global_actions for action in ACTIONS
                if kernel.get("source_audit", {}).get(f"{action}_{suffix}", 0)):
            raise ValueError("observed actions require a global fallback head")
        for scope in [kernel["global"], *kernel["home_groups"].values()]:
            if (not set(scope["actions"]) <= set(ACTIONS) or any(not set(pair) <= set(ACTIONS)
                    for pair in scope["transitions"].values())):
                raise ValueError("unrecognized source action head")
            for block in [*scope["actions"].values(), *(b for pair in scope["transitions"].values() for b in pair.values())]:
                counts = block["relation_counts"]
                if (set(counts) != set(ITEM_RELATIONS) or any(type(n) is not int or n < 0 for n in counts.values())
                        or type(block["count"]) is not int or sum(counts.values()) != block["count"] or block["count"] <= 0):
                    raise ValueError("population item relations need observed positive frequencies")
                for relation, n in counts.items():
                    if not n:
                        continue
                    price = block["price_log_ratio"][relation]
                    category = block["same_category"][relation]
                    if (not all(np.isfinite(price[k]) for k in ("mean", "std", "min", "max"))
                            or price["std"] < 0 or not price["min"] <= price["mean"] <= price["max"]
                            or price["count"] != n or any(type(category[k]) is not int for k in ("same", "total"))
                            or not 0 <= category["same"] <= category["total"] <= n):
                        raise ValueError("population item price/category summaries are invalid")
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"invalid aggregate population item model: {exc}") from exc


def compile_population_items(products_by_id, *, price_order=False):
    """Compile one immutable synthetic catalog for repeated vectorized item choices."""
    if not products_by_id:
        raise ValueError("population item choice needs a nonempty priced catalog")
    ids = np.array(list(products_by_id))
    prices = np.array([products_by_id[pid]["unit_price_minor"] for pid in ids], float)
    if (any(not isinstance(pid, str) or not pid for pid in products_by_id)
            or any(isinstance(row["unit_price_minor"], bool) or not isinstance(row["unit_price_minor"], numbers.Integral)
                   for row in products_by_id.values()) or not np.isfinite(prices).all() or (prices <= 0).any()):
        raise ValueError("population item catalog requires positive finite prices")
    categories = np.array([str(products_by_id[pid]["category_id"]) if products_by_id[pid].get("category_id") is not None
                           else "" for pid in ids])
    log_prices = np.log(prices)
    if price_order:
        order = np.argsort(log_prices, kind="stable")
        ids, log_prices, categories = ids[order], log_prices[order], categories[order]
    for values in (ids, log_prices, categories):
        values.setflags(write=False)
    return ids, log_prices, categories, {pid: i for i, pid in enumerate(ids)}


def _price_grid_weights(log_prices, price):
    """Quantize the fitted price variable, without multiplying by catalog density."""
    from scipy.special import ndtr
    ordered = bool(np.all(log_prices[:-1] <= log_prices[1:]))
    if ordered:
        starts = np.r_[0, np.flatnonzero(log_prices[1:] != log_prices[:-1]) + 1]
        unique = log_prices[starts]
        counts = np.diff(np.r_[starts, len(log_prices)])
    else:
        # Existing callers may supply an unsorted four-tuple compiled before v2.
        unique, inverse, counts = np.unique(log_prices, return_inverse=True, return_counts=True)
    if len(unique) == 1:
        return np.full(len(log_prices), 1 / len(log_prices))
    if price["std"] == 0:
        distance = np.abs(unique - price["mean"])
        mass = np.isclose(distance, distance.min(), rtol=0, atol=1e-12).astype(float)
    else:
        edges = np.r_[-np.inf, (unique[:-1] + unique[1:]) / 2, np.inf]
        z = (edges - price["mean"]) / price["std"]
        # Complementary tails avoid cancellation when a price interval lies above the mean.
        mass = np.where(z[:-1] >= 0, ndtr(-z[:-1]) - ndtr(-z[1:]),
                        ndtr(z[1:]) - ndtr(z[:-1]))
    if not mass.sum():
        distance = np.abs(unique - price["mean"])
        mass = np.isclose(distance, distance.min(), rtol=0, atol=1e-12).astype(float)
    per_price = mass / mass.sum() / counts
    return np.repeat(per_price, counts) if ordered else per_price[inverse]


def _pooled_item_price(block):
    summaries = list(block["price_log_ratio"].values())
    count = sum(p["count"] for p in summaries)
    mean = sum(p["count"] * p["mean"] for p in summaries) / count
    variance = sum(p["count"] * (p["std"] ** 2 + (p["mean"] - mean) ** 2) for p in summaries) / count
    return {"mean": mean, "std": float(np.sqrt(variance))}


def _population_item_parts_single(kernel, profile, action, previous_action, previous_product, products_by_id,
                                  held, exposures, catalog_index, *, global_only=False):
    if kernel.get("type") != POPULATION_ITEM_TYPE or action not in ACTIONS:
        raise ValueError("incompatible population item kernel or action")
    ids, log_prices, categories, positions = catalog_index or compile_population_items(
        products_by_id, price_order=kernel.get("schema_version", 1) >= 2)
    held, exposures = held or {}, exposures or {}
    for values in (held, exposures):
        if any(isinstance(q, bool) or not isinstance(q, numbers.Integral) or q < 0 for q in values.values()):
            raise ValueError("item inventory and exposure counts must be nonnegative integers")
    group = kernel["home_groups"].get(profile["home_group"], kernel["global"])
    head = _item_head(previous_action, previous_product, held)
    block = (group["transitions"].get(head, {}).get(action) or group["actions"].get(action)
             or kernel["global"]["transitions"].get(head, {}).get(action) or kernel["global"]["actions"].get(action))
    if global_only:
        block = kernel["global"]["actions"].get(action)
    if block is None:
        raise ValueError("population item action has no source support")
    modern = kernel["schema_version"] >= 2
    pooled = kernel["global"]["actions"][action]
    pooled_price = _pooled_item_price(pooled) if modern else None
    pooled_category = {key: sum(row[key] for row in pooled["same_category"].values()) for key in ("same", "total")}
    preferred = float(profile["preferred_price_minor"])
    if not np.isfinite(preferred) or preferred <= 0:
        raise ValueError("population item preference requires a positive finite price")
    relations = np.full(len(ids), 3, dtype=np.int8)
    exposed_indices = [positions[pid] for pid, q in exposures.items() if q and pid in positions]
    held_indices = [positions[pid] for pid, q in held.items() if q and pid in positions]
    relations[exposed_indices] = 2
    relations[held_indices] = 1
    previous_index = positions.get(previous_product)
    if previous_index is not None:
        relations[previous_index] = 0
    allowed = np.ones(len(ids), dtype=bool)
    if action == "remove":
        allowed[:] = False
        allowed[held_indices] = True
    log_ratio = log_prices - np.log(preferred)
    parts, masses = [], []
    for i, relation in enumerate(ITEM_RELATIONS):
        mass = block["relation_counts"][relation]
        if modern:
            mass += pooled["relation_counts"][relation] / pooled["count"]
        candidates = np.flatnonzero(allowed & (relations == i))
        if not mass or not len(candidates):
            continue
        price = block["price_log_ratio"].get(relation)
        if modern:
            if price is None or price["std"] == 0:
                price = pooled_price
        else:
            # The schema1 prototype keeps its historical empirical support rule.
            supported = candidates[(log_ratio[candidates] >= price["min"]) & (log_ratio[candidates] <= price["max"])]
            if len(supported):
                candidates = supported
            elif relation == "unseen":
                distance = np.abs(log_ratio[candidates] - price["mean"])
                candidates = candidates[np.isclose(distance, distance.min(), rtol=0, atol=1e-12)]
        scores = (-.5 * ((log_ratio[candidates] - price["mean"]) / price["std"]) ** 2
                  if price["std"] > 0 else -np.abs(log_ratio[candidates] - price["mean"]))
        weights = (_price_grid_weights(log_ratio[candidates], price) if kernel["schema_version"] >= 2
                   else np.exp(scores - scores.max()))
        category = block["same_category"].get(relation, {})
        category_total = category.get("total", 0)
        if modern and pooled_category["total"]:
            category_probability = (category.get("same", 0) + pooled_category["same"] / pooled_category["total"]) / (category_total + 1)
        else:
            category_probability = category.get("same", 0) / category_total if category_total else None
        if previous_index is not None and categories[previous_index] and category_probability is not None and relation != "previous":
            same = categories[candidates] == categories[previous_index]
            probability = category_probability
            category_weights = np.zeros(len(candidates))
            for mask, amount in ((same, probability), (~same, 1-probability)):
                if mask.any() and amount:
                    local = (_price_grid_weights(log_ratio[candidates[mask]], price) if kernel["schema_version"] >= 2
                             else np.exp(scores[mask] - scores[mask].max()))
                    category_weights[mask] = amount * local / local.sum()
            if category_weights.sum():
                weights = category_weights
        parts.append((relation, candidates, weights / weights.sum()))
        masses.append(mass)
    if not parts and allowed.any():
        candidates = np.flatnonzero(allowed)
        distance = np.abs(log_ratio[candidates])
        candidates = candidates[np.isclose(distance, distance.min(), rtol=0, atol=1e-12)]
        parts, masses = [("support_fallback", candidates, np.full(len(candidates), 1/len(candidates)))], [1]
    masses = np.array(masses, float)
    if len(masses):
        masses /= masses.sum()
    diagnostics = {"head": head, "source_count": block["count"],
        "observed_relation_probabilities": {r: n / block["count"] for r, n in block["relation_counts"].items()},
        "posterior_relation_probabilities": {r: (n + pooled["relation_counts"][r] / pooled["count"]) / (block["count"] + 1)
            for r, n in block["relation_counts"].items()} if modern else None,
        "effective_relation_probabilities": {part[0]: float(m) for part, m in zip(parts, masses)},
        "support_size": sum(len(part[1]) for part in parts),
        "fallback_reason": "no_fitted_relation_on_available_support" if parts and parts[0][0] == "support_fallback" else None}
    return ids, parts, masses, diagnostics


def _population_item_parts(kernel, profile, action, previous_action, previous_product, products_by_id,
                           held, exposures, catalog_index):
    local = _population_item_parts_single(kernel, profile, action, previous_action, previous_product,
        products_by_id, held, exposures, catalog_index)
    if kernel.get("schema_version") != 3:
        return local
    ids, parts, masses, diagnostics = local
    _, parent_parts, parent_masses, _ = _population_item_parts_single(kernel, profile, action,
        previous_action, previous_product, products_by_id, held, exposures, catalog_index, global_only=True)
    concentration = kernel["joint_shrinkage"]["concentration"]
    weight = diagnostics["source_count"] / (diagnostics["source_count"] + concentration)
    combined = np.r_[weight*masses, (1-weight)*parent_masses]
    effective = Counter()
    for part, mass in zip([*parts, *parent_parts], combined):
        effective[part[0]] += float(mass)
    diagnostics.update(context_weight=float(weight), global_action_weight=float(1-weight))
    diagnostics["local_effective_relation_probabilities"] = diagnostics["effective_relation_probabilities"]
    diagnostics["effective_relation_probabilities"] = dict(effective)
    return ids, [*parts, *parent_parts], combined, diagnostics


def population_item_probabilities(kernel, profile, action, previous_action, previous_product, products_by_id,
                                  *, held=None, exposures=None, catalog_index=None):
    """Expose the aggregate synthetic-SKU mixture without changing legacy donor kernels."""
    ids, parts, masses, diagnostics = _population_item_parts(kernel, profile, action, previous_action,
        previous_product, products_by_id, held, exposures, catalog_index)
    values = np.zeros(len(ids), dtype=float)
    for (_, indices, weights), mass in zip(parts, masses):
        values[indices] += mass * weights
    positive = values > 0
    probabilities = dict(zip(ids[positive].tolist(), values[positive].tolist()))
    return probabilities, diagnostics


def sample_population_item(kernel, profile, action, previous_action, previous_product, products_by_id, rng,
                           *, held=None, exposures=None, catalog_index=None):
    """Draw the same mixture without constructing a full catalog-sized probability mapping."""
    ids, parts, masses, diagnostics = _population_item_parts(kernel, profile, action, previous_action,
        previous_product, products_by_id, held, exposures, catalog_index)
    if not parts:
        return None, diagnostics
    relation, candidates, weights = parts[int(rng.choice(len(parts), p=masses))]
    diagnostics["selected_relation"] = relation
    return str(ids[candidates[int(rng.choice(len(candidates), p=weights))]]), diagnostics


def population_purchase_item_weights(kernel, candidates, held, exposures, products_by_id, reference_price):
    """Use fitted conditional held-item preferences while retaining sampled checkout unit budgets."""
    selection = kernel.get("purchase_selection", {})
    beta = np.asarray(selection.get("coefficients", []), float)
    if (kernel.get("type") != POPULATION_ITEM_TYPE or selection.get("features") != list(PURCHASE_ITEM_FEATURES)
            or beta.shape != (3,) or not np.isfinite(beta).all() or not np.isfinite(reference_price) or reference_price <= 0
            or not candidates or any(not isinstance(held.get(pid), numbers.Integral) or isinstance(held[pid], bool)
                or held[pid] <= 0 or not isinstance(exposures.get(pid, 0), numbers.Integral)
                or isinstance(exposures.get(pid, 0), bool) or exposures.get(pid, 0) < 0 for pid in candidates)):
        raise ValueError("population checkout selection requires fitted finite coefficients and a positive target price")
    features = np.array([[np.log1p(held[pid]), np.log1p(exposures.get(pid, 0)),
        abs(np.log(products_by_id[pid]["unit_price_minor"] / reference_price))] for pid in candidates])
    scores = features @ beta
    weights = np.exp(scores - scores.max())
    return weights / weights.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-model", type=Path, default=Path("data/models/shopping_profiles_checkout.json"))
    parser.add_argument("--source-cache", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("data/models/shopping_profiles_checkout_items.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"item candidate must use a new artifact path: {args.output}")
    base_bytes = args.base_model.read_bytes()
    base = json.loads(base_bytes)
    if base.get("choice_unit") != "source_checkout_episode" or "item_choice" in base:
        raise ValueError("item candidate requires an unmodified checkout base artifact")
    import pyarrow.parquet as pq
    cache = json.loads(pq.read_schema(args.source_cache).metadata[b"quality_source_cache"])
    provenance = cache["source_provenance"]
    if provenance["files"] != base["source"]["files"] or provenance["sample_modulus"] != base["source"]["sample_modulus"]:
        raise ValueError("source cache and checkout base provenance differ")
    rows = pd.read_parquet(args.source_cache)
    kernel = fit_item_choice(rows, base)
    kernel["provenance"] = {"base_artifact_sha256": hashlib.sha256(base_bytes).hexdigest(),
                            "source_cache_fingerprint": cache["fingerprint"],
                            "source_cache_sha256": hashlib.sha256(args.source_cache.read_bytes()).hexdigest(),
                            "fitter_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}
    candidate = copy.deepcopy(base)
    candidate["item_choice"] = kernel
    assert all(candidate[key] == value for key, value in base.items())
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        json.dump(candidate, stream, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    print(json.dumps({"output": str(args.output), "sha256": hashlib.sha256(args.output.read_bytes()).hexdigest(),
                      "base_fields_unchanged": True, "source_audit": kernel["source_audit"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
