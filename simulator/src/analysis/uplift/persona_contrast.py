"""Frozen v3 matched four-week persona contrasts; no source files are opened here."""
from __future__ import annotations

from bisect import bisect_left
import hashlib

import numpy as np
import pandas as pd
from scipy.special import expit, logsumexp
from sklearn.linear_model import LogisticRegression

from .p1_transport import FEATURES

OUTCOMES = ("purchase_any", "return")
COVARIATES = (*FEATURES, "log_prior_receipts")
BOOTSTRAPS = 2000
BOOTSTRAP_SEED = 107


def fit_propensity(context):
    """Fit standardized C=1 receipt propensity using TRAIN users only."""
    if "user_id" in context and any(
        hashlib.sha256(f"193:{uid}".encode()).digest()[0] >= 153
        for uid in context["user_id"]
    ):
        raise ValueError("propensity fitting is restricted to TRAIN-byte users")
    x = np.asarray(context["features"], float)
    y = np.asarray(context["treated"], int)
    if (x.ndim != 2 or x.shape[1] != len(COVARIATES) or len(x) != len(y)
            or not np.isfinite(x).all() or set(np.unique(y)) != {0, 1}):
        raise ValueError("propensity needs finite strict-past covariates and both exposure arms")
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale = np.where(scale > 0, scale, 1.)
    model = LogisticRegression(C=1., max_iter=300).fit((x - mean) / scale, y)
    if np.any(model.n_iter_ >= model.max_iter):
        raise ValueError("TRAIN propensity did not converge")
    return {"feature_mean": mean.tolist(), "feature_scale": scale.tolist(),
            "intercept": float(model.intercept_[0]), "coef": model.coef_[0].tolist(),
            "C": 1., "training_users": len(x), "covariates": list(COVARIATES),
            "standardization": "TRAIN population mean and SD (ddof=0)",
            "exposure": "anchor-day coupon receipt", "train_only": True}


def propensity_logits(context, model):
    x = np.asarray(context["features"], float)
    result = ((x - np.asarray(model["feature_mean"])) / np.asarray(model["feature_scale"])) @ np.asarray(model["coef"]) + model["intercept"]
    if not np.isfinite(result).all():
        raise ValueError("propensity logits must be finite")
    return result


def persona_memberships(bridge, features):
    """Expose exactly the eligible RBF persona probabilities in bridge_prior."""
    values = np.asarray(features, float)[:, :len(FEATURES)]
    z = (values - np.asarray(bridge["center"])) / np.asarray(bridge["scale"])
    distance = np.sqrt(np.square(z[:, None] - np.asarray(bridge["centroids"])[None]).mean(axis=2))
    ratio = distance / np.asarray(bridge["radii"])
    logp = -.5 * ratio ** 2 + np.log(bridge["role_priors"])
    eligible = np.ones(logp.shape, bool)
    eligible[values[:, list(FEATURES).index("purchase_share")] > 0, bridge["roles"].index("P1")] = False
    logp = np.where(eligible, logp, -np.inf)
    memberships = np.exp(logp - logsumexp(logp, axis=1, keepdims=True))
    support = np.where(eligible, ratio, np.inf).min(axis=1) <= 1.
    if not np.isfinite(memberships).all() or not np.allclose(memberships.sum(axis=1), 1., rtol=0, atol=1e-12):
        raise ValueError("persona bridge probabilities are invalid")
    return memberships, support


def match_pairs(logits, treated, past_purchase, support):
    """Greedy descending-propensity 1:1 matching, without control replacement."""
    logits = np.asarray(logits, float)
    treated, past_purchase, support = [np.asarray(value, bool) for value in (treated, past_purchase, support)]
    if (logits.ndim != 1 or any(value.shape != logits.shape for value in (treated, past_purchase, support))
            or not np.isfinite(logits).all()):
        raise ValueError("matching vectors must have the same finite one-dimensional support")
    caliper = .2 * float(logits.std(ddof=0))
    pairs, strata = [], {}
    for past in (False, True):
        selected = support & (past_purchase == past)
        receipt = np.flatnonzero(selected & treated)
        controls = sorted((float(logits[index]), int(index)) for index in np.flatnonzero(selected & ~treated))
        matched = 0
        for index in receipt[np.argsort(-logits[receipt], kind="stable")]:
            position = bisect_left(controls, (float(logits[index]), -1))
            nearby = [i for i in (position - 1, position) if 0 <= i < len(controls)]
            if not nearby:
                continue
            closest = min(nearby, key=lambda i: (abs(controls[i][0] - logits[index]), controls[i][1]))
            if abs(controls[closest][0] - logits[index]) <= caliper:
                pairs.append((int(index), controls.pop(closest)[1]))
                matched += 1
        strata["past_purchase" if past else "no_past_purchase"] = {
            "treated": int(len(receipt)), "controls": int((selected & ~treated).sum()),
            "matched_pairs": matched, "unmatched_treated": int(len(receipt) - matched),
            "unused_controls": len(controls)}
    result = np.asarray(pairs, int).reshape(-1, 2)
    matched = len(result)
    diagnostics = {
        "strata": strata, "pairs": matched, "caliper": caliper,
        "phase_logit_sd": float(logits.std(ddof=0)), "caliper_sd_ddof": 0,
        "caliper_scope": "all users in this phase, before bridge-support exclusion",
        "order": "descending treated propensity; stable source-row ties",
        "replacement": False, "supported_users": int(support.sum()),
        "unsupported_users": int((~support).sum()),
        "unsupported_treated": int((~support & treated).sum()),
        "unsupported_controls": int((~support & ~treated).sum()),
        "unmatched": {"supported_treated": int((support & treated).sum() - matched),
                      "unsupported_treated": int((~support & treated).sum()),
                      "all_treated": int(treated.sum() - matched)}}
    return result, diagnostics


def pair_bootstrap(treated_y, control_y, weights):
    """Resample complete pairs jointly across personas and outcomes."""
    treated_y, control_y, weights = [np.asarray(value, float) for value in (treated_y, control_y, weights)]
    if treated_y.ndim == 1:
        treated_y, control_y = treated_y[:, None], control_y[:, None]
    n = len(weights)
    if n < 2 or treated_y.shape != control_y.shape or len(treated_y) != n:
        raise ValueError("pair bootstrap needs at least two aligned matched pairs")
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = np.empty((BOOTSTRAPS, weights.shape[1], treated_y.shape[1]))
    difference = treated_y - control_y
    for lower in range(0, BOOTSTRAPS, 64):
        upper = min(lower + 64, BOOTSTRAPS)
        indices = rng.integers(0, n, size=(upper - lower, n))
        selected_weights = weights[indices]
        mass = selected_weights.sum(axis=1)
        numerator = np.einsum("bpc,bpm->bcm", selected_weights, difference[indices])
        draws[lower:upper] = np.divide(numerator, mass[:, :, None],
            out=np.full_like(numerator, np.nan), where=mass[:, :, None] > 0)
    if not np.isfinite(draws).all():
        raise ValueError("a persona has no soft mass in at least one bootstrap replicate")
    return draws.std(axis=0, ddof=1)


def empirical_bayes(delta, se):
    """Normal-normal empirical Bayes using the frozen precision-weighted formula."""
    delta, se = np.asarray(delta, float), np.asarray(se, float)
    if delta.shape != se.shape or not np.isfinite(delta).all() or not np.isfinite(se).all() or (se < 0).any():
        raise ValueError("shrinkage needs finite aligned estimates and nonnegative SE")
    zero = se == 0
    precision = zero.astype(float) if zero.any() else 1. / np.square(se)
    precision /= precision.sum()
    pooled = float(precision @ delta)
    tau2 = max(0., float(precision @ np.square(delta - pooled) - np.square(se).mean()))
    factor = np.divide(tau2, tau2 + np.square(se), out=np.zeros_like(se), where=tau2 + np.square(se) > 0)
    factor[zero] = 1.
    target = pooled + factor * (delta - pooled)
    return target, {"pooled": pooled, "tau2": tau2, "shrinkage_factors": factor.tolist(),
                    "zero_se_precision_rule": "continuous infinite-precision limit"}


def _outcomes(context):
    return np.column_stack([np.asarray(context["buy"]).sum(axis=1) > 0, np.asarray(context["return_y"])])


def _contrasts(context, pairs, memberships, roles, shrink):
    y = _outcomes(context)
    treated, control = pairs.T
    weights = memberships[treated]
    mass = weights.sum(axis=0)
    if (mass <= 0).any():
        raise ValueError("all personas need positive matched treated soft mass")
    p0, p1 = weights.T @ y[control] / mass[:, None], weights.T @ y[treated] / mass[:, None]
    delta = p1 - p0
    se = pair_bootstrap(y[treated], y[control], weights)
    outcomes = {}
    for outcome_index, outcome in enumerate(OUTCOMES):
        target, shrinkage = empirical_bayes(delta[:, outcome_index], se[:, outcome_index]) if shrink else (None, None)
        personas = {}
        for persona_index, role in enumerate(roles):
            personas[role] = {
                "soft_treated_mass": float(mass[persona_index]),
                "p_c0": float(p0[persona_index, outcome_index]),
                "p_c1": float(p1[persona_index, outcome_index]),
                "weighted_control_successes": float(p0[persona_index, outcome_index] * mass[persona_index]),
                "weighted_treated_successes": float(p1[persona_index, outcome_index] * mass[persona_index]),
                "delta": float(delta[persona_index, outcome_index]),
                "se": float(se[persona_index, outcome_index]),
                **({"target": float(target[persona_index])} if shrink else {})}
        outcomes[outcome] = {"personas": personas, "shrinkage": shrinkage,
            "unweighted_treated_successes": int(y[treated, outcome_index].sum()),
            "unweighted_control_successes": int(y[control, outcome_index].sum())}
    return outcomes


def _smd(x, treated, support, pairs):
    """Use the supported pre-match pooled arm SD for both before and after."""
    result = {}
    before = (x[support & treated], x[support & ~treated])
    after = (x[pairs[:, 0]], x[pairs[:, 1]])
    if min(map(len, before)) < 2 or len(pairs) < 2:
        return {"available": False, "reason": "fewer than two users/pairs in an arm"}
    denominator = np.sqrt((before[0].var(axis=0, ddof=1) + before[1].var(axis=0, ddof=1)) / 2)
    for name, arms in (("before", before), ("after", after)):
        difference = arms[0].mean(axis=0) - arms[1].mean(axis=0)
        values = [float(d / sd) if sd > 0 else 0. if d == 0 else None for d, sd in zip(difference, denominator)]
        result[name] = {"covariates": dict(zip(COVARIATES, values)),
                        "max_abs_smd": max((abs(value) for value in values if value is not None), default=None),
                        "unavailable_covariates": [name for name, value in zip(COVARIATES, values) if value is None]}
    result.update(available=True, denominator="pre-match supported pooled arm sample SD; held fixed after matching")
    return result


def frozen_q_persona_means(bridge):
    actors = np.asarray(bridge["actor_indices"], int)
    q = np.asarray(bridge["q_support"], float)
    transport = np.asarray(bridge["actor_given_persona"], float)
    means = np.array([q[actors == actor].mean(axis=0) for actor in range(transport.shape[1])])
    return transport @ means


def _overlap(context, memberships, logits, support, roles):
    treated = np.asarray(context["treated"], bool)
    propensity = expit(logits)
    base = np.where(treated, 1 - propensity, propensity) * support
    y, result = _outcomes(context), {}
    for outcome_index, outcome in enumerate(OUTCOMES):
        result[outcome] = {}
        for persona_index, role in enumerate(roles):
            weight = base * memberships[:, persona_index]
            mass0, mass1 = weight[~treated].sum(), weight[treated].sum()
            p0 = float(weight[~treated] @ y[~treated, outcome_index] / mass0) if mass0 > 0 else None
            p1 = float(weight[treated] @ y[treated, outcome_index] / mass1) if mass1 > 0 else None
            result[outcome][role] = {"p_c0": p0, "p_c1": p1,
                "delta": p1 - p0 if p0 is not None and p1 is not None else None,
                "control_mass": float(mass0), "treated_mass": float(mass1)}
    return {"outcomes": result, "weights": "own soft persona membership times A(1-e)+(1-A)e, bridge-supported only; no propensity trimming"}


def anchor_day_activity(records_path, user_ids, anchor):
    """Action0/1 on the anchor date, reconstructed from the cached raw records."""
    records = pd.read_parquet(records_path, columns=["user_id", "at", "action_code"])
    date = pd.Timestamp(anchor)
    date = date.tz_localize("UTC") if date.tzinfo is None else date.tz_convert("UTC")
    observed = records.loc[records.action_code.isin([0, 1]) & pd.to_datetime(records["at"], utc=True).dt.normalize().eq(date.normalize()), "user_id"]
    active = set(observed.astype(str))
    return np.asarray([str(uid) in active for uid in user_ids], bool)


def analyze_context(context, bridge, propensity, anchor_activity=None, *, shrink=True):
    """Analyze an already-opened phase; the caller alone controls sealed-file access."""
    x = np.asarray(context["features"], float)
    treated = np.asarray(context["treated"], bool)
    memberships, support = persona_memberships(bridge, x)
    if "support" in context and not np.array_equal(support, np.asarray(context["support"], bool)):
        raise ValueError("cached bridge support differs from the frozen RBF calculation")
    past = x[:, list(FEATURES).index("purchase_share")] > 0
    logits = propensity_logits(context, propensity)
    pairs, matching = match_pairs(logits, treated, past, support)
    if len(pairs) < 2:
        raise ValueError("fewer than two supported matched pairs")
    roles = bridge["roles"]
    outcomes = _contrasts(context, pairs, memberships, roles, shrink)
    q = frozen_q_persona_means(bridge)
    eq3 = {}
    for index, role in enumerate(roles):
        cell = outcomes["purchase_any"]["personas"][role]
        p0, p1 = cell["p_c0"], cell["p_c1"]
        pi = [p0 * p1, (1 - p0) * p1, p0 * (1 - p1), (1 - p0) * (1 - p1)]
        eq3[role] = {"pi_c": dict(zip(("ST", "P", "SD", "LC"), pi)),
                     "frozen_q": dict(zip(("ST", "P", "SD", "LC"), q[index].tolist()))}
    negative = {"available": False, "reason": "anchor-day raw activity not supplied"}
    if anchor_activity is not None:
        indices = np.flatnonzero(~treated)
        untreated = {key: np.asarray(value)[indices] for key, value in context.items()}
        untreated["treated"] = np.asarray(anchor_activity, bool)[indices].astype(int)
        nc_model = fit_propensity(untreated)
        nc_model["exposure"] = "anchor-day Action0/1 presence among untreated TRAIN users"
        nc_logits = propensity_logits(untreated, nc_model)
        nc_pairs, nc_matching = match_pairs(nc_logits, untreated["treated"], past[indices], support[indices])
        negative = {"available": len(nc_pairs) >= 2, "propensity": nc_model,
                    "matching": nc_matching,
                    "scope": "untreated TRAIN users only; separate C=1 presence propensity on the same strict-past covariates"}
        if len(nc_pairs) >= 2:
            negative["outcomes"] = _contrasts(untreated, nc_pairs, memberships[indices], roles, False)
            negative["smd"] = _smd(x[indices], untreated["treated"].astype(bool), support[indices], nc_pairs)
    smd = _smd(x, treated, support, pairs)
    smd["strata"] = {}
    for value, name in ((False, "no_past_purchase"), (True, "past_purchase")):
        stratum_pairs = pairs[past[pairs[:, 0]] == value]
        smd["strata"][name] = _smd(x, treated, support & (past == value), stratum_pairs)
    return {"schema_version": 1, "users": len(x), "treated": int(treated.sum()),
            "controls": int((~treated).sum()), "roles": roles, "matching": matching,
            "propensity": propensity, "outcomes": outcomes,
            "bootstrap": {"B": BOOTSTRAPS, "seed": BOOTSTRAP_SEED, "rng": "numpy.default_rng", "unit": "matched pair", "sd_ddof": 1},
            "outcome_window": "days 1..28 after anchor; anchor day excluded",
            "diagnostics": {"eq3": eq3, "smd": smd, "negative_control": negative,
                            "overlap_weighted": _overlap(context, memberships, logits, support, roles)},
            "interpretation": "Matched observational persona contrasts; cross-domain runtime transport is a scenario assumption, not identified individual causal effects."}
