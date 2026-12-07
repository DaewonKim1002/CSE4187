
"""Analysis of the complete, verified set of randomized experiment blocks."""

from decimal import Context, Decimal, localcontext
from fractions import Fraction
from math import erfc, sqrt

from .experiment_analysis import _apply_holm
from .experiment_economics import economic_arm_metrics
from .experiment_spec import ARMS, PRIMARY

_Z95 = 1.959963984540054


def _difference(blocks, pair, count_key):
    left, right = pair
    total = sum(block["n_itt"] for block in blocks)
    rows = []
    for block in blocks:
        a, b = (block["arms"][arm] for arm in pair)
        n_a, n_b = a["n_itt"], b["n_itt"]
        weight = Fraction(block["n_itt"], total)
        difference = variance = None
        reason = None
        if a["n_censored"] or b["n_censored"]:
            reason = "incomplete_itt_observation"
        elif min(n_a, n_b) < 2:
            reason = "insufficient_arm_size"
        else:
            p_a, p_b = Fraction(a[count_key], n_a), Fraction(b[count_key], n_b)
            difference = p_b - p_a
            variance = p_a * (1 - p_a) / (n_a - 1) + p_b * (1 - p_b) / (n_b - 1)
        rows.append((block["block_id"], weight, difference, variance, reason))

    def interval(effect, variance):
        if effect is None or not variance:
            return None
        margin = _Z95 * sqrt(float(variance))
        return [max(-1., float(effect) - margin), min(1., float(effect) + margin)]

    reason = next((row[4] for row in rows if row[4]), None)
    effect = variance = p_value = None
    if reason is None:
        effect = sum(weight * delta for _, weight, delta, _, _ in rows)
        variance = sum(weight**2 * var for _, weight, _, var, _ in rows)
        if variance:
            p_value = erfc(abs(float(effect)) / sqrt(2 * float(variance)))
        else:
            reason = "zero_estimated_variance"
    effects = [delta for _, _, delta, _, _ in rows if delta is not None]
    return dict(
        baseline_arm=left, comparison_arm=right, reason=reason,
        absolute_difference=None if effect is None else float(effect),
        variance=None if variance is None else float(variance),
        confidence_interval=interval(effect, variance), raw_p_value=p_value,
        block_effect_range=[float(min(effects)), float(max(effects))] if effects else None,
        all_block_effects_available=len(effects) == len(rows),
        blocks=[dict(block_id=block_id, weight=float(weight),
                     absolute_difference=None if delta is None else float(delta),
                     variance=None if var is None else float(var),
                     confidence_interval=interval(delta, var),
                     reason=why or ("zero_estimated_variance" if not var else None))
                for block_id, weight, delta, var, why in rows],
    )


def _sum_amount(values):
    if any(value is None for value in values):
        return None
    with localcontext(Context(prec=200)):
        return str(sum((Decimal(str(value)) for value in values), Decimal(0)))


def _arm_totals(rows):
    counts = {key: sum(row[key] for row in rows) for key in (
        "n_itt", "n_observed", "n_censored", "purchase_customers_observed",
        "churn_customers_observed", "n_requested", "n_sent", "n_failed", "n_received", "n_redeemed_known",
        "n_redemption_unknown",
    )}
    for metric, numerator in (("purchase", "purchase_customers_observed"), ("churn", "churn_customers_observed")):
        counts[f"{metric}_rate_itt"] = counts[numerator] / counts["n_itt"] if not counts["n_censored"] else None
    money = {key: _sum_amount([row["money"][key] for row in rows]) for key in (
        "itt_paid_minor", "send_cost_minor", "itt_coupon_discount_minor", "realized_spend_minor",
        "expected_cost_minor", "budget_minor", "known_spend_minor",
    )}
    if all("planning_budget_minor" in row for row in rows):
        money["planning_budget_minor"] = _sum_amount([row["planning_budget_minor"] for row in rows])
    statuses = [row["money"]["realized_budget_status"] for row in rows]
    # Keep the authoritative statuses and never net an overrun against another block.
    return counts | {
        "money": money,
        "plan_within_all_block_budgets": all(row["money"]["plan_within_budget"] for row in rows),
        "realized_over_budget_blocks": sum(
            Decimal(str(row["money"]["known_spend_minor"])) > Decimal(str(row["money"]["budget_minor"]))
            for row in rows),
        "realized_budget_status_by_block": statuses,
        "planned_expected_net_value": _sum_amount([row["planned_expected_net_value"] for row in rows]),
    }


def analyze_verified_blocks(blocks, *, family_alpha):
    """Aggregate independent blocks; the caller must first verify all receipts."""
    primary = tuple(_difference(blocks, pair, "purchase_customers_observed") |
                    dict(adjusted_p_value=None, confirmatory_decision="withheld") for pair in PRIMARY)
    holm = _apply_holm(primary, family_alpha)
    secondary = (("D1", "D2"),)
    totals = {arm: _arm_totals([block["arms"][arm] for block in blocks]) for arm, _ in ARMS}
    with localcontext(Context(prec=200)):
        allocation = []
        for block in blocks:
            greedy, milp = (block["arms"][arm] for arm in ("D1", "D2"))
            delta = Decimal(milp["planned_expected_net_value"]) - Decimal(greedy["planned_expected_net_value"])
            allocation.append(dict(block_id=block["block_id"], selected_difference=milp["n_requested"] - greedy["n_requested"],
                                   expected_net_value_difference=str(delta)))
    return {
        "primary_metric": "purchase_conversion_28d",
        "method": "assigned_count_weighted_risk_difference_neyman_variance",
        "confidence_level": .95,
        "confidence_intervals_multiplicity_adjusted": False,
        "primary_comparisons": primary,
        "holm": holm,
        "exploratory_purchase": [_difference(blocks, pair, "purchase_customers_observed") for pair in secondary],
        "exploratory_no_session": [_difference(blocks, pair, "churn_customers_observed")
                                  for pair in (*PRIMARY, *secondary)],
        "blocks": blocks,
        "d2_minus_d1_plan_by_block": allocation,
        "d2_minus_d1_plan_expected_net_value": _sum_amount([row["expected_net_value_difference"] for row in allocation]),
        "by_arm": totals,
        "economic_metrics": economic_arm_metrics({
            arm: row | {"planned_revenue_net_proxy": row["planned_expected_net_value"]}
            for arm, row in totals.items()
        }),
        "n_itt": sum(block["n_itt"] for block in blocks),
        "solver_time_seconds": sum(row["solver"]["solver_time"] or 0
                                   for block in blocks for row in block["arms"].values() if row["solver"]),
        "comparison_scope": "block_local_policy_and_budget",
        "no_session_interpretation": "producer_definition_confirmation_pending",
        "causal_interpretation": "unverified",
        "confirmatory_approved": False,
        "dispatch_authorized": False,
        "roi": None,
        "roi_reason": "roi_definition_unresolved",
    }
