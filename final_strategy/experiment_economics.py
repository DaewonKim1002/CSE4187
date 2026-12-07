"""Descriptive ITT economics over validated experiment arm totals."""
from decimal import Context, Decimal, localcontext
from fractions import Fraction


def _amount(value):
    return None if value is None else Fraction(Decimal(str(value)))


def _display(value):
    if value is None:
        return None
    with localcontext(Context(prec=34)):
        return str(Decimal(value.numerator) / Decimal(value.denominator))


def _ratio(a, b):
    return _display(a/b) if a is not None and b is not None and b > 0 else None


def _delta(a, b, weight):
    return a-b*weight if None not in (a, b, weight) else None


def economic_arm_metrics(by_arm):
    """Report descriptive A contrasts; normalize A to each arm's assigned count."""
    baseline = by_arm["A"]
    anchor = baseline["money"]
    a_paid = _amount(anchor["itt_paid_minor"])
    a_discount = _amount(anchor["itt_coupon_discount_minor"])
    a_fee = _amount(anchor["send_cost_minor"])
    a_gross = a_paid + a_discount if None not in (a_paid, a_discount) else None
    rows = {}
    for arm, row in by_arm.items():
        m = row["money"]
        n = row["n_itt"]
        complete = bool(n and row["n_observed"] == n)
        paired = complete and baseline["n_itt"] and baseline["n_observed"] == baseline["n_itt"]
        weight = Fraction(n, baseline["n_itt"]) if paired else None
        paid = _amount(m["itt_paid_minor"]) if complete else None
        discount = _amount(m["itt_coupon_discount_minor"]) if complete else None
        fee = _amount(m["send_cost_minor"])
        cost = _amount(m["realized_spend_minor"]) if complete else None
        expected = _amount(m["expected_cost_minor"])
        budget = _amount(m["budget_minor"])
        gross = paid + discount if None not in (paid, discount) else None
        buyers = row.get("purchase_customers_observed")
        a_buyers = baseline.get("purchase_customers_observed")
        incremental_buyers = _delta(buyers, a_buyers, weight)
        incremental_paid = _delta(paid, a_paid, weight)
        incremental_fee = _delta(fee, a_fee, weight)
        rows[arm] = {
            "purchase_rate_itt": row["purchase_rate_itt"],
            "no_session_rate_itt": row["churn_rate_itt"],
            "incremental_buyers_vs_a": _display(incremental_buyers),
            "gross_purchase_minor": _display(gross),
            "incremental_gross_purchase_vs_a_minor": _display(_delta(gross, a_gross, weight)),
            "paid_minor": _display(paid),
            "incremental_paid_vs_a_minor": _display(incremental_paid),
            "send_fee_minor": _display(fee),
            "coupon_discount_minor": _display(discount),
            "marketing_cost_minor": _display(cost),
            "official_budget_utilization": _ratio(cost, budget),
            "incremental_paid_per_cost": _ratio(incremental_paid, cost),
            "incremental_buyers_per_cost": _ratio(incremental_buyers, cost),
            "incremental_paid_less_incremental_send_fee_minor": _display(
                incremental_paid-incremental_fee if None not in (incremental_paid, incremental_fee) else None),
            "expected_revenue_roi_proxy": _ratio(_amount(row.get("planned_revenue_net_proxy")), expected),
            "realized_roi": None,
            "realized_roi_reason": "product_cost_and_roi_definition_unavailable",
            "economic_comparison_scope": "descriptive_itt_vs_a_scaled_to_arm_size",
        }
    return rows
