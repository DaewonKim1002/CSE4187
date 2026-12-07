"""Offline exact knapsack audit for prevalidated Decimal budget snapshots."""
from __future__ import annotations

import argparse
from bisect import bisect_right
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from hashlib import sha256
from itertools import accumulate
import json
import math
from pathlib import Path
from time import perf_counter

from . import budget as engine
from . import budget_quality as quality
from .validation import InputValidationError


def certify_exact(problem, greedy_ids, milp_ids, *, time_limit=120):
    """Prove or bound the optimal value without assigning a planning approval.

    The limit applies to branch-and-bound, excluding preparation, feasibility
    checks and the final bound aggregation. Time-limited runs return a feasible
    incumbent and an exact upper bound over all remaining branches.
    """
    if type(time_limit) not in (int, float) or not 0 <= time_limit <= 600:
        raise InputValidationError("exact audit requires a time limit from 0 to 600 seconds")
    if problem.objective_column != "expected_net_value":
        raise InputValidationError("exact audit requires the Decimal expected_net_value objective")

    root_upper = quality.fractional_upper_bound(problem)
    greedy = quality._certify_selection(problem, greedy_ids, root_upper)
    milp = quality._certify_selection(problem, milp_ids, root_upper)
    seed = max((milp, greedy), key=lambda result: result.lower_bound)
    order = quality._density_order(problem)
    weights = [problem.ticks[i] for i in order]
    scores = [problem.scores[i] for i in order]
    free = sum((problem.scores[i] for i in problem.free), Fraction())
    # Python integers preserve all digits without an int64 or binary64 conversion.
    unit = math.lcm(*(score.denominator for score in scores))
    values = [score.numerator * (unit // score.denominator) for score in scores]
    prefix_cost = list(accumulate(weights, initial=0))
    prefix_value = list(accumulate(values, initial=0))
    n = len(order)

    def upper_bound(index, capacity, value):
        end = bisect_right(prefix_cost, prefix_cost[index] + capacity, lo=index) - 1
        whole = value + prefix_value[end] - prefix_value[index]
        if end == n:
            return whole
        remaining = capacity - (prefix_cost[end] - prefix_cost[index])
        # The fractional relaxation is an upper bound. Feasible scores here are integers.
        return whole + remaining * values[end] // weights[end]

    selected = set(seed.selected_customer_ids)
    best_mask = sum(1 << j for j, i in enumerate(order) if problem.customer_ids[i] in selected)
    best_value = sum(value for j, value in enumerate(values) if best_mask & (1 << j))
    root_budget = problem.budget_ticks
    stack = [(0, root_budget, 0, 0, upper_bound(0, root_budget, 0))]
    started = perf_counter()
    deadline = started + time_limit
    nodes = 0
    while stack and perf_counter() < deadline:
        index, capacity, value, mask, bound = stack.pop()
        nodes += 1
        if value > best_value:
            best_value, best_mask = value, mask
        if bound <= best_value:
            continue
        child = index + 1
        stack.append((child, capacity, value, mask, upper_bound(child, capacity, value)))
        if weights[index] <= capacity:
            child_capacity = capacity - weights[index]
            child_value = value + values[index]
            stack.append((child, child_capacity, child_value, mask | (1 << index),
                          upper_bound(child, child_capacity, child_value)))
    elapsed = perf_counter() - started
    upper = free + Fraction(max([best_value, *(node[-1] for node in stack)]), unit)
    best_ids = [problem.customer_ids[i] for i in problem.free]
    best_ids.extend(problem.customer_ids[i] for j, i in enumerate(order) if best_mask & (1 << j))
    best = quality._certify_selection(problem, best_ids, root_upper)
    if not best.lower_bound == free + Fraction(best_value, unit) <= upper <= root_upper:
        raise RuntimeError("exact audit bound reconciliation failed")
    gap = upper - best.lower_bound
    return {
        "method": "integer-branch-and-bound-v1",
        "input_sha256": problem.input_sha256,
        "optimality_proven": gap == 0,
        "termination": "proven" if gap == 0 else "time_limit",
        "lower_bound": str(best.lower_bound),
        "upper_bound": str(upper),
        "root_fractional_upper_bound": str(root_upper),
        "absolute_gap": str(gap),
        "relative_gap_upper_bound": str(gap / upper) if upper else "0",
        "best_customer_ids": list(best.selected_customer_ids),
        "best_expected_cost": str(best.total_expected_cost),
        "greedy_value": str(greedy.lower_bound),
        "milp_value": str(milp.lower_bound),
        "best_minus_milp": str(best.lower_bound - milp.lower_bound),
        "nodes_examined": nodes,
        "pending_nodes": len(stack),
        "search_seconds": elapsed,
    }


def _read_snapshot(raw):
    """Read one ruled-in candidate population and its exact planning inputs."""
    try:
        data = json.loads(raw)
        fields = {"schema_version", "budget", "decimal_places", "candidates", "greedy_ids", "milp_ids"}
        if not isinstance(data, dict) or set(data) != fields or type(data["schema_version"]) is not int \
                or data["schema_version"] != 1:
            raise ValueError("expected schema_version 1 and the required snapshot fields")
        places = data["decimal_places"]
        if type(places) is not int or not 0 <= places <= 9:
            raise ValueError("decimal_places must be an integer from 0 to 9")
        if not isinstance(data["budget"], str):
            raise ValueError("budget must be a decimal string")
        budget = engine._decimal(data["budget"], "amount")
        budget_ticks = engine._ticks(budget, places, "amount")
        if not all(isinstance(data[key], list) for key in ("candidates", "greedy_ids", "milp_ids")):
            raise ValueError("candidates, greedy_ids and milp_ids must be arrays")
        rows = {}
        for row in data["candidates"]:
            if not isinstance(row, dict) or set(row) != {"customer_id", "expected_net_value", "expected_cost"}:
                raise ValueError("invalid candidate fields")
            customer_id, value, cost = (row[k] for k in ("customer_id", "expected_net_value", "expected_cost"))
            if not all(isinstance(field, str) for field in (customer_id, value, cost)):
                raise ValueError("customer_id, expected_net_value and expected_cost must be strings")
            if not customer_id or customer_id in rows:
                raise ValueError("customer IDs must be nonempty and unique")
            value = Decimal(value)
            if not value.is_finite():
                raise ValueError("expected_net_value must be finite")
            cost = engine._decimal(cost, "expected_cost")
            rows[customer_id] = (Fraction(value), cost, engine._ticks(cost, places, "expected_cost"))
    except (ValueError, InvalidOperation) as exc:
        raise InputValidationError(f"exact audit snapshot: {exc}") from exc

    ids = tuple(sorted(rows))
    scores, costs, ticks = (tuple(rows[i][j] for i in ids) for j in range(3))
    active = tuple(i for i in range(len(ids)) if scores[i] > 0 and 0 < ticks[i] <= budget_ticks)
    free = tuple(i for i in range(len(ids)) if scores[i] > 0 and ticks[i] == 0)
    # Unscaled ticks are equivalent to the cost-GCD-scaled constraint for this audit.
    problem = quality.QualityProblem(
        customer_ids=ids, scores=scores, costs=costs, ticks=ticks,
        budget=budget, budget_ticks=budget_ticks, active=active, free=free,
        scaled_costs=tuple(ticks[i] for i in active), scaled_budget=budget_ticks,
        input_metadata_json=json.dumps({"schema_version": 1, "decimal_places": places}),
        input_sha256=sha256(raw).hexdigest(), objective_column="expected_net_value",
    )
    return problem, data["greedy_ids"], data["milp_ids"]


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path, help="versioned planning snapshot JSON")
    parser.add_argument("--time-limit", type=float, default=120, help="search seconds, at most 600")
    args = parser.parse_args(argv)
    try:
        problem, greedy, milp = _read_snapshot(args.snapshot.read_bytes())
        result = certify_exact(problem, greedy, milp, time_limit=args.time_limit)
    except (OSError, InputValidationError) as exc:
        parser.error(str(exc))
    print(json.dumps(result, indent=2))
    return 0 if result["optimality_proven"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
