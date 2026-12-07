from fractions import Fraction
from itertools import combinations
import json
import random

import pytest

from final_strategy.exact_budget_audit import _read_snapshot, certify_exact, main
from final_strategy.validation import InputValidationError


def snapshot(items, budget="10", places=0, *, greedy=(), milp=()):
    return json.dumps({
        "schema_version": 1, "budget": budget, "decimal_places": places,
        "candidates": [
            {"customer_id": name, "expected_net_value": value, "expected_cost": cost}
            for name, value, cost in items
        ],
        "greedy_ids": list(greedy), "milp_ids": list(milp),
    }).encode()


def test_exact_audit_matches_exhaustive_search():
    rng = random.Random(301)
    for _ in range(64):
        costs = [rng.randrange(10) for _ in range(8)]
        scores = [rng.randrange(-20, 200) for _ in costs]
        budget = rng.randrange(20)
        encoded = snapshot(
            [(str(i), f"{score}e-2", str(cost)) for i, (score, cost) in enumerate(zip(scores, costs))],
            str(budget),
        )
        feasible = (
            sum(scores[i] for i in subset)
            for size in range(9)
            for subset in combinations(range(8), size)
            if sum(costs[i] for i in subset) <= budget
        )
        out = certify_exact(*_read_snapshot(encoded))
        assert out["optimality_proven"]
        assert Fraction(out["lower_bound"]) == Fraction(max(feasible), 100)
        assert out["lower_bound"] == out["upper_bound"]


def test_tiny_exact_score_difference_survives_integer_scaling():
    a = "918.3610503930726598306689453125"
    b = "918.361050393072869418564453125"
    encoded = snapshot(
        [("a", a, "118.078522"), ("b", b, "118.078522"), ("unaffordable", "4000", "118.078523")],
        "118.078522", 6, greedy=("a",), milp=("a",),
    )
    out = certify_exact(*_read_snapshot(encoded))
    assert out["optimality_proven"]
    assert out["best_customer_ids"] == ["b"]
    assert out["best_expected_cost"] == "118.078522"
    assert Fraction(out["best_minus_milp"]) == Fraction(b) - Fraction(a)


def test_ties_preserve_seed_and_positive_free_candidate():
    raw = snapshot(
        [("a", "5.00", "6"), ("b", "5", "6"), ("free", "1.2", "0"), ("negative", "-3", "0")],
        "6", greedy=("a",), milp=("b",),
    )
    out = certify_exact(*_read_snapshot(raw))
    assert out["optimality_proven"]
    assert out["best_customer_ids"] == ["b", "free"]
    assert Fraction(out["lower_bound"]) == Fraction("6.2")


@pytest.mark.parametrize("bad_ids", [("a", "b"), ("a", "a"), ("absent",), ("negative",)])
def test_invalid_milp_incumbent_is_rejected(bad_ids):
    raw = snapshot([("a", "5", "6"), ("b", "4", "5"), ("negative", "-1", "0")], milp=bad_ids)
    with pytest.raises(InputValidationError):
        certify_exact(*_read_snapshot(raw))


def test_invalid_greedy_incumbent_is_rejected():
    with pytest.raises(InputValidationError):
        certify_exact(*_read_snapshot(snapshot([], greedy=("absent",))))


@pytest.mark.parametrize("value,cost,budget", [("NaN", "1", "1"), ("1", "-1", "1"),
                                             ("1", "0.01", "0.1"), ("1", "0", "0.01")])
def test_invalid_decimal_or_unrepresentable_tick_is_rejected(value, cost, budget):
    with pytest.raises(InputValidationError):
        _read_snapshot(snapshot([("a", value, cost)], budget, 1))


def test_timeout_preserves_exact_bounds_on_cli(tmp_path, capsys):
    path = tmp_path / "planning.json"
    path.write_bytes(snapshot([("a", "7", "6"), ("b", "5", "5")], greedy=("b",), milp=("a",)))
    assert main([str(path), "--time-limit", "0"]) == 2
    out = json.loads(capsys.readouterr().out)
    assert out["termination"] == "time_limit"
    assert out["nodes_examined"] == 0
    assert Fraction(out["lower_bound"]) == 7
    assert Fraction(out["upper_bound"]) == 11
    assert Fraction(out["absolute_gap"]) == 4
    assert main([str(path)]) == 0
    assert json.loads(capsys.readouterr().out)["optimality_proven"]


def test_empty_population_has_trivial_proof():
    result = certify_exact(*_read_snapshot(snapshot([])), time_limit=0)
    assert result["optimality_proven"]
    assert result["lower_bound"] == result["upper_bound"] == "0"
