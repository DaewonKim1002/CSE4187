from decimal import Decimal, localcontext
from fractions import Fraction

import pandas as pd
import pytest

from final_strategy.customer_coupon_costs import (_predict, _total, fit_customer_costs, load_frozen_customer_costs,
                                                  selected_cost_evidence)
from final_strategy.tests.test_what_if import run
from final_strategy.validation import InputValidationError


def _cohort(name):
    count = 500
    point = pd.Timestamp("2026-01-01" if name == "fit" else "2027-01-01", tz="UTC")
    requested = [i % 2 == 0 for i in range(count)]
    used = [requested[i] and (i // 2) % 4 < (1 + ((i // 2) % 7 > 3)) for i in range(count)]
    return pd.DataFrame({
        "customer_id": [f"{name}-{i}" for i in range(count)], "dataset_id": name,
        "as_of_at": point, "reference_week": point, "snapshot_id": [f"{name}-s{i}" for i in range(count)],
        "currency": "SOURCE_UNSPECIFIED", "amount_unit": Decimal(".01"), "raw_database_sha256": name,
        "source_model_sha256": "source", "purchase_count_4w": [(i // 2) % 7 for i in range(count)],
        "coupon_action": list(map(int, requested)), "actual_sent": requested, "outcome_observed": True,
        "is_censored": False, "assignment_probability": .5, "redeemed_in_outcome": used,
        "send_cost_minor": [100 if val else 0 for val in requested],
        "outcome_redemption_discount_cost_minor": [200+i % 5 if val else 0 for i, val in enumerate(used)],
    })


def _origin(data):
    first = data.iloc[0]
    return {"dataset_id": first.dataset_id, "raw_sha256": first.raw_database_sha256, "cutoff": first.as_of_at,
            "observation_end": first.as_of_at + pd.Timedelta(days=28)}


def test_fit_freeze_score_and_roster_rejection():
    fit, target = _cohort("fit"), _cohort("eval")
    origin = _origin(fit)
    with pytest.raises(InputValidationError, match="immature"):
        fit_customer_costs(fit, origin, frozen_at=origin["cutoff"])
    origin = {key: value.isoformat() if isinstance(value, pd.Timestamp) else value for key, value in origin.items()}
    artifacts, grid = fit_customer_costs(fit, origin, frozen_at=origin["observation_end"])
    assert len(grid) == 13
    assert set(artifacts) == {"population", "group", "two_part"}
    model = artifacts["two_part"]
    table, metadata = model.predict(target, _origin(target))
    assert table.expected_cost.nunique() > 1
    assert table.source_id.eq(model.to_dict()["sha256"]).all() and metadata.decimal_places == 6
    assert model.document["features"] == ["purchase_count_4w"]
    original = model.fingerprint
    record = model.to_dict()
    restored = load_frozen_customer_costs(record, expected_sha256=original)
    pd.testing.assert_frame_equal(restored.predict(target, _origin(target))[0], table)
    record["document"]["state"]["ridge"][0] = 0
    with pytest.raises(InputValidationError, match="seal"):
        load_frozen_customer_costs(record, expected_sha256=original)
    model.document["training"]["roster"].clear()
    assert model.fingerprint == original
    with pytest.raises(InputValidationError, match="reused"):
        model.predict(fit, origin)
    target.loc[0, "customer_id"] = fit.customer_id.iloc[0]
    with pytest.raises(InputValidationError, match="overlapping"):
        model.predict(target, _origin(target))


def test_probability_cost_exact_with_low_decimal_context():
    row = (Decimal("100"), Decimal(".1404"), Decimal("270.74"))
    with localcontext() as context:
        context.prec = 3
        assert _total(row) == Decimal("138.011896")
    with pytest.raises(InputValidationError, match="component"):
        _total((Decimal(100), Decimal("1.001"), Decimal("2.10")))
    with pytest.raises(InputValidationError, match="purchase count"):
        _predict(pd.DataFrame({"purchase_count_4w":[float("nan")]}), "population", {}, {"pool": row})


def test_itt_cost_uses_only_matched_requests_and_official_budget():
    data = _cohort("eval").iloc[:4].copy()
    ids = set(data.customer_id.iloc[:2])
    actual = 2 * int(data.send_cost_minor.iat[0] + data.outcome_redemption_discount_cost_minor.iat[0])
    evidence = selected_cost_evidence(data, ids, Decimal(actual-10))
    assert evidence["estimated_cost_minor"] == actual
    assert Fraction(evidence["estimated_overrun_minor"]) == 10
    assert evidence["matched_requests"] == evidence["cost_ess"] == 1
    assert evidence["action_matches"] == 2
    assert evidence["exceedance_probability"] is None
    controls = selected_cost_evidence(data, {data.customer_id.iat[1]}, Decimal(actual))
    assert controls["estimated_cost_minor"] is None
    assert selected_cost_evidence(data, set(), Decimal(0))["estimated_cost_minor"] == 0
    data.loc[0, "is_censored"] = True
    with pytest.raises(InputValidationError, match="observed"):
        selected_cost_evidence(data, ids, Decimal(actual))


def test_reserve_limits_are_exact_and_legacy_scenarios_preserved():
    with localcontext() as context:
        context.prec = 3
        reserves = run(amount="101.05", places=2, algorithm="greedy", reserve_percentages=[0, 5, 30])
    assert reserves.metadata["what_if_version"] == "budget-what-if-reserve-v2"
    assert reserves.summary.planning_budget.tolist() == list(map(Decimal, ("101.05", "95.99", "70.73")))
    assert reserves.summary.reserved_amount.tolist() == list(map(Decimal, ("0", "5.06", "30.32")))
    assert reserves.summary.official_budget.eq(Decimal("101.05")).all()
    assert reserves.summary.budget_compliant.all()
    assert run(algorithm="greedy").metadata["executed_scenarios"] == ["budget_050", "budget_100", "budget_200"]


@pytest.mark.parametrize("values", [[5, 5], [True], [35], [], [5.0]])
def test_reserve_percentage_validation(values):
    with pytest.raises(InputValidationError, match="reserve percentage"):
        run(algorithm="greedy", reserve_percentages=values)
