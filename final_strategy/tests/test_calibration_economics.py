from decimal import Decimal, localcontext
from fractions import Fraction

import pandas as pd
import pytest

from final_strategy.coupon_cost_calibration import (
    EDGES, VERSION, _fit_factors, apply_discount_calibration, fit_discount_calibration,
)
from final_strategy.experiment_budget import planning_budget
from final_strategy.experiment_economics import economic_arm_metrics
from final_strategy.extended_coupon_costs import fit_extended_costs
from final_strategy.tests.test_extended_coupon_costs import _expanded
from final_strategy.tests.test_customer_coupon_costs import _origin
from final_strategy.validation import InputValidationError


def test_oof_calibration_reuses_models_and_keeps_fee_and_probability():
    data, target = _expanded("fit"), _expanded("eval")
    origin = {k: v.isoformat() if isinstance(v, pd.Timestamp) else v for k, v in _origin(data).items()}
    origin["files"] = {"raw.sqlite": "synthetic-sha"}
    models, _ = fit_extended_costs(data, origin, frozen_at=origin["observation_end"])
    model = models["extended_linear"]
    before = model.to_dict()
    artifact = fit_discount_calibration(model, data, origin)
    assert model.to_dict() == before
    assert artifact["document"]["base_model_sha256"] == before["sha256"]
    original, metadata = model.predict(target, _origin(target))
    output, adjusted = apply_discount_calibration(original, metadata, artifact, expected_sha256=artifact["sha256"])
    assert output.send_cost.equals(original.send_cost)
    assert output.redemption_probability.equals(original.redemption_probability)
    assert output.source_id.eq(artifact["sha256"]).all() and adjusted.definition_id == VERSION
    assert output.source_version.eq(adjusted.version).all() and adjusted.version.endswith(artifact["sha256"])
    assert not output.expected_cost.equals(original.expected_cost)
    assert sum(b["requests"] for b in artifact["document"]["bands"]) == int(data.coupon_action.sum())
    with pytest.raises(InputValidationError, match="source differs"):
        fit_discount_calibration(model, target, _origin(target))
    with pytest.raises(InputValidationError, match="artifact"):
        apply_discount_calibration(original, metadata, artifact, expected_sha256="bad")


def test_sparse_band_fallback_and_supported_band_shrink():
    typical = (Decimal(100), Decimal(".5"), Decimal(100))
    sparse = (Decimal(100), Decimal(".5"), Decimal(220))
    data = [typical]*100+[sparse]*10
    flags = [True]*50+[False]*50+[True]*5+[False]*5
    observed = [120]*50+[0]*50+[500]*5+[0]*5
    factors = _fit_factors(data,flags,observed)
    pooled = Fraction(8500,6100)
    assert len(factors) == len(EDGES)+1
    assert factors[3]["fallback"] and Fraction(factors[3]["factor"])==pooled
    assert not factors[2]["fallback"] and Fraction(factors[2]["factor"])==(Fraction(6,5)+pooled)/2


def test_economic_report_does_not_double_subtract_discounts():
    def row(n,buy,paid,discount,fee,cost,observed=None):
        return dict(n_itt=n,n_observed=n if observed is None else observed,purchase_customers_observed=buy,
                    purchase_rate_itt=buy/n,churn_rate_itt=.5,
                    money=dict(itt_paid_minor=paid,itt_coupon_discount_minor=discount,send_cost_minor=fee,
                               realized_spend_minor=cost,budget_minor=400,expected_cost_minor=40))
    a=row(10,2,800,0,0,0)
    d=row(20,8,5000,200,100,300)|{"planned_revenue_net_proxy":"80"}
    q=economic_arm_metrics({"A":a,"D1":d,"D2":row(20,6,None,None,100,None,19)})
    m=q["D1"]
    assert m["incremental_buyers_vs_a"]=="4"
    assert m["incremental_gross_purchase_vs_a_minor"]=="3600"
    assert m["incremental_paid_vs_a_minor"]=="3400"
    assert m["incremental_paid_less_incremental_send_fee_minor"]=="3300"
    assert m["marketing_cost_minor"]=="300" and m["official_budget_utilization"]=="0.75"
    assert m["expected_revenue_roi_proxy"]=="2" and m["realized_roi"] is None
    assert q["D2"]["incremental_buyers_vs_a"] is None and q["D2"]["marketing_cost_minor"] is None
    assert q["A"]["incremental_paid_per_cost"] is None


def test_common_reserve_floor_and_zero_boundary():
    with localcontext() as context:
        context.prec=3
        assert planning_budget(Decimal("101.05"),2,45)==Decimal("55.57")
        assert planning_budget(Decimal("101.05"),2,100)==0
    with pytest.raises(InputValidationError,match="reserve"):
        planning_budget(Decimal("101.05"),2,True)
