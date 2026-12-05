"""Versioned four-week allocation inputs shared by Weekly and policy search."""
from dataclasses import asdict, dataclass
from decimal import Context, Decimal, Inexact, localcontext

import pandas as pd

from .budget import _decimal
from .validation import CONTEXT_COLUMNS, InputValidationError, JOIN_KEYS

NET_VALUE = "expected_net_value_4w_v1"
LEGACY = "uplift_x_clv_52w_v1"
GROSS = "predicted_gross_4w_if_purchase"
REVENUE = "expected_incremental_revenue"


def validate_objective(objective):
    if objective not in (LEGACY, NET_VALUE):
        raise InputValidationError("unsupported allocation objective")
    return objective


def incremental_revenue(effect, gross):
    if pd.isna(effect) or pd.isna(gross):
        return None
    with localcontext(Context(prec=200, traps=[Inexact])):
        return Decimal(str(effect)) * Decimal(str(gross))


def net_after_cost(revenue, cost):
    try:
        with localcontext(Context(prec=200, traps=[Inexact])):
            return revenue - _decimal(cost, "expected_cost")
    except Inexact as exc:
        raise InputValidationError("unsupported precision for four-week expected net value") from exc


class DelayedAllocation(InputValidationError):
    """The candidate requires a send date outside the supported economics."""


@dataclass(frozen=True)
class NetValueInputs:
    gross: pd.DataFrame
    revenue: pd.Series
    evidence: dict

    def scores(self, candidates):
        from .retention_strategy import _aligned

        known = self.gross.set_index(list(JOIN_KEYS), verify_integrity=True)
        keys = pd.MultiIndex.from_frame(candidates[list(JOIN_KEYS)])
        if not keys.isin(known.index).all():
            raise InputValidationError("four-week purchase amount missing for budget candidate")
        source = known.loc[keys].reset_index()
        _aligned(source[list(CONTEXT_COLUMNS)], CONTEXT_COLUMNS, candidates, "four-week purchase amount")
        if not source.uplift_score.eq(candidates.uplift_score.to_numpy()).all():
            raise InputValidationError("uplift differs from four-week allocation inputs")
        return [net_after_cost(self.revenue.loc[key], cost) for key, cost in zip(keys, candidates.expected_cost)]


def prepare_net_value(handoff, retention):
    from .policy_search import _fingerprint, _json_value
    from .weekly_prediction_adapter import WeeklyStrategyInputs, _WeeklyContents

    if not isinstance(handoff, (WeeklyStrategyInputs, _WeeklyContents)):
        raise InputValidationError("net value requires validated Weekly prediction inputs")
    meta = handoff.prediction_metadata.get("gross_4w")
    if meta is None or (handoff.evidence.get("feature_store") or {}).get("source_monetary_values_observed") is False:
        raise InputValidationError("official four-week conditional purchase amounts required")
    eligible = retention.evaluation.loc[retention.evaluation.budget_candidate]
    if eligible.requires_eligibility_recheck.eq(True).any():
        raise DelayedAllocation("unsupported_delayed_send")
    roster = handoff.roster
    gross = roster.loc[roster.status.eq("scored"), [*CONTEXT_COLUMNS, GROSS, "uplift_score"]].copy()
    gross[GROSS] = gross[GROSS].map(lambda value: _decimal(value, GROSS))
    revenue = pd.Series(
        [incremental_revenue(effect, value) for effect, value in zip(gross.uplift_score, gross[GROSS])],
        index=pd.MultiIndex.from_frame(gross[list(JOIN_KEYS)]), dtype=object,
    )
    evidence = {
        "id": NET_VALUE, "version": 2, "score_arithmetic": "exact_decimal_net_value",
        "gross_model": asdict(meta),
        "gross_inputs_sha256": _fingerprint(gross.sort_values(list(JOIN_KEYS)).to_dict("records")),
        "cost_inputs_sha256": _fingerprint(retention.cost_estimates.sort_values(list(JOIN_KEYS)).to_dict("records")),
        "cost_metadata": asdict(retention.cost_metadata),
        "revenue_assumption": "same conditional four-week gross under both actions",
    }
    return NetValueInputs(gross, revenue, _json_value(evidence))
