"""Re-query immutable generated records under a shorter outcome definition."""
from __future__ import annotations

import copy
import math
import numbers

import numpy as np
import pandas as pd
from scipy.special import expit, logit

from .receipt_visits import RETENTION_SESSION_SCOPE, receipt_session_ids, return_sessions

GENERATION_WINDOW_DAYS = 30
NATIVE_TIME_SPEC = "native_4w_v1"


def generation_window_days(metadata):
    """Keep unmarked ledgers on their original 30-day generation contract."""
    spec = metadata.get("generation_time_spec")
    days = metadata.get("generation_window_days", GENERATION_WINDOW_DAYS)
    if (isinstance(days, bool) or not isinstance(days, numbers.Integral) or days not in (28, 30)
            or spec not in (None, NATIVE_TIME_SPEC)):
        raise ValueError("unsupported generation window contract")
    if spec == NATIVE_TIME_SPEC:
        weeks = metadata.get("activity_window_weeks")
        if days != 28 or isinstance(weeks, bool) or not isinstance(weeks, numbers.Integral) or weeks != 4:
            raise ValueError("native four-week generation requires 28 days and activity_window_weeks=4")
        if metadata.get("activity_window_days", days) != days:
            raise ValueError("native activity and generation windows must agree")
    elif days != GENERATION_WINDOW_DAYS:
        raise ValueError("28-day generation requires the native_4w_v1 contract")
    return int(days)


def outcome_contract(metadata):
    """Resolve native outcomes and shorter views without relabeling legacy clocks."""
    generation_days = generation_window_days(metadata)
    eligibility_days = experiment_window_days(metadata, "eligibility_window_days")
    generated = f"future_no_session_{generation_days}d_active{eligibility_days}d"
    definition = metadata.get("definition_id", generated)
    horizons = {generated: generation_days}
    if generation_days == 30:
        horizons[f"future_no_session_28d_active{eligibility_days}d"] = 28
    else:
        horizons.update({f"future_no_session_{days}d_active{eligibility_days}d": days
                         for days in range(1, generation_days)})
    if not isinstance(definition, str) or definition not in horizons:
        raise ValueError("unsupported outcome definition")
    days = horizons[definition]
    for field, expected in (("outcome_window_days", days), ("generation_window_days", generation_days)):
        value = metadata.get(field, expected if days == generation_days else None)
        if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value != expected:
            raise ValueError(f"{field} must match {expected}")
    if days != generation_days and (metadata.get("generation_definition_id") != generated
            or not isinstance(metadata.get("parent_dataset_id"), str) or not metadata["parent_dataset_id"].strip()):
        raise ValueError("shorter outcomes require the original generation definition and parent dataset")
    return definition, days, generation_days


def experiment_window_days(metadata, key):
    """Resolve a declared experiment window under its explicit generation clock."""
    value = metadata.get(key, generation_window_days(metadata))
    if isinstance(value, bool) or not isinstance(value, numbers.Integral) or value not in (28, 30):
        raise ValueError(f"{key} must be 28 or 30")
    return int(value)


def _utc(value):
    result = pd.to_datetime(value, utc=True, errors="raise")
    if isinstance(result, pd.Series) and result.isna().any():
        raise ValueError("Outcome timestamps must be known")
    return result


def _first_session_share(profile, group, outcome_days, generation_days=GENERATION_WINDOW_DAYS):
    """P(min(positive idle gap, generation_days*U) < outcome_days), given activity."""
    gaps = profile.get("idle_gap_seconds") or group.get("idle_gap_seconds") or [1.0]
    positive = [float(value) for value in gaps if not isinstance(value, bool) and math.isfinite(float(value)) and float(value) > 0]
    positive = positive or [1.0]
    tail = sum(value >= outcome_days * 86400 for value in positive) / len(positive)
    return 1 - (generation_days - outcome_days) / generation_days * tail


def shift_return_probability(baseline, shift):
    """Apply canonical log-odds shifts without moving or clipping the baseline."""
    if (any(isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) for value in (baseline, shift)) or not 0 <= baseline <= 1):
        raise ValueError("canonical return needs a probability and finite log-odds shift")
    baseline = float(baseline)
    if baseline in (0., 1.) or shift == 0:
        return baseline
    probability = float(expit(logit(baseline) + shift))
    # Inversion can differ by an ulp for tiny shifts; never reverse their sign.
    return max(baseline, probability) if shift > 0 else min(baseline, probability)


_GATE_WEEKS = {}


def _receipt_gate_weeks(templates, limit_seconds, first):
    """Per timing template, the receipt week of its first or last START before the outcome limit.

    Returns the template indices that have an eligible START, each one's index into the distinct
    receipt weeks, and one receipt age (days) per distinct week. Depends on the templates only.
    """
    key = id(templates), limit_seconds, first
    cached = _GATE_WEEKS.get(key)
    if cached is None or cached[0] is not templates:
        indices, ages = [], []
        for index, offsets in enumerate(templates):
            eligible = [offset for offset in offsets if offset < limit_seconds]
            if eligible:
                indices.append(index)
                ages.append((eligible[0] if first else eligible[-1]) / 86400)
        ages = np.asarray(ages, dtype=float)
        weeks = np.floor(ages / 7)
        if not np.isfinite(weeks).all():
            # Each invalid age keeps its own gate evaluation, which rejects it.
            representatives, codes = ages.tolist(), np.arange(len(ages))
        else:
            _, first_index, codes = np.unique(weeks, return_index=True, return_inverse=True)
            representatives = ages[first_index].tolist()
        if len(_GATE_WEEKS) >= 16:
            _GATE_WEEKS.clear()
        cached = _GATE_WEEKS[key] = (templates, np.asarray(indices, dtype=np.intp), codes, representatives)
    return cached[1:]


def paper_return_probability(baseline, return_offset, strength, visit_timing_model, timing_key, outcome_days, *, prior_session_count=None, older_session_count=None):
    """Integrate one t0 receipt over joint START templates sharing a gate uniform."""
    from ..irl.fit_visit_timing import _bank, first_session_share
    from .canonical_response import response_offsets

    horizon = visit_timing_model.get("horizon_days")
    if (isinstance(horizon, bool) or not isinstance(horizon, numbers.Integral) or horizon not in (28, 30)
            or isinstance(outcome_days, bool) or not isinstance(outcome_days, numbers.Integral)
            or not 1 <= outcome_days <= horizon):
        raise ValueError("paper return outcome_days must be inside the fitted visit horizon")
    if (any(isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real)
            or not math.isfinite(value) for value in (baseline, return_offset, strength))
            or not 0 <= baseline <= 1 or strength < 0):
        raise ValueError("paper return requires a baseline probability, finite offset and nonnegative strength")
    timing_context = {"prior_session_count": prior_session_count} if visit_timing_model.get("schema_version") in (3, 4) else {}
    if visit_timing_model.get("schema_version") == 4:
        timing_context["older_session_count"] = older_session_count
    share = first_session_share(visit_timing_model, str(timing_key), True, int(outcome_days), **timing_context)
    probability = float(baseline * share)
    if baseline in (0., 1.) or return_offset == 0 or strength == 0:
        return probability
    response = {"return_offset": return_offset, "purchase_offset": 0., "strength": strength}
    bank, _ = _bank(visit_timing_model, str(timing_key), False, True, **timing_context)
    # Single-receipt decay is monotone: P's largest gate is first, SD's is last.
    templates, weeks, ages = _receipt_gate_weeks(bank["offsets_seconds"], outcome_days * 86400, return_offset > 0)
    probability = 0.
    if len(templates):
        # Eq4 exposure is constant within a receipt week, so each week's shifted probability is evaluated once.
        gated = np.array([shift_return_probability(baseline, response_offsets(response, [age])["return"]) for age in ages])
        terms = np.asarray(bank["frequencies"], dtype=float)[templates] * gated[weeks]
        probability = float(terms.cumsum()[-1])  # the template-order running sum
    probability /= bank["observed_windows"]
    return min(1., max(0., probability))


def redefine_outcomes(tables, metadata, outcome_days=28, shopping_model=None, visit_timing_model=None, *,
                      eligibility_days=None):
    """Re-query the declared generation horizon without changing its fitted law."""
    generation_days = generation_window_days(metadata)
    native = metadata.get("generation_time_spec") == NATIVE_TIME_SPEC
    if isinstance(outcome_days, bool) or not isinstance(outcome_days, numbers.Integral) or not 1 <= outcome_days <= generation_days:
        raise ValueError(f"outcome_days must be an integer from 1 through {generation_days}")
    eligibility_days = experiment_window_days(
        metadata if eligibility_days is None else {"eligibility_window_days": eligibility_days},
        "eligibility_window_days",
    )
    definition = f"future_no_session_{int(outcome_days)}d_active{eligibility_days}d"
    if "labels" not in tables or "treatments" not in tables:
        raise ValueError("Outcome redefinition requires original labels and factual assignments")
    paper_kernel = (metadata.get("canonical_type_assignment") or {}).get("effect_kernel") == "paper_equation4"
    if paper_kernel and (visit_timing_model is None or "diagnostics" not in tables):
        raise ValueError("paper return probabilities require the fitted visit clock and private diagnostics")
    if visit_timing_model is not None:
        from simulate.v4.irl.fit_visit_timing import first_session_share, validate_model
        validate_model(visit_timing_model)
        if visit_timing_model.get("horizon_days") != generation_days:
            raise ValueError("visit timing horizon differs from the declared generation window")
    labels = tables["labels"].copy()
    generation_revenue = f"future_revenue_{generation_days}d"
    if not {"customer_id", "as_of_at", generation_revenue} <= set(labels):
        raise ValueError(f"Original canonical labels must retain explicit {generation_revenue}")
    labels["as_of_at"] = _utc(labels.as_of_at)
    if labels.duplicated(["customer_id", "as_of_at"]).any():
        raise ValueError("Duplicate customer/snapshot labels")
    observation_end = _utc(metadata["observation_end_at"])
    observation_start = _utc(metadata["observation_start_at"])
    if labels.as_of_at.lt(observation_start).any() or labels.as_of_at.gt(observation_end).any():
        raise ValueError("Outcome snapshot lies outside the observed history")
    natural_sessions = return_sessions(tables)
    session_times = _utc(natural_sessions.started_at)
    purchases = tables["events"].loc[tables["events"].event_type.eq("purchase"), ["event_id", "customer_id", "event_at"]].copy()
    purchases["event_at"] = _utc(purchases.event_at)
    orders = tables["orders"][["purchase_event_id", "paid_minor"]].merge(purchases, left_on="purchase_event_id", right_on="event_id", validate="one_to_one")
    retained = pd.Series(pd.NA, index=labels.index, dtype="Int8")
    revenue = pd.Series(pd.NA, index=labels.index, dtype="Int64")
    for t0, indices in labels.groupby("as_of_at", sort=False).groups.items():
        end = t0 + pd.Timedelta(days=int(outcome_days))
        if end > observation_end:
            continue
        active = set(natural_sessions.loc[session_times.ge(t0) & session_times.lt(end), "customer_id"])
        paid = orders.loc[orders.event_at.ge(t0) & orders.event_at.lt(end)].groupby("customer_id").paid_minor.sum()
        customers = labels.loc[indices, "customer_id"]
        retained.loc[indices] = customers.isin(active).astype("Int8")
        revenue.loc[indices] = customers.map(paid).fillna(0).astype("Int64")
    labels["retained"] = retained
    labels["future_retained"] = retained
    labels["churn"] = 1 - retained
    revenue_column = f"future_revenue_{int(outcome_days)}d"
    labels[revenue_column] = revenue
    labels["future_revenue"] = revenue
    labels["outcome_end_at"] = labels.as_of_at + pd.Timedelta(days=int(outcome_days))
    labels["outcome_window_days"] = int(outcome_days)
    labels["eligibility_window_days"] = eligibility_days
    labels["definition_id"] = definition
    labels["is_censored"] = labels.churn.isna()
    labels["observation_status"] = np.where(labels.is_censored, "immature", "complete")

    result = {**tables, "labels": labels}
    new_metadata = copy.deepcopy(metadata)
    if receipt_session_ids(tables):
        new_metadata["retention_session_scope"] = RETENTION_SESSION_SCOPE
    parent = metadata.get("parent_dataset_id", metadata["dataset_id"])
    suffix = ""
    if metadata.get("session_completion") is not None:
        from ..session_observations import completion_digest, completion_exclusions
        completion_exclusions(metadata, tables["sessions"].session_id)
        suffix = "-completion-" + completion_digest(metadata["session_completion"])
    generation_definition = metadata.get("generation_definition_id", metadata.get("definition_id"))
    native_base = native and outcome_days == generation_days
    new_metadata.update({
        "dataset_id": (f"{parent.removesuffix(suffix)}{suffix}" if native_base
                       else f"{parent.removesuffix(suffix)}-{int(outcome_days)}d{suffix}"),
        "generation_definition_id": generation_definition,
        "generation_policy_id": metadata.get("generation_policy_id", metadata.get("policy_id")),
        "generation_target_churn_rate": metadata.get("generation_target_churn_rate", metadata.get("target_churn_rate")),
        "generation_window_days": generation_days,
        "outcome_window_days": int(outcome_days), "eligibility_window_days": eligibility_days,
        "definition_id": definition,
        "outcome_revenue_column": revenue_column,
        "analysis_view": ("native four-week generation reconciled with observed records" if native_base else
                          f"immutable {generation_days}d generation queried under a shorter observation window"),
        "analysis_target_recalibrated": False,
        "observed_churn_rate": float(labels.churn.mean()) if labels.churn.notna().any() else None,
        "generation_observed_churn_rate": metadata.get("generation_observed_churn_rate", metadata.get("observed_churn_rate")),
        "generation_expected_control_churn_rate": metadata.get("generation_expected_control_churn_rate", metadata.get("expected_control_churn_rate")),
    })
    if not native_base or "parent_dataset_id" in metadata:
        new_metadata["parent_dataset_id"] = parent
    for field in ("expected_control_churn_rate", "expected_treatment_churn_rate", "expected_churn_rate"):
        new_metadata[f"generation_{field}"] = metadata.get(f"generation_{field}", metadata.get(field))
        new_metadata[field] = None
    assignment = tables["treatments"][["customer_id", "as_of_at", "treatment"]].copy()
    assignment["as_of_at"] = _utc(assignment.as_of_at)
    observed = labels.merge(assignment, on=["customer_id", "as_of_at"], validate="one_to_one")
    for arm, name in ((0, "control"), (1, "treatment")):
        values = observed.loc[observed.treatment.eq(arm), "churn"]
        new_metadata[f"observed_{name}_churn_rate"] = float(values.mean()) if values.notna().any() else None

    if "diagnostics" in tables:
        diagnostics = tables["diagnostics"].copy()
        count_conditioned_timing = (visit_timing_model is not None and visit_timing_model.get("schema_version") in (3, 4))
        memory_timing = visit_timing_model is not None and visit_timing_model.get("schema_version") == 4
        if count_conditioned_timing and "timing_prior_session_count_4w" not in diagnostics:
            raise ValueError("count-conditioned outcome probabilities require the strict-past four-week session count")
        if memory_timing and "timing_older_session_count_4w" not in diagnostics:
            raise ValueError("memory-conditioned outcome probabilities require the frozen older four-week session count")
        baseline_column = f"no_coupon_return_probability_{generation_days}d"
        if paper_kernel and not {baseline_column, f"coupon_return_probability_{generation_days}d",
                                 "canonical_coupon_return_offset", "canonical_coupon_strength"} <= set(diagnostics):
            raise ValueError("paper return diagnostics require the baseline, signed return offset and strength")
        contact_days = None if paper_kernel else (metadata.get("coupon_effect_calibration") or {}).get("contact_days")
        if contact_days is not None and visit_timing_model is None:
            raise ValueError("calibrated return probabilities require the fitted visit clock")
        profiles = {str(profile["profile_id"]): profile for profile in (shopping_model or {}).get("profiles", [])}
        groups = (shopping_model or {}).get("home_groups", {})
        timing_key = ("home_persona" if (visit_timing_model or {}).get("profile_key_scope") == "synthetic_home_group"
                      else "source_profile_id")
        if paper_kernel and timing_key not in diagnostics:
            raise ValueError("paper return diagnostics require the fitted visit timing key")
        shares, short_contact_fractions, fallbacks = [], [], 0
        for row in diagnostics.itertuples():
            if visit_timing_model is not None:
                key = str(getattr(row, timing_key, ""))
                timing_context = ({"prior_session_count": row.timing_prior_session_count_4w}
                                  if count_conditioned_timing else {})
                if memory_timing:
                    timing_context["older_session_count"] = row.timing_older_session_count_4w
                share = first_session_share(visit_timing_model, key, True, int(outcome_days), **timing_context)
                shares.append(share)
                if contact_days is not None and outcome_days < contact_days:
                    contact_share = first_session_share(visit_timing_model, key, True, contact_days, **timing_context)
                    short_contact_fractions.append(share / contact_share if contact_share else 0.)
                continue
            profile = profiles.get(str(getattr(row, "source_profile_id", "")), {})
            group_name = profile.get("home_group", getattr(row, "home_persona", None))
            group = groups.get(group_name, {})
            if not profile.get("idle_gap_seconds") and not group.get("idle_gap_seconds"):
                fallbacks += 1
            shares.append(_first_session_share(profile, group, int(outcome_days), generation_days))
        diagnostics[f"first_session_within_{int(outcome_days)}d_share"] = shares
        for prefix in ("no_coupon", "coupon"):
            original = f"{prefix}_return_probability_{generation_days}d"
            if original in diagnostics:
                probability = pd.to_numeric(diagnostics[original], errors="raise").astype(float)
                if probability.isna().any() or not probability.between(0, 1).all():
                    raise ValueError("Original analytic return probabilities must be in [0,1]")
                marginal = probability * np.asarray(shares)
                if prefix == "coupon" and paper_kernel:
                    marginal = [paper_return_probability(
                        getattr(row, baseline_column), row.canonical_coupon_return_offset,
                        row.canonical_coupon_strength, visit_timing_model, getattr(row, timing_key), int(outcome_days),
                        **({"prior_session_count": row.timing_prior_session_count_4w} if count_conditioned_timing else {}),
                        **({"older_session_count": row.timing_older_session_count_4w} if memory_timing else {}))
                        for row in diagnostics.itertuples()]
                elif prefix == "coupon" and contact_days is not None:
                    baseline = diagnostics[baseline_column]
                    fraction = np.asarray(short_contact_fractions) if outcome_days < contact_days else 1.
                    marginal = (baseline * np.asarray(shares) + (probability - baseline) * fraction).clip(0., 1.)
                if (prefix == "coupon" and metadata.get("coupon_receipt_contract") == "next_visit_v1"
                        and "response_type" in diagnostics):
                    # ST/P always make the day-0 coupon visit (next_visit_v1), so they return within any window.
                    from .coupon_receipt import MUST_VISIT_TYPES
                    marginal = np.where(diagnostics.response_type.isin(MUST_VISIT_TYPES), 1., np.asarray(marginal, float))
                diagnostics[f"{prefix}_return_probability_{int(outcome_days)}d"] = marginal
        result["diagnostics"] = diagnostics
        required = {f"no_coupon_return_probability_{int(outcome_days)}d", f"coupon_return_probability_{int(outcome_days)}d"}
        if required <= set(diagnostics):
            analytic = assignment.merge(diagnostics[["customer_id", *sorted(required)]], on="customer_id", how="left", validate="one_to_one")
            if analytic[list(required)].isna().any().any():
                raise ValueError("Analytic diagnostics must cover every assigned customer")
            control = analytic[f"no_coupon_return_probability_{int(outcome_days)}d"]
            treated = analytic[f"coupon_return_probability_{int(outcome_days)}d"]
            factual = np.where(analytic.treatment.eq(1), treated, control)
            new_metadata["expected_control_churn_rate"] = float(1 - control.mean())
            new_metadata["expected_treatment_churn_rate"] = float(1 - treated.mean())
            new_metadata["expected_churn_rate"] = float(np.mean(1 - factual))
        new_metadata["analytic_outcome_view"] = ({
            "formula": (f"p(days)=p{generation_days}*P(first_synthetic_session_offset<days | home_group,active_previous{generation_days}=True)"
                        if timing_key == "home_persona" else f"p(days)=p{generation_days}*P(first_native_session_offset<days | source_profile,active_previous{generation_days}=True)"),
            "generation_window_days": generation_days, "outcome_window_days": int(outcome_days),
            "timing_source": (f"the same synthetic home-group/active{generation_days} schedules as the runtime sampler"
                              if timing_key == "home_persona" else f"exact same profile/active{generation_days} source-frequency-weighted regular bank as runtime sampler"),
            "timing_model_type": visit_timing_model['type'],
            "interpretation": f"conditional first-offset CDF of the fitted {generation_days}d timing law; the analysis view does not refit coefficients",
        } if visit_timing_model is not None else {
            "formula": f"p(days)=p{generation_days}*[1-({generation_days}-days)/{generation_days}*P(positive_idle_gap>=days)]",
            "generation_window_days": generation_days, "outcome_window_days": int(outcome_days),
            "gap_source": "profile idle gaps, else home-group gaps, else explicit one-second fallback",
            "one_second_fallback_customers": fallbacks,
            "interpretation": f"analytic query of original {generation_days}d activity law; the analysis view does not refit coefficients",
        })
        if count_conditioned_timing:
            new_metadata["analytic_outcome_view"].update(
                formula=f"p(days)=p{generation_days}*P(first_synthetic_session_offset<days | snapshot_prior4w_session_count_bin)",
                timing_source="the same pooled count-conditioned bank selected by the frozen snapshot prior4w START count as runtime",
                conditioning_column="timing_prior_session_count_4w")
        if memory_timing:
            new_metadata["analytic_outcome_view"].update(
                timing_source="the same conditional memory mixture selected by frozen snapshot prior4w and older4w START counts as runtime",
                conditioning_columns=["timing_prior_session_count_4w", "timing_older_session_count_4w"])
        if contact_days is not None:
            new_metadata["analytic_outcome_view"]["formula"] = (
                f"p0(days)=p0({generation_days})*F(days); p1(days)=p0(days)+(p1({generation_days})-p0({generation_days}))*F(min(days,contact_days))/F(contact_days)"
            )
        if paper_kernel:
            new_metadata["analytic_outcome_view"]["formula"] = (
                f"p0(h)=p0({generation_days})*F(h); p1(h)=sum_templates weight * "
                f"max_{{offset<h}} sigmoid(logit(p0({generation_days}))+paper_return_offset(offset)); no candidate means zero"
            )
            new_metadata["analytic_outcome_view"]["effect_kernel"] = "paper_equation4"
            new_metadata["analytic_outcome_view"]["interpretation"] = (
                "one t0 receipt; exact joint timing-template marginal with the same cached uniform at each candidate START"
            )
    if "_metadata" in tables:
        result["_metadata"] = new_metadata
    return result, new_metadata
