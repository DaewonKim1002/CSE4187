"""Weekly public predictors and the explicit boundary to frozen legacy models.

The legacy order is retained only for fitted assets. Public weekly data uses
weeks for elapsed time and explicit fractions of a week for clock coordinates.
"""
from __future__ import annotations

import numpy as np

from .time_spec import LEGACY_WEEKLY_FEATURE_VERSION, WEEKLY_FEATURE_VERSION


LEGACY_KIT_FEATURES = (
    "visit_recency_days", "purchase_recency_days", "observed_tenure_days", "session_count_30d",
    "view_count_30d", "purchase_count_30d", "net_spend_30d", "mean_net_order_value_30d",
    "mean_session_duration_minutes_30d", "views_per_session_30d", "orders_per_session_30d",
    "mean_purchase_gap_days", "intervisit_start_gap_mean_days_90d", "intervisit_start_gap_cv_90d",
    "unique_purchase_products_30d", "purchased_qty_30d", "mean_basket_qty_30d", "cart_qty_current",
    "cart_sku_current", "cart_gross_value_current", "last_session_min_viewed_price",
    "last_session_max_viewed_price", "last_session_start_hour", "last_session_start_weekday",
    "coupon_uses_30d", "coupon_redemption_recency_days", "coupon_discount_amount_30d",
    "orders_delta_30d", "net_spend_delta_30d", "mean_net_order_value_delta_30d",
    "unique_purchase_products_delta_30d", "purchased_qty_delta_30d",
)
LEGACY_BEHAVIOR_FEATURES = (
    "review_count_30d", "mean_review_rating_30d",
    "cart_adds_per_nonpurchase_session_30d", "cart_removes_per_nonpurchase_session_30d",
    "review_last_order_mean_rating", "review_recency_days", "review_non5_share_30d",
)
LEGACY_FEATURES = (*LEGACY_KIT_FEATURES, *LEGACY_BEHAVIOR_FEATURES)


def _weekly_name(name):
    return name.replace("_30d", "_4w").replace("_90d", "_13w").replace("_days", "_weeks")


# Each factor converts the public weekly value back to the frozen model value.
FEATURE_CONVERSION = {
    name: (_weekly_name(name), 7. if "_days" in name else 1.)
    for name in LEGACY_FEATURES
}
FEATURE_CONVERSION.update({
    "mean_session_duration_minutes_30d": ("mean_session_duration_weeks_4w", 7. * 24 * 60),
    "last_session_start_hour": ("last_session_start_hour_week_fraction", 7. * 24),
    "last_session_start_weekday": ("last_session_start_weekday_week_fraction", 7.),
    "stage_tenure_days": ("stage_tenure_weeks", 7.),
    "inter_event_gap_sequence": ("inter_event_gap_weeks_sequence", 7. * 24 * 60 * 60),
    **{f"{name}_change_ratio_30d": (f"{name}_change_ratio_4w", 1.)
       for name in ("visit", "orders", "spend", "basket_qty", "coupon")},
})
WEEKLY_KIT_FEATURES = tuple(FEATURE_CONVERSION[name][0] for name in LEGACY_KIT_FEATURES)
WEEKLY_BEHAVIOR_FEATURES = tuple(FEATURE_CONVERSION[name][0] for name in LEGACY_BEHAVIOR_FEATURES)
WEEKLY_FEATURES = (*WEEKLY_KIT_FEATURES, *WEEKLY_BEHAVIOR_FEATURES)
_FACTORS = np.asarray([FEATURE_CONVERSION[name][1] for name in LEGACY_FEATURES])


def feature_names_for_version(version):
    """Resolve a declared fitted/public schema; unknown versions never fall back."""
    if version == WEEKLY_FEATURE_VERSION:
        return WEEKLY_FEATURES
    if version in {LEGACY_WEEKLY_FEATURE_VERSION, "kit39-review-cart-v2", "kit39-review-cart-v3"}:
        return LEGACY_FEATURES
    raise ValueError(f"Unknown KIT39 feature version: {version!r}")


def _frame(frame, *, weekly):
    result = frame.copy(deep=True)
    version = "expanded_feature_set_version"
    if weekly and version in result and not result[version].eq(LEGACY_WEEKLY_FEATURE_VERSION).all():
        raise ValueError("Weekly conversion requires weekly-window legacy calculations; do not relabel calendar windows")
    for legacy, (public, factor) in FEATURE_CONVERSION.items():
        source, target = (legacy, public) if weekly else (public, legacy)
        if source not in result:
            continue
        if source != target and target in result:
            raise ValueError(f"Ambiguous weekly/legacy feature columns: {source}, {target}")
        if factor != 1:
            scale = 1 / factor if weekly else factor
            if legacy == "inter_event_gap_sequence":
                result[source] = result[source].map(lambda values: [float(value) * scale for value in values])
            else:
                result[source] = result[source] * scale
        if source != target:
            result = result.rename(columns={source: target})
    result.attrs = {**frame.attrs, "feature_units": "weeks" if weekly else "legacy_fitted_model"}
    if version in result:
        if weekly:
            result[version] = WEEKLY_FEATURE_VERSION
        else:
            result.loc[result[version].eq(WEEKLY_FEATURE_VERSION), version] = LEGACY_WEEKLY_FEATURE_VERSION
    return result


def weekly_feature_frame(frame):
    """Convert named legacy-unit calculations to the public weekly schema."""
    return _frame(frame, weekly=True)


def legacy_model_feature_frame(frame):
    """Explicitly restore the named inputs expected by an existing fitted model."""
    return _frame(frame, weekly=False)


def _vector(values, *, weekly):
    result = np.asarray(values, dtype=float)
    if result.ndim == 0 or result.shape[-1] != len(LEGACY_FEATURES):
        raise ValueError("KIT39 feature vectors must have exactly 39 ordered predictors")
    return result / _FACTORS if weekly else result * _FACTORS


def weekly_feature_vector(values):
    """Convert a legacy KIT39 vector or batch to public weekly magnitudes."""
    return _vector(values, weekly=True)


def legacy_model_feature_vector(values):
    """Restore frozen KIT39 magnitudes at a declared model boundary."""
    return _vector(values, weekly=False)
