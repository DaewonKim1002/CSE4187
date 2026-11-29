"""The explicit weekly research clock; legacy calendar datasets keep their contract."""
import pandas as pd


WEEKLY_TIME_SPEC_VERSION = "weekly_104w_v1"
LEGACY_WEEKLY_FEATURE_VERSION = "kit39-weekly-4-8-13w-v1"
WEEKLY_FEATURE_VERSION = "kit39-weekly-4-8-13w-v2"
WEEKLY_TIME_SPEC_WEEKS = {
    "total_weeks": 104, "pre_weeks": 52, "post_weeks": 52,
    "min_history_weeks": 13, "eligibility_weeks": 4, "coupon_weeks": 4,
    "uplift_weeks": 4, "recent_weeks": 4, "delta_weeks": 8,
    "gap_weeks": 13, "clv_input_weeks": 13, "clv_label_weeks": 52,
}
# Old metadata keeps this derived representation for readers of existing ledgers.
WEEKLY_TIME_SPEC = {name.replace("_weeks", "_days"): value * 7
                    for name, value in WEEKLY_TIME_SPEC_WEEKS.items()}


def is_weekly(metadata):
    spec = metadata.get("time_spec")
    if spec is not None and spec != WEEKLY_TIME_SPEC_VERSION:
        raise ValueError("unknown simulator time_spec")
    return spec == WEEKLY_TIME_SPEC_VERSION or metadata.get("feature_version") in {
        WEEKLY_FEATURE_VERSION, LEGACY_WEEKLY_FEATURE_VERSION}


def feature_window_weeks(metadata):
    """Require the weekly clock before selecting its 4/8/13-week windows."""
    if not is_weekly(metadata):
        raise ValueError("weekly feature windows require explicit weekly metadata")
    return tuple(WEEKLY_TIME_SPEC_WEEKS[name] for name in ("recent_weeks", "delta_weeks", "gap_weeks"))


def feature_window_days(metadata):
    if is_weekly(metadata):
        return tuple(weeks * 7 for weeks in feature_window_weeks(metadata))
    return 30, 60, 90


def weekly_calendar(start_at):
    start = pd.Timestamp(start_at)
    if pd.isna(start) or start.tzinfo is None:
        raise ValueError("weekly start_at must be an explicit timezone-aware Monday midnight in Asia/Seoul")
    local = start.tz_convert("Asia/Seoul")
    if local.weekday() != 0 or local != local.normalize():
        raise ValueError("weekly start_at must be Monday midnight in Asia/Seoul")
    start = start.tz_convert("UTC")
    return (start, start + pd.Timedelta(days=WEEKLY_TIME_SPEC["pre_days"]),
            start + pd.Timedelta(days=WEEKLY_TIME_SPEC["total_days"]))


def weekly_metadata():
    return {"time_spec": WEEKLY_TIME_SPEC_VERSION, "feature_version": WEEKLY_FEATURE_VERSION,
            "time_windows_weeks": dict(WEEKLY_TIME_SPEC_WEEKS),
            "time_windows_days": dict(WEEKLY_TIME_SPEC), "feature_time_unit": "weeks"}
