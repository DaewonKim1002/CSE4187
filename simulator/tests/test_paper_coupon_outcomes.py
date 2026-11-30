"""The paper's changing weekly return shift is integrated once over START times."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest
from scipy.special import expit, logit

from simulate.v4.irl.fit_visit_timing import TYPE, _pack, first_session_share
from simulate.v4.simulator.outcomes import paper_return_probability, redefine_outcomes
from test_v4_outcome_definitions import outcome_fixture


@pytest.fixture
def timing():
    bank = _pack(Counter({(day * 86400.,): 1 for day in (0, 6, 7, 13, 14, 20, 21, 27, 28, 29)}))
    return {"schema_version": 1, "type": TYPE, "horizon_days": 30,
            "fit_available_rule": "window_end < cutoff", "regular_anchor_hour_utc": 15,
            "cutoff_at": "2020-01-29T00:00:00Z", "observation_start_at": "2019-10-01T00:00:00Z",
            "observation_end_at": "2020-03-01T00:00:00Z", "training": {"max_window_end_at": "2020-01-20T00:00:00Z"},
            "profile_key_scope": "synthetic_home_group", "entry_pool": bank, "entry_profile_banks": {},
            "regular_pool": bank, "regular_stratum_banks": {"1": bank},
            "regular_profile_banks": {"H": {"1": bank}}}


@pytest.mark.parametrize("days,weeks", [(14, 2), (28, 4), (30, 5)])
@pytest.mark.parametrize("offset", [-.6, 0., .6])
def test_weekly_boundary_integrates_each_bin_at_its_own_effect(timing, days, weeks, offset):
    actual = paper_return_probability(.4, offset, 4., timing, "H", days)
    expected = .2 * sum(expit(logit(.4) + 4 * offset * (1 - week / 5)) for week in range(weeks))
    assert actual == pytest.approx(expected)
    assert 0 <= actual <= 1
    if offset:
        assert np.sign(actual - .4 * first_session_share(timing, "H", True, days)) == np.sign(offset)


@pytest.mark.parametrize("baseline,offset,strength", [(0., .6, 4.), (1., -.6, 4.), (.4, 0., 4.), (.4, .6, 0.)])
def test_baseline_endpoints_and_zero_effects_stay_exact(timing, baseline, offset, strength):
    assert paper_return_probability(baseline, offset, strength, timing, "H", 28) == baseline * .8


@pytest.mark.parametrize("days", [14, 28, 30])
def test_analysis_view_uses_baseline_and_kernel_without_multiplying_timing_twice(timing, days):
    tables, metadata, _ = outcome_fixture()
    metadata["canonical_type_assignment"] = {"effect_kernel": "paper_equation4"}
    # Legacy contact metadata cannot override the explicitly declared paper kernel.
    metadata["coupon_effect_calibration"] = {"contact_days": 14}
    original = tables["diagnostics"]
    original["home_persona"] = "H"
    original["no_coupon_return_probability_30d"] = .4
    original["canonical_coupon_return_offset"] = [.6, -.6, 0., .6]
    original["canonical_coupon_strength"] = [4., 4., 4., 0.]
    original["coupon_return_probability_30d"] = [paper_return_probability(
        .4, row.canonical_coupon_return_offset, row.canonical_coupon_strength, timing, "H", 30)
        for row in original.itertuples()]
    saved = original.copy(deep=True)
    view, info = redefine_outcomes(tables, metadata, outcome_days=days, visit_timing_model=timing)
    diagnostic = view["diagnostics"]
    share = first_session_share(timing, "H", True, days)
    np.testing.assert_allclose(diagnostic[f"no_coupon_return_probability_{days}d"], .4 * share)
    expected = [paper_return_probability(.4, row.canonical_coupon_return_offset,
                row.canonical_coupon_strength, timing, "H", days) for row in saved.itertuples()]
    np.testing.assert_allclose(diagnostic[f"coupon_return_probability_{days}d"], expected)
    if days < 30:
        assert expected[0] != pytest.approx(saved.coupon_return_probability_30d.iloc[0] * share)
        pd.testing.assert_series_equal(diagnostic.coupon_return_probability_30d, saved.coupon_return_probability_30d)
    pd.testing.assert_frame_equal(tables["diagnostics"], saved)
    assert info["analytic_outcome_view"]["effect_kernel"] == "paper_equation4"
    assert "sum_templates" in info["analytic_outcome_view"]["formula"]


def test_sleeping_dog_can_fail_first_gate_and_return_when_the_negative_effect_decays(timing):
    bank = _pack(Counter({(86400., 21 * 86400.): 1}))
    timing.update(regular_pool=bank, regular_stratum_banks={"1": bank},
                  regular_profile_banks={"H": {"1": bank}})
    first = expit(logit(.4) - 4 * .6)
    later = expit(logit(.4) - 4 * .6 * .4)
    shared_uniform = (first + later) / 2
    assert shared_uniform >= first and shared_uniform < later
    assert paper_return_probability(.4, -.6, 4., timing, "H", 28) == pytest.approx(later)
    assert paper_return_probability(.4, -.6, 4., timing, "H", 14) == pytest.approx(first)
    positive_first = expit(logit(.4) + 4 * .6)
    assert paper_return_probability(.4, .6, 4., timing, "H", 28) == pytest.approx(positive_first)


@pytest.mark.parametrize("missing", ["clock", "diagnostics", "canonical_coupon_return_offset", "canonical_coupon_strength"])
def test_paper_view_requires_explicit_private_kernel_evidence(timing, missing):
    tables, metadata, _ = outcome_fixture()
    metadata["canonical_type_assignment"] = {"effect_kernel": "paper_equation4"}
    tables["diagnostics"]["canonical_coupon_return_offset"] = .6
    tables["diagnostics"]["canonical_coupon_strength"] = 4.
    if missing == "diagnostics":
        tables.pop("diagnostics")
    elif missing != "clock":
        tables["diagnostics"].pop(missing)
    with pytest.raises(ValueError, match="paper return"):
        redefine_outcomes(tables, metadata, visit_timing_model=None if missing == "clock" else timing)
