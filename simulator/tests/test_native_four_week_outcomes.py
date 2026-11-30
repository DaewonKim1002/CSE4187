"""Native four-week ledgers keep their own horizon and legacy ledgers stay30d."""
from copy import deepcopy
import json

import numpy as np
import pandas as pd
import pytest

from simulate.v4.data.campaign_export import export_campaign
from simulate.v4.simulator.outcomes import (
    NATIVE_TIME_SPEC, generation_window_days, outcome_contract, paper_return_probability, redefine_outcomes,
)
from simulate.v4.simulator.paired_evaluation import paired_retention_rollouts
from simulate.v4.validation import audit_sidecars
from test_main_campaign_export import DailyFixture
from test_paper_coupon_outcomes import timing
from test_v4_outcome_definitions import outcome_fixture
from test_v4_source_validation import records


def native_metadata(metadata):
    return {**metadata, "schema_version": 7, "simulator_version": "source-shopping-v15",
            "seed": metadata.get("seed", 42), "as_of_at": metadata.get("as_of_at", "2025-01-06T00:00:00Z"),
            "generation_time_spec": NATIVE_TIME_SPEC, "generation_window_days": 28, "activity_window_weeks": 4,
            "outcome_window_days": 28, "eligibility_window_days": 28, "coupon_validity_days": 28,
            "definition_id": "future_no_session_28d_active28d"}


def native_fixture():
    tables, metadata, model = outcome_fixture()
    metadata = native_metadata(metadata)
    tables["labels"] = tables["labels"].rename(columns={"future_revenue_30d": "future_revenue_28d"})
    tables["labels"]["future_revenue_28d"] = [300, 0, 0, 0]
    tables["labels"]["future_revenue"] = tables["labels"].future_revenue_28d
    tables["labels"]["outcome_end_at"] = tables["labels"].as_of_at + pd.Timedelta(weeks=4)
    tables["labels"]["definition_id"] = metadata["definition_id"]
    tables["diagnostics"] = tables["diagnostics"].rename(columns={
        "no_coupon_return_probability_30d": "no_coupon_return_probability_28d",
        "coupon_return_probability_30d": "coupon_return_probability_28d"})
    return tables, metadata, model


def test_native_default_reconciles_28d_without_inventing_30d_columns_or_parent():
    tables, metadata, model = native_fixture()
    view, info = redefine_outcomes(tables, metadata, shopping_model=model)
    assert info["dataset_id"] == metadata["dataset_id"] and "parent_dataset_id" not in info
    assert generation_window_days(info) == 28
    assert outcome_contract(info) == ("future_no_session_28d_active28d", 28, 28)
    assert "future_revenue_30d" not in view["labels"]
    assert not any("30d" in name for name in view["diagnostics"])
    assert view["labels"].future_revenue_28d.tolist() == [300, 0, 0, 0]
    pd.testing.assert_series_equal(view["diagnostics"].no_coupon_return_probability_28d,
                                   tables["diagnostics"].no_coupon_return_probability_28d)
    pairs, truth = paired_retention_rollouts(view["diagnostics"], info, repetitions=2)
    assert pairs.generation_window_days.eq(28).all()
    assert pairs.outcome_scope.eq("first_4_week_activity_equation").all()
    assert pairs.parent_dataset_id.isna().all()
    assert "no_coupon_return_probability_28d" in truth


def test_native_shorter_view_keeps_28d_base_and_rejects_expansion_to30():
    tables, metadata, model = native_fixture()
    view, info = redefine_outcomes(tables, metadata, outcome_days=14, shopping_model=model)
    assert info["parent_dataset_id"] == metadata["dataset_id"]
    assert info["generation_definition_id"] == "future_no_session_28d_active28d"
    assert info["dataset_id"] == metadata["dataset_id"] + "-14d"
    assert view["labels"].future_revenue_14d.tolist() == [100, 0, 0, 0]
    pd.testing.assert_series_equal(view["labels"].future_revenue_28d, tables["labels"].future_revenue_28d)
    pairs, _ = paired_retention_rollouts(view["diagnostics"], info, repetitions=2)
    assert pairs.outcome_window_days.eq(14).all() and pairs.generation_window_days.eq(28).all()
    with pytest.raises(ValueError, match="1 through 28"):
        redefine_outcomes(tables, metadata, outcome_days=30, shopping_model=model)


@pytest.mark.parametrize("mutation", ["no_marker", "old_generation", "float_weeks", "wrong_weeks", "wrong_activity_days"])
def test_native_clock_cannot_be_declared_by_renaming_the_outcome_only(mutation):
    metadata = native_metadata({})
    if mutation == "no_marker":
        metadata.pop("generation_time_spec")
    elif mutation == "old_generation":
        metadata["generation_window_days"] = 30
    elif mutation == "float_weeks":
        metadata["activity_window_weeks"] = 4.
    elif mutation == "wrong_activity_days":
        metadata["activity_window_days"] = 30
    else:
        metadata["activity_window_weeks"] = 5
    with pytest.raises(ValueError):
        generation_window_days(metadata)
    assert generation_window_days({}) == 30


def test_native_paper_view_uses_the_fitted28d_clock(timing):
    from collections import Counter
    from simulate.v4.irl.fit_visit_timing import _pack
    timing = deepcopy(timing)
    timing.update(schema_version=2, horizon_days=28, horizon_weeks=4)
    bank = _pack(Counter({(day * 86400.,): 1 for day in (0, 6, 7, 13, 14, 20, 21, 27)}))
    timing.update(entry_pool=bank, regular_pool=bank, regular_stratum_banks={"1": bank},
                  regular_profile_banks={"H": {"1": bank}})
    tables, metadata, _ = native_fixture()
    metadata["canonical_type_assignment"] = {"effect_kernel": "paper_equation4"}
    diagnostics = tables["diagnostics"]
    diagnostics["home_persona"] = "H"
    diagnostics["canonical_coupon_return_offset"] = [.6, -.6, 0., .6]
    diagnostics["canonical_coupon_strength"] = [4., 4., 4., 0.]
    diagnostics["coupon_return_probability_28d"] = [paper_return_probability(
        row.no_coupon_return_probability_28d, row.canonical_coupon_return_offset,
        row.canonical_coupon_strength, timing, "H", 28) for row in diagnostics.itertuples()]
    view, info = redefine_outcomes(tables, metadata, outcome_days=14, visit_timing_model=timing)
    expected = [paper_return_probability(row.no_coupon_return_probability_28d, row.canonical_coupon_return_offset,
                row.canonical_coupon_strength, timing, "H", 14) for row in diagnostics.itertuples()]
    np.testing.assert_allclose(view["diagnostics"].coupon_return_probability_14d, expected)
    assert info["analytic_outcome_view"]["generation_window_days"] == 28
    with pytest.raises(ValueError, match="fitted visit horizon"):
        paper_return_probability(.5, 1., 4., timing, "H", 30)
    timing.update(schema_version=1, horizon_days=30)
    with pytest.raises(ValueError, match="timing horizon differs"):
        redefine_outcomes(tables, metadata, visit_timing_model=timing)


def test_raw_audit_accepts_native28d_without_a_legacy30d_revenue_label(records):
    tables, metadata, labels, treatments = records
    metadata = native_metadata(metadata)
    labels = labels.rename(columns={"future_revenue_30d": "future_revenue_28d"})
    labels["definition_id"] = metadata["definition_id"]
    labels["outcome_end_at"] = labels.as_of_at + pd.Timedelta(weeks=4)
    tables["coupons"]["expires_at"] = tables["coupons"].sent_at + pd.Timedelta(weeks=4)
    audit = audit_sidecars(tables, metadata, labels, treatments)
    assert audit["passed"], audit["mismatch_counts"]
    assert audit["windows"][0]["generation_window_days"] == 28


def test_campaign_export_preserves_native_marker_without_creating30d_alias(tmp_path):
    class NativeDailyFixture(DailyFixture):
        def reset(self, seed):
            values = super().reset(seed)
            self.records["_metadata"].update(native_metadata(self.records["_metadata"]))
            return values
    export_campaign(NativeDailyFixture(), tmp_path / "native", domain="tianchi", customers=2, seed=42)
    labels = pd.read_parquet(tmp_path / "native/labels.parquet")
    metadata = json.loads((tmp_path / "native/manifest.json").read_text())
    assert "future_revenue_28d" in labels and "future_revenue_30d" not in labels
    assert metadata["generation_time_spec"] == NATIVE_TIME_SPEC
    assert metadata["generation_window_days"] == 28 and metadata["activity_window_weeks"] == 4
