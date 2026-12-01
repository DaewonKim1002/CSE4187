"""Initial IRL types survive coupon assignment and reach the generated outcomes."""
from collections import Counter

import numpy as np
import pandas as pd
import pytest

from simulate.v4.configuration import POPULATION_CONFIG, load_config
from simulate.v4.simulator import population_response
from simulate.v4.simulator.engine import EcommerceSimulator
from simulate.v4.simulator.raw_store import RAW_COLUMNS, validate_raw_dataset


def test_initial_four_types_are_fixed_across_coupon_modes_and_private(monkeypatch):
    sampled = []
    original = population_response.sample_response

    def sample(*args):
        response = original(*args)
        sampled.append(response)
        return response

    monkeypatch.setattr(population_response, "sample_response", sample)
    simulator = EcommerceSimulator(load_config(POPULATION_CONFIG))
    treated = simulator.generate(n_customers=128, months=3, seed=42)
    assert len(sampled) == treated.metadata["candidate_customers"]
    expected_types = Counter(row["canonical_type"] for row in sampled)
    # A finite draw need not contain every rare type; each retained draw must keep its sampled identity.
    assert set(treated.tables["diagnostics"].response_type) <= {"ST", "P", "SD", "LC"}
    expected_draws = {(tuple(row["latent_coefficients"]), row["canonical_type"]) for row in sampled}
    coefficient_columns = [f"canonical_irl_{name}" for name in ("view", "cart", "remove", "purchase", "return_logit")]
    assert all((tuple(row), kind) in expected_draws for row, kind in zip(
        treated.tables["diagnostics"][coefficient_columns].to_numpy(), treated.tables["diagnostics"].response_type))
    assert all(expected_types[kind] >= count for kind, count in treated.tables["diagnostics"].response_type.value_counts().items())
    sampled.clear()
    control = simulator.generate(n_customers=128, months=3, seed=42, coupon_assignment={"mode": "none"})
    assert len(sampled) == control.metadata["candidate_customers"]
    columns = ["customer_id", "response_type", *treated.tables["diagnostics"].filter(regex="^canonical_").columns]
    pd.testing.assert_frame_equal(treated.tables["diagnostics"][columns], control.tables["diagnostics"][columns])
    t0 = pd.Timestamp(treated.metadata["as_of_at"])
    for name, clock in (("sessions", "started_at"), ("events", "event_at")):
        columns = [column for column in treated.tables[name] if column not in ("event_id", "related_purchase_event_id")]
        left = treated.tables[name].loc[treated.tables[name][clock].lt(t0), columns].reset_index(drop=True)
        right = control.tables[name].loc[control.tables[name][clock].lt(t0), columns].reset_index(drop=True)
        # A future non-null discount changes pandas' whole-column inference, not the past values.
        pd.testing.assert_frame_equal(left, right, check_dtype=False)
    diagnostics = treated.tables["diagnostics"]
    np.testing.assert_allclose(diagnostics.filter(like="canonical_probability_").sum(axis=1), 1.)
    assert diagnostics.loc[diagnostics.response_type.eq("P"), "intervention_logit_shift"].gt(0).all()
    assert diagnostics.loc[diagnostics.response_type.eq("SD"), "intervention_logit_shift"].lt(0).all()
    assert diagnostics.loc[diagnostics.response_type.isin(["ST", "LC"]), "intervention_logit_shift"].eq(0).all()
    for name in RAW_COLUMNS:
        assert not any(column.startswith("canonical_") or column == "response_type" for column in treated.tables[name])
    validate_raw_dataset({name: treated.tables[name] for name in RAW_COLUMNS}, treated.metadata)
    # The installed asset carries calibrated persona strengths (paper section 3.4 protocol).
    assert treated.metadata["coupon_effect_calibration"]["aggregate_effects_recalibrated"] is True


def test_bundled_population_config_supports_online_coupons_and_rejects_full_gmm():
    from simulate.v4.simulator.main_campaign import MainCampaignEnv

    config = load_config(POPULATION_CONFIG)
    env = MainCampaignEnv(config, warmup_days=30, min_history_days=0, horizon_days=14)
    env.reset(42)
    private = env.state["canonical_type_response"].copy()
    env.advance(1, 7)
    assert env.state["canonical_type_response"] == private
    assert len(env.tables["coupons"]) == 1
    assert env._features().shape == (39,)
    config["source_simulation"].update(reward_gmm_return_only=False)
    config["source_simulation"].pop("choice_model")
    with pytest.raises(ValueError, match="fixed IRL critic"):
        MainCampaignEnv(config, warmup_days=30, min_history_days=0, horizon_days=14)


def test_bundled_population_generates_and_loads_native_four_week_outcomes(tmp_path):
    from simulate.v4.data.loader import load_tables
    from simulate.v4.simulator.paired_evaluation import paired_retention_rollouts
    from simulate.v4.validation import audit_sidecars

    result = EcommerceSimulator(POPULATION_CONFIG).generate(n_customers=8, weeks=104, seed=42)
    metadata, tables = result.metadata, result.tables
    assert metadata['simulator_version'] == 'source-shopping-v15'
    assert metadata['generation_time_spec'] == 'native_4w_v1'
    assert metadata['generation_window_days'] == 28 and metadata['activity_window_weeks'] == 4
    assert 'parent_dataset_id' not in metadata
    assert tables['labels'].outcome_end_at.sub(tables['labels'].as_of_at).eq(pd.Timedelta(weeks=4)).all()
    assert 'future_revenue_28d' in tables['labels'] and 'future_revenue_30d' not in tables['labels']
    assert 'no_coupon_return_probability_28d' in tables['diagnostics']
    assert 'no_coupon_return_probability_30d' not in tables['diagnostics']
    audit = audit_sidecars(tables, metadata, tables['labels'], tables['treatments'], tables['lifecycle'], tables['diagnostics'])
    assert audit['passed'], audit['mismatch_counts']
    pairs, truth = paired_retention_rollouts(tables['diagnostics'], metadata, repetitions=2)
    assert pairs.generation_window_days.eq(28).all() and truth.outcome_scope.eq('first_4_week_activity_equation').all()
    result.save(tmp_path / 'native')
    loaded = load_tables(tmp_path / 'native')
    assert loaded['_metadata']['generation_time_spec'] == 'native_4w_v1'
    assert loaded['labels'].definition_id.eq('future_no_session_28d_active28d').all()


def test_checkout_fulfillment_rejects_a_different_cart_expiry():
    from simulate.v4.simulator.main_campaign import MainCampaignEnv

    config = load_config(POPULATION_CONFIG)
    config['source_simulation']['cart_expiry_weeks'] = 8
    with pytest.raises(ValueError, match='fulfillment.*cart expiry'):
        MainCampaignEnv(config, warmup_days=28, min_history_days=0, horizon_days=7)
    with pytest.raises(ValueError, match='(fulfillment|inventory contract).*cart expiry'):
        EcommerceSimulator(config).generate(n_customers=8, weeks=104)


def test_next_visit_st_p_coupon_return_probability_survives_outcome_redefinition():
    """Issue #29: ST/P always make the day-0 coupon visit, so their coupon 4-week return stays exactly 1."""
    from simulate.v4.simulator.coupon_receipt import MUST_VISIT_TYPES
    # generate() already ran redefine_outcomes() before returning; the saved diagnostics are checked.
    result = EcommerceSimulator(load_config(POPULATION_CONFIG)).generate(n_customers=128, months=3, seed=42)
    assert result.metadata["coupon_receipt_contract"] == "next_visit_v1"
    diagnostics = result.tables["diagnostics"].set_index("customer_id")
    treated = result.tables["treatments"].set_index("customer_id").treatment.eq(1)
    column = next(name for name in diagnostics if name.startswith("coupon_return_probability_"))
    must = diagnostics.response_type.isin(MUST_VISIT_TYPES)
    assert must.any() and (must & treated.reindex(diagnostics.index)).any()
    assert diagnostics.loc[must, column].eq(1.).all()
    assert diagnostics.loc[~must, column].lt(1.).any()
    # The preserved probability agrees with the realized labels: every treated ST/P visited and is retained.
    labels = result.tables["labels"].set_index("customer_id")
    visited = must & treated.reindex(diagnostics.index)
    assert labels.loc[visited[visited].index, "retained"].eq(1).all()
    coupons = result.tables["coupons"].set_index("customer_id")
    assert coupons.loc[visited[visited].index, "received_session_id"].notna().all()
