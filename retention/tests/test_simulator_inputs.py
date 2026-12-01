from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from retention.dataset import experiment_splits
from retention.simulator_input import (
    CONTROL_POLICY, KEYS, prediction_inputs, simulator_imports, training_inputs,
)


@pytest.fixture(scope="module")
def simulator_release(tmp_path_factory):
    source = Path(__file__).resolve().parents[2] / "simulator" / "src"
    if not source.is_dir():
        pytest.skip("Sibling simulator source is unavailable")
    simulator_imports()
    from simulate.v4.configuration import POPULATION_CONFIG
    from simulate.v4.simulator.engine import EcommerceSimulator
    from simulate.v4.storage import materialize_features

    folder = tmp_path_factory.mktemp("simulator_retention")
    dataset, features = folder / "dataset", folder / "features"
    EcommerceSimulator(POPULATION_CONFIG).generate(n_customers=24, months=6, seed=17).save(dataset)
    materialize_features(dataset, features)
    return dataset, features


def test_official_training_and_raw_only_prediction_match(simulator_release):
    dataset, features = simulator_release
    config = {"input_dir": dataset, "feature_dir": features}
    meta, x, seqs, _, _ = training_inputs(config)
    # Deliberately pass only raw SQLite and its manifest to inference.
    raw_only = dataset.parent / "raw_only"
    raw_only.mkdir()
    from shutil import copyfile
    for name in ("raw.sqlite", "raw.manifest.json"):
        copyfile(dataset / name, raw_only / name)
    predicted, features_at_t0, inference_seqs, excluded = prediction_inputs(raw_only, meta.as_of_at.iloc[0], config)
    assert excluded.empty
    order = predicted.reset_index().merge(meta[KEYS], on=KEYS, validate="one_to_one").set_index("customer_id")
    indices = order.loc[meta.customer_id, "index"].to_numpy()
    pd.testing.assert_frame_equal(x, features_at_t0.iloc[indices].reset_index(drop=True))
    assert x.shape == (24, 49)
    for i, seq in zip(indices, seqs):
        np.testing.assert_array_equal(inference_seqs[i], seq)
    assert meta.label_end.eq(meta.as_of_at + pd.Timedelta(days=28)).all()
    control, _, _, _, _ = training_inputs({**config, "policy_condition": CONTROL_POLICY})
    assert control.policy_id.eq(CONTROL_POLICY).all()
    assert len(control) == 12


def test_fixed_snapshot_holdouts_are_disjoint_and_keep_both_classes():
    meta = pd.DataFrame({"customer_id": [f"u{i}" for i in range(120)],
                         "as_of_at": pd.Timestamp("2024-04-08", tz="Asia/Seoul"),
                         "y": [int(i % 4 == 0) for i in range(120)]})
    folds, dev, test, fit, selection, inner_fit, inner_stop = experiment_splits(meta, 42)
    assert set(fit) | set(selection) == set(dev)
    assert set(fit).isdisjoint(selection) and set(dev).isdisjoint(test)
    assert set(inner_fit) | set(inner_stop) == set(fit)
    assert set(inner_fit).isdisjoint(inner_stop)
    assert len(folds) == 5
    for train, valid in folds:
        assert set(train).isdisjoint(valid) and set(train) | set(valid) == set(fit)
        assert meta.loc[valid, "y"].nunique() == 2


def test_native_future_removal_and_exact_boundary_do_not_change_features(simulator_release, monkeypatch):
    from retention import simulator_input
    dataset, _ = simulator_release
    tables, metadata = simulator_input.read_raw(dataset)
    point = simulator_input.aware_utc(metadata["as_of_at"])
    before, x, seqs, _ = prediction_inputs(dataset, point, {})
    past = dict(tables)
    for name, clock in (("sessions", "started_at"), ("events", "event_at"), ("coupons", "sent_at")):
        past[name] = tables[name].loc[tables[name][clock].lt(point)].copy()
    # A session exactly at t0 belongs to the outcome, never to the past predictors.
    boundary = tables["sessions"].iloc[[0]].copy()
    boundary["session_id"] = "boundary-session"
    boundary["started_at"] = point
    boundary["ended_at"] = point + pd.Timedelta(minutes=1)
    past["sessions"] = pd.concat([past["sessions"], boundary], ignore_index=True)
    monkeypatch.setattr(simulator_input, "read_prediction_raw", lambda *_: (past, metadata))
    after, other, other_seqs, _ = prediction_inputs(dataset, point, {})
    pd.testing.assert_frame_equal(before, after)
    pd.testing.assert_frame_equal(x, other)
    for left, right in zip(seqs, other_seqs):
        np.testing.assert_array_equal(left, right)


def test_native_empty_eligibility_and_source_mismatch(simulator_release, monkeypatch):
    from retention import simulator_input
    dataset, features = simulator_release
    tables, metadata = simulator_input.read_raw(dataset)
    point = simulator_input.aware_utc(metadata["observation_start_at"])
    meta, x, seqs, excluded = prediction_inputs(dataset, point, {})
    assert meta.empty and x.empty and not seqs and len(excluded) == 24
    monkeypatch.setattr(simulator_input, "read_training_raw", lambda *_: (tables, {**metadata, "dataset_id": "different-source"}))
    with pytest.raises(ValueError, match="dataset_id"):
        training_inputs({"input_dir": dataset, "feature_dir": features})


def test_projected_training_records_match_full_validated_reader(simulator_release, monkeypatch):
    from retention import simulator_input
    dataset, features = simulator_release
    config = {"input_dir": dataset, "feature_dir": features}
    projected, x, seqs, _, _ = training_inputs(config)
    monkeypatch.setattr(simulator_input, "read_training_raw", lambda path, _: simulator_input.read_raw(path))
    full, other, other_seqs, _, _ = training_inputs(config)
    pd.testing.assert_frame_equal(projected, full)
    pd.testing.assert_frame_equal(x, other)
    for left, right in zip(seqs, other_seqs):
        np.testing.assert_array_equal(left, right)


def test_training_verification_excludes_receipt_only_session(simulator_release, monkeypatch):
    from retention import simulator_input as inputs
    dataset, features = simulator_release
    tables, metadata = inputs.read_raw(dataset)
    load_features, *remaining = inputs.simulator_imports()
    meta, matrix, labels = load_features(features)
    point = inputs.aware_utc(metadata["as_of_at"])
    user = tables["coupons"].customer_id.iloc[0]
    receipt = tables["coupons"].set_index("customer_id").loc[user, "received_session_id"]
    sessions = tables["sessions"]
    # Keep all strict-past history and this customer's receipt visit, no natural return.
    tables["sessions"] = sessions.loc[~sessions.customer_id.eq(user) | sessions.started_at.lt(point)
                                      | sessions.session_id.eq(receipt)].copy()
    labels = labels.copy()
    labels.loc[meta.customer_id.eq(user)] = 1
    monkeypatch.setattr(inputs, "simulator_imports", lambda: (
        lambda _: (meta.copy(), matrix.copy(), labels.copy()), *remaining))
    monkeypatch.setattr(inputs, "read_training_raw", lambda *_: (tables, metadata))
    verified, _, _, _, _ = inputs.training_inputs({"input_dir": dataset, "feature_dir": features})
    assert verified.set_index("customer_id").loc[user, "y"] == 1


def test_projected_prediction_prefix_matches_full_validated_reader(simulator_release, monkeypatch):
    from retention import simulator_input
    dataset, _ = simulator_release
    _, metadata = simulator_input.read_raw(dataset)
    point = simulator_input.aware_utc(metadata["as_of_at"])
    projected, x, seqs, _ = prediction_inputs(dataset, point, {})
    monkeypatch.setattr(simulator_input, "read_prediction_raw", lambda path, _: simulator_input.read_raw(path))
    full, other, other_seqs, _ = prediction_inputs(dataset, point, {})
    pd.testing.assert_frame_equal(projected, full)
    pd.testing.assert_frame_equal(x, other)
    for left, right in zip(seqs, other_seqs):
        np.testing.assert_array_equal(left, right)


def test_weekly_public_inputs_and_frozen_v1_boundary_preserve_exact_inputs(tmp_path, monkeypatch):
    from retention import simulator_input as inputs
    from simulate.v4.configuration import POPULATION_CONFIG
    from simulate.v4.simulator.engine import EcommerceSimulator
    from simulate.v4.features import build_legacy_model_features
    from simulate.v4.time_spec import WEEKLY_FEATURE_VERSION, LEGACY_WEEKLY_FEATURE_VERSION, weekly_metadata
    from simulate.v4.weekly_features import LEGACY_FEATURES
    path = tmp_path / "weekly"
    EcommerceSimulator(POPULATION_CONFIG).generate(n_customers=8, weeks=104, seed=17).save(path)
    tables, metadata = inputs.read_raw(path)
    point = inputs.aware_utc(metadata["as_of_at"])
    config = {"history_features": True}
    meta, public, _, _ = prediction_inputs(path, point, config)
    profile = {}
    adapted_meta, adapted, seqs, _ = prediction_inputs(path, point, config, profile,
        fitted_feature_version=LEGACY_WEEKLY_FEATURE_VERSION, fitted_time_contract=weekly_metadata())
    assert meta.expanded_feature_set_version.eq(WEEKLY_FEATURE_VERSION).all()
    pd.testing.assert_frame_equal(meta.drop(columns="history_group"), adapted_meta.drop(columns="history_group"))
    assert "stage_tenure_weeks" in public and "history_active_weeks" in public
    assert not any("_days" in name or "_30d" in name or "_90d" in name for name in public)
    assert profile["feature_compatibility_adapter"] == "retention-weekly-v2-to-fitted-v1-from-raw"
    original = build_legacy_model_features(tables, as_of_at=point)
    original = original.loc[original.customer_id.isin(meta.customer_id)].reset_index(drop=True)
    tables["_history"] = inputs.read_history_features(path, point, legacy_model=True)
    _, exact, exact_sequences = inputs.enrich(tables, original[KEYS + inputs.PROVENANCE],
        original[list(LEGACY_FEATURES)], {**config, "_legacy_model_boundary": True})
    pd.testing.assert_frame_equal(adapted, exact)
    for actual, expected in zip(seqs, exact_sequences):
        np.testing.assert_array_equal(actual, expected)
    assert (public.history_active_weeks.to_numpy() < adapted.history_active_days.to_numpy()).any()
    import joblib
    from retention import pipeline
    bundle = {"config": {**config, "input_mode": "simulator"}, "winner": "fixture", "threshold": .5,
              "input_contract": {"expanded_feature_set_version": LEGACY_WEEKLY_FEATURE_VERSION,
                  "definition_id": inputs.DEFINITION, "currency": metadata["currency"],
                  "amount_unit": str(metadata["amount_unit"])}, "training_provenance": weekly_metadata()}
    file = tmp_path / "bundle.joblib"
    joblib.dump(bundle, file)
    def score(_bundle, matrix, _sequences, names):
        pd.testing.assert_frame_equal(matrix, exact)
        return {"fixture": np.full(len(matrix), .25)}
    monkeypatch.setattr(pipeline, "score", score)
    result = pipeline.infer(file, path, point)
    producer = result.attrs["producer_metadata"]
    assert producer["feature_compatibility_adapter"] == profile["feature_compatibility_adapter"]
    assert producer["feature_version"] == WEEKLY_FEATURE_VERSION
    assert producer["fitted_feature_version"] == LEGACY_WEEKLY_FEATURE_VERSION
    assert result.horizon_weeks.eq(4).all() and "horizon_days" not in result
    with pytest.raises(ValueError, match="feature/time contract"):
        prediction_inputs(path, point, config, fitted_feature_version="kit39-review-cart-v3",
                          fitted_time_contract=weekly_metadata())


def test_weekly_activity_block_is_public_in_weeks_and_day_based_only_for_a_fitted_v1_model(tmp_path):
    from retention import simulator_input as inputs
    from retention.activity import ACTIVITY_FEATURES, WEEKLY_ACTIVITY_CONVERSION, WEEKLY_ACTIVITY_FEATURES
    from simulate.v4.configuration import POPULATION_CONFIG
    from simulate.v4.simulator.engine import EcommerceSimulator
    from simulate.v4.storage import materialize_features
    from simulate.v4.time_spec import LEGACY_WEEKLY_FEATURE_VERSION, weekly_metadata
    path = tmp_path / "weekly"
    EcommerceSimulator(POPULATION_CONFIG).generate(n_customers=12, weeks=104, seed=17).save(path)
    materialize_features(path, tmp_path / "features")
    config = {"input_dir": path, "feature_dir": tmp_path / "features", "history_features": True,
              "activity_features": True, "sequence_scope": "sessions", "max_length": 16}
    meta, x, seqs, _, _ = training_inputs(config)
    assert list(x.columns)[-len(WEEKLY_ACTIVITY_FEATURES):] == list(WEEKLY_ACTIVITY_FEATURES)
    assert not any("_days" in name or name.endswith(("_7d", "_14d", "_30d", "_90d")) for name in x)
    # Ledger scoring reproduces the trained weekly inputs.
    point = meta.as_of_at.iloc[0]
    predicted, scored, scored_seqs, _ = prediction_inputs(path, point, config)
    order = predicted.reset_index().merge(meta[KEYS], on=KEYS, validate="one_to_one").set_index("customer_id")
    indices = order.loc[meta.customer_id, "index"].to_numpy()
    pd.testing.assert_frame_equal(x, scored.iloc[indices].reset_index(drop=True))
    for i, seq in zip(indices, seqs):
        np.testing.assert_array_equal(scored_seqs[i], seq)
    # A model fitted before v2 keeps its day-based activity inputs at the declared boundary.
    _, fitted, fitted_seqs, _ = prediction_inputs(path, point, config, fitted_feature_version=LEGACY_WEEKLY_FEATURE_VERSION,
                                                  fitted_time_contract=weekly_metadata())
    assert list(fitted.columns)[-len(ACTIVITY_FEATURES):] == list(ACTIVITY_FEATURES)
    for name, (public, factor) in WEEKLY_ACTIVITY_CONVERSION.items():
        if factor is not None:
            np.testing.assert_allclose(scored[public] * factor, fitted[name])
    known = fitted.second_visit_recency_days.notna()
    assert known.any() and (fitted_seqs[int(np.flatnonzero(known)[0])][:, 5] >= scored_seqs[int(np.flatnonzero(known)[0])][:, 5]).all()
    frames = inputs.activity_frames(inputs.read_raw(path)[0], point)
    assert inputs._weekly_public(inputs.read_raw(path)[1], {}) and len(frames["sessions"])


def test_activity_block_and_session_sequences_match_between_training_and_ledger_scoring(simulator_release):
    from retention.activity import ACTIVITY_FEATURES
    dataset, features = simulator_release
    config = {"input_dir": dataset, "feature_dir": features, "activity_features": True,
              "sequence_scope": "sessions", "max_length": 16}
    meta, x, seqs, _, _ = training_inputs(config)
    assert list(x.columns)[-len(ACTIVITY_FEATURES):] == list(ACTIVITY_FEATURES) and x.shape == (24, 49 + len(ACTIVITY_FEATURES))
    # The dataset directory carries the generation's session-end record used by the official features.
    predicted, scored, scored_seqs, excluded = prediction_inputs(dataset, meta.as_of_at.iloc[0], config)
    assert excluded.empty
    order = predicted.reset_index().merge(meta[KEYS], on=KEYS, validate="one_to_one").set_index("customer_id")
    indices = order.loc[meta.customer_id, "index"].to_numpy()
    pd.testing.assert_frame_equal(x, scored.iloc[indices].reset_index(drop=True))
    for i, seq in zip(indices, seqs):
        np.testing.assert_array_equal(scored_seqs[i], seq)
    assert all(seq.shape[1] == 8 and 1 <= len(seq) <= 16 for seq in seqs)
    assert meta.truncated_groups.ge(0).all()
    # A tree-only bundle does not pay for sequences.
    _, _, skipped, _ = prediction_inputs(dataset, meta.as_of_at.iloc[0], {**config, "_include_sequences": False})
    assert skipped == []


def test_pooled_runs_stack_customers_by_dataset_and_reject_a_repeated_run(simulator_release, tmp_path_factory):
    from retention.pipeline import validate_config
    from retention.simulator_input import pooled_training_inputs
    from simulate.v4.configuration import POPULATION_CONFIG
    from simulate.v4.simulator.engine import EcommerceSimulator
    from simulate.v4.storage import materialize_features
    dataset, features = simulator_release
    folder = tmp_path_factory.mktemp("second_run")
    EcommerceSimulator(POPULATION_CONFIG).generate(n_customers=24, months=6, seed=18).save(folder / "dataset")
    materialize_features(folder / "dataset", folder / "features")
    config = {"input_dir": dataset, "feature_dir": features, "activity_features": True, "sequence_scope": "sessions",
              "additional_inputs": [{"input_dir": folder / "dataset", "feature_dir": folder / "features"}]}
    single = training_inputs(config)
    meta, x, seqs, _, validation = pooled_training_inputs(config)
    assert len(meta) == len(x) == len(seqs) == 48 and meta.dataset_id.nunique() == 2
    # Both runs name their customers U0000001...; the dataset keeps them apart.
    assert meta.customer_id.duplicated().any() and not meta.duplicated(["dataset_id", "customer_id"]).any()
    pd.testing.assert_frame_equal(x.iloc[:24], single[1])
    assert [run["seed"] for run in validation["additional_training_runs"]] == [18]
    assert sorted(validation["pooled_rows"].values()) == [24, 24]
    folds, dev, test, fit, selection, _, _ = experiment_splits(meta.assign(y=[0, 1] * 24), 42)
    assert len(set(dev) | set(test)) == 48 and len(folds) == 5
    with pytest.raises(ValueError, match="different datasets"):
        pooled_training_inputs({**config, "additional_inputs": [{"input_dir": dataset, "feature_dir": features}]})
    base = {"input_mode": "simulator", "input_dir": "a", "feature_dir": "b", "output_dir": "c"}
    with pytest.raises(ValueError, match="additional_inputs"):
        validate_config({**base, "additional_inputs": [{"input_dir": "only"}]})
    assert validate_config({**base, "additional_inputs": [{"input_dir": "d", "feature_dir": "e"}]})["additional_inputs"]


def test_bootstrap_interval_resamples_customers_within_their_dataset():
    from retention.evaluate import cluster_auc_interval
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400)
    meta = pd.DataFrame({"customer_id": [f"u{i}" for i in range(200)] * 2, "dataset_id": ["a"] * 200 + ["b"] * 200, "y": y})
    low, high = cluster_auc_interval(meta, np.where(y == 1, .7, .3) + rng.normal(0, .3, 400), repeats=50)
    assert .5 < low < high <= 1
