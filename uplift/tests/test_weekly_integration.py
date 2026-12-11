"""Maintained peer learners consume the public weekly export, never reconstructed futures."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from simulate.v4.time_spec import weekly_metadata, WEEKLY_FEATURE_VERSION
from simulate.v4.weekly_features import WEEKLY_FEATURES
from uplift.common import schema as S
from uplift.common.weekly import load_features, sha256
from uplift.common.simulator import load_feature_dataset
from uplift.common.base import make_classifier, make_regressor
from uplift.Tlearner import TLearner
from uplift.Xlearner import XLearner
from uplift.Hlearner import HLearner
from uplift.api import bind_training_contract, predict_for_strategy

WEEKLY_KIT39 = list(WEEKLY_FEATURES)
WEEKLY_MODEL_FEATURES = S.features_for_version(WEEKLY_FEATURE_VERSION)


@pytest.mark.parametrize("version", ["kit39-weekly-4-8-13w-v1", WEEKLY_FEATURE_VERSION])
def test_weekly_version_cannot_fall_back_to_legacy_calendar_raw_features(version):
    from types import SimpleNamespace
    from uplift.common.features import build_dataset
    with pytest.raises(ValueError, match="Weekly data requires load_feature_dataset"):
        build_dataset(SimpleNamespace(metadata={"feature_version": version}))


def test_shared_sqlite_reader_validates_weekly_names_units_and_registry_order():
    import sqlite3
    from common.simulator_features import read_kit_features
    with sqlite3.connect(":memory:") as connection:
        pd.DataFrame({"ordinal": range(39), "feature_name": WEEKLY_KIT39,
                      "feature_set_version": WEEKLY_FEATURE_VERSION}).to_sql("feature_registry", connection, index=False)
        frame = pd.DataFrame([{**dict.fromkeys(WEEKLY_KIT39, 2.), "dataset_id": "d",
            "customer_id": "u", "as_of_at": "2025-01-06T00:00:00+09:00", "snapshot_id": "u:t0"}])
        frame.to_sql("features", connection, index=False)
        pd.DataFrame({"key": list(weekly_metadata()), "value_json":
            [json.dumps(value) for value in weekly_metadata().values()]}).to_sql("metadata", connection, index=False)
        result = read_kit_features(connection, WEEKLY_KIT39)
        assert result.visit_recency_weeks.iloc[0] == 2.
        assert list(result)[4:] == WEEKLY_KIT39
        connection.execute("UPDATE feature_registry SET ordinal=-ordinal")
        with pytest.raises(ValueError, match="names and order"):
            read_kit_features(connection, WEEKLY_KIT39)
        connection.execute("UPDATE feature_registry SET ordinal=-ordinal")
        connection.execute("UPDATE metadata SET value_json='\"days\"' WHERE key='feature_time_unit'")
        with pytest.raises(ValueError, match="week names and magnitudes"):
            read_kit_features(connection, WEEKLY_KIT39)


def make_export(root, *, dataset="train", probability=.25, randomized=True, daily=False, incomplete=False):
    root.mkdir()
    folder = root / "features"
    folder.mkdir()
    at = pd.Timestamp("2025-01-06T00:00:00+09:00")
    ids = [f"u{i:02}" for i in range(16)]
    features = pd.DataFrame({"customer_id": ids, "dataset_id": dataset, "as_of_at": at,
        "snapshot_id": [f"{uid}:{at.isoformat()}" for uid in ids], "reference_week": at,
        "currency": "SOURCE_UNSPECIFIED", "amount_unit": "0.01"})
    for name in WEEKLY_KIT39:
        features[name] = np.arange(16, dtype=float) / 16
    features["visit_recency_weeks"] = 2. / 7
    features["observed_tenure_weeks"] = 100. / 7
    if daily:
        features[["net_spend_4w", "cart_qty_current", "mean_net_order_value_4w"]] = np.nan
    ledger = root / "raw.sqlite"
    ledger.write_bytes(("engineering fixture " + dataset).encode())
    checksum = sha256(ledger)
    features["raw_database_sha256"] = checksum
    features.to_parquet(folder / "feature_store.parquet", index=False)
    keys = features[["customer_id", "as_of_at", "snapshot_id"]]
    labels = keys.assign(outcome_end_at=at + pd.Timedelta(days=28),
        observation_end_at=at + pd.Timedelta(days=364), outcome_window_days=28,
        eligibility_window_days=28, is_censored=False, purchased_28d=[0, 1] * 8)
    if incomplete:
        labels.loc[0, "is_censored"] = True
        labels.loc[0, "observation_end_at"] = at + pd.Timedelta(days=27)
    labels.to_parquet(folder / "labels.parquet", index=False)
    # Campaign exports need not repeat snapshot_id in their assignment sidecar.
    assignments = features[["customer_id", "as_of_at"]].assign(assigned_at=at,
        treatment=[int(i < round(16 * probability)) for i in range(16)],
        assignment_probability=probability)
    assignments.to_parquet(folder / "treatments.parquet", index=False)
    meta = {**weekly_metadata(), "predictors": WEEKLY_KIT39, "raw_database_sha256": checksum,
            "file_sha256": {p.name: sha256(p) for p in folder.iterdir()}}
    (folder / "manifest.json").write_text(json.dumps(meta))
    source = {**weekly_metadata(), "dataset_id": dataset, "randomized_assignment": randomized}
    (root / "raw.manifest.json").write_text(json.dumps({"metadata": source, "database_sha256": checksum}))
    return folder, ledger


def classifier():
    return make_classifier(max_iter=3, min_samples_leaf=2, early_stopping=False)


def regressor():
    return make_regressor(max_iter=3, min_samples_leaf=2, early_stopping=False)


def test_weekly_quarter_assignment_retains_missing_predictors_and_outcomes(tmp_path):
    path, ledger = make_export(tmp_path / "data", daily=True, incomplete=True)
    data = load_feature_dataset(path, ledger=ledger)
    assert len(data) == 16 and data.attrs["assignment_probability"] == .25
    assert data.attrs["dataset_id"] == "train"
    assert data.net_spend_4w.isna().all() and pd.isna(data.y.iloc[0])
    assert data.y.iloc[1:].tolist() == [1., 0.] * 7 + [1.]
    assert list(data[WEEKLY_KIT39]) == WEEKLY_KIT39


def test_none_predicts_but_cannot_fit(tmp_path):
    path, _ = make_export(tmp_path / "none", probability=0, randomized=False)
    with pytest.raises(ValueError, match="randomized"):
        load_feature_dataset(path)
    assert load_feature_dataset(path, for_training=False).treatment.eq(0).all()


def test_feature_clock_and_ledger_tampering_are_rejected(tmp_path):
    path, ledger = make_export(tmp_path / "data")
    ledger.write_bytes(b"changed source")
    with pytest.raises(ValueError, match="checksum"):
        load_feature_dataset(path, ledger=ledger)
    meta = json.loads((path / "manifest.json").read_text())
    meta["time_windows_days"]["recent_days"] = 30
    (path / "manifest.json").write_text(json.dumps(meta))
    with pytest.raises(ValueError, match="4/8/13"):
        load_features(path)


@pytest.mark.parametrize("feature_set,features_count", [
    (S.LEGACY_SHOPPING_FEATURE_SET, 46),
    (S.SHOPPING_FEATURE_SET, 41),
])
def test_shopping_funnel_uses_public_history_at_fit_and_prediction(tmp_path, feature_set, features_count):
    from contextlib import closing
    import sqlite3

    from simulate.v4.session_observations import completion_digest

    completion = {"clock": "ended_at_plus_30min_v1", "censored_session_ids": []}
    dataset = f"retail-completion-{completion_digest(completion)}"
    path, ledger = make_export(tmp_path / "retail", dataset=dataset)
    feature_file = path / "feature_store.parquet"
    snapshots = pd.read_parquet(feature_file)
    cutoff = snapshots.as_of_at.iloc[0].tz_convert("UTC")
    week = pd.Timedelta(weeks=1)
    hour = pd.Timedelta(hours=1)
    uid = snapshots.customer_id.iloc[0]

    def stamp(at):
        return at.isoformat(timespec="nanoseconds")

    ledger.unlink()
    with closing(sqlite3.connect(ledger)) as db:
        snapshots[["customer_id"]].assign(signed_up_at=stamp(cutoff - 20 * week)).to_sql(
            "customers", db, index=False)
        pd.DataFrame([
            (uid, "bought", stamp(cutoff - 2 * week), stamp(cutoff - 2 * week + hour)),
            (uid, "left_cart", stamp(cutoff - week), stamp(cutoff - week + hour)),
            (uid, "open", stamp(cutoff - hour), stamp(cutoff + hour)),
            (uid, "completion_pending", stamp(cutoff - 2 * hour), stamp(cutoff - hour / 4)),
            (uid, "future", stamp(cutoff), stamp(cutoff + hour)),
        ], columns=["customer_id", "session_id", "started_at", "ended_at"]).to_sql("sessions", db, index=False)
        pd.DataFrame([
            (1, uid, "bought", stamp(cutoff - 2 * week), "view", "a", 100),
            (2, uid, "bought", stamp(cutoff - 2 * week), "view", "a", 100),
            (3, uid, "bought", stamp(cutoff - 2 * week), "cart", "a", 100),
            (4, uid, "bought", stamp(cutoff - 2 * week), "purchase", None, None),
            (5, uid, "left_cart", stamp(cutoff - week), "cart", "b", 100),
            (6, uid, "left_cart", stamp(cutoff - week), "view", "b", 100),
            (7, uid, "left_cart", stamp(cutoff - week), "remove_from_cart", "b", 100),
            (8, uid, "open", stamp(cutoff - hour), "cart", "c", 1000),
            (9, uid, "open", stamp(cutoff), "purchase", None, None),
            (10, uid, "future", stamp(cutoff), "view", "d", 1000),
        ], columns=["event_id", "customer_id", "session_id", "event_at", "event_type", "product_id",
                    "unit_price_minor"]).to_sql("events", db, index=False)
        pd.DataFrame([("a", 4, "mixed"), ("b", 9, "buy_now")],
                     columns=["order_id", "purchase_event_id", "checkout_source"]).to_sql("orders", db, index=False)
        pd.DataFrame([("a", 50), ("b", 1)], columns=["order_id", "unit_price_minor"]).to_sql(
            "order_items", db, index=False)
    checksum = sha256(ledger)
    snapshots.assign(raw_database_sha256=checksum).to_parquet(feature_file, index=False)
    manifest_file = path / "manifest.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["raw_database_sha256"] = checksum
    manifest["file_sha256"][feature_file.name] = sha256(feature_file)
    manifest_file.write_text(json.dumps(manifest))
    source_file = ledger.with_suffix(".manifest.json")
    source = json.loads(source_file.read_text())
    source["database_sha256"] = checksum
    source["metadata"].update(observation_start_at=stamp(cutoff - 52 * week), session_completion=completion)
    source_file.write_text(json.dumps(source))

    data = load_feature_dataset(path, ledger=ledger, feature_set=feature_set)
    columns = S.features_for_contract(data.attrs["input_contract"])
    assert len(columns) == features_count
    excluded = () if feature_set == S.LEGACY_SHOPPING_FEATURE_SET else S.SHOPPING_EXCLUDED_FEATURES
    assert columns == [name for name in [*WEEKLY_MODEL_FEATURES, *S.SHOPPING_FEATURES] if name not in excluded]
    np.testing.assert_allclose(data.loc[0, list(S.SHOPPING_FEATURES)].to_numpy(float),
                               [4, 2/13, .5, .5, .5, .5, .25, 1/3, 2, 0])
    assert data.loc[1, "observed_session_count_13w"] == 0
    assert pd.isna(data.loc[1, "cart_to_purchase_same_session_share_13w"])

    model = XLearner(make_model=classifier, make_effect_model=regressor).fit(
        data[columns], data.treatment, data.y, .25)
    bind_training_contract(model, data)
    file = tmp_path / "model.pkl"
    model.save(file)
    (path / "labels.parquet").unlink()
    (path / "treatments.parquet").unlink()
    prediction = predict_for_strategy(file, path, ledger=ledger, allow_training_customers=True)
    expected = model.predict(data[columns])
    pd.testing.assert_frame_equal(prediction.frame[list(expected)], expected)
    assert prediction.producer_metadata["input_contract"] == weekly_metadata()
    assert prediction.producer_metadata["fitted_input_contract"]["uplift_feature_set"] == feature_set


@pytest.mark.parametrize("learner", [
    lambda: TLearner(make_model=classifier),
    lambda: XLearner(make_model=classifier, make_effect_model=regressor),
    lambda: HLearner(make_model=classifier, n_rounds=3, lambdas=(.5,), min_samples_leaf=2),
])
def test_actual_learners_save_reload_and_strategy_handoff_without_future_files(tmp_path, learner):
    path, _ = make_export(tmp_path / "train", daily=True)
    data = load_feature_dataset(path)
    model = learner().fit(data[WEEKLY_MODEL_FEATURES], data.treatment, data.y, .25)
    bind_training_contract(model, data)
    file = tmp_path / "model.pkl"
    model.save(file)
    with pytest.raises(ValueError, match="training/selection"):
        predict_for_strategy(file, path)
    target, _ = make_export(tmp_path / "decision", dataset="unseen", probability=0, randomized=False, daily=True)
    (target / "labels.parquet").unlink()
    (target / "treatments.parquet").unlink()
    before = predict_for_strategy(model, target)
    after = predict_for_strategy(file, target)
    pd.testing.assert_frame_equal(before.frame, after.frame)
    assert before.frame.customer_id.tolist() == [f"u{i:02}" for i in range(16)]
    assert (before.frame.prediction_end_at-before.frame.input_cutoff_at).eq(pd.Timedelta(weeks=4)).all()
    from final_strategy.weekly_inputs import PredictionBatch, join_weekly_predictions as integrate_inputs
    joined = integrate_inputs(load_features(target), {"uplift": PredictionBatch(
        before.frame, before.metadata, before.producer_metadata)})
    np.testing.assert_allclose(joined.p1-joined.p0, joined.uplift_score)
    # With the file SHA-256 the version names the file: the same for a path, for the loaded model and
    # for a reloaded copy, whatever the process did before. The predictions do not change.
    digest = sha256(file)
    pinned = [predict_for_strategy(source, target, model_file_sha256=digest)
              for source in (file, model, type(model).load(file))]
    assert {item.metadata["model_version"] for item in pinned} == {"kit36-purchase28d:" + digest[:16]}
    for item in pinned:
        pd.testing.assert_frame_equal(item.frame, before.frame)
        assert item.producer_metadata == before.producer_metadata
    # Without it the version is still the digest of the re-serialized model (official weekly-v2
    # releases pin it). That digest follows the object in memory, not the file.
    model.note_ = "changed after saving"
    assert predict_for_strategy(model, target).metadata["model_version"] != pinned[0].metadata["model_version"]
    assert (predict_for_strategy(model, target, model_file_sha256=digest).metadata["model_version"]
            == pinned[0].metadata["model_version"])
    del model.note_
    with pytest.raises(ValueError, match="differs from model_file_sha256"):
        predict_for_strategy(file, target, model_file_sha256="0" * 64)
    for malformed in (digest.upper(), digest[:16], 1):
        with pytest.raises(ValueError, match="lowercase SHA-256"):
            predict_for_strategy(file, target, model_file_sha256=malformed)
    # A legacy fit and an unbound model cannot be silently used on weekly predictors.
    model.uplift_input_contract_["time_spec"] = "legacy_calendar"
    with pytest.raises(ValueError, match="input contract"):
        predict_for_strategy(model, target)
    del model.uplift_input_contract_
    with pytest.raises(ValueError, match="input contract"):
        predict_for_strategy(model, target)


def test_explicit_assignment_can_be_read_without_causal_training(tmp_path):
    path, _ = make_export(tmp_path / "explicit", randomized=False)
    with pytest.raises(ValueError, match="randomized"):
        load_feature_dataset(path)
    assert len(load_feature_dataset(path, for_training=False)) == 16


def test_saved_weekly_v1_fit_uses_an_explicit_value_preserving_adapter(tmp_path):
    from simulate.v4.time_spec import LEGACY_WEEKLY_FEATURE_VERSION
    from simulate.v4.weekly_features import legacy_model_feature_frame
    path, _ = make_export(tmp_path / "train")
    public = load_feature_dataset(path)
    legacy = legacy_model_feature_frame(public)
    legacy.attrs = {**public.attrs, "input_contract": {
        key: value for key, value in weekly_metadata().items()
        if key in ("time_spec", "feature_version", "time_windows_days")}}
    legacy.attrs["input_contract"]["feature_version"] = LEGACY_WEEKLY_FEATURE_VERSION
    model = TLearner(make_model=classifier).fit(legacy[S.FEATURES], legacy.treatment, legacy.y, .25)
    bind_training_contract(model, legacy)
    file = tmp_path / "legacy.pkl"
    model.save(file)
    target, _ = make_export(tmp_path / "target", dataset="new", randomized=False)
    current = load_features(target)
    expected = model.predict(legacy_model_feature_frame(current)[S.FEATURES])
    result = predict_for_strategy(file, target)
    pd.testing.assert_frame_equal(result.frame[["p0", "p1", "uplift_score"]], expected)
    assert result.producer_metadata["feature_compatibility_adapter"] == "kit39-weekly-v2-to-fitted-v1"
    assert result.producer_metadata["fitted_input_contract"]["feature_version"] == LEGACY_WEEKLY_FEATURE_VERSION
    assert result.producer_metadata["input_contract"]["feature_version"] == WEEKLY_FEATURE_VERSION
    assert legacy.visit_recency_days.equals(public.visit_recency_weeks * 7)


def test_retention_peer_caller_uses_maintained_t_x_h_models(tmp_path, monkeypatch):
    from retention.experiments import train_peer_models, predict_peer_models
    import uplift.Tlearner as t
    import uplift.Xlearner as x
    import uplift.Hlearner as h
    import clv.api as clv_api
    import retention.experiments as experiments
    path, ledger = make_export(tmp_path / "data")
    def local_output(path):
        Path(path).mkdir(parents=True, exist_ok=True)
        return Path(path)
    monkeypatch.setattr(experiments, "local_output", local_output)
    monkeypatch.setattr(t, "TLearner", lambda: TLearner(make_model=classifier))
    monkeypatch.setattr(x, "XLearner", lambda: XLearner(make_model=classifier, make_effect_model=regressor))
    monkeypatch.setattr(h, "HLearner", lambda: HLearner(make_model=classifier, n_rounds=3,
                                                        lambdas=(.5,), min_samples_leaf=2))
    monkeypatch.setattr(clv_api, "train_clv", lambda *a, **kw: {"provenance": {"dataset_id": "train"}})
    peers = train_peer_models(path, ledger, tmp_path / "peers")
    assert isinstance(peers["uplift"], (TLearner, XLearner, HLearner))
    selection = json.loads((tmp_path / "peers/uplift_selection.json").read_text())
    assert selection["assignment_probability"] == .25
    assert set(selection["selection_qini"]) == {"tlearner", "xlearner", "hlearner"}
    target, ledger = make_export(tmp_path / "target", dataset="new", probability=0, randomized=False)
    features = load_features(target)
    retained = features[["customer_id", "dataset_id", "as_of_at", "currency", "amount_unit"]].assign(
        churn_probability=.2)
    clv_frame = retained.drop(columns="churn_probability").assign(reference_week=features.as_of_at,
                                                                  predicted_clv_12m=100.)
    monkeypatch.setattr(clv_api, "predict_clv", lambda *a, **kw: clv_frame.copy())
    monkeypatch.setattr(clv_api, "evaluate_clv",
                        lambda *a, **kw: {"scope": "unit fixture; no CLV model fitted"})
    result = predict_peer_models(peers, target, ledger, retained, tmp_path / "peer_predictions")
    assert len(result) == 16
    np.testing.assert_allclose(result.purchase_probability_coupon-result.purchase_probability_no_coupon,
                               result.uplift_score)
