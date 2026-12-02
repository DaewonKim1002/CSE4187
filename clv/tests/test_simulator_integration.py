"""시뮬레이터 동봉 population 설정으로 만든 데이터에 대한 계약 테스트(WBS 4.1~4.7 전 과정).

``population.yaml``(동봉 집계 모델, 외부 자산 불필요) 60명 × 24개월로 스키마·금액·관측·원장 배선을
처음부터 끝까지 확인한다. 표본이 작아 모델 지표에는 의미가 없다.
"""
import json
import shutil

import pandas as pd
import pytest

from clv.config import CLVConfig
from clv.dataset import build_dataset, find_eligible_cutoffs, labeled_rows
from clv.pipeline import predict, prepare_inputs, train, write_predictions
from clv.api import load_clv_predictions, predict_for_strategy
from clv.schema import EXTENDED_FEATURES, PREDICTOR_FEATURES

from .simulator_fixture import generate, import_simulator, other_checkout_config

# 배선 확인용 최소 XGBoost 설정. 추론 계약을 XGBoost 번들로 검사한다(작은 데이터에서는 선택 규칙이 다른 모델을 고를 수 있다).
FAST = {"xgb_grid": {"objective": ["reg:squarederror"], "max_depth": [2], "learning_rate": [0.1]},
        "xgb_fixed": {"n_estimators": 100, "early_stopping_rounds": 10, "n_jobs": 1}, "final_model": "xgboost"}


@pytest.fixture(scope="module")
def simulated(tmp_path_factory):
    """시뮬레이터로 60명·24개월 데이터를 만들어 ``(dataset, features)`` 경로를 반환한다(코드가 없으면 skip)."""
    try:
        import_simulator()
    except Exception as error:  # sklearn이나 시뮬레이터 코드가 없는 경우
        pytest.skip(f"simulator code path unavailable: {error}")
    folder = tmp_path_factory.mktemp("simulator-v5")
    return generate(folder, n_customers=60, months=24)


def test_simulator_outputs_pass_clv_validation_and_ledger_reconciliation(simulated):
    dataset, features = simulated
    panel, orders, reports = prepare_inputs(features, dataset)
    assert all(report.ok for report in reports), [report.errors for report in reports]
    by_name = {report.name: report for report in reports}
    assert by_name["ledger_vs_weekly"].stats["weekly_paid"] == by_name["ledger_vs_weekly"].stats["ledger_paid"]
    manifest = json.loads((dataset / "raw.manifest.json").read_text())["metadata"]
    assert panel.attrs["currency"] == manifest["currency"] == orders.attrs["currency"]
    assert panel.attrs["amount_unit"] == manifest["amount_unit"] == orders.attrs["amount_unit"]
    # 실제 시뮬레이터 출력에도 부분 관측 주와 미관측 주가 있다.
    assert panel["partial_coverage"].any() and (~panel["observed_week"]).any()


def test_simulator_weekly_panel_maps_coupon_columns(simulated):
    """coupons_sent·coupon_actions·net_revenue_minor가 합계 그대로 CLV 열(coupons·coupon_action·결제액)로 옮겨진다."""
    _, features = simulated
    raw = pd.read_parquet(features / "weekly_panel.parquet")
    panel, _, _ = prepare_inputs(features)
    assert int(panel["coupons"].sum()) == int(raw["coupons_sent"].sum())
    assert int(panel["coupon_action"].sum()) == int(raw["coupon_actions"].sum())
    assert int(panel["paid_amount"].sum()) == int(raw["net_revenue_minor"].sum())


def test_clv_labels_from_simulator_match_raw_orders(simulated):
    dataset, features = simulated
    panel, orders, _ = prepare_inputs(features, dataset)
    cutoffs = find_eligible_cutoffs(panel)
    t0 = cutoffs.loc[cutoffs["eligible_customers"].idxmax(), "reference_week"]
    rows = labeled_rows(build_dataset(panel, t0, orders))  # 정답 하나라도 원장과 다르면 여기서 오류
    assert len(rows) > 0


def test_end_to_end_on_simulator_outputs(simulated, tmp_path):
    pytest.importorskip("xgboost")
    dataset, features = simulated
    registry = train(features, dataset, tmp_path / "clv", CLVConfig.from_dict(FAST))
    assert registry["model_status"]["baseline"] == "trained"
    assert registry["model_status"]["xgboost"] == "trained"
    # 실제 시뮬레이터 출력에는 확장 피처 입력(조회·장바구니 열, Feature Store 장바구니, order_items)이 모두 있다.
    assert registry["predictors"] == list(EXTENDED_FEATURES) and registry["skipped_feature_groups"] == []
    # 표본이 작아 BG/NBD + GG는 최소 적합 인원 미달로 failed일 수 있다.
    assert registry["model_status"]["bgnbd_gg"] == "trained" or registry["model_status"]["bgnbd_gg"].startswith("failed")
    predictions = predict(features, dataset, tmp_path / "clv")
    experiment = pd.read_parquet(features / "experiment_log.parquet")
    as_of = pd.Timestamp(experiment["as_of_at"].iloc[0]).tz_convert("Asia/Seoul").isoformat()
    assert predictions["reference_week"].eq(as_of).all()
    path = write_predictions(predictions, tmp_path / "results" / "clv_predictions.csv")
    loaded = load_clv_predictions(path)
    assert set(loaded["customer_id"]) <= set(experiment["customer_id"])
    assert loaded["is_high_value_customer"].sum() == int(-(-len(loaded) * 2 // 10))  # ceil(0.2·N)


def test_strategy_batch_covers_the_simulator_feature_store(simulated, tmp_path):
    """실제 시뮬레이터 Feature Store의 모든 (고객, as_of_at) 키를 그대로 덮고, 원천 raw SQLite 체크섬을 두 입력과 대조한다."""
    pytest.importorskip("xgboost")
    dataset, features = simulated
    train(features, dataset, tmp_path / "clv", CLVConfig.from_dict(FAST))
    # 같은 데이터셋이므로 학습 고객이 섞여 기본 설정에서는 거절하고, 개발용 허용 시에만 만든다.
    with pytest.raises(ValueError, match="never saw"):
        predict_for_strategy(features, ledger=dataset, model_dir=tmp_path / "clv")
    result = predict_for_strategy(features, ledger=dataset, model_dir=tmp_path / "clv", allow_training_customers=True)
    store = pd.read_parquet(features / "feature_store.parquet")
    keys = ["dataset_id", "customer_id", "as_of_at", "snapshot_id", "reference_week", "raw_database_sha256"]
    pd.testing.assert_frame_equal(result.frame[keys], store[keys].astype({"as_of_at": "datetime64[ns, UTC]"}))
    assert result.frame["prediction_end_at"].eq(result.frame["as_of_at"] + pd.Timedelta(weeks=52)).all()
    assert result.producer_metadata["inputs"]["raw_database_sha256_verified_by"] == ["weekly_manifest", "ledger_manifest"]


def test_strategy_batch_refuses_training_customers_regenerated_under_another_dataset_id(simulated, tmp_path):
    """같은 seed·시뮬레이터로 고객 수만 바꿔 다시 만들면 dataset_id는 달라도 학습 고객 이력이 그대로라 거절한다.

    시뮬레이터를 다른 경로에 받아 만들어도(설정 해시가 달라짐) 똑같이 거절한다.
    """
    pytest.importorskip("xgboost")
    dataset, features = simulated
    train(features, dataset, tmp_path / "clv", CLVConfig.from_dict(FAST))
    other_dataset, other_features = generate(tmp_path / "regenerated", n_customers=40, months=24,
                                             config=other_checkout_config(tmp_path / "other-checkout"))
    assert (pd.read_parquet(other_features / "feature_store.parquet")["dataset_id"].iloc[0]
            != pd.read_parquet(features / "feature_store.parquet")["dataset_id"].iloc[0])
    with pytest.raises(ValueError, match="same seed and simulator code"):
        predict_for_strategy(other_features, ledger=other_dataset, model_dir=tmp_path / "clv")
    result = predict_for_strategy(other_features, ledger=other_dataset, model_dir=tmp_path / "clv",
                                  allow_training_customers=True)
    assert result.producer_metadata["training_overlap"]["regenerated_training_data"]
    warnings = result.producer_metadata["warnings"]
    assert sum("same seed" in text for text in warnings) == 1  # 같은 내용을 두 번 경고하지 않는다
    assert not any("simulator build" in text for text in warnings)  # 경로만 다른 같은 시뮬레이터다


def test_training_data_regenerated_from_another_checkout_path_keeps_its_roles(simulated, tmp_path):
    """학습 데이터를 다른 경로의 시뮬레이터로 똑같이 다시 만들면 dataset_id만 달라진다. raw SQLite 체크섬이 같으므로
    학습 데이터셋으로 보고 고객 역할을 그대로 붙인다. seed가 다른 데이터는 경로가 달라도 경고 없이 받는다."""
    pytest.importorskip("xgboost")
    dataset, features = simulated
    train(features, dataset, tmp_path / "clv", CLVConfig.from_dict(FAST))
    config = other_checkout_config(tmp_path / "other-checkout")
    same_dataset, same_features = generate(tmp_path / "same", n_customers=60, months=24, config=config)
    store, original = (pd.read_parquet(path / "feature_store.parquet") for path in (same_features, features))
    assert store["raw_database_sha256"].iloc[0] == original["raw_database_sha256"].iloc[0]
    assert store["dataset_id"].iloc[0] != original["dataset_id"].iloc[0]
    with pytest.raises(ValueError, match="never saw"):
        predict_for_strategy(same_features, ledger=same_dataset, model_dir=tmp_path / "clv")
    result = predict_for_strategy(same_features, ledger=same_dataset, model_dir=tmp_path / "clv",
                                  allow_training_customers=True)
    overlap = result.producer_metadata["training_overlap"]
    splits = pd.read_csv(tmp_path / "clv" / "splits.csv", dtype={"customer_id": str}).set_index("customer_id")["split"]
    assert result.audit["clv_training_role"].tolist() == store["customer_id"].map(splits).fillna("unused").tolist()
    assert overlap["same_dataset"] and overlap["roles"]["train"] > 0 and not overlap["regenerated_training_data"]
    assert not any("simulator build" in text or "same simulator seed" in text
                   for text in result.producer_metadata["warnings"])

    unseen_dataset, unseen_features = generate(tmp_path / "unseen", n_customers=40, months=24, seed=18, config=config)
    unseen = predict_for_strategy(unseen_features, ledger=unseen_dataset, model_dir=tmp_path / "clv")
    assert unseen.audit["clv_training_role"].eq("unused").all()
    assert not any("simulator build" in text or "seed" in text for text in unseen.producer_metadata["warnings"])


def test_extended_bundle_refuses_inputs_without_its_predictors(simulated, tmp_path):
    """확장 피처로 학습한 번들은 Feature Store 장바구니가 없는 입력으로 조용히 예측하지 않는다. base는 17개만 쓴다."""
    pytest.importorskip("xgboost")
    dataset, features = simulated
    train(features, dataset, tmp_path / "clv", CLVConfig.from_dict(FAST))
    bare = tmp_path / "features-without-store"
    bare.mkdir()
    for name in ("weekly_panel.parquet", "manifest.json"):
        shutil.copy(features / name, bare / name)
    with pytest.raises(ValueError, match="cart_qty_current"):
        predict(bare, dataset, tmp_path / "clv", model="xgboost")
    with pytest.raises(ValueError, match="need the order ledger"):
        predict(features, None, tmp_path / "clv", model="xgboost")
    # Feature Store에 없는 고객은 장바구니 상태가 결측이다. 학습에 없던 값이라 그 고객을 예측하지 않는다.
    partial = tmp_path / "features-partial-store"
    partial.mkdir()
    for name in ("weekly_panel.parquet", "manifest.json"):
        shutil.copy(features / name, partial / name)
    pd.read_parquet(features / "feature_store.parquet").iloc[1:].to_parquet(partial / "feature_store.parquet")
    with pytest.raises(ValueError, match="1 customers have no cart snapshot"):
        predict(partial, dataset, tmp_path / "clv", model="xgboost", verify_checksum=False)
    base = train(features, dataset, tmp_path / "clv-base", CLVConfig.from_dict({**FAST, "feature_set": "base"}))
    assert base["predictors"] == list(PREDICTOR_FEATURES) and base["skipped_feature_groups"] == []
    assert len(predict(bare, dataset, tmp_path / "clv-base")) > 0


def test_packaged_bundle_holds_only_checksummed_files_and_predicts(simulated, tmp_path):
    """패키징한 번들은 체크섬 대상·모델 카드·보고서만 담고 바로 예측한다. 있는 디렉터리, 바뀐 번들, 학습 데이터가 아닌
    출처는 거부하고, 중간에 실패하면 임시 디렉터리를 남기지 않는다."""
    pytest.importorskip("xgboost")
    from clv.bundle import read_model_card
    from clv.pipeline import evaluate
    from clv.scripts.package_bundle import main as package

    dataset, features = simulated
    source = tmp_path / "clv"
    train(features, dataset, source, CLVConfig.from_dict(FAST))
    holdout = tmp_path / "evaluate.json"
    evaluate(features, dataset, source, population="all", output=holdout)
    compare = tmp_path / "compare.json"
    compare.write_text(json.dumps({"clv_52w": {"new:xgboost - old:xgboost": {
        "mae_diff": -12.5, "mae_diff_ci95": [-20.0, -5.0], "rmse_diff": -3.0, "rmse_diff_ci95": [-9.0, 2.0]}}}))
    run = tmp_path / "run"
    (run / "features").mkdir(parents=True)
    shutil.copy(features / "manifest.json", run / "features" / "manifest.json")
    (run / "validate.json").write_text('{"valid": true}')
    artifacts = tmp_path / "artifacts"
    artifacts.mkdir()
    target = artifacts / "candidate"
    package([str(source), str(target), "--simulator-commit", "abc1234def", "--data", f"학습={run}",
             "--holdout-eval", str(holdout), "--base-eval", str(holdout), "--compare", str(compare)])
    card = read_model_card(target)
    files = {path.relative_to(target).as_posix() for path in target.rglob("*") if path.is_file()}
    verification = {f"reports/verification/{name}" for name in (
        "data.json", "evaluate_holdout.json", "evaluate_base_holdout.json", "compare_base_vs_bundle_holdout.json")}
    assert files == {*card["files_sha256"], "model_card.json", "reports/evaluation.json", "README.md", *verification}
    sources = json.loads((target / "reports/verification/data.json").read_text())
    assert sources["runs"]["학습"]["valid"] is True and sources["simulator_commit"] == "abc1234def"
    readme = (target / "README.md").read_text()
    assert "`abc1234`" in readme and "| 기본 피처 번들 | `xgboost` |" in readme
    assert "| `new:xgboost - old:xgboost` | -12 | [-20, -5] | -3 | [-9, 2] |" in readme
    assert predict(features, dataset, target).equals(predict(features, dataset, source))

    with pytest.raises(FileExistsError, match="never overwritten"):
        package([str(source), str(target)])
    other = tmp_path / "other-run"
    (other / "features").mkdir(parents=True)
    manifest = json.loads((features / "manifest.json").read_text())
    (other / "features" / "manifest.json").write_text(json.dumps({**manifest, "raw_database_sha256": "f" * 64}))
    with pytest.raises(ValueError, match="training data"):
        package([str(source), str(artifacts / "wrong-data"), "--data", f"학습={other}"])
    with pytest.raises(FileNotFoundError):  # 모델 파일을 복사한 뒤 실패
        package([str(source), str(artifacts / "missing-report"), "--compare", str(tmp_path / "absent.json")])
    (source / "splits.csv").write_text("changed")
    with pytest.raises(ValueError, match="changed after training"):
        package([str(source), str(artifacts / "changed")])
    assert sorted(path.name for path in artifacts.iterdir()) == ["candidate"]  # 실패한 임시 디렉터리를 남기지 않는다


@pytest.mark.parametrize("name, final_model", [(None, "xgboost_two_part"),
                                               ("population-104w-n20000-seed42-none-37cc4f0", "xgboost")],
                         ids=["handoff", "previous-handoff"])
def test_handoff_bundle_serves_strategy_batches_on_simulator_outputs(simulated, name, final_model):
    """전달 번들과 이전 전달 번들(확장 피처 38개, Control-only)이 현재 시뮬레이터 출력으로 52주·4주 batch를 같은 행에 낸다."""
    pytest.importorskip("xgboost")
    from clv.api import HANDOFF_BUNDLE, load_model

    dataset, features = simulated
    bundle = HANDOFF_BUNDLE if name is None else HANDOFF_BUNDLE.parent / name
    model = load_model(bundle)
    assert model.name == final_model and model.policy_condition == "control_no_coupon"
    assert model.registry["predictors"] == list(EXTENDED_FEATURES) and model.gross_4w_status == "trained"
    result = predict_for_strategy(features, ledger=dataset, model_dir=bundle, require_gross_4w=True,
                                  require_control_only=True)
    assert len(result.frame) == len(pd.read_parquet(features / "feature_store.parquet"))
    assert result.frame["predicted_clv_12m"].ge(0).all()
    assert result.gross_4w["predicted_gross_4w_if_purchase"].notna().all()
