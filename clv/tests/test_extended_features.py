"""확장 예측 변수(activity, cart_state, basket, long_history): 계산값, t0 이후 미사용, 입력이 없을 때의 처리."""
import numpy as np
import pandas as pd
import pytest

from clv.adapter import adapt_orders, adapt_weekly, attach_cart_state, load_weekly
from clv.config import CLVConfig
from clv.dataset import complete_grid
from clv.features import build_features, select_predictors
from clv.schema import (
    ACTIVITY_FEATURES, BASKET_FEATURES, CART_STATE_FEATURES, EXTENDED_FEATURES, LONG_HISTORY_FEATURES,
    PREDICTOR_FEATURES, check_predictors,
)

from .conftest import clv_rows

START = "2024-03-04"
T0 = pd.Timestamp(START, tz="Asia/Seoul") + pd.Timedelta(weeks=14)


def _weekly():
    """고객 a: 0~15주 활동, 12주차(t0 - 2주) 미관측. 고객 b: 활동·주문 없음. t0 = 14주차 시작."""
    weeks = {"a": [(1, 0, 0, 0)] * 16, "b": [(1, 0, 0, 0)] * 16}
    weeks["a"][12] = None
    frame = clv_rows(weeks, start=START)
    frame["views"] = np.where(frame["customer_id"].eq("a"), 1, 0)
    frame["cart_adds"] = np.where(frame["customer_id"].eq("a"), 2, 0)
    frame["cart_removes"] = np.where(frame["customer_id"].eq("a"), 1, 0)
    # t0 이후 주에 큰 값을 넣어도 피처에 섞이면 안 된다.
    after = frame["week"].ge(T0)
    frame.loc[after, ["views", "cart_adds", "cart_removes"]] = 1000
    return frame


def _orders():
    rows = [("o1", "a", T0 - pd.Timedelta(days=1), 300, 3, 300, ("p1", "p2")),
            ("o2", "a", T0 - pd.Timedelta(weeks=8), 500, 1, 500, ("p1",)),
            ("o3", "a", T0 - pd.Timedelta(weeks=30), 200, 2, 200, ("p3",)),
            ("o4", "a", T0 + pd.Timedelta(days=1), 99999, 100, 99999, ("p9",)),
            ("o5", "a", T0 - pd.Timedelta(weeks=60), 70, 7, 70, ("p8",))]
    frame = pd.DataFrame(rows, columns=["order_id", "customer_id", "order_at", "gross_amount", "units", "item_value",
                                        "products"])
    frame = frame.assign(discount_amount=0, paid_amount=frame["gross_amount"])
    return adapt_orders(frame, currency="SOURCE_UNSPECIFIED", amount_unit="0.01")


def test_activity_and_ledger_features_use_only_observed_weeks_and_orders_before_t0():
    features = build_features(complete_grid(adapt_weekly(_weekly())), T0, _orders())
    a, b = features.loc["a"], features.loc["b"]
    # 13주 입력 중 12주차 미관측(최근 4주에도 포함)이므로 a는 관측 12주·최근 3주만 센다.
    assert (a["views_13w"], a["views_4w"]) == (12, 3)
    assert (a["cart_adds_13w"], a["cart_adds_4w"], a["cart_removes_13w"], a["cart_removes_4w"]) == (24, 6, 12, 3)
    assert a["net_cart_13w"] == 12
    # 원장: 4주(o1), 13주(o1, o2), 52주(o1, o2, o3). t0 이후 o4와 52주 밖 o5는 쓰지 않는다.
    assert (a["purchased_qty_4w"], a["mean_basket_qty_4w"], a["unique_products_4w"]) == (3, 3, 2)
    assert (a["purchased_qty_13w"], a["mean_basket_qty_13w"], a["unique_products_13w"]) == (4, 2, 2)
    assert a["mean_unit_price_13w"] == pytest.approx(800 / 4)
    assert (a["purchase_count_52w"], a["mean_basket_qty_52w"]) == (3, 2)
    assert a["avg_gross_per_purchase_52w"] == pytest.approx(1000 / 3)
    assert a["mean_unit_price_52w"] == pytest.approx(1000 / 6)
    # 주문이 없는 고객: 횟수·수량은 0, 평균은 정의되지 않으므로 NaN
    assert b["purchase_count_52w"] == 0 and b["purchased_qty_13w"] == 0 and b["unique_products_13w"] == 0
    assert np.isnan(b["mean_basket_qty_13w"]) and np.isnan(b["avg_gross_per_purchase_52w"])
    assert not set(CART_STATE_FEATURES) & set(features)  # 장바구니 스냅숏이 없으면 묶음을 만들지 않는다
    assert list(features.columns[:len(PREDICTOR_FEATURES)]) == list(PREDICTOR_FEATURES)


def test_missing_inputs_leave_out_whole_groups():
    plain = clv_rows({"a": [(1, 1, 100, 0)] * 16}, start=START)
    features = build_features(complete_grid(adapt_weekly(plain)), T0)
    assert [name for name in EXTENDED_FEATURES if name in features] == list(PREDICTOR_FEATURES)
    assert select_predictors("extended", features.columns) == (
        list(PREDICTOR_FEATURES), ["activity", "cart_state", "basket", "long_history"])
    full = list(PREDICTOR_FEATURES) + list(ACTIVITY_FEATURES) + list(BASKET_FEATURES) + list(LONG_HISTORY_FEATURES)
    chosen, skipped = select_predictors("extended", full)
    assert skipped == ["cart_state"] and chosen == [name for name in EXTENDED_FEATURES if name in full]
    assert select_predictors("base", EXTENDED_FEATURES) == (list(PREDICTOR_FEATURES), [])
    with pytest.raises(ValueError, match="feature_set"):
        select_predictors("everything", EXTENDED_FEATURES)
    with pytest.raises(ValueError, match="feature_set"):
        CLVConfig(feature_set="everything")
    assert CLVConfig().feature_set == "extended" and CLVConfig.from_registry({}).feature_set == "base"
    check_predictors(EXTENDED_FEATURES)


def _store(as_of, quantity=(4.0, 0.0), digest=None):
    return pd.DataFrame({"customer_id": ["a", "b"], "as_of_at": [as_of.tz_convert("UTC")] * 2,
                         "raw_database_sha256": [digest] * 2, "cart_qty_current": list(quantity),
                         "cart_sku_current": [2.0, 0.0], "cart_gross_value_current": [900.0, 0.0]})


def test_cart_state_comes_from_the_feature_store_snapshot_at_t0_only(tmp_path):
    _weekly().to_parquet(tmp_path / "weekly_panel.parquet", index=False)
    _store(T0).to_parquet(tmp_path / "feature_store.parquet", index=False)
    panel = complete_grid(load_weekly(tmp_path))
    assert panel.attrs["cart_state_as_of"] == [T0.isoformat()]
    features = build_features(panel, T0)
    assert features.loc["a", "cart_qty_current"] == 4 and features.loc["a", "cart_gross_value_current"] == 900
    assert features.loc["b", "cart_sku_current"] == 0
    # 다른 기준시점에는 그 시각의 장바구니 상태를 모르므로 묶음을 만들지 않는다. 이전 시점에 t0 스냅숏이 새면 누수다.
    for other in (T0 + pd.Timedelta(weeks=1), T0 - pd.Timedelta(weeks=1)):
        assert not set(CART_STATE_FEATURES) & set(build_features(panel, other))


def test_ledger_without_product_lists_is_rejected():
    """CSV처럼 주문별 상품 목록을 담지 못한 원장은 상품 종류 수를 0으로 두지 않고 거절한다."""
    frame = pd.DataFrame({"order_id": ["o1"], "customer_id": ["a"], "order_at": [T0 - pd.Timedelta(days=1)],
                          "gross_amount": [300], "discount_amount": [0], "paid_amount": [300], "units": [3],
                          "item_value": [300], "products": ["('p1', 'p2')"]})
    with pytest.raises(ValueError, match="list of product IDs"):
        adapt_orders(frame, currency="SOURCE_UNSPECIFIED", amount_unit="0.01")


def test_cart_state_from_another_raw_database_is_rejected(tmp_path):
    panel = adapt_weekly(_weekly())
    panel.attrs["raw_database_sha256"] = "aaa"
    _store(T0, digest="bbb").to_parquet(tmp_path / "feature_store.parquet", index=False)
    with pytest.raises(ValueError, match="different raw database"):
        attach_cart_state(panel, tmp_path / "feature_store.parquet", verify_checksum=False)
