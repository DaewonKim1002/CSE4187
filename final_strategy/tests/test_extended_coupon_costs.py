from decimal import Decimal

import numpy as np
import pandas as pd
import pytest

from final_strategy.extended_coupon_costs import (
    KEYS, PUBLIC_FEATURES, VERSION, _history_features, _matrix,
    fit_extended_costs, load_frozen_extended_costs,
)
from final_strategy.tests.test_customer_coupon_costs import _cohort, _origin
from final_strategy.validation import InputValidationError


def _expanded(name):
    rows = _cohort(name)
    for col in PUBLIC_FEATURES:
        rows[col] = np.arange(len(rows)) % 11 + 1.0
    rows["purchase_count_8w"] = rows.purchase_count_4w * 2
    rows["purchase_count_13w"] = rows.purchase_count_4w * 3
    rows["mean_net_order_value_13w"] = rows.mean_net_order_value_4w * 13
    rows["net_spend_13w"] = rows.mean_net_order_value_13w * rows.purchase_count_13w
    rows.loc[rows.purchase_count_4w.eq(0), "mean_net_order_value_4w"] = np.nan
    return rows


def test_complete_pre_cutoff_panel_and_parity():
    data = _cohort("fit").iloc[:2][KEYS].copy().assign(
        session_count_4w=8, purchase_count_4w=4, net_spend_4w=120)
    weekly = pd.concat([data[KEYS].assign(reference_week=data.as_of_at-pd.Timedelta(weeks=week),
                                         sessions=2, purchases=1, net_revenue_minor=30)
                        for week in range(1, 14)], ignore_index=True)
    extended = _history_features(data, weekly)
    assert extended.purchase_count_8w.tolist() == [8, 8]
    assert extended.purchase_count_13w.tolist() == [13, 13]
    assert extended.mean_net_order_value_13w.tolist() == [30, 30]
    lookahead = weekly.copy()
    lookahead.loc[0, "reference_week"] = lookahead.as_of_at.iloc[0]
    with pytest.raises(InputValidationError, match="pre-cutoff"):
        _history_features(data, lookahead)
    with pytest.raises(InputValidationError, match="incomplete"):
        _history_features(data, weekly.iloc[1:])
    with pytest.raises(InputValidationError, match="purchase_count_4w"):
        _history_features(data.assign(purchase_count_4w=6), weekly)


def test_missing_feature_handling_uses_fitted_fill_only():
    original = pd.DataFrame({"a": [None, 4.0, 9.0]})
    matrix, fill = _matrix(original, ["a"])
    assert matrix[:, 1].tolist() == [1, 0, 0]
    target, keep = _matrix(pd.DataFrame({"a": [None, 99.0]}), ["a"], fill)
    assert keep == fill
    assert target[0, 0] == matrix[0, 0]
    with pytest.raises(InputValidationError, match="unsigned"):
        _matrix(pd.DataFrame({"a": [-1.0]}), ["a"])


def test_fit_extended_artifacts_restore_and_keep_v2_metadata_distinct():
    fit, evaluation = _expanded("fit"), _expanded("eval")
    origin = {key: value.isoformat() if isinstance(value, pd.Timestamp) else value
              for key, value in _origin(fit).items()}
    models, folds = fit_extended_costs(fit, origin, frozen_at=origin["observation_end"])
    assert {key: len(value) for key, value in folds.items()} == {"extended_linear": 2, "extended_xgboost": 2}
    for artifact in models.values():
        record = artifact.to_dict()
        model = load_frozen_extended_costs(record, expected_sha256=record["sha256"])
        table, meta = model.predict(evaluation, _origin(evaluation))
        assert meta.definition_id == VERSION and meta.decimal_places == 6
        assert table.expected_cost.map(lambda amt: isinstance(amt, Decimal) and amt >= 0).all()
        assert table.source_id.eq(record["sha256"]).all()
        assert model.document["features"]["usage"] != model.document["features"]["discount"]
        assert model.document["cv_selection"]["folds"][0]["overall"]["conditional_discount_rmse"] > 0
        assert model.predict(evaluation, _origin(evaluation))[0].equals(table)
        with pytest.raises(InputValidationError, match="seal"):
            load_frozen_extended_costs(record, expected_sha256="wrong")
