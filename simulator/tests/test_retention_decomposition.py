"""Synthetic checks of the frozen receipt, time-window and estimation contracts."""
import csv
import hashlib

import numpy as np
import pandas as pd
import pytest

from analysis.uplift import retention_decomposition as decomposition
from analysis.uplift import tianchi_events
from analysis.uplift.p1_transport import FEATURES


ANCHOR = pd.Timestamp("2016-02-07", tz="UTC")


def _uid(lower=0, upper=153):
    return next(str(uid) for uid in range(10000)
                if lower <= hashlib.sha256(f"193:{uid}".encode()).digest()[0] < upper)


def _bridge():
    return {"features": list(FEATURES), "center": [0.] * 13, "scale": [1.] * 13,
            "roles": ["P1", "P0", "P3", "P2"],
            "centroids": [[0.] * 13, [.1] * 13, [.2] * 13, [.3] * 13],
            "radii": [10.] * 4, "role_priors": [.1, .2, .3, .4]}


def _record(uid, action, date=None, received=None, coupon=None):
    return {"User_id": uid, "Merchant_id": 1, "Action": action,
            "Coupon_id": coupon if coupon is not None else "null",
            "Discount_rate": "null", "Date_received": received or "null",
            "Date": date or "null"}


def _date(offset):
    return (ANCHOR + pd.Timedelta(days=offset)).strftime("%Y%m%d")


def _read(tmp_path, records, chunksize=2):
    path = tmp_path / "online.csv"
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["User_id", "Merchant_id", "Action",
                                                  "Coupon_id", "Discount_rate", "Date_received", "Date"])
        writer.writeheader()
        writer.writerows(records)
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, tianchi_events.read_tianchi_events(path, digest, chunksize=chunksize)


def _rows(tmp_path, behavior, receipts=()):
    uid = _uid()
    records = [_record(uid, action, _date(day)) for day, action in behavior]
    records.extend(_record(uid, 2, received=_date(day), coupon=100 + index)
                   for index, day in enumerate(receipts))
    _, (events, received, _) = _read(tmp_path, records)
    return decomposition.build_rows(events, received, _bridge(), anchors=[ANCHOR])


def test_redeemed_purchase_is_also_receipt_at_received_date_and_null_is_missing(tmp_path):
    train, holdout, failed_fold = _uid(), _uid(153, 205), _uid(205, 256)
    records = [
        _record(train, 1, "20160209", "20160207", "123"),
        _record(train, 2, received="20160207", coupon="124"),
        _record(train, 0, "20160207"),
        _record(train, 1, "20160210"),
        _record(holdout, 1, "20160208", "20160207", "125"),
        _record(failed_fold, 0, "20160207"),
    ]
    path, (events, receipts, _) = _read(tmp_path, records, chunksize=1)
    assert tianchi_events.file_sha256(path) == hashlib.sha256(path.read_bytes()).hexdigest()
    assert tianchi_events.is_train_user(train)
    assert not tianchi_events.is_train_user(holdout)
    assert not tianchi_events.is_train_user(failed_fold)
    assert set(events.user_id) == {train} and set(receipts.user_id) == {train}
    assert len(events) == 3 and len(receipts) == 2
    assert events.action.eq("purchase").sum() == 2
    assert set(events["at"]) == {pd.Timestamp(day, tz="UTC")
                              for day in ["2016-02-07", "2016-02-09", "2016-02-10"]}
    assert receipts["at"].eq(ANCHOR).all()
    assert receipts.redeemed.tolist() == [True, False]
    assert receipts.old_receipt.tolist() == [False, True]
    assert set(receipts.coupon_id.astype(str)) == {"123", "124"}
    assert events["at"].notna().all() and receipts["at"].notna().all()


def test_raw_hash_mismatch_refuses_extraction(tmp_path):
    path, _ = _read(tmp_path, [_record(_uid(), 0, _date(0))])
    with pytest.raises(ValueError, match="(?i)(sha|hash)"):
        tianchi_events.read_tianchi_events(path, "0" * 64, chunksize=1)


def test_holdout_users_are_absent_before_building_outcomes(tmp_path):
    train, holdout = _uid(), _uid(153, 205)
    records = [_record(train, 0, _date(-1)), _record(train, 0, _date(0)),
               _record(holdout, 0, _date(-1)), _record(holdout, 0, _date(0)),
               _record(holdout, 1, _date(1), _date(0), 12)]
    _, (events, receipts, _) = _read(tmp_path, records)
    rows = decomposition.build_rows(events, receipts, _bridge(), anchors=[ANCHOR])
    assert rows.user_id.tolist() == [train]
    assert rows.return_early.tolist() == [0]
    assert rows.purchase_early.tolist() == [0]
    assert rows.treated.tolist() == [0]


@pytest.mark.parametrize("offset,early,late", [
    (0, 0, 0), (1, 1, 0), (28, 1, 0), (29, 0, 0),
    (35, 0, 0), (36, 0, 1), (63, 0, 1), (64, 0, 0),
])
def test_outcome_windows_exclude_anchor_and_obey_inclusive_edges(tmp_path, offset, early, late):
    row = _rows(tmp_path, [(-1, 0), (0, 0), (offset, 1)]).iloc[0]
    assert row.return_early == early and row.purchase_early == early
    assert row.return_late == late and row.purchase_late == late
    assert row.active_days_early == early


@pytest.mark.parametrize("offset,placebo", [(-36, 0), (-35, 1), (-29, 1), (-28, 0)])
def test_pre_placebo_window_is_days_minus35_through_minus29(tmp_path, offset, placebo):
    row = _rows(tmp_path, [(-1, 0), (0, 0), (offset, 0)]).iloc[0]
    assert row.pre_placebo == placebo


@pytest.mark.parametrize("offset,primary,treated,remote_receipt", [
    (-36, True, 0, 0), (-35, False, 0, 1), (-29, False, 0, 1),
    (-28, False, 0, 0), (-1, False, 0, 0), (0, True, 1, 0), (1, True, 0, 0),
])
def test_prior_receipt_restriction_is_strict_past35_days(tmp_path, offset, primary, treated, remote_receipt):
    row = _rows(tmp_path, [(-1, 0), (0, 0)], receipts=[offset]).iloc[0]
    assert bool(row.primary) == primary
    assert row.treated == treated
    assert row.prior_receipts_35d == int(not primary)
    assert row.log_receipts_29_35d == pytest.approx(np.log1p(remote_receipt))
    assert bool(row.old_primary) == primary and row.old_treated == treated
    assert row.further_receipt_early == int(offset == 1)


def test_covariates_use_only_days_minus28_through_minus1(tmp_path):
    behavior = [(-29, 1), (-28, 0), (-28, 0), (-28, 1), (-1, 0),
                (0, 0), *[(0, 1)] * 10, (1, 1)]
    row = _rows(tmp_path, behavior, receipts=[-35, -29, -28, 0, 1]).iloc[0]
    assert row.log_clicks == pytest.approx(np.log1p(3))
    assert row.log_purchases == pytest.approx(np.log1p(1))
    assert row.log_active_days == pytest.approx(np.log1p(2))
    assert row.log_recency == pytest.approx(np.log1p(1))
    assert row.purchase_share == pytest.approx(1 / 4)
    assert row.any_purchase == 1
    assert row.log_receipts_29_35d == pytest.approx(np.log1p(2))


def test_redeemed_receipts_change_current_and_prior_treatment_definitions(tmp_path):
    uid = _uid()
    records = [_record(uid, 0, _date(-1)), _record(uid, 0, _date(0)),
               _record(uid, 1, _date(-34), _date(-35), 12),
               _record(uid, 1, _date(3), _date(0), 13)]
    _, (events, receipts, _) = _read(tmp_path, records)
    row = decomposition.build_rows(events, receipts, _bridge(), anchors=[ANCHOR]).iloc[0]
    assert row.treated == 1 and row.old_treated == 0
    assert row.prior_receipts_35d == 1 and row.old_prior_receipts_35d == 0
    assert not bool(row.primary) and bool(row.old_primary)
    assert row.log_receipts_29_35d == pytest.approx(np.log1p(1))
    assert row.old_log_receipts_29_35d == 0
    assert bool(row.treated_redeemed) and not bool(row.treated_unredeemed)
    assert row.purchase_early == 1


def test_active_days_counts_distinct_days_and_persona_ignores_anchor_and_future(tmp_path):
    baseline = _rows(tmp_path, [(-1, 0), (0, 0)]).iloc[0]
    changed = _rows(tmp_path, [(-1, 0), (0, 0), (0, 1), (1, 0), (1, 1), (28, 0)]).iloc[0]
    assert changed.active_days_early == 2
    for persona in ("P0", "P1", "P2", "P3"):
        assert changed[f"persona_{persona}"] == pytest.approx(baseline[f"persona_{persona}"])


def test_anchor_presence_and_missing_strict_past_history_are_explicit(tmp_path):
    row = _rows(tmp_path, [(0, 0), (1, 1)]).iloc[0]
    assert not bool(row.bridge_supported)
    assert row.log_recency == pytest.approx(np.log1p(28))
    assert row.log_clicks == 0 and row.log_purchases == 0
    with pytest.raises(ValueError, match="no present"):
        _rows(tmp_path, [(-1, 0), (1, 1)])


def test_persona_memberships_follow_frozen_bridge_math_and_p1_purchase_exclusion():
    bridge = _bridge()
    features = np.zeros((3, len(FEATURES)))
    features[1, list(FEATURES).index("purchase_share")] = .2
    features[2, 2] = 1000.
    persona, supported = decomposition.bridge_memberships(bridge, features)
    z = (features - np.asarray(bridge["center"])) / np.asarray(bridge["scale"])
    distance = np.sqrt(np.square(z[:, None] - np.asarray(bridge["centroids"])[None]).mean(axis=2))
    ratio = distance / np.asarray(bridge["radii"])
    expected = np.exp(-.5 * ratio ** 2) * np.asarray(bridge["role_priors"])
    expected[1, 0] = 0
    expected[:2] /= expected[:2].sum(axis=1, keepdims=True)
    np.testing.assert_allclose(persona[:2], expected[:2], rtol=1e-14)
    np.testing.assert_allclose(persona.sum(axis=1), 1.)
    assert persona[1, 0] == 0. and persona[0, 0] > 0.
    assert supported.tolist() == [True, True, False]


def test_bridge_support_does_not_use_ineligible_p1_radius():
    bridge = _bridge()
    bridge["centroids"] = [[0.] * 13, [10.] * 13, [10.] * 13, [10.] * 13]
    bridge["radii"] = [1.] * 4
    features = np.zeros((1, len(FEATURES)))
    features[0, list(FEATURES).index("purchase_share")] = .01
    persona, supported = decomposition.bridge_memberships(bridge, features)
    assert persona[0, 0] == 0. and not bool(supported[0])


def test_overlap_weight_formula():
    treatment = np.array([1, 0, 1, 0])
    propensity = np.array([.1, .2, .8, .9])
    np.testing.assert_allclose(decomposition.overlap_weights(treatment, propensity), [.9, .2, .2, .9])


def test_clustered_bootstrap_draws_users_and_keeps_all_their_anchor_rows():
    user_ids = np.array(["u1", "u1", "u1", "u2", "u3", "u3"])
    unique, inverse = np.unique(user_ids, return_inverse=True)
    rng = np.random.default_rng(107)
    counts = decomposition.cluster_bootstrap_counts(user_ids, rng)
    expected = np.bincount(np.random.default_rng(107).choice(len(unique), len(unique), replace=True),
                           minlength=len(unique))
    np.testing.assert_array_equal(counts, expected)
    assert counts.sum() == len(unique)
    row_multiplicity = counts[inverse]
    for uid in unique:
        assert len(set(row_multiplicity[user_ids == uid])) == 1


def test_bootstrap_contrast_intervals_equal_manual_all_rows_per_user_resampling():
    user_ids = np.array(["u1", "u1", "u1", "u2", "u2", "u3", "u3"])
    a = np.array([1, 0, 0, 1, 0, 1, 0])
    weights = np.array([.2, .3, .5, .7, .4, .6, .8])
    rows = pd.DataFrame({"user_id": user_ids,
                         "return_early": [1, 0, 0, 0, 1, 1, 0],
                         "return_late": [0, 1, 0, 1, 0, 0, 1],
                         "purchase_early": [0, 0, 0, 0, 1, 1, 0],
                         "purchase_late": [0, 1, 0, 0, 0, 0, 1],
                         "active_days_early": [3, 0, 0, 0, 2, 4, 0],
                         "pre_placebo": [1, 1, 0, 1, 0, 0, 1],
                         "further_receipt_early": [1, 0, 0, 0, 1, 0, 1],
                         "treated_redeemed": [1, 0, 0, 0, 0, 1, 0],
                         "treated_unredeemed": [0, 0, 0, 1, 0, 0, 0]})
    memberships = np.array([[.1, .2, .3, .4], [.2, .3, .1, .4], [.4, .1, .2, .3],
                            [.1, .4, .2, .3], [.2, .2, .3, .3], [.3, .2, .1, .4],
                            [.2, .1, .3, .4]])
    for index, persona in enumerate(decomposition.PERSONAS):
        rows[f"persona_{persona}"] = memberships[:, index]
    methods = {"overlap": (a, weights), "unweighted": (a, np.ones(len(a)))}
    actual = decomposition._bootstrap_contrasts(rows, methods, np.random.default_rng(107), repeats=20)
    unique, inverse = np.unique(user_ids, return_inverse=True)
    manual_rng = np.random.default_rng(107)
    multiplicities = [np.bincount(manual_rng.integers(len(unique), size=len(unique)),
                                  minlength=len(unique))[inverse] for _ in range(20)]
    metrics = (*decomposition.OUTCOMES, "further_receipt_early", "treated_redeemed", "treated_unredeemed")
    values = rows[list(metrics)].to_numpy(float)
    for method, (_, weight) in methods.items():
        for persona in ("pooled", *decomposition.PERSONAS):
            membership = np.ones(len(rows)) if persona == "pooled" else rows[f"persona_{persona}"].to_numpy()
            w = weight * membership
            def contrast(multiplier):
                sample_weight = w * multiplier
                treated = np.average(values[a == 1], weights=sample_weight[a == 1], axis=0)
                control = np.average(values[a == 0], weights=sample_weight[a == 0], axis=0)
                return treated - control
            point = contrast(np.ones(len(rows)))
            draws = np.array([contrast(multiplier) for multiplier in multiplicities])
            contrasts = actual[method]["groups"][persona]["contrasts"]
            for index, metric in enumerate(metrics):
                assert contrasts[metric]["estimate"] == pytest.approx(point[index])
                np.testing.assert_allclose(contrasts[metric]["ci95"], np.quantile(draws[:, index], [.025, .975]))
                assert contrasts[metric]["bootstrap_valid"] == 20
            for outcome in ("return", "purchase"):
                early, late = metrics.index(outcome + "_early"), metrics.index(outcome + "_late")
                did = contrasts["DiD_" + outcome]
                assert did["estimate"] == pytest.approx(point[early] - point[late])
                np.testing.assert_allclose(did["ci95"], np.quantile(draws[:, early] - draws[:, late], [.025, .975]))


def test_matching_obeys_anchor_purchase_strata_caliper_and_no_replacement():
    from scipy.special import expit
    logits = np.array([.10, .12, .11, .20, .21, .30, .31, 10., .09, 10.001])
    a = np.array([1, 0, 0, 1, 0, 1, 0, 1, 1, 0])
    rows = pd.DataFrame({"treated": a, "anchor": ["A", "A", "A", "B", "B", "A", "A", "A", "A", "B"],
                         "any_purchase": [0, 0, 0, 0, 0, 1, 1, 0, 0, 1]})
    pairs, caliper = decomposition.match_propensity(rows, expit(logits))
    assert set(map(tuple, pairs)) == {(8, 2), (0, 1), (3, 4), (5, 6)}
    assert len(set(pairs[:, 1])) == len(pairs)
    assert np.all(a[pairs[:, 0]] == 1) and np.all(a[pairs[:, 1]] == 0)
    assert np.all(rows.anchor.to_numpy()[pairs[:, 0]] == rows.anchor.to_numpy()[pairs[:, 1]])
    assert np.all(rows.any_purchase.to_numpy()[pairs[:, 0]] == rows.any_purchase.to_numpy()[pairs[:, 1]])
    assert np.all(np.abs(logits[pairs[:, 0]] - logits[pairs[:, 1]]) <= caliper)


def test_propensity_uses_frozen_covariates_and_anchors_without_outcomes():
    rng = np.random.default_rng(10)
    rows = pd.DataFrame(rng.normal(size=(60, len(decomposition.COVARIATES))), columns=decomposition.COVARIATES)
    rows["treated"] = np.tile([0, 1], 30)
    rows["anchor"] = np.repeat([ANCHOR, ANCHOR + pd.Timedelta(weeks=1)], 30)
    rows["log_receipts_29_35d"] = 0.
    for metric in decomposition.OUTCOMES:
        rows[metric] = rng.integers(0, 2, len(rows))
    original, metadata = decomposition.fit_propensity(rows)
    changed = rows.copy()
    changed[list(decomposition.OUTCOMES)] = 1000.
    repeated, _ = decomposition.fit_propensity(changed)
    np.testing.assert_array_equal(original, repeated)
    assert np.isfinite(original).all() and ((original > 0) & (original < 1)).all()
    assert len(metadata["coefficients"]) == len(decomposition.COVARIATES) + 1
    assert metadata["C"] == 1.


def test_smd_keeps_preweight_denominator_and_includes_pre_placebo():
    values = np.array([0., 2., 1., 3.])
    rows = pd.DataFrame({name: values for name in decomposition.COVARIATES})
    rows["treated"] = [1, 1, 0, 0]
    rows["anchor"] = ANCHOR
    rows["pre_placebo"] = [0, 1, 0, 1]
    rows["log_receipts_29_35d"] = 0.
    weights = np.array([1., 2., 3., 4.])
    result = decomposition.standardized_differences(rows, weights)
    assert result["smd_before"]["log_clicks"] == pytest.approx(-1.)
    assert result["smd_after"]["log_clicks"] == pytest.approx(4 / 3 - 15 / 7)
    assert result["smd_before"]["pre_placebo"] == 0.
    assert result["smd_after"]["pre_placebo"] == pytest.approx((2 / 3 - 4 / 7) / .5)
    assert result["smd_after"]["log_receipts_29_35d"] == 0.


def test_difference_in_differences_subtracts_late_contrast():
    assert decomposition.difference_in_differences(.12, .07) == pytest.approx(.05)
    assert decomposition.difference_in_differences(-.01, .02) == pytest.approx(-.03)


def test_holdout_bootstrap_se_is_sample_sd_and_default_report_is_unchanged():
    draws = np.array([-.1, .0, .2, np.nan])
    original = decomposition._interval(.05, draws)
    holdout = decomposition._interval(.05, draws, include_se=True)
    assert 'bootstrap_se' not in original
    assert holdout.pop('bootstrap_se') == pytest.approx(np.std(draws[:3], ddof=1))
    assert holdout == original


def test_all_twelve_frozen_weekly_anchors_are_exact():
    expected = pd.date_range("2016-02-07", "2016-04-24", freq="W-SUN", tz="UTC")
    assert list(decomposition.ANCHORS) == list(expected)
    assert len(decomposition.ANCHORS) == 12


def test_amended_unit_counts_receipt_only_visit_as_treated_and_original_excludes_it(tmp_path):
    receipt_only, visitor = [str(uid) for uid in range(10000)
                             if hashlib.sha256(f"193:{uid}".encode()).digest()[0] < 153][:2]
    records = [_record(receipt_only, 0, _date(-3)), _record(receipt_only, 2, received=_date(0), coupon=7),
               _record(visitor, 0, _date(-2)), _record(visitor, 0, _date(0))]
    _, (events, receipts, _) = _read(tmp_path, records)
    amended = decomposition.build_rows(events, receipts, _bridge(), anchors=[ANCHOR], unit="amended")
    original = decomposition.build_rows(events, receipts, _bridge(), anchors=[ANCHOR])
    by_user = amended.set_index("user_id")
    assert by_user.loc[str(receipt_only), "treated"] == 1 and by_user.loc[str(visitor), "treated"] == 0
    assert str(receipt_only) not in set(original.user_id.astype(str))
    assert set(original.user_id.astype(str)) == {str(visitor)}
    with pytest.raises(ValueError, match="unit"):
        decomposition.build_rows(events, receipts, _bridge(), anchors=[ANCHOR], unit="other")
