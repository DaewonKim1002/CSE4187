"""Public cohort names must not change the internal customer's seeded behavior."""
import argparse
import copy
import hashlib
import json
from pathlib import Path
import re

import pandas as pd
import pytest

from simulate.v4 import cli
from simulate.v4.configuration import POPULATION_CONFIG, load_config
from simulate.v4.data.weekly import build_experiment_log, build_weekly_panel
from simulate.v4.irl.fit_shopping import fit_shopping, load_source
from simulate.v4.simulator import EcommerceSimulator
from simulate.v4.simulator.coupon_assignment import validate_coupon_assignments
from simulate.v4.simulator.coupon_response import sample_coupon_response
from simulate.v4.simulator.customer_ids import relabel_customer_ids
from simulate.v4.simulator.raw_store import RAW_COLUMNS, load_raw_dataset
from simulate.v4.storage import materialize_features
from simulate.v4.validation import audit_coupon_responses, audit_sidecars, validate_directory


PREFIX = "COST-FIT"
INTERNAL_ID = re.compile(r"(?<![A-Z0-9])U\d{7,}(?!\d)")


@pytest.fixture(scope="module")
def prefix_config(tmp_path_factory):
    folder = tmp_path_factory.mktemp("customer-id-prefix")
    source = folder / "source"
    source.mkdir()
    rows = []
    sequence = [("view", "A"), ("cart", "A"), ("cart", "A"), ("remove_from_cart", "A"),
                ("view", "B"), ("cart", "B"), ("purchase", "B"), ("purchase", "A"), ("view", "A")]
    for user in range(0, 400, 20):
        for session, day in enumerate(("2020-01-01", "2020-01-03", "2020-02-15")):
            for step, (kind, product) in enumerate(sequence):
                at = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=user // 20, seconds=step * 5)
                rows.append(dict(event_time=at.isoformat(), event_type=kind, product_id=product,
                                 category_id=f"category-{product}", category_code="", brand="",
                                 price="1.05" if product == "A" else "2.50", user_id=str(user),
                                 user_session=f"{user}:{session}"))
    pd.DataFrame(rows).to_csv(source / "2020-01.csv", index=False)
    observed, provenance = load_source(source, sample_modulus=20)
    model = fit_shopping(observed, provenance)
    model_path = folder / "shopping.json"
    model_path.write_text(json.dumps(model, allow_nan=False))
    config = load_config(Path(__file__).parents[1] / "src/simulate/v4/config/simulator.yaml")
    config["churn"]["target_rate"] = .2
    config["source_simulation"].update(model_path=str(model_path), retention_mode="target",
        signup_mode="legacy_bounded_uniform", gaussian_reward_model_path=None,
        return_model_path=None, coupon_response_model_path=None, visit_timing_model_path=None)
    config["source_simulation"].pop("coupon_effect_calibration")
    for name in ("search", "review", "cs"):
        config["source_simulation"][f"{name}_model_path"] = None
    return config


def _generate(config, **kwargs):
    return EcommerceSimulator(copy.deepcopy(config)).generate(n_customers=6, months=3, seed=17, **kwargs)


@pytest.fixture(scope="module")
def prefix_runs(prefix_config):
    return _generate(prefix_config), _generate(prefix_config, customer_id_prefix=PREFIX)


def _reverse(value, prefix=PREFIX):
    if isinstance(value, str):
        return re.sub(rf"{re.escape(prefix)}-(\d{{7,}})(?!\d)", r"U\1", value)
    return value


def _assert_relabel(control, public, prefix=PREFIX):
    assert control.tables.keys() == public.tables.keys()
    for name, expected in control.tables.items():
        actual = public.tables[name].copy()
        for column in actual:
            if column == "dataset_id":
                actual[column] = actual[column].replace(public.metadata["dataset_id"], control.metadata["dataset_id"])
            elif actual[column].dtype == object or isinstance(actual[column].dtype, pd.StringDtype):
                actual[column] = actual[column].map(lambda value: _reverse(value, prefix))
        pd.testing.assert_frame_equal(actual, expected, obj=name)


def _saved_bytes(result, output):
    result.save(output)
    return {path.name: path.read_bytes() for path in sorted(output.iterdir())}


def _assert_public(frame, prefix=PREFIX):
    if "customer_id" in frame:
        assert frame.customer_id.str.fullmatch(rf"{re.escape(prefix)}-\d{{7,}}").all()
    for column in frame:
        for value in frame[column]:
            if isinstance(value, str):
                assert not INTERNAL_ID.search(value), (column, value)


def test_absent_and_explicit_none_are_byte_identical(prefix_config, prefix_runs, tmp_path):
    control, _ = prefix_runs
    explicit = _generate(prefix_config, customer_id_prefix=None)
    assert control.metadata == explicit.metadata
    for name in control.tables:
        pd.testing.assert_frame_equal(control.tables[name], explicit.tables[name], obj=name)
    first = _saved_bytes(control, tmp_path / "absent")
    second = _saved_bytes(explicit, tmp_path / "none")
    assert first == second
    assert hashlib.sha256(first["raw.manifest.json"]).hexdigest() == hashlib.sha256(second["raw.manifest.json"]).hexdigest()


def test_prefix_only_relabels_every_table_and_persisted_file(prefix_runs, tmp_path):
    control, public = prefix_runs
    _assert_relabel(control, public)
    assert public.metadata["customer_id_prefix"] == PREFIX
    assert public.metadata["customer_id_scheme"] == "internal U%07d, public PREFIX-%07d; RNG keyed by internal"
    assert public.tables["coupons"].coupon_id.eq(public.tables["coupons"].customer_id + ":C1").all()
    received = public.tables["coupons"].received_session_id
    assert received.notna().all()
    assert received.isin(public.tables["sessions"].session_id).all()
    assert received.str.startswith(PREFIX + "-").all()
    output = tmp_path / "prefixed"
    saved = _saved_bytes(public, output)
    for frame in public.tables.values():
        _assert_public(frame)
    for name, data in saved.items():
        assert not INTERNAL_ID.search(data.decode("utf-8", errors="ignore")), name
        if name.endswith(".parquet"):
            _assert_public(pd.read_parquet(output / name))
        elif name.endswith(".json"):
            assert not INTERNAL_ID.search(json.dumps(json.loads(data))), name
    raw, metadata = load_raw_dataset(output / "raw.sqlite")
    for name in RAW_COLUMNS:
        _assert_public(raw[name])
    assert metadata["customer_id_prefix"] == PREFIX


def test_seed_and_prefix_reproduce_identical_files(prefix_config, prefix_runs, tmp_path):
    _, public = prefix_runs
    repeated = _generate(prefix_config, customer_id_prefix=PREFIX)
    assert public.metadata == repeated.metadata
    assert _saved_bytes(public, tmp_path / "first") == _saved_bytes(repeated, tmp_path / "repeat")
    other = EcommerceSimulator(copy.deepcopy(prefix_config)).generate(
        n_customers=6, months=3, seed=23, customer_id_prefix="FINAL-EVAL")
    assert set(public.tables["customers"].customer_id).isdisjoint(other.tables["customers"].customer_id)


def test_prefixed_directory_weekly_experiment_features_and_money(prefix_runs, prefix_config, tmp_path):
    control, public = prefix_runs
    output = tmp_path / "dataset"
    public.save(output)
    report = validate_directory(output, Path(prefix_config["source_simulation"]["model_path"]))
    assert report["exact_checks_passed"], report
    assert report["raw_integrity"]["passed"]
    for build in (build_weekly_panel, build_experiment_log):
        expected, actual = build(control.tables, control.metadata), build(public.tables, public.metadata)
        _assert_public(actual)
        for column in actual:
            if column == "dataset_id":
                actual[column] = actual[column].replace(public.metadata["dataset_id"], control.metadata["dataset_id"])
            elif actual[column].dtype == object or isinstance(actual[column].dtype, pd.StringDtype):
                actual[column] = actual[column].map(_reverse)
        pd.testing.assert_frame_equal(actual, expected)
    pd.testing.assert_frame_equal(public.tables["orders"][["gross_minor", "discount_minor", "paid_minor"]],
                                  control.tables["orders"][["gross_minor", "discount_minor", "paid_minor"]])
    assert public.tables["orders"].paid_minor.eq(
        public.tables["orders"].gross_minor - public.tables["orders"].discount_minor).all()
    features = tmp_path / "features"
    feature_manifest = materialize_features(output, features)
    assert feature_manifest["coupon_receipt_contract"] == "next_visit_v1"
    assert "ST/P visit on day 0 to use a sent coupon" in feature_manifest["session_count_scope"]
    panel = build_weekly_panel(public.tables, public.metadata)
    assert panel.attrs["coupon_receipt_contract"] == "next_visit_v1"
    assert panel.sessions.sum() == len(public.tables["sessions"])
    experiment = build_experiment_log(public.tables, public.metadata)
    assert experiment.attrs["coupon_receipt_contract"] == "next_visit_v1"
    assert experiment.factual_no_session.astype(int).tolist() == experiment.factual_churn_label.tolist()
    for path in features.glob("*.parquet"):
        _assert_public(pd.read_parquet(path))


def test_prefixed_canonical_weekly_contract_and_clv_exports(prefix_config, tmp_path):
    from simulate.v4.data.loader import load_clv_inputs

    simulator = EcommerceSimulator(copy.deepcopy(prefix_config))
    options = {"n_customers": 2, "seed": 17, "coupon_assignment": {"mode": "none"}}
    control = simulator.generate(**options)
    public = simulator.generate(**options, customer_id_prefix="POLICY-DEV")
    _assert_relabel(control, public, "POLICY-DEV")
    metadata = public.metadata
    t0 = pd.Timestamp(metadata["as_of_at"])
    assert metadata["weeks"] == 104
    assert t0 - pd.Timestamp(metadata["observation_start_at"]) == pd.Timedelta(weeks=52)
    assert pd.Timestamp(metadata["observation_end_at"]) - t0 == pd.Timedelta(weeks=52)
    assert public.tables["labels"].clv_outcome_end_at.eq(t0 + pd.Timedelta(weeks=52)).all()
    output, features = tmp_path / "weekly", tmp_path / "features"
    public.save(output)
    materialize_features(output, features)
    keys, weekly, target = load_clv_inputs(features)
    assert len(keys) == 2 and len(weekly) == 26 and target.notna().all()
    for path in features.glob("*.parquet"):
        _assert_public(pd.read_parquet(path), "POLICY-DEV")


def test_prefix_preserves_native_population_rng_and_private_checkout_trace():
    simulator = EcommerceSimulator(POPULATION_CONFIG)
    options = {"n_customers": 2, "weeks": 104, "seed": 17, "_first_checkout_trace": True}
    control = simulator.generate(**options)
    public = simulator.generate(**options, customer_id_prefix=PREFIX)
    _assert_relabel(control, public)
    assert public.tables["diagnostics"].filter(like="canonical_probability_").sum(axis=1).eq(1.).all()
    # A two-customer fixture need not buy in the four-week checkout trace window.
    assert "first_checkout_trace" in public.tables["diagnostics"]
    assert "review_diagnostics" in public.tables
    validate_coupon_assignments(public.tables["treatments"], public.metadata)
    report = audit_sidecars(public.tables, public.metadata, public.tables["labels"], public.tables["treatments"],
        lifecycle=public.tables["lifecycle"], diagnostics=public.tables["diagnostics"])
    assert report["passed"], report["mismatch_counts"]
    for frame in public.tables.values():
        _assert_public(frame)


@pytest.mark.parametrize("spec", [{"mode": "auto"}, {"mode": "none"},
    {"mode": "assign", "count": 3}, {"mode": "assign", "ratio": .5, "seed": 99}])
def test_coupon_randomization_is_unchanged(prefix_config, spec):
    control = _generate(prefix_config, coupon_assignment=spec)
    public = _generate(prefix_config, customer_id_prefix=PREFIX, coupon_assignment=spec)
    _assert_relabel(control, public)
    validate_coupon_assignments(public.tables["treatments"], public.metadata)
    assert control.metadata["coupon_assignment"]["assignment_seed"] == public.metadata["coupon_assignment"]["assignment_seed"]


def test_explicit_coupon_assignment_accepts_public_ids_and_persists_public_design(prefix_config):
    internal = ["U0000002", "U0000005"]
    public_ids = [f"{PREFIX}-0000002", f"{PREFIX}-0000005"]
    control = _generate(prefix_config, coupon_assignment={"customer_ids": internal})
    public = _generate(prefix_config, customer_id_prefix=PREFIX, coupon_assignment={"customer_ids": public_ids})
    _assert_relabel(control, public)
    assert set(public.tables["coupons"].customer_id) == set(public_ids)
    assert public.metadata["coupon_assignment"]["spec"]["customer_ids"] == public_ids
    validate_coupon_assignments(public.tables["treatments"], public.metadata)
    _assert_public(build_experiment_log(public.tables, public.metadata))
    with pytest.raises(ValueError, match="customer"):
        _generate(prefix_config, customer_id_prefix=PREFIX, coupon_assignment={"customer_ids": internal})


def test_relabel_handles_nested_trace_ids_without_changing_product_or_source_ids():
    uid = "U0000001"
    trace = {"order_id": f"{uid}:O1", "customer_id": uid, "product_id": uid,
             "source_profile_id": uid, "items": [{"order_id": f"{uid}:O2", "product_id": uid}]}
    tables = {"customers": pd.DataFrame({"customer_id": [uid]}),
        "treatments": pd.DataFrame({"customer_id": [uid], "treatment": [0]}),
        "coupons": pd.DataFrame({"customer_id": [uid], "received_session_id": [f"{uid}:S1"]}),
        "diagnostics": pd.DataFrame({"customer_id": [uid], "source_profile_id": [uid],
            "product_id": [uid], "first_checkout_trace": [json.dumps(trace)],
            "first_planned_context": [json.dumps({"last_session_id": f"{uid}:S1", "product_id": uid})]})}
    tables["diagnostics"].attrs = {"customer_ids": [uid], "source_profile_id": uid}
    metadata = {"seed": 17, "coupon_assignment": {"spec": {"mode": "none"}},
                "session_completion": {"censored_session_ids": [f"{uid}:S1"]}}
    tables, metadata = relabel_customer_ids(tables, metadata, PREFIX)
    public = f"{PREFIX}-0000001"
    row = tables["diagnostics"].iloc[0]
    actual = json.loads(row.first_checkout_trace)
    assert actual["order_id"] == f"{public}:O1" and actual["customer_id"] == public
    assert actual["items"] == [{"order_id": f"{public}:O2", "product_id": uid}]
    assert actual["source_profile_id"] == actual["product_id"] == row.source_profile_id == row.product_id == uid
    assert json.loads(row.first_planned_context) == {"last_session_id": f"{public}:S1", "product_id": uid}
    assert tables["diagnostics"].attrs == {"customer_ids": [public], "source_profile_id": uid}
    assert metadata["session_completion"]["censored_session_ids"] == [f"{public}:S1"]
    assert tables["coupons"].received_session_id.tolist() == [f"{public}:S1"]


def test_coupon_response_audit_replays_internal_rng_key_for_public_customer(prefix_config):
    result = _generate(prefix_config, coupon_assignment={"mode": "none"})
    t0 = pd.Timestamp(result.metadata["as_of_at"])
    orders = result.tables["orders"].merge(result.tables["events"][["event_id", "customer_id", "event_at"]],
        left_on="purchase_event_id", right_on="event_id", validate="one_to_one")
    prior = orders.loc[orders.event_at.lt(t0)].groupby("customer_id").event_at.max()
    groups = {name: {"receipts": 2, "redeemed": 1, "response_probability": .5, "redemption_delay_days": [1]}
              for name in ("pooled", "no_observed_purchase", "purchased_within_28d", "lapsed_purchase")}
    model = {"type": "tianchi_o2o_descriptive_response", "inactivity_days": 28, "window_days": 30, "groups": groups}
    rows = []
    for uid in result.tables["customers"].customer_id:
        row = sample_coupon_response(model, 17, uid, t0, prior.get(uid))
        row.update(treatment=0, coupon_id=None, response_status="control")
        rows.append(row)
    result.tables["coupon_response_diagnostics"] = pd.DataFrame(rows)
    tables, metadata = relabel_customer_ids(result.tables, result.metadata, PREFIX)
    metadata["customer_id_prefix"] = PREFIX
    report = audit_coupon_responses(tables, metadata, tables["coupon_response_diagnostics"],
        tables["treatments"], response_model=model)
    assert report["passed"], report["mismatch_counts"]
    _assert_public(tables["coupon_response_diagnostics"])


@pytest.mark.parametrize("prefix", ["", "lower", "cost-FIT", "1COST", "-COST", "COST-", "COST--FIT",
    "COST_FIT", "COST FIT", "COST/FIT", "COST\n", "A" * 33, 123, True])
def test_invalid_prefixes_are_rejected(prefix_config, prefix):
    with pytest.raises(ValueError, match="customer_id_prefix"):
        _generate(prefix_config, customer_id_prefix=prefix)


@pytest.mark.parametrize("prefix", ["A", "COST-FIT", "POLICY-DEV", "A" * 32, "U0000001"])
def test_valid_prefixes_are_accepted(prefix_config, prefix):
    result = _generate(prefix_config, customer_id_prefix=prefix)
    assert result.tables["customers"].customer_id.str.startswith(prefix + "-").all()


def test_prefix_rejects_user_owned_customer_ids(prefix_config, prefix_runs):
    customers = prefix_runs[0].tables["customers"]
    with pytest.raises(ValueError, match="customers"):
        _generate(prefix_config, customers=customers, customer_id_prefix=PREFIX)


def _parser():
    parser = argparse.ArgumentParser()
    cli.add_parser(parser.add_subparsers(dest="command", required=True))
    return parser


def test_cli_flag_reaches_generate(prefix_config, prefix_runs, tmp_path, monkeypatch, capsys):
    calls = []
    def generate(self, **kwargs):
        calls.append(kwargs)
        return prefix_runs[1]
    monkeypatch.setattr(cli, "load_config", lambda *args: copy.deepcopy(prefix_config))
    monkeypatch.setattr(EcommerceSimulator, "generate", generate)
    monkeypatch.setattr("simulate.v4.data.make_dataset.ensure_source_models", lambda _: None)
    output = tmp_path / "cli"
    args = _parser().parse_args(["v4", "generate", "--output", str(output),
        "--n-customers", "6", "--months", "3", "--seed", "17", "--fit-missing", "--customer-id-prefix", PREFIX])
    cli.run(args)
    assert calls[0]["customer_id_prefix"] == PREFIX
    assert calls[0]["seed"] == 17
    assert (output / "raw.sqlite").exists()
    assert json.loads(capsys.readouterr().out)["customers"] == 6


def test_cli_prefix_rejects_customers_before_generation(prefix_config, tmp_path, monkeypatch):
    monkeypatch.setattr(cli, "load_config", lambda *args: copy.deepcopy(prefix_config))
    monkeypatch.setattr("simulate.v4.data.make_dataset.ensure_source_models",
        lambda _: pytest.fail("invalid cohort requested model fitting"))
    with pytest.raises((ValueError, SystemExit)):
        args = _parser().parse_args(["v4", "generate", "--output", str(tmp_path / "output"),
            "--customers", str(tmp_path / "customers.csv"), "--customer-id-prefix", PREFIX])
        cli.run(args)
    assert not (tmp_path / "output").exists()
