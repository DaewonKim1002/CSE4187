
from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
from fractions import Fraction

import pandas as pd
import pytest

from final_strategy import block_experiment as blocks
from final_strategy import block_runner
from final_strategy.block_experiment_analysis import _difference, analyze_verified_blocks
from final_strategy.coupon_cost_estimation import EstimationConfig


def _contract():
    block = blocks._blocks()[0]
    versions = dict(churn="r", uplift="u", clv="c", gross_4w="g")
    cost_config = dict(version="cost", min_requests=100, min_redemptions=20, send_places=0,
                       probability_places=4, discount_places=2, decimal_places=6,
                       purchase_count_4w_threshold=None)
    base = {
        "selected_policy": {"configuration_fingerprint": "p0"},
        "stages": {
            "cost": {"frozen_at": "2025-12-29T00:00:00+09:00", "config": cost_config},
            "final_runner": {"experiment": {"allocation_weights": [1] * 5}},
        },
    }
    declaration = dict(experiment="test", base=base, model_versions=versions,
                       upstream_cohorts={"cost_training": {"dataset_id": "train", "raw_database_sha256": "raw"}})
    spec = blocks.block_spec(declaration, block, Path("fixture")).to_dict()
    receipt = dict(experiment_id="test-B01", allocation_objective=blocks.NET_VALUE,
                   seeds={"simulator": 17104, "strategy_assignment": 27104, "random_policy": 37104})
    generation = dict(blocks.DATES, seed=17104, customer_id_prefix="FINAL-EVAL-B01",
                      weeks=104, raw_schema_version=6, coupon_receipt_contract="next_visit_v1")
    arms = {}
    for arm in blocks.ARM_IDS:
        arms[arm] = dict(
            budget="0" if arm == "A" else "55204.760000",
            model_version=blocks._fingerprint(versions), configuration_fingerprint="p0", decision_fingerprint=arm,
            solver_kind="greedy" if arm == "D1" else "milp", accepted_for_planning=True,
            solver_summary=dict(optimality="numeric_optimal", allocation_metadata={"solver_config": blocks.SOLVER}),
        )
    manifest = dict(
        allocation_objective=blocks.NET_VALUE, budget_per_customer=blocks.BUDGET, arms=arms,
        cost_provenance={
            "metadata": {"as_of_at": "2025-12-28T15:00:00+00:00"},
            "evidence": {"status": "complete", "config": asdict(EstimationConfig(**cost_config)),
                         "training": declaration["upstream_cohorts"]["cost_training"]},
        },
    )
    return declaration, block, spec, receipt, manifest, generation


@pytest.mark.parametrize(("section", "path", "bad", "message"), [
    (4, ("arms", "D2", "model_version"), "old", "model version"),
    (4, ("arms", "D1", "configuration_fingerprint"), "other", "policy configuration"),
    (4, ("cost_provenance", "metadata", "as_of_at"), "2020-01-01", "cost freeze"),
    (4, ("cost_provenance", "evidence", "config"), {}, "cost freeze"),
    (4, ("arms", "B", "budget"), "1", "block budget"),
    (4, ("arms", "D2", "solver_summary", "allocation_metadata", "solver_config"), {}, "Solver configuration"),
    (4, ("arms", "C", "accepted_for_planning"), False, "Solver approval"),
    (4, ("allocation_objective",), "legacy", "objective or budget"),
    (5, ("as_of_at",), "2028-02-01", "dates"),
    (3, ("seeds", "simulator"), 10, "seed mismatch"),
])
def test_frozen_contract_rejects_divergence(section, path, bad, message):
    contract = deepcopy(_contract())
    blocks._verify_contract(*contract)
    field = contract[section]
    for key in path[:-1]:
        field = field[key]
    field[path[-1]] = bad
    with pytest.raises(ValueError, match=message):
        blocks._verify_contract(*contract)


def test_distinct_simulator_seeds_and_no_upstream_overlap():
    schedule = blocks._blocks()
    blocks._check_blocks(schedule, [42, 17101, 17102, 17103])
    with pytest.raises(ValueError, match="overlaps"):
        blocks._check_blocks(schedule, [17106])
    schedule[-1]["simulator_seed"] = schedule[0]["simulator_seed"]
    with pytest.raises(ValueError, match="duplicate simulator_seed"):
        blocks._check_blocks(schedule, [])


def test_exact_eligibility_gate(monkeypatch):
    monkeypatch.setattr(blocks, "BLOCK_CUSTOMERS", 2)
    seen = []

    def existing(features, path, minimum):
        seen.append((path, minimum))
        return {"eligibility": features}

    monkeypatch.setattr(blocks, "_prepare_final_planning", existing)
    features = pd.DataFrame({"business_eligible": [True, True]})
    assert blocks.prepare_block_planning(features, "baseline")["eligibility"] is features
    assert seen == [("baseline", 2)]
    for invalid in ([True, False], [True, True, False]):
        with pytest.raises(ValueError, match="pre-assignment eligible"):
            blocks.prepare_block_planning(pd.DataFrame({"business_eligible": invalid}), "baseline")


def _small_block(i, n=4, b=1, c=1, d2=3, censored=0):
    money = dict.fromkeys(
        ("itt_paid_minor", "send_cost_minor", "itt_coupon_discount_minor", "realized_spend_minor",
         "expected_cost_minor", "budget_minor", "known_spend_minor"), "1")
    money.update(plan_within_budget=True, realized_budget_status="within_budget")
    arms = {
        arm: dict(n_itt=n, n_observed=n, n_censored=0, purchase_customers_observed=purchases,
                  churn_customers_observed=1, n_requested=1, n_sent=1, n_failed=0, n_received=1,
                  n_redeemed_known=0, n_redemption_unknown=0, money=deepcopy(money),
                  planned_expected_net_value="3.00000000000000000001" if arm == "D2" else "2",
                  solver={"solver_time": 2})
        for arm, purchases in zip(blocks.ARM_IDS, (1, b, c, 1, d2), strict=True)
    }
    arms["B"]["n_censored"] = censored
    arms["B"]["n_observed"] -= censored
    if censored:
        arms["B"]["money"]["realized_spend_minor"] = None
    result = dict(block_id=f"B{i:02}", n_itt=n * 5, arms=arms,
                  customers=[f"{i}-{j}" for j in range(n * 5)],
                  seeds={name: i for name in ("simulator", "strategy_assignment", "random_policy")},
                  currency="minor", amount_unit="0.01",
                  generation_inputs=dict.fromkeys(("simulator_code_sha256", "runtime_code_sha256",
                      "configuration_sha256", "model_sha256", "retention_mode", "feature_version", "time_spec"), "same"))
    for world in ("baseline", "replay"):
        result[world] = dict.fromkeys(("dataset_id", "raw_database_sha256", "generation_fingerprint"), f"{i}-{world}")
    return result


def test_stratified_effect_variance_and_holm_use_all_blocks():
    one = _small_block(1, n=4, b=1, c=2, d2=3)
    two = _small_block(2, n=6, b=3, c=1, d2=2)
    result = analyze_verified_blocks([one, two], family_alpha=.05)
    left, right = result["primary_comparisons"]
    assert left["absolute_difference"] == pytest.approx(Fraction(1, 10))
    expected = Fraction(2, 5)**2 * Fraction(1, 8) + Fraction(3, 5)**2 * Fraction(17, 180)
    assert left["variance"] == pytest.approx(expected)
    assert left["block_effect_range"] == [-1 / 6, .5]
    assert result["holm"]["status"] == "applied"
    small, large = sorted((left, right), key=lambda row: row["raw_p_value"])
    assert small["adjusted_p_value"] == min(1, 2 * small["raw_p_value"])
    assert large["adjusted_p_value"] == max(large["raw_p_value"], small["adjusted_p_value"])
    assert result["d2_minus_d1_plan_expected_net_value"] == "2.00000000000000000002"
    assert result["n_itt"] == 50
    assert result["solver_time_seconds"] == 20


def test_censoring_keeps_itt_and_holds_holm_family():
    result = analyze_verified_blocks([_small_block(1, censored=1), _small_block(2)], family_alpha=.05)
    left, right = result["primary_comparisons"]
    assert left["reason"] == "incomplete_itt_observation" and left["absolute_difference"] is None
    assert left["blocks"][1]["absolute_difference"] == .5
    assert right["raw_p_value"] is not None and right["adjusted_p_value"] is None
    assert result["holm"]["status"] == "withheld"
    assert result["by_arm"]["B"]["n_itt"] == 8
    assert result["by_arm"]["B"]["purchase_rate_itt"] is None
    assert result["by_arm"]["B"]["money"]["realized_spend_minor"] is None


def test_boundary_effect_with_zero_variance_does_not_claim_significance():
    row = _difference([_small_block(1, b=0, d2=4)], ("B", "D2"), "purchase_customers_observed")
    assert row["absolute_difference"] == 1 and row["variance"] == 0
    assert row["raw_p_value"] is None and row["confidence_interval"] is None
    assert row["reason"] == "zero_estimated_variance"


@pytest.mark.parametrize(("change", "message"), [
    ("missing", "missing, duplicate"),
    ("block", "missing, duplicate"),
    ("customer", "duplicate customer"),
    ("origin", "duplicate block raw_database_sha256"),
    ("seed", "duplicate block simulator seed"),
    ("quotas", "invalid total ITT"),
])
def test_all_blocks_are_required(monkeypatch, change, message):
    monkeypatch.setattr(blocks, "BLOCK_CUSTOMERS", 20)
    monkeypatch.setattr(blocks, "ARM_CUSTOMERS", 4)
    verified = [_small_block(i) for i in range(1, 6)]
    declaration = {"blocks": blocks._blocks(), "upstream_raw_sha256": ["upstream"]}
    blocks.validate_block_set(declaration, verified)
    if change == "missing":
        verified.pop()
    if change == "block":
        verified[1] = verified[0]
    if change == "customer":
        verified[1]["customers"][0] = verified[0]["customers"][0]
    if change == "origin":
        verified[1]["baseline"]["raw_database_sha256"] = verified[0]["replay"]["raw_database_sha256"]
    if change == "seed":
        verified[1]["seeds"]["simulator"] = verified[0]["seeds"]["simulator"]
    if change == "quotas":
        verified[1]["arms"]["D1"]["n_itt"] -= 1
    with pytest.raises(ValueError, match=message):
        blocks.validate_block_set(declaration, verified)


def _write_verified_fixture(tmp_path, monkeypatch):
    monkeypatch.setattr(blocks, "BLOCK_CUSTOMERS", 5)
    monkeypatch.setattr(blocks, "ARM_CUSTOMERS", 1)
    output = tmp_path / "experiment"
    bundle = output / "bundle"
    declaration, block, _, receipt, manifest, generation = _contract()
    manifest.update(currency="test", amount_unit="0.01", model_provenance={}, ledger_sha256={}, model_exclusions=[])
    spec = blocks.block_spec(declaration, block, output).to_dict()
    receipt.update(generation_inputs=generation, selected_ids=["FINAL-EVAL-B01-1"], files={})
    ids = [f"FINAL-EVAL-B01-{j}" for j in range(5)]
    for world in ("baseline", "replay"):
        dataset = bundle / world / "dataset"
        dataset.mkdir(parents=True)
        path = dataset / "manifest.json"
        path.write_text(json.dumps({"generation_fingerprint": world}))
        receipt[world] = {"dataset_manifest_sha256": blocks.file_sha256(path)}
    raw = bundle / "replay/dataset/raw.sqlite"
    with sqlite3.connect(raw) as connection:
        connection.execute("CREATE TABLE coupons(customer_id TEXT, received_session_id TEXT, sent_at TEXT)")
        connection.execute("INSERT INTO coupons VALUES (?, ?, ?)",
                           (ids[1], "session", pd.Timestamp(blocks.DATES["as_of_at"]).isoformat(timespec="nanoseconds")))
    receipt["replay"]["raw_database_sha256"] = blocks.file_sha256(raw)
    (bundle / "ledgers").mkdir()
    (bundle / "manifest.json").write_text(json.dumps(manifest))
    (bundle / "analysis.json").write_text(json.dumps({"by_arm": _small_block(1, n=1, d2=1)["arms"]}))
    pd.DataFrame({"expected_cost": [str(blocks.REQUEST_COST)] * 5}).to_parquet(bundle / "common_costs.parquet")
    assignments = pd.DataFrame({"customer_id": ids, "arm_id": blocks.ARM_IDS})
    assignments.to_parquet(bundle / "ledgers/assignments.parquet")
    assignments.to_parquet(bundle / "ledgers/outcomes.parquet")
    pd.DataFrame({"customer_id": ids, "redeemed_in_outcome": [False, True, False, False, False]}).to_parquet(
        bundle / "execution_outcomes.parquet")
    receipt["files"] = {str(path.relative_to(bundle).as_posix()): blocks.file_sha256(path)
                        for path in bundle.rglob("*") if path.suffix in (".parquet", ".json")}
    (bundle / "receipt.json").write_text(json.dumps(receipt))
    (output / "stage-manifest.json").write_text(json.dumps({
        "stage": "experiment", "status": "complete", "bundle": str(bundle), "settings_sha256": blocks._fingerprint(spec),
        "files": {"bundle/receipt.json": blocks.file_sha256(bundle / "receipt.json")},
    }))
    # Isolate the new block checks. The ordinary Runner verifier runs in its own regression suite.
    calls = []
    monkeypatch.setattr(blocks, "verify_experiment_receipt", lambda path: calls.append(path) or receipt)
    return declaration, block, output, receipt, calls


@pytest.mark.parametrize(("case", "message"), [
    ("clean", ""), ("receipt", "Workflow receipt"), ("file", "verified block file changed"),
    ("origin", "dataset manifest changed"), ("counts", "arm enrollment"), ("raw", "coupon receipt ledger mismatch"),
])
def test_receipt_consumption_checks_artifact_binding(tmp_path, monkeypatch, case, message):
    declaration, block, output, receipt, calls = _write_verified_fixture(tmp_path, monkeypatch)
    bundle = output / "bundle"
    if case == "clean":
        result = blocks.verify_block(declaration, block, output)
        assert result["arms"]["B"]["n_received"] == result["arms"]["B"]["n_redeemed_known"] == 1
        assert calls == [bundle]
        return
    if case == "receipt":
        with (bundle / "receipt.json").open("ab") as stream:
            stream.write(b" ")
    if case == "file":
        (bundle / "analysis.json").write_text("{}")
    if case == "origin":
        (bundle / "baseline/dataset/manifest.json").write_text("{}")
    if case == "counts":
        path = bundle / "ledgers/assignments.parquet"
        assignments = pd.read_parquet(path)
        assignments.loc[0, "arm_id"] = "B"
        assignments.to_parquet(path)
        receipt["files"]["ledgers/assignments.parquet"] = blocks.file_sha256(path)
    if case == "raw":
        with sqlite3.connect(bundle / "replay/dataset/raw.sqlite") as connection:
            connection.execute("INSERT INTO coupons VALUES ('extra', NULL, NULL)")
    with pytest.raises(ValueError, match=message):
        blocks.verify_block(declaration, block, output)


def test_worker_holds_before_inference_and_preserves_failure(tmp_path, monkeypatch):
    declaration, block, *_ = _contract()
    declaration["cost_directory"] = "cost"
    attempt = tmp_path / "attempt"
    attempt.mkdir()
    events = []

    def workflow(spec, stage, *, output, cost_source, prepare_planning):
        failure = output / "bundle/failure.json"
        failure.parent.mkdir(parents=True)
        try:
            prepare_planning("features", "history")
        except ValueError:
            failure.write_text(json.dumps({"stage": "planning", "reason": "below required"}))
            raise
        events.append("inference and replay")

    def reject(*_):
        raise ValueError("eligible customer count below required")

    monkeypatch.setattr(block_runner, "run_workflow", workflow)
    monkeypatch.setattr(block_runner, "prepare_block_planning", reject)
    with pytest.raises(ValueError, match="eligible customer count"):
        block_runner._worker(declaration, block, attempt)
    assert not events
    assert (attempt / "experiment/bundle/failure.json").is_file()
    assert json.loads((attempt / "result.json").read_text())["status"] == "blocked"
    assert "eligibility_verified" not in (attempt / "progress.jsonl").read_text()


def test_supervisor_reuses_and_retries_only_same_technical_block(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    root = tmp_path / "out"
    attempt = root / "B01/attempt-001"
    attempt.mkdir(parents=True)
    (attempt / "result.json").write_text('{"status":"failed","reason_type":"OSError"}')
    request = tmp_path / "blocks.json"
    request.write_text("{}")
    (root / "declaration.json").write_bytes(request.read_bytes())
    digest = sha256(request.read_bytes()).hexdigest()
    declaration = {"output_root": str(root), "blocks": blocks._blocks()}
    launched = []
    monkeypatch.setattr(block_runner, "_preflight", lambda path: None)

    def child(command, path, checksum, block, current, lock, **kwargs):
        launched.append((command, checksum, None if block is None else block["simulator_seed"]))
        if command == "_worker":
            (current / "result.json").write_text('{"status":"completed_verified"}')
        return 0

    monkeypatch.setattr(block_runner, "_child", child)
    assert block_runner._supervise(declaration, request, digest, None) == 1
    assert not launched and len(list(attempt.parent.iterdir())) == 1
    assert block_runner._supervise(declaration, request, digest, "B01") == 0
    assert launched[0] == ("_worker", digest, 17104)
    assert (attempt / "result.json").read_text() == '{"status":"failed","reason_type":"OSError"}'
    assert (attempt.parent / "attempt-002/result.json").is_file()
    launched.clear()
    assert block_runner._supervise(declaration, request, digest, None) == 0
    assert [call[0] for call in launched] == ["_verify"] * 5 + ["_report"]


@pytest.fixture
def interrupted_block(tmp_path, monkeypatch):
    pytest.importorskip("fcntl")
    root = tmp_path / "out"
    attempt = root / "B01/attempt-001"
    attempt.mkdir(parents=True)
    preserved = attempt / "worker.log"
    preserved.write_bytes(b"interrupted")
    request = root / "declaration.json"
    request.write_bytes(b"{}")
    digest = sha256(request.read_bytes()).hexdigest()
    declaration = {"output_root": str(root), "blocks": blocks._blocks()}
    approval = dict(
        schema_version=1, authorization="restart_interrupted_once", declaration_sha256=digest,
        block_id="B01", attempt="attempt-001", outcome_access="not_accessed",
        approved_by="fixture custodian", approved_at="2026-12-05T16:00:00+09:00", runner_sha256="a" * 64,
        previous_processes={"boot_id": "00000000-0000-0000-0000-000000000000", "supervisor": 402, "worker": 615},
        attempt_files_sha256={preserved.name: sha256(preserved.read_bytes()).hexdigest()},
    )
    monkeypatch.setattr(block_runner, "_preflight", lambda path: None)
    return declaration, request, digest, attempt, approval


def _write_recovery(request, approval):
    path = request.parent / "approval.json"
    path.write_text(json.dumps(approval))
    return path, sha256(path.read_bytes()).hexdigest()


def test_interrupted_recovery_preserves_attempt_and_reuses_completed_blocks(interrupted_block, monkeypatch):
    declaration, request, digest, interrupted, approval = interrupted_block
    recovery = _write_recovery(request, approval)
    calls = []

    def child(command, path, checksum, block, attempt, lock, **kwargs):
        calls.append((command, block["simulator_seed"] if block else None))
        assert checksum == digest
        assert kwargs["recovery"] == recovery
        if command == "_worker":
            if block["block_id"] == "B01":
                assert attempt.name == "attempt-002"
                assert json.loads((attempt / "recovery-authorization.json").read_text())["authorization"] == approval
            (attempt / "result.json").write_text('{"status":"completed_verified"}')
        return 0

    monkeypatch.setattr(block_runner, "_child", child)
    assert block_runner._supervise(declaration, request, digest, None) == 1
    assert not calls
    assert block_runner._supervise(declaration, request, digest, None, recovery) == 0
    assert calls == [("_worker", seed) for seed in range(17104, 17109)] + [("_report", None)]
    assert list(interrupted.iterdir()) == [interrupted / "worker.log"]
    assert (interrupted / "worker.log").read_bytes() == b"interrupted"
    assert request.read_bytes() == b"{}"
    calls.clear()
    assert block_runner._supervise(declaration, request, digest, None, recovery) == 0
    assert [kind for kind, _ in calls] == ["_verify"] * 5 + ["_report"]


@pytest.mark.parametrize(("defect", "message"), [
    ("declaration", "declaration binding"), ("artifact", "artifact SHA-256"),
    ("receipt", "existing receipt"), ("limit", "attempt limit"),
    ("active", "process is still present"), ("attestation", "outcome attestation"),
    ("exit", "without an exit record"),
])
def test_recovery_rejects_invalid_or_consumed_evidence(interrupted_block, defect, message):
    import os
    from pathlib import Path

    declaration, request, digest, interrupted, approval = interrupted_block
    if defect == "declaration":
        approval["declaration_sha256"] = "0" * 64
    elif defect == "artifact":
        (interrupted / "worker.log").write_bytes(b"changed")
    elif defect == "receipt":
        (interrupted / "receipt.json").touch()
    elif defect == "limit":
        interrupted.with_name("attempt-002").mkdir()
    elif defect == "active":
        approval["previous_processes"].update(
            boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(), worker=os.getpid())
    elif defect == "exit":
        (interrupted / "resources.json").write_text('{"exit_status":1}')
    else:
        approval["outcome_access"] = "unknown"
    with pytest.raises(ValueError, match=message):
        block_runner._supervise(declaration, request, digest, None, _write_recovery(request, approval))
    assert not (interrupted.with_name("attempt-002") / "recovery-authorization.json").exists()


def test_recovery_refuses_another_lock_holder(interrupted_block):
    import fcntl

    declaration, request, digest, interrupted, approval = interrupted_block
    with (request.parent / ".execution.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(BlockingIOError):
            block_runner._supervise(declaration, request, digest, None, _write_recovery(request, approval))
    assert not interrupted.with_name("attempt-002").exists()


def test_approved_runtime_replaces_only_supervisor_pin(monkeypatch):
    from pathlib import Path

    runner = str(Path(block_runner.__file__).resolve())
    original = {"runtime": {runner: "old", "model.py": "unchanged"}, "pins": {}, "environment": {}}
    monkeypatch.setattr(block_runner, "load_declaration", lambda path, sha, verify_inputs: original)
    monkeypatch.setattr(block_runner, "_environment", lambda: {})
    approved = "a" * 64
    actual = {runner: approved, "model.py": "unchanged"}
    monkeypatch.setattr(block_runner, "_runtime_pins", lambda: actual)
    assert block_runner._load_run_declaration("fixture", "digest", {"runner_sha256": approved}) is original
    assert original["runtime"][runner] == "old"
    actual["model.py"] = "altered"
    with pytest.raises(ValueError, match="runtime differs"):
        block_runner._load_run_declaration("fixture", "digest", {"runner_sha256": approved})


@pytest.mark.parametrize("restored", [True, False])
def test_resource_wait_does_not_reverify_completed_block(tmp_path, monkeypatch, restored):
    pytest.importorskip("fcntl")
    root = tmp_path / "run"
    first = root / "B01/attempt-001"
    first.mkdir(parents=True)
    (first / "result.json").write_text('{"status":"completed_verified"}')
    path = tmp_path / "declaration.json"
    path.write_bytes(b"{}")
    (root / "declaration.json").write_bytes(path.read_bytes())
    digest = sha256(path.read_bytes()).hexdigest()
    declaration = {"output_root": str(root), "blocks": blocks._blocks()[:2]}
    calls, events, check_times, sleeps = [], [], [], []
    now = 0

    def preflight(_path):
        if calls:
            check_times.append(now)
            assert not (root / "B02").exists()
            if not restored or now < 90:
                raise block_runner._ResourceShortage(["windows_ram"])

    def sleep_for(seconds):
        nonlocal now
        sleeps.append(seconds)
        now += seconds

    def child(command, binding, checksum, block, attempt, lock, **kwargs):
        calls.append((command, None if block is None else block["block_id"]))
        if command == "_worker":
            (attempt / "result.json").write_text('{"status":"completed_verified"}')
        return 0

    monkeypatch.setattr(block_runner, "_child", child)
    monkeypatch.setattr(block_runner, "_preflight", preflight)
    monkeypatch.setattr(block_runner, "_event", lambda block, stage, **details: events.append((block, stage, details)))
    monkeypatch.setattr(block_runner, "monotonic", lambda: now)
    monkeypatch.setattr(block_runner, "sleep", sleep_for)
    assert block_runner._supervise(declaration, path, digest, None) == (0 if restored else 1)
    end = 90 if restored else 1800
    assert check_times == list(range(0, end + 1, 30))
    assert sleeps == [30] * (end // 30)
    assert calls == ([("_verify", "B01"), ("_worker", "B02"), ("_report", None)] if restored else [("_verify", "B01")])
    expected = ("B02", "resources_restored", {"elapsed_seconds": 90}) if restored else (
        "B02", "blocked", {"reason": "resource_wait_timeout", "elapsed_seconds": 1800, "resources": ["windows_ram"]}
    )
    assert expected in events
    assert (first / "result.json").read_text() == '{"status":"completed_verified"}'


def test_resource_wait_does_not_retry_environment_error(monkeypatch):
    def reject(_):
        raise ValueError("WSL memory or Swap differs from the prepared environment")

    monkeypatch.setattr(block_runner, "_preflight", reject)
    monkeypatch.setattr(block_runner, "sleep", lambda _: pytest.fail("environment error must fail immediately"))
    with pytest.raises(ValueError, match="differs"):
        block_runner._wait_for_resources("fixture", "B02")


def test_resource_wait_approval_chains_to_original_recovery(tmp_path, monkeypatch):
    from pathlib import Path

    runner = str(Path(block_runner.__file__).resolve())
    recovery = (tmp_path / "original-recovery.json", "b" * 64)
    digest = "c" * 64
    original = {"runtime": {runner: "original", "model.py": "unchanged"}, "pins": {}, "environment": {}}
    prior = {"runner_sha256": "d" * 64}
    doc = dict(schema_version=1, authorization="bounded_resource_wait", declaration_sha256=digest,
               recovery_approval_sha256=recovery[1], previous_runner_sha256=prior["runner_sha256"],
               runner_sha256="e" * 64, interval_seconds=30, timeout_seconds=1800,
               approved_by="fixture owner", approved_at="2026-12-05T20:00:00+09:00")
    approval = tmp_path / "resources.json"
    approval.write_text(json.dumps(doc))
    checksum = sha256(approval.read_bytes()).hexdigest()
    checked = block_runner._approved_resource_wait(approval, checksum, digest, recovery, prior)
    monkeypatch.setattr(block_runner, "load_declaration", lambda path, sha, verify_inputs: original)
    monkeypatch.setattr(block_runner, "_environment", lambda: {})
    new_pins = {runner: doc["runner_sha256"], "model.py": "unchanged"}
    monkeypatch.setattr(block_runner, "_runtime_pins", lambda: new_pins)
    assert block_runner._load_run_declaration("fixture", digest, prior, checked) is original
    with pytest.raises(ValueError, match="original recovery binding"):
        block_runner._approved_resource_wait(approval, checksum, digest, recovery, {"runner_sha256": "a" * 64})
    with pytest.raises(ValueError, match="runtime differs"):
        block_runner._load_run_declaration("fixture", digest, prior)
    new_pins["model.py"] = "altered"
    with pytest.raises(ValueError, match="runtime differs"):
        block_runner._load_run_declaration("fixture", digest, prior, checked)


def test_v2_block_spec_carries_common_reserve_and_baseline_reference(tmp_path):
    from final_strategy.block_experiment import _blocks, _check_v2, block_spec
    from final_strategy.experiment_sources import CALIBRATED_COST, FIXED_BASELINE, INDEPENDENT_COHORT

    common = dict(version=CALIBRATED_COST, family="extended_linear", model_path=str(tmp_path / "model.json"),
                  calibration_path=str(tmp_path / "calibration.json"), model_file_sha256="a"*64,
                  calibration_file_sha256="b"*64, model_sha256="c"*64, calibration_sha256="d"*64)
    block = _blocks()[0]
    sources = {entry["block_id"]: dict(bundle=str(tmp_path / entry["block_id"]), receipt_sha256="e"*64)
               for entry in _blocks()}
    doc = dict(schema_version=2, base={"stages": {"final_runner": {"experiment": {}}}},
               experiment="v2-fixture", output_root=str(tmp_path / "out"), evaluation_scope=FIXED_BASELINE,
               calibrated_cost=common, reserve_percentage=45, baseline_sources=sources, frozen_cost_seal="d"*64,
               block_budget_by_arm={arm: "0" if arm == "A" else "55204.760000"
                                    for arm in ("A", "B", "C", "D1", "D2")})
    assert _check_v2(doc, verify_inputs=False) == _blocks()
    stage = block_spec(doc, block, tmp_path).to_dict()["stages"]["final_runner"]
    assert stage["reserve_percentage"] == 45
    assert stage["calibrated_cost"] == common and stage["baseline_source"] == sources["B01"]
    with pytest.raises(ValueError, match="cannot reuse a Baseline"):
        _check_v2(doc | {"evaluation_scope": INDEPENDENT_COHORT}, verify_inputs=False)


def test_solver_recovery_runtime_allows_only_the_approved_diff(monkeypatch, tmp_path):
    from final_strategy import solver_recovery

    old = tmp_path / "old"
    new = tmp_path / "new"
    shared = "final_strategy/frozen.py"
    previous = {"final_strategy/budget.py": "old-budget", "final_strategy/block_runner.py": "old-runner",
                shared: "shared"}
    approved = {name: f"new:{name}" for name in solver_recovery.CHANGES}
    declaration = {"runtime": {str(old / name): digest for name, digest in previous.items()}}
    actual = {str(new / name): digest for name, digest in (previous | approved).items()}
    monkeypatch.setattr(solver_recovery, "SOURCE", new)
    monkeypatch.setattr(solver_recovery, "_runtime_pins", lambda: actual)
    solver_recovery._runtime(declaration, old, approved)
    actual[str(new / shared)] = "changed"
    with pytest.raises(ValueError, match="differs from approved"):
        solver_recovery._runtime(declaration, old, approved)
