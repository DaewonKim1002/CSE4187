"""Synthetic stage isolation and frozen solver checks; no real holdout reads."""
from copy import deepcopy
import hashlib
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest


def _module():
    path = Path(__file__).resolve().parents[1] / "scripts/calibrate_persona_effect.py"
    spec = importlib.util.spec_from_file_location("synthetic_persona_stages", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture
def stages(tmp_path, monkeypatch):
    cli = _module()
    output = tmp_path / "artifacts/persona"
    output.mkdir(parents=True)
    source_root = tmp_path / "artifacts/contexts"
    source_root.mkdir()
    users = [str(index) for index in range(30)
             if hashlib.sha256(f"193:{index}".encode()).digest()[0] < 153][:4]
    train = source_root / "train_context.private.npz"
    np.savez(train, user_id=np.asarray(users), features=np.zeros((4, 14)),
             treated=np.asarray([1, 0, 1, 0]), buy=np.zeros((4, 28)), return_y=np.zeros(4))
    holdout = source_root / "validation_context.private.npz"
    holdout.write_bytes(b"SEALED, intentionally not a valid NPZ")
    bridge, records, bank = [tmp_path / name for name in ("bridge.json", "records.parquet", "bank.pkl")]
    bridge.write_text("{}")
    records.write_bytes(b"synthetic anchor records")
    bank.write_bytes(b"synthetic bank")
    (bank.parent / "execution_source").mkdir()
    (bank.parent / "execution_source/engine.py").write_text("# synthetic capture engine\n")
    protocol = {"source": {
        "train_context": {"path": str(train.relative_to(tmp_path)), "sha256": cli.sha(train)},
        "holdout_context": {"path": str(holdout.relative_to(tmp_path)), "sha256": cli.sha(holdout)}},
        "calibration": {"generated": {"customers": 1000, "seed": 1042,
            "initial_bank": str(bank.relative_to(tmp_path)), "initial_bank_sha256": cli.sha(bank)},
            "transport": "synthetic scenario"}}
    (output / "protocol.json").write_text(json.dumps(protocol))
    monkeypatch.setattr(cli, "ROOT", tmp_path)
    monkeypatch.setattr(cli, "BRIDGE", bridge)
    monkeypatch.setattr(cli, "RECORDS", records)
    monkeypatch.setattr(cli, "PROTOCOL_SHA256", cli.sha(output / "protocol.json"))
    monkeypatch.setattr(cli, "versions", lambda: {"synthetic": "1"})
    monkeypatch.setattr(cli, "load_config", lambda path: {"source_simulation": {}})
    roles = ["P1", "P0", "P3", "P2"]
    propensity = {"train_only": True, "training_users": len(users)}
    monkeypatch.setattr(cli.source, "fit_propensity", lambda context: deepcopy(propensity))
    monkeypatch.setattr(cli.source, "anchor_day_activity", lambda path, ids, anchor: np.zeros(len(ids), bool))

    def analyze(context, bridge, fitted, **kwargs):
        assert fitted == propensity
        assert kwargs["shrink"] is True
        return {"outcomes": {outcome: {"personas": {role: {"target": .25, "se": .1}
            for role in roles}} for outcome in cli.OUTCOMES}}

    monkeypatch.setattr(cli.source, "analyze_context", analyze)

    class Evaluator:
        canonical = {"persona_transport": {"cluster_personas": roles}}
        shopping, gmm = {}, {}

        @classmethod
        def from_protocol(cls, actual):
            assert actual == protocol
            return cls()

        def evaluate(self, strengths):
            return {"delta": (np.asarray(strengths) / 20).tolist(), "seconds": .0001}

    monkeypatch.setattr(cli.runtime, "PairedEvaluator", Evaluator)
    monkeypatch.setattr(cli.runtime, "candidate_asset",
        lambda canonical, strengths, shopping, gmm: {"synthetic_strengths": strengths})
    opened = []
    original_load = np.load

    def load_spy(path, *args, **kwargs):
        opened.append(Path(path))
        assert Path(path) != holdout, "source/calibrate crossed the sealed holdout boundary"
        return original_load(path, *args, **kwargs)

    monkeypatch.setattr(cli.np, "load", load_spy)
    return cli, output, protocol, opened, train, holdout


def test_successful_source_and_calibrate_never_load_holdout(stages):
    cli, output, protocol, opened, train, holdout = stages
    report = cli.run("source", output)
    assert report["holdout_opened"] is False
    result = cli.run("calibrate", output, max_seconds=100)
    assert result["status"] == "converged"
    assert result["sweeps_used"] == 1
    assert opened == [train]
    assert holdout.read_bytes() == b"SEALED, intentionally not a valid NPZ"
    frozen = cli.read(output / "calibration_frozen.json")
    assert frozen["candidate_sha256"] == cli.sha(output / "candidate_canonical.json")
    assert frozen["holdout_expected_sha256"] == protocol["source"]["holdout_context"]["sha256"]
    assert str(holdout.resolve()) not in frozen["file_sha256"]
    for stage in ("source", "calibrate"):
        with pytest.raises(ValueError, match="refusing overwrite"):
            cli.run(stage, output)
    assert opened == [train]


def test_calibration_timing_stop_preserves_seal_and_does_not_freeze(stages, monkeypatch):
    cli, output, _, opened, train, _ = stages
    cli.run("source", output)
    clock = [0.]
    original_evaluate = cli.runtime.PairedEvaluator.evaluate

    def slow_evaluate(evaluator, strengths):
        result = original_evaluate(evaluator, strengths)
        clock[0] += 1.
        result["seconds"] = 1.
        return result

    monkeypatch.setattr(cli.runtime.PairedEvaluator, "evaluate", slow_evaluate)
    monkeypatch.setattr(cli.time, "monotonic", lambda: clock[0])
    result = cli.run("calibrate", output, max_seconds=.1)
    assert result["status"] == "stopped_timing"
    assert len(result["evaluations"]) == 1
    assert result["sweeps_used"] == 0
    assert opened == [train]
    assert not (output / "candidate_canonical.json").exists()
    assert not (output / "calibration_frozen.json").exists()
    with pytest.raises(ValueError, match="refusing overwrite"):
        cli.run("calibrate", output)


def test_frozen_mismatch_refuses_holdout_before_any_open(stages):
    cli, output, _, opened, train, _ = stages
    cli.run("source", output)
    cli.run("calibrate", output, max_seconds=100)
    (output / "candidate_canonical.json").write_text("{}")
    with pytest.raises(ValueError, match="changed since calibration freeze"):
        cli.run("holdout", output)
    assert opened == [train]
    assert not (output / "holdout_opened.json").exists()


def test_solver_bisection_bounds_gauss_seidel_and_nonpositive_targets():
    cli = _module()
    calls = []

    def evaluate(strengths):
        assert strengths.shape == (4, 2)
        assert ((strengths >= 0) & (strengths <= 20)).all()
        calls.append(strengths.copy())
        return {"delta": (strengths / 20).tolist(), "seconds": .001}

    targets = np.full((4, 2), .25)
    targets[0, 0] = -.01
    result = cli.solve(evaluate, targets, np.full((4, 2), .1))
    assert result["strengths"][0][0] == 0.
    np.testing.assert_allclose(np.asarray(result["strengths"]).ravel()[1:], 5.)
    assert result["sweeps_used"] == 1
    assert result["unreachable_cells"] == [{"persona_index": 0, "outcome": "purchase_any",
        "reason": "unreachable_sign_under_frozen_q"}]
    assert any(row[0, 1] == 5. and row[1, 0] == 20. for row in calls)
    assert len({tuple(row.ravel()) for row in calls}) == len(calls)


def test_solver_keeps_eight_sweep_limit_and_original_tolerance():
    cli = _module()
    result = cli.solve(lambda strengths: {"delta": np.zeros((4, 2)).tolist(), "seconds": .001},
                       np.full((4, 2), .2), np.full((4, 2), .1))
    assert result["status"] == "not_converged"
    assert result["sweeps_used"] == 8
    assert len(result["unreachable_cells"]) == 8
    np.testing.assert_allclose(result["tolerance"], .01)
