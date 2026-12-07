"""통합 진입점(src/main.py): 모듈 명령 구성, 설정 우선순위, 다시 실행 규칙, 결과 내보내기."""
import importlib.util
import json
import os
import shutil
import sys
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
SHARED = ROOT / "config" / "config.yaml"
_spec = importlib.util.spec_from_file_location("capstone_main", ROOT / "src" / "main.py")
M = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = M
_spec.loader.exec_module(M)


def _config(tmp_path, **sections):
    """결과 위치가 모두 tmp_path 안인 설정 파일."""
    document = {
        "data": {"dataset_dir": str(tmp_path / "data/dataset"), "feature_dir": str(tmp_path / "data/features")},
        "outputs": {"models_dir": str(tmp_path / "models"), "results_dir": str(tmp_path / "results")},
        "uplift": {"output_dir": str(tmp_path / "work/uplift")},
        "retention": {"output_dir": str(tmp_path / "work/retention")},
        **sections,
    }
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return path


def _data(tmp_path):
    for name in ("data/dataset/raw.sqlite", "data/features/feature_store.parquet"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")


class Modules:
    """모듈 명령 대신 실행 순서를 기록하고, 각 모듈이 남기는 파일을 만든다."""

    def __init__(self, tmp_path, fail=None, skip=()):
        self.tmp_path, self.fail, self.skip, self.calls = tmp_path, fail, skip, []

    def __call__(self, argv):
        assert argv[0] == sys.executable and argv[1] == "-m"
        name = " ".join(argv[2:5 if argv[2] == "cli" else 4 if argv[2] in ("retention", "clv") else 3])
        self.calls.append(name)
        if name == self.fail:
            return 7
        files = {
            "cli v4 generate": {"data/dataset/raw.sqlite": "", "data/dataset/raw.manifest.json": "{}"},
            "cli v4 features": {"data/features/feature_store.parquet": "", "data/features/manifest.json": "{}"},
            "retention train": {
                "work/retention/run_status.json": json.dumps({"status": "complete", "model_version": "abc123"}),
                "work/retention/bundle.joblib": "bundle", "work/retention/metrics.json": "{}",
                "work/retention/comparison.md": "# comparison", "work/retention/shap_summary.png": "png",
                "work/retention/shap_importance.csv": "feature,mean_abs_shap\n",
                "work/retention/lstm.pt": "not exported"},
            "uplift.train": {
                "work/uplift/uplift_predictions.csv": "customer_id,model_version,segment\nU1,kit36-purchase28d-v1,Persuadables\n",
                "work/uplift/evaluation.csv": "model\n", "work/uplift/qini_curve.csv": "x\n",
                "work/uplift/qini_decile_curve.csv": "x\n", "work/uplift/dataset.parquet": "",
                "work/uplift/tlearner.pkl": "t", "work/uplift/xlearner.pkl": "x", "work/uplift/hlearner.pkl": "h"},
            "clv run": {
                "results/clv/registry.json": "{}", "results/clv/splits.csv": "customer_id\n",
                "results/clv/model_card.json": json.dumps(
                    {"final_model": "xgboost", "model_versions": {"baseline": "clv-0.5.0+baseline.1",
                                                                  "xgboost": "clv-0.5.0+xgboost.150492653b2f"}}),
                "results/clv/models/xgboost/xgboost_model.json": "{}", "results/clv/reports/evaluation.json": "{}",
                "results/clv_predictions.csv": "customer_id\n"},
        }.get(name, {})
        for relative, text in files.items():
            if relative in self.skip:
                continue
            path = self.tmp_path / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
        return 0


def _files(folder):
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())


# --- 설정과 우선순위 ---

def test_shared_config_sections_equal_code_defaults():
    document = yaml.safe_load(SHARED.read_text(encoding="utf-8"))
    assert document["simulator"] == M.SIMULATOR_DEFAULTS
    assert document["outputs"] == M.OUTPUT_DEFAULTS
    settings = M.load_settings(SHARED)
    assert settings.dataset_dir == ROOT / "data/dataset" and settings.feature_dir == ROOT / "data/features"
    assert settings.models_dir == ROOT / "models" and settings.results_dir == ROOT / "results"
    assert settings.retention_dir == ROOT / document["retention"]["output_dir"]
    assert settings.uplift_dir == ROOT / document["uplift"]["output_dir"]


def test_precedence_is_command_line_then_config_then_default(tmp_path):
    config = _config(tmp_path, simulator={"customers": 500, "mode": "small"})
    settings = M.load_settings(config)
    assert (settings.simulator["customers"], settings.simulator["mode"]) == (500, "small")    # 설정 파일
    assert (settings.simulator["seed"], settings.simulator["weeks"]) == (42, 104)              # 코드 기본값
    settings = M.load_settings(config, customers=300, seed=7, results_dir=tmp_path / "elsewhere")
    assert (settings.simulator["customers"], settings.simulator["seed"]) == (300, 7)           # 명령행
    assert settings.results_dir == tmp_path / "elsewhere" and settings.models_dir == tmp_path / "models"


def test_sections_missing_from_an_old_config_use_defaults(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({"data": {"dataset_dir": "data/dataset", "feature_dir": "data/features"}}),
                    encoding="utf-8")
    settings = M.load_settings(path)
    assert settings.simulator == M.SIMULATOR_DEFAULTS
    assert settings.models_dir == ROOT / "models" and settings.uplift_dir == ROOT / "uplift/artifacts"
    assert settings.retention_dir is None
    with pytest.raises(M.MainError, match="retention.output_dir"):
        M.commands("train", settings)


@pytest.mark.parametrize("sections, message", [
    ({"simulator": {"n_customers": 300}}, "알 수 없는 simulator 설정"),
    ({"outputs": {"model_dir": "models"}}, "알 수 없는 outputs 설정"),
    ({"simulator": {"mode": "tiny"}}, "simulator.mode"),
    ({"simulator": {"coupon_mode": "assign"}}, "coupon_ratio"),
    ({"simulator": {"coupon_ratio": 0.25}}, "assign일 때만"),
    ({"outputs": {"models_dir": "."}}, "저장소 루트"),
    ({"data": {"dataset_dir": "data/dataset"}}, "data.feature_dir"),
])
def test_invalid_settings_are_rejected(tmp_path, sections, message):
    with pytest.raises(M.MainError, match=message):
        M.load_settings(_config(tmp_path, **sections))


# --- 모듈 명령 ---

def test_commands_for_the_shared_config_are_the_documented_module_commands():
    settings = M.load_settings(SHARED)
    path = lambda text: str(Path(text))
    assert [argv[1:] for argv in M.commands("simulate", settings)] == [
        ["-m", "cli", "v4", "generate", "--config", path("simulator/src/simulate/v4/config/population.yaml"),
         "--mode", "full", "--n-customers", "20000", "--weeks", "104", "--seed", "42", "--coupon-mode", "auto",
         "--output", path("data/dataset")],
        ["-m", "cli", "v4", "validate", "--data", path("data/dataset/raw.sqlite")],
        ["-m", "cli", "v4", "features", "--data", path("data/dataset"), "--output", path("data/features")],
    ]
    config = path("config/config.yaml")
    assert [argv[1:] for argv in M.commands("train", settings)] == [
        ["-m", "retention", "train", "--config", config, "--output", path("retention/artifacts/simulator_run_001")]]
    assert [argv[1:] for argv in M.commands("uplift", settings)] == [
        ["-m", "uplift.train", "--config", config, "--out", path("uplift/artifacts")]]
    assert [argv[1:] for argv in M.commands("clv", settings)] == [
        ["-m", "clv", "run", "--config", config, "--output", path("results/clv"),
         "--predictions", path("results/clv_predictions.csv")]]
    assert all(argv[0] == sys.executable for mode in M.PIPELINE for argv in M.commands(mode, settings))


def test_coupon_assignment_is_passed_to_the_simulator(tmp_path):
    section = {"coupon_mode": "assign", "coupon_ratio": 0.25, "coupon_assignment_seed": 7}
    generate = M.commands("simulate", M.load_settings(_config(tmp_path, simulator=section)))[0]
    assert generate[generate.index("--coupon-mode"):generate.index("--output")] == [
        "--coupon-mode", "assign", "--coupon-ratio", "0.25", "--coupon-assignment-seed", "7"]
    generate = M.commands("simulate", M.load_settings(_config(tmp_path, simulator={"coupon_mode": "none"})))[0]
    assert "--coupon-ratio" not in generate and generate[generate.index("--coupon-mode") + 1] == "none"


def test_module_commands_run_from_the_root_with_simulator_and_root_on_the_path(monkeypatch):
    monkeypatch.setenv("PYTHONPATH", "already-set")
    assert M.module_environment()["PYTHONPATH"] == os.pathsep.join(
        [str(ROOT / "simulator" / "src"), str(ROOT), "already-set"])
    seen = {}
    monkeypatch.setattr(M.subprocess, "run", lambda argv, **options: seen.update(options, argv=argv)
                        or type("Done", (), {"returncode": 5})())
    assert M.run_command(["python", "-m", "clv"]) == 5
    assert seen["cwd"] == ROOT and seen["env"]["PYTHONPATH"].startswith(str(ROOT / "simulator" / "src"))


# --- 실행 순서와 내보내기 ---

def test_all_runs_every_connected_step_in_order_and_exports(tmp_path, capsys):
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", str(_config(tmp_path))], runner=modules) == 0
    assert modules.calls == ["cli v4 generate", "cli v4 validate", "cli v4 features",
                             "retention train", "uplift.train", "clv run"]
    assert _files(tmp_path / "models") == [
        "clv/clv-0.5.0+xgboost.150492653b2f/model_card.json",
        "clv/clv-0.5.0+xgboost.150492653b2f/models/xgboost/xgboost_model.json",
        "clv/clv-0.5.0+xgboost.150492653b2f/registry.json",
        "clv/clv-0.5.0+xgboost.150492653b2f/splits.csv",
        "retention/abc123/bundle.joblib", "retention/abc123/run_status.json",
        "uplift/kit36-purchase28d-v1/hlearner.pkl", "uplift/kit36-purchase28d-v1/tlearner.pkl",
        "uplift/kit36-purchase28d-v1/xlearner.pkl",
    ]
    assert sorted(path.name for path in (tmp_path / "results").iterdir()) == [
        "clv", "clv_predictions.csv", "retention_comparison.md", "retention_metrics.json", "shap_importance.csv",
        "shap_summary.png", "uplift_evaluation.csv", "uplift_predictions.csv", "uplift_qini_curve.csv",
        "uplift_qini_decile_curve.csv"]
    assert (tmp_path / "results/shap_summary.png").read_text() == "png"            # 모듈 파일 그대로
    assert "[optimize] 연결되지 않아 실행하지 않았다" in capsys.readouterr().out


def test_first_failure_stops_the_run_and_shows_the_command(tmp_path, capsys):
    modules = Modules(tmp_path, fail="retention train")
    assert M.main(["--mode", "all", "--config", str(_config(tmp_path))], runner=modules) == 7
    assert modules.calls[-1] == "retention train" and "uplift.train" not in modules.calls
    error = capsys.readouterr().err
    assert "실패(종료 코드 7)" in error and "python -m retention train --config" in error
    assert not (tmp_path / "models").exists()


def test_a_file_the_module_did_not_write_is_reported_not_invented(tmp_path, capsys):
    _data(tmp_path)
    modules = Modules(tmp_path, skip=("work/retention/shap_summary.png",))
    assert M.main(["--mode", "train", "--config", str(_config(tmp_path))], runner=modules) == 1
    assert "모듈이 만들지 않은 파일이 있다(retention)" in capsys.readouterr().err
    assert not (tmp_path / "results/shap_summary.png").exists()


def test_single_modes_need_the_simulator_data(tmp_path, capsys):
    modules = Modules(tmp_path)
    assert M.main(["--mode", "uplift", "--config", str(_config(tmp_path))], runner=modules) == 1
    assert modules.calls == [] and "--mode simulate" in capsys.readouterr().err


def test_dry_run_prints_the_commands_and_runs_nothing(tmp_path, capsys):
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--dry-run", "--config", str(_config(tmp_path))], runner=modules) == 0
    assert modules.calls == [] and not (tmp_path / "models").exists()
    assert "$ python -m uplift.train --config" in capsys.readouterr().out


# --- 다시 실행 규칙 ---

def test_existing_results_stop_the_run_before_any_command(tmp_path, capsys):
    _data(tmp_path)
    config = str(_config(tmp_path))
    assert M.main(["--mode", "uplift", "--config", config], runner=Modules(tmp_path)) == 0
    again = Modules(tmp_path)
    assert M.main(["--mode", "uplift", "--config", config], runner=again) == 1
    assert again.calls == []
    error = capsys.readouterr().err
    assert "이미 결과가 있어 멈춘다(uplift)" in error and "--overwrite" in error
    # all은 뒤 단계의 결과만 남아 있어도 데이터를 만들기 전에 멈춘다.
    shutil.rmtree(tmp_path / "data")
    everything = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=everything) == 1 and everything.calls == []
    assert "이미 결과가 있어 멈춘다(uplift)" in capsys.readouterr().err


def test_overwrite_replaces_only_this_modes_previous_results(tmp_path):
    _data(tmp_path)
    config = str(_config(tmp_path))
    for mode in ("train", "uplift"):
        assert M.main(["--mode", mode, "--config", config], runner=Modules(tmp_path)) == 0
    stale = tmp_path / "work/uplift/stale.txt"
    stale.write_text("old")
    (tmp_path / "results/uplift_evaluation.csv").write_text("old")
    assert M.main(["--mode", "uplift", "--config", config, "--overwrite"], runner=Modules(tmp_path)) == 0
    assert not stale.exists() and (tmp_path / "results/uplift_evaluation.csv").read_text() == "model\n"
    assert _files(tmp_path / "models/uplift") == ["kit36-purchase28d-v1/hlearner.pkl",
                                                  "kit36-purchase28d-v1/tlearner.pkl",
                                                  "kit36-purchase28d-v1/xlearner.pkl"]
    assert (tmp_path / "models/retention/abc123/bundle.joblib").exists()            # 다른 모드의 결과는 그대로
    assert (tmp_path / "results/shap_summary.png").exists()


def test_overwrite_refuses_a_folder_that_is_not_a_previous_result(tmp_path, capsys):
    _data(tmp_path)
    config = str(_config(tmp_path))
    keep = tmp_path / "work/uplift/notes.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("mine")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "uplift", "--config", config, "--overwrite"], runner=modules) == 1
    assert keep.read_text() == "mine" and modules.calls == []
    assert "이전 결과로 보이지 않아 지우지 않는다" in capsys.readouterr().err


def test_overwrite_checks_every_folder_before_deleting_any(tmp_path):
    config = str(_config(tmp_path))
    assert M.main(["--mode", "simulate", "--config", config], runner=Modules(tmp_path)) == 0
    (tmp_path / "data/features/manifest.json").unlink()
    (tmp_path / "data/features/feature_store.parquet").unlink()
    (tmp_path / "data/features/unrelated.txt").write_text("mine")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "simulate", "--config", config, "--overwrite"], runner=modules) == 1
    assert (tmp_path / "data/dataset/raw.sqlite").exists() and modules.calls == []


# --- optimize와 명령행 ---

def test_optimize_reports_what_is_missing_and_runs_nothing(tmp_path, capsys):
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--budget", "50000000", "--config", str(_config(tmp_path))],
                  runner=modules) == M.NOT_CONNECTED == 3
    error = capsys.readouterr().err
    assert modules.calls == [] and not (tmp_path / "results").exists()
    for evidence in ("final_strategy/weekly_v2.py", "final_strategy/weekly_prediction_adapter.py",
                     "python -m final_strategy weekly-v2"):
        assert evidence in error
    for name in ("weekly_v2.py", "weekly_prediction_adapter.py", "readme.md"):
        assert (ROOT / "final_strategy" / name).is_file()


@pytest.mark.parametrize("argv", [
    ["--mode", "optimize"],                              # 예산 없음
    ["--mode", "optimize", "--budget", "0"],
    ["--mode", "optimize", "--budget", "many"],
    ["--mode", "train", "--budget", "100"],
    ["--mode", "train", "--seed", "7"],
    ["--mode", "clv", "--customers", "300"],
    ["--mode", "deploy"],
])
def test_command_line_misuse_is_a_usage_error(argv):
    with pytest.raises(SystemExit) as stopped:
        M.main(argv, runner=lambda command: 0)
    assert stopped.value.code == 2
