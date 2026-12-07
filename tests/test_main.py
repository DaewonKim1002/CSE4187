"""통합 진입점(src/main.py): 모듈 명령 구성, 설정 우선순위, 폴더 배치, 다시 실행 규칙, 실행 기록, 결과 내보내기."""
import errno
import importlib.util
import json
import os
import shutil
import subprocess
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


@pytest.fixture(autouse=True)
def retention_package(tmp_path, monkeypatch):
    """Retention은 retention/ 안에만 쓴다. 테스트는 tmp_path/work를 그 폴더로 본다."""
    monkeypatch.setattr(M, "RETENTION_PACKAGE", tmp_path / "work")


def _monitor(tmp_path, **changes):
    return {"dataset_dir": str(tmp_path / "data/monitor/dataset"),
            "feature_dir": str(tmp_path / "data/monitor/features"), "output_dir": str(tmp_path / "work/monitor"), **changes}


def _config(tmp_path, drop=(), **sections):
    """결과 위치가 모두 tmp_path 안인 설정 파일. drop의 섹션은 뺀다."""
    document = {
        "data": {"dataset_dir": str(tmp_path / "data/dataset"), "feature_dir": str(tmp_path / "data/features")},
        "outputs": {"models_dir": str(tmp_path / "models"), "results_dir": str(tmp_path / "results")},
        "uplift": {"output_dir": str(tmp_path / "work/uplift")},
        "retention": {"output_dir": str(tmp_path / "work/retention")},
        "clv": {"seed": 42},
        "monitor": _monitor(tmp_path),
        **sections,
    }
    for name in drop:
        document.pop(name)
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump(document, sort_keys=False), encoding="utf-8")
    return str(path)


def _data(tmp_path):
    for name in ("data/dataset/raw.sqlite", "data/features/feature_store.parquet"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_bytes(b"x")


class Modules:
    """모듈 명령 대신 실행 순서를 기록하고, 명령이 준 출력 폴더(--output, --out)에 모듈이 남기는 파일을 쓴다.

    실제 모듈처럼 시뮬레이터, retention train, uplift.train은 비어 있지 않은 출력 폴더에 쓰지 않는다.
    fail은 명령 이름이나 (명령 이름, 출력 폴더)다. 실패하는 명령은 partial의 파일만 출력 폴더에 쓰고 7로 끝난다.
    """

    def __init__(self, tmp_path, fail=None, skip=(), partial=(), version="abc123"):
        self.tmp_path, self.fail, self.skip, self.partial, self.version = tmp_path, fail, skip, partial, version
        self.calls = []

    def __call__(self, argv):
        assert argv[0] == sys.executable and argv[1] == "-m"
        name = " ".join(argv[2:5 if argv[2] == "cli" else 4 if argv[2] in ("retention", "clv") else 3])
        self.calls.append(name)
        option = lambda flag: M.ROOT / argv[argv.index(flag) + 1] if flag in argv else None
        output = option("--out") or option("--output")
        if self.fail in (name, (name, output)):
            self._write({output / relative: "partial" for relative in self.partial})
            return 7
        if name in ("cli v4 generate", "cli v4 features", "retention train", "uplift.train") \
                and output.exists() and any(output.iterdir()):
            return 1
        if name == "retention evaluate" and not option("--bundle").is_file():
            return 1
        value = lambda flag: argv[argv.index(flag) + 1]
        files = {
            "cli v4 generate": lambda: {
                "raw.sqlite": f"seed {value('--seed')}", "manifest.json": "{}",
                "raw.manifest.json": json.dumps({"database_sha256": f"sha-{value('--seed')}-{value('--n-customers')}",
                                                 "metadata": {"seed": int(value("--seed"))}})},
            "cli v4 features": lambda: {"feature_store.parquet": "", "manifest.json": "{}"},
            "retention evaluate": lambda: {
                "monitoring_report.json": '{"alerts": []}', "evaluation.json": "{}", "ab_test_report.json": "{}",
                "ab_test_report.md": "# A/B", "evaluated_predictions.parquet": "not exported"},
            "retention train": lambda: {
                "run_status.json": json.dumps({"status": "complete", "model_version": self.version}),
                "bundle.joblib": "bundle", "metrics.json": "{}", "comparison.md": "# comparison",
                "shap_summary.png": "png", "shap_importance.csv": "feature,mean_abs_shap\n", "lstm.pt": "not exported"},
            "uplift.train": lambda: {
                "uplift_predictions.csv": "customer_id,model_version,segment\nU1,kit36-purchase28d-v1,Persuadables\n",
                "evaluation.csv": "model\n", "qini_curve.csv": "x\n", "qini_decile_curve.csv": "x\n",
                "dataset.parquet": "", "tlearner.pkl": "t", "xlearner.pkl": "x", "hlearner.pkl": "h"},
            "clv run": lambda: {
                "registry.json": "{}", "splits.csv": "customer_id\n", "models/baseline.json": "{}",
                "model_card.json": json.dumps(
                    {"final_model": "xgboost", "model_versions": {"baseline": "clv-0.5.0+baseline.1",
                                                                  "xgboost": "clv-0.5.0+xgboost.150492653b2f"}}),
                "models/xgboost/xgboost_model.json": "{}", "reports/evaluation.json": "{}",
                option("--predictions"): "customer_id\n"},
        }.get(name, dict)()
        self._write({output / relative: text for relative, text in files.items()})
        return 0

    def _write(self, files):
        for path, text in files.items():
            if path.relative_to(self.tmp_path).as_posix() not in self.skip:
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(text, encoding="utf-8")


def _files(folder):
    return sorted(path.relative_to(folder).as_posix() for path in folder.rglob("*") if path.is_file())


def _state(tmp_path):
    path = tmp_path / "results" / M.STATE_FILE
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}


ALL_CALLS = ["cli v4 generate", "cli v4 validate", "cli v4 features", "retention train", "uplift.train", "clv run",
             "cli v4 generate", "cli v4 validate", "cli v4 features", "retention evaluate"]


# --- 설정과 우선순위 ---

def test_shared_config_sections_equal_code_defaults():
    document = yaml.safe_load(SHARED.read_text(encoding="utf-8"))
    assert document["simulator"] == M.SIMULATOR_DEFAULTS
    assert document["outputs"] == M.OUTPUT_DEFAULTS
    assert document["monitor"] == M.MONITOR_DEFAULTS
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
    # 값이 비어 있으면(null) 기본값으로 착각하지 않고 멈춘다.
    ({"outputs": {"models_dir": None}}, r"outputs 설정에 값이 비어 있는 항목이 있다: \['models_dir'\]"),
    ({"simulator": {"customers": None}}, "simulator 설정에 값이 비어"),
    ({"monitor": {"seed": None}}, "monitor 설정에 값이 비어"),
    ({"uplift": {"output_dir": None}}, "uplift.output_dir가 비어 있다"),
    ({"retention": ["output_dir"]}, "retention 섹션은"),
])
def test_invalid_settings_are_rejected(tmp_path, sections, message):
    with pytest.raises(M.MainError, match=message):
        M.load_settings(_config(tmp_path, **sections))


# --- 폴더 배치 ---

@pytest.mark.parametrize("change, message", [
    (lambda t: {"monitor": _monitor(t, output_dir=str(t / "work/retention"))},
     "monitor.output_dir와 retention.output_dir가 같은 폴더다"),
    (lambda t: {"monitor": _monitor(t, output_dir=str(t / "work"))},
     "monitor.output_dir와 retention.output_dir가 한쪽이 다른 쪽 안에 있다"),
    (lambda t: {"monitor": _monitor(t, dataset_dir=str(t / "data/dataset"))},
     "data.dataset_dir와 monitor.dataset_dir가 같은 폴더다"),
    (lambda t: {"uplift": {"output_dir": str(t / "results/uplift")}}, "uplift.output_dir와 outputs.results_dir"),
    (lambda t: {"outputs": {"models_dir": str(t / "models"), "results_dir": str(t / "models/results")}},
     "outputs.models_dir와 outputs.results_dir"),
])
def test_folders_that_one_mode_deletes_must_not_overlap_another(tmp_path, capsys, change, message):
    config = _config(tmp_path, **change(tmp_path))
    with pytest.raises(M.MainError, match=message):
        M.load_settings(config)
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--dry-run", "--config", config], runner=modules) == 1 and modules.calls == []
    assert message in capsys.readouterr().err


@pytest.mark.parametrize("change, message", [
    (lambda t: {"outputs": {"models_dir": str(t / "models"), "results_dir": "src"}}, "저장소의 src 폴더"),
    (lambda t: {"uplift": {"output_dir": "retention"}}, "저장소의 retention 폴더"),
    (lambda t: {"data": {"dataset_dir": "data", "feature_dir": str(t / "features")}}, "저장소의 data 폴더"),
    (lambda t: {"outputs": {"models_dir": str(ROOT.parent), "results_dir": str(t / "results")}}, "저장소 루트"),
    (lambda t: {"monitor": _monitor(t, feature_dir=".")}, "저장소 루트"),
    (lambda t: {"data": {"dataset_dir": str(t / "dataset"), "feature_dir": "uplift/Tlearner"}}, r"소스 코드\(\.py\)"),
])
def test_folders_must_not_cover_the_repository(tmp_path, change, message):
    with pytest.raises(M.MainError, match=message):
        M.load_settings(_config(tmp_path, **change(tmp_path)))


def test_repository_dirs_lists_every_tracked_top_level_folder():
    try:
        tracked = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git 저장소가 아니다")
    folders = {line.split("/")[0] for line in tracked.splitlines() if "/" in line}
    assert folders <= set(M.REPOSITORY_DIRS)


def test_retention_folders_must_be_inside_the_retention_package(tmp_path, capsys):
    _data(tmp_path)
    outside = _config(tmp_path, retention={"output_dir": str(tmp_path / "elsewhere/retention")})
    modules = Modules(tmp_path)
    assert M.main(["--mode", "train", "--config", outside], runner=modules) == 1 and modules.calls == []
    assert "retention.output_dir는 retention/ 안이어야 한다" in capsys.readouterr().err
    assert M.main(["--mode", "all", "--dry-run", "--config", outside], runner=modules) == 1
    assert M.main(["--mode", "uplift", "--dry-run", "--config", outside], runner=modules) == 0   # 쓰지 않는 모드
    capsys.readouterr()
    outside = _config(tmp_path, monitor=_monitor(tmp_path, output_dir=str(tmp_path / "elsewhere/monitor")))
    assert M.main(["--mode", "monitor", "--dry-run", "--config", outside], runner=modules) == 1
    assert "monitor.output_dir는 retention/ 안이어야 한다" in capsys.readouterr().err and modules.calls == []


def test_deletion_does_not_follow_a_link(tmp_path, capsys):
    shared = tmp_path / "shared_features"
    shared.mkdir()
    for name in ("feature_store.parquet", "manifest.json"):
        (shared / name).write_text("shared")
    (tmp_path / "data/dataset").mkdir(parents=True)
    (tmp_path / "data/dataset/raw.sqlite").write_text("old")
    try:
        (tmp_path / "data/features").symlink_to(shared, target_is_directory=True)
    except OSError:
        pytest.skip("링크를 만들 수 없다")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "simulate", "--overwrite", "--config", _config(tmp_path)], runner=modules) == 1
    assert "링크라서 지우지 않는다" in capsys.readouterr().err and modules.calls == []
    assert (tmp_path / "data/dataset/raw.sqlite").read_text() == "old"                    # 아무것도 지우지 않았다
    assert _files(shared) == ["feature_store.parquet", "manifest.json"]


def test_deletion_refuses_a_folder_with_source_code(tmp_path, capsys):
    _data(tmp_path)
    config = _config(tmp_path)
    assert M.main(["--mode", "train", "--config", config], runner=Modules(tmp_path)) == 0
    tool = tmp_path / "models/retention/old/tool.py"
    tool.parent.mkdir()
    tool.write_text("")
    (tool.parent / "bundle.joblib").write_text("bundle")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "train", "--overwrite", "--config", config], runner=modules) == 1
    assert "소스 코드나 .git이 있는 폴더라서 지우지 않는다" in capsys.readouterr().err and modules.calls == []
    assert tool.exists() and (tmp_path / "models/retention/abc123/bundle.joblib").exists()


def test_a_folder_that_cannot_itself_be_removed_is_emptied_and_reused(tmp_path, monkeypatch):
    """Docker의 bind mount 지점은 안을 비울 수 있지만 폴더 자체는 지울 수 없다(Device or resource busy)."""
    _data(tmp_path)
    config = _config(tmp_path)
    assert M.main(["--mode", "uplift", "--config", config], runner=Modules(tmp_path)) == 0
    (tmp_path / "work/uplift/stale.txt").write_text("old")
    mount, rmdir = tmp_path / "work/uplift", os.rmdir

    def busy(path, *args, **kwargs):
        if Path(path) == mount:
            raise OSError(errno.EBUSY, "Device or resource busy", str(path))
        return rmdir(path, *args, **kwargs)

    monkeypatch.setattr(M.os, "rmdir", busy)
    modules = Modules(tmp_path)
    assert M.main(["--mode", "uplift", "--overwrite", "--config", config], runner=modules) == 0
    assert modules.calls == ["uplift.train"] and not (mount / "stale.txt").exists()
    assert (mount / "evaluation.csv").exists()


def test_a_file_that_cannot_be_removed_stops_the_run(tmp_path, monkeypatch, capsys):
    _data(tmp_path)
    config = _config(tmp_path)
    assert M.main(["--mode", "uplift", "--config", config], runner=Modules(tmp_path)) == 0
    unlink = os.unlink

    def locked(path, *args, **kwargs):
        if Path(path).name == "tlearner.pkl":
            raise PermissionError(errno.EACCES, "Permission denied", str(path))
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(M.os, "unlink", locked)
    modules = Modules(tmp_path)
    assert M.main(["--mode", "uplift", "--overwrite", "--config", config], runner=modules) == 1
    assert "지우지 못해 멈춘다" in capsys.readouterr().err and modules.calls == []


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


def test_modes_stop_before_running_when_their_config_section_is_missing(tmp_path, capsys):
    _data(tmp_path)
    for drop, mode in (("clv", "clv"), ("clv", "all"), ("retention", "train"), ("retention", "monitor")):
        config = _config(tmp_path, drop=(drop,))
        for dry_run in ([], ["--dry-run"]):
            modules = Modules(tmp_path)
            assert M.main(["--mode", mode, "--config", config, *dry_run], runner=modules) == 1 and modules.calls == []
            assert f"{drop} 섹션이 없다" in capsys.readouterr().err
    # Uplift는 섹션이 없으면 코드 기본값으로 실행한다.
    settings = M.load_settings(_config(tmp_path, drop=("uplift",)))
    M._check_modes(("uplift",), settings)
    assert settings.uplift_dir == ROOT / "uplift/artifacts"


# --- 실행 순서와 내보내기 ---

def test_all_runs_every_connected_step_in_order_and_exports(tmp_path, capsys):
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", _config(tmp_path)], runner=modules) == 0
    assert modules.calls == ALL_CALLS
    assert _files(tmp_path / "models") == [
        "clv/clv-0.5.0+xgboost.150492653b2f/model_card.json",
        "clv/clv-0.5.0+xgboost.150492653b2f/models/baseline.json",
        "clv/clv-0.5.0+xgboost.150492653b2f/models/xgboost/xgboost_model.json",
        "clv/clv-0.5.0+xgboost.150492653b2f/registry.json",
        "clv/clv-0.5.0+xgboost.150492653b2f/splits.csv",
        "retention/abc123/bundle.joblib", "retention/abc123/run_status.json",
        "uplift/kit36-purchase28d-v1/hlearner.pkl", "uplift/kit36-purchase28d-v1/tlearner.pkl",
        "uplift/kit36-purchase28d-v1/xlearner.pkl",
    ]
    assert sorted(path.name for path in (tmp_path / "results").iterdir()) == [
        "ab_test_report.json", "ab_test_report.md", "clv", "clv_predictions.csv", "monitoring_report.json",
        "pipeline_state.json", "retention_comparison.md", "retention_independent_evaluation.json",
        "retention_metrics.json", "shap_importance.csv", "shap_summary.png", "uplift_evaluation.csv",
        "uplift_predictions.csv", "uplift_qini_curve.csv", "uplift_qini_decile_curve.csv"]
    assert (tmp_path / "results/shap_summary.png").read_text() == "png"            # 모듈 파일 그대로
    assert (tmp_path / "work/monitor/monitoring_report.json").is_file()            # 명령이 준 폴더에 썼다
    assert "[optimize] 연결되지 않아 실행하지 않았다" in capsys.readouterr().out


def test_first_failure_stops_the_run_and_shows_the_command(tmp_path, capsys):
    modules = Modules(tmp_path, fail="retention train")
    assert M.main(["--mode", "all", "--config", _config(tmp_path)], runner=modules) == 7
    assert modules.calls[-1] == "retention train" and "uplift.train" not in modules.calls
    error = capsys.readouterr().err
    assert "실패(종료 코드 7)" in error and "python -m retention train --config" in error
    assert not (tmp_path / "models").exists()


def test_a_file_the_module_did_not_write_is_reported_not_invented(tmp_path, capsys):
    _data(tmp_path)
    modules = Modules(tmp_path, skip=("work/retention/shap_summary.png",))
    assert M.main(["--mode", "train", "--config", _config(tmp_path)], runner=modules) == 1
    assert "모듈이 만들지 않은 파일이 있다(retention)" in capsys.readouterr().err
    assert not (tmp_path / "results/shap_summary.png").exists()


def test_single_modes_need_the_simulator_data(tmp_path, capsys):
    modules = Modules(tmp_path)
    assert M.main(["--mode", "uplift", "--config", _config(tmp_path)], runner=modules) == 1
    assert modules.calls == [] and "--mode simulate" in capsys.readouterr().err


def test_dry_run_prints_the_commands_and_checks_neither_inputs_nor_results(tmp_path, capsys):
    config = _config(tmp_path)
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--dry-run", "--config", config], runner=modules) == 0
    assert modules.calls == [] and not (tmp_path / "models").exists()
    assert "$ python -m uplift.train --config" in capsys.readouterr().out
    assert M.main(["--mode", "uplift", "--dry-run", "--config", config], runner=modules) == 0   # 데이터가 없어도
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path)) == 0
    assert M.main(["--mode", "all", "--dry-run", "--config", config], runner=modules) == 0      # 결과가 있어도
    assert modules.calls == []


# --- 다시 실행 규칙 ---

def test_existing_results_stop_the_run_before_any_command(tmp_path, capsys):
    _data(tmp_path)
    config = _config(tmp_path)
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
    config = _config(tmp_path)
    for mode in ("train", "uplift"):
        assert M.main(["--mode", mode, "--config", config], runner=Modules(tmp_path)) == 0
    stale = tmp_path / "work/uplift/stale.txt"
    stale.write_text("old")
    (tmp_path / "results/uplift_evaluation.csv").write_text("old")
    (tmp_path / "models/uplift/kit36-purchase28d-v1/tlearner.pkl").write_text("old")
    assert M.main(["--mode", "uplift", "--config", config, "--overwrite"], runner=Modules(tmp_path)) == 0
    assert not stale.exists() and (tmp_path / "results/uplift_evaluation.csv").read_text() == "model\n"
    assert _files(tmp_path / "models/uplift") == ["kit36-purchase28d-v1/hlearner.pkl",
                                                  "kit36-purchase28d-v1/tlearner.pkl",
                                                  "kit36-purchase28d-v1/xlearner.pkl"]
    assert (tmp_path / "models/uplift/kit36-purchase28d-v1/tlearner.pkl").read_text() == "t"   # 같은 버전 폴더를 바꿨다
    assert (tmp_path / "models/retention/abc123/bundle.joblib").exists()            # 다른 모드의 결과는 그대로
    assert (tmp_path / "results/shap_summary.png").exists()


def test_overwrite_replaces_the_old_model_version_folder(tmp_path):
    _data(tmp_path)
    config = _config(tmp_path)
    assert M.main(["--mode", "train", "--config", config], runner=Modules(tmp_path, version="v1")) == 0
    assert M.main(["--mode", "train", "--config", config, "--overwrite"], runner=Modules(tmp_path, version="v2")) == 0
    assert _files(tmp_path / "models/retention") == ["v2/bundle.joblib", "v2/run_status.json"]
    assert _state(tmp_path)["train"]["model_version"] == "v2"


def test_overwrite_on_clv_and_monitor(tmp_path):
    config = _config(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path)) == 0
    for leftover in ("results/clv/leftover.txt", "models/clv/clv-0.5.0+xgboost.150492653b2f/leftover.txt",
                     "work/monitor/leftover.txt", "data/monitor/dataset/leftover.txt"):
        (tmp_path / leftover).write_text("old")
    (tmp_path / "results/clv_predictions.csv").write_text("old")
    (tmp_path / "results/monitoring_report.json").write_text("old")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "clv", "--config", config, "--overwrite"], runner=modules) == 0
    assert M.main(["--mode", "monitor", "--config", config, "--overwrite"], runner=modules) == 0
    assert modules.calls == ["clv run", "cli v4 generate", "cli v4 validate", "cli v4 features", "retention evaluate"]
    assert not list(tmp_path.rglob("leftover.txt"))
    assert (tmp_path / "results/clv_predictions.csv").read_text() == "customer_id\n"
    assert (tmp_path / "results/monitoring_report.json").read_text() == '{"alerts": []}'
    assert (tmp_path / "data/dataset/raw.sqlite").exists() and (tmp_path / "models/retention/abc123").is_dir()


def test_overwrite_refuses_a_folder_that_is_not_a_previous_result(tmp_path, capsys):
    _data(tmp_path)
    config = _config(tmp_path)
    keep = tmp_path / "work/uplift/notes.txt"
    keep.parent.mkdir(parents=True)
    keep.write_text("mine")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "uplift", "--config", config, "--overwrite"], runner=modules) == 1
    assert keep.read_text() == "mine" and modules.calls == []
    assert "이전 결과로 보이지 않아 지우지 않는다" in capsys.readouterr().err


def test_overwrite_checks_every_folder_before_deleting_any(tmp_path):
    config = _config(tmp_path)
    assert M.main(["--mode", "simulate", "--config", config], runner=Modules(tmp_path)) == 0
    (tmp_path / "data/features/manifest.json").unlink()
    (tmp_path / "data/features/feature_store.parquet").unlink()
    (tmp_path / "data/features/unrelated.txt").write_text("mine")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "simulate", "--config", config, "--overwrite"], runner=modules) == 1
    assert (tmp_path / "data/dataset/raw.sqlite").exists() and modules.calls == []


@pytest.mark.parametrize("again", ["--overwrite", "--resume"])
def test_an_interrupted_clv_run_is_recognised_as_a_previous_result(tmp_path, again):
    """clv run은 models/, reports/를 쓴 뒤 registry.json, model_card.json을 쓴다. 그 전에 멈춘 폴더도 지울 수 있다."""
    _data(tmp_path)
    config = _config(tmp_path)
    partial = ("models/baseline.json", "reports/validation.json")
    assert M.main(["--mode", "clv", "--config", config], runner=Modules(tmp_path, fail="clv run", partial=partial)) == 7
    modules = Modules(tmp_path)
    assert M.main(["--mode", "clv", "--config", config, again], runner=modules) == 0
    assert modules.calls == ["clv run"] and (tmp_path / "results/clv/reports/validation.json").exists() is False


def test_a_leftover_training_lock_stops_train_before_anything_runs(tmp_path, capsys):
    """retention train은 <output_dir>.lock을 만들고 끝날 때 지운다. 멈춘 학습이 남긴 잠금 파일이 있으면 학습이 실패한다."""
    config = _config(tmp_path)
    lock = tmp_path / "work/retention.lock"
    lock.parent.mkdir(parents=True)
    lock.write_text(str(tmp_path / "work/retention"))
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=modules) == 1 and modules.calls == []
    error = capsys.readouterr().err
    assert os.path.realpath(lock) in error and "다른 학습이 실행 중이 아니면 이 파일을 지우고" in error
    assert lock.exists()                                                           # 직접 지우게 둔다


def test_optimize_reports_what_is_missing_and_runs_nothing(tmp_path, capsys):
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--budget", "50000000", "--config", _config(tmp_path)],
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


# --- monitor ---

def test_monitor_evaluates_the_trained_model_on_a_separate_run(tmp_path):
    settings = M.load_settings(_config(tmp_path))
    generate, _, features, evaluate = M.commands("monitor", settings)
    assert generate[generate.index("--seed") + 1] == "43" and generate[generate.index("--n-customers") + 1] == "10000"
    assert generate[generate.index("--output") + 1] == str(tmp_path / "data/monitor/dataset")   # 학습 데이터와 다른 폴더
    assert features[features.index("--output") + 1] == str(tmp_path / "data/monitor/features")
    assert evaluate[2:4] == ["retention", "evaluate"]
    assert evaluate[evaluate.index("--bundle") + 1] == str(tmp_path / "work/retention/bundle.joblib")
    assert evaluate[evaluate.index("--input") + 1] == str(tmp_path / "data/monitor/dataset")
    assert M.outputs("monitor", settings)[:3] == [tmp_path / "data/monitor/dataset", tmp_path / "data/monitor/features",
                                                 tmp_path / "work/monitor"]
    assert tmp_path / "models/retention" not in M.outputs("monitor", settings)   # 모델은 train의 결과다


def test_monitor_needs_a_trained_model_and_a_different_seed(tmp_path, capsys):
    modules = Modules(tmp_path)
    assert M.main(["--mode", "monitor", "--config", _config(tmp_path)], runner=modules) == 1
    assert "Retention 모델이 없다" in capsys.readouterr().err and modules.calls == []
    same_seed = _config(tmp_path, simulator={"seed": 43})
    assert M.main(["--mode", "all", "--config", same_seed], runner=modules) == 1
    assert "monitor.seed는 simulator.seed와 달라야 한다" in capsys.readouterr().err and modules.calls == []


def test_monitor_seed_is_compared_with_the_seed_of_the_training_data(tmp_path, capsys):
    config = _config(tmp_path)                                    # simulator.seed 42, monitor.seed 43
    assert M.main(["--mode", "simulate", "--config", config, "--seed", "43"], runner=Modules(tmp_path)) == 0
    assert M.main(["--mode", "train", "--config", config], runner=Modules(tmp_path)) == 0
    capsys.readouterr()
    for dry_run in ([], ["--dry-run"]):
        modules = Modules(tmp_path)
        assert M.main(["--mode", "monitor", "--config", config, *dry_run], runner=modules) == 1 and modules.calls == []
        error = capsys.readouterr().err
        assert "monitor.seed는 학습 데이터의 생성 seed" in error and "raw.manifest.json" in error


# --- 이어서 실행 ---

def test_resume_skips_finished_steps_and_rebuilds_from_the_first_unfinished_one(tmp_path, capsys):
    config = _config(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path, fail="uplift.train")) == 7
    (tmp_path / "work/uplift").mkdir(parents=True, exist_ok=True)
    (tmp_path / "work/uplift/dataset.parquet").write_text("left by the failed run", encoding="utf-8")
    capsys.readouterr()
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path)) == 1    # 그냥 다시 실행하면 멈춘다
    assert "--resume" in capsys.readouterr().err

    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config, "--resume"], runner=modules) == 0
    assert modules.calls == ALL_CALLS[4:]
    out = capsys.readouterr().out
    assert "[simulate] 이미 끝나 건너뛴다" in out and "[train] 이미 끝나 건너뛴다" in out
    assert (tmp_path / "work/uplift/dataset.parquet").read_text() == ""            # 실패한 실행의 찌꺼기를 지우고 다시 만들었다

    again = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config, "--resume"], runner=again) == 0
    assert again.calls == []                                                      # 다 끝났으면 아무것도 실행하지 않는다
    assert capsys.readouterr().out.count("이미 끝나 건너뛴다") == 5


def test_resume_copies_a_finished_training_and_rebuilds_later_steps(tmp_path, capsys):
    config = _config(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path)) == 0
    (tmp_path / "results/shap_summary.png").unlink()                              # 복사하다 멈췄다
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config, "--resume"], runner=modules) == 0
    assert modules.calls == ALL_CALLS[4:]                                         # Retention은 다시 학습하지 않는다
    assert "[train] 학습이 끝난 작업 폴더에서 결과만 복사한다" in capsys.readouterr().out
    assert (tmp_path / "results/shap_summary.png").read_text() == "png"


def test_resume_only_copies_a_training_run_by_hand(tmp_path, capsys):
    _data(tmp_path)
    config = _config(tmp_path)
    work = tmp_path / "work/retention"
    Modules(tmp_path, version="by-hand")([sys.executable, "-m", "retention", "train", "--config", config,
                                          "--output", str(work)])
    (work / "trained_for_two_hours.txt").write_text("keep")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "train", "--config", config, "--resume"], runner=modules) == 0
    assert modules.calls == [] and (work / "trained_for_two_hours.txt").exists()
    assert (tmp_path / "models/retention/by-hand/bundle.joblib").exists()
    assert (tmp_path / "results/retention_metrics.json").exists()
    assert "train" not in _state(tmp_path)                                      # 무엇으로 학습했는지 모르므로 적지 않는다
    # 학습이 끝나지 않은 작업 폴더는 다시 학습한다.
    (work / "run_status.json").write_text(json.dumps({"status": "failed"}))
    shutil.rmtree(tmp_path / "models")
    for name in ("bundle.joblib", "trained_for_two_hours.txt"):
        (work / name).unlink()
    modules = Modules(tmp_path)
    assert M.main(["--mode", "train", "--config", config, "--resume"], runner=modules) == 0
    assert modules.calls == ["retention train"]


def test_resume_keeps_a_finished_dataset_and_rebuilds_only_the_features(tmp_path, capsys):
    config = _config(tmp_path)
    assert M.main(["--mode", "simulate", "--config", config], runner=Modules(tmp_path, fail="cli v4 features")) == 7
    (tmp_path / "data/dataset/raw.sqlite").write_text("from the first run")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "simulate", "--config", config, "--resume"], runner=modules) == 0
    assert modules.calls == ["cli v4 validate", "cli v4 features"]
    assert (tmp_path / "data/dataset/raw.sqlite").read_text() == "from the first run"
    assert "[simulate] 끝난 데이터셋을 그대로 쓴다" in capsys.readouterr().out
    assert _state(tmp_path)["simulate"]["built_from"]["simulator"]["seed"] == 42


def test_resume_keeps_the_monitoring_data_and_reruns_the_rest(tmp_path):
    config = _config(tmp_path)
    fail = ("cli v4 features", tmp_path / "data/monitor/features")
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path, fail=fail)) == 7
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config, "--resume"], runner=modules) == 0
    assert modules.calls == ["cli v4 validate", "cli v4 features", "retention evaluate"]
    (tmp_path / "work/monitor/ab_test_report.md").unlink()                       # 평가만 다시
    (tmp_path / "results/ab_test_report.md").unlink()
    modules = Modules(tmp_path)
    assert M.main(["--mode", "monitor", "--config", config, "--resume"], runner=modules) == 0
    assert modules.calls == ["retention evaluate"]


# --- 실행 기록(pipeline_state.json) ---

def test_each_finished_step_records_what_it_was_built_from(tmp_path):
    config = _config(tmp_path, retention={"output_dir": str(tmp_path / "work/retention"), "trials": 2})
    assert M.main(["--mode", "all", "--config", config, "--customers", "300"], runner=Modules(tmp_path)) == 0
    state = _state(tmp_path)
    assert sorted(state) == sorted(M.PIPELINE)
    assert state["simulate"]["built_from"]["simulator"] == {**M.SIMULATOR_DEFAULTS, "customers": 300}
    train = state["train"]["built_from"]
    assert train["dataset_sha256"] == "sha-42-300" and train["retention"]["trials"] == 2
    assert state["train"]["model_version"] == "abc123"
    assert state["monitor"]["built_from"]["retention_model_version"] == "abc123"
    assert "seed" not in state["monitor"]["built_from"]["simulator"]
    # --overwrite는 그 모드의 기록만 새로 쓴다.
    assert M.main(["--mode", "simulate", "--config", config, "--overwrite", "--seed", "7"],
                  runner=Modules(tmp_path)) == 0
    refreshed = _state(tmp_path)
    assert refreshed["simulate"]["built_from"]["simulator"]["seed"] == 7 and refreshed["train"] == state["train"]


def test_resume_stops_when_the_settings_changed_since_a_step_finished(tmp_path, capsys):
    config = _config(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path)) == 0
    capsys.readouterr()
    for argv in (["--seed", "7"], ["--customers", "300"]):
        modules = Modules(tmp_path)
        assert M.main(["--mode", "all", "--config", config, "--resume", *argv], runner=modules) == 1
        error = capsys.readouterr().err
        assert modules.calls == [] and "  simulate: simulator 설정" in error and "--overwrite" in error
        assert "train:" not in error                                               # 데이터는 그대로다
    changed = _config(tmp_path, retention={"output_dir": str(tmp_path / "work/retention"), "trials": 2})
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", changed, "--resume"], runner=modules) == 1 and modules.calls == []
    error = capsys.readouterr().err
    assert "  train: retention 설정" in error and "simulate:" not in error and "uplift:" not in error


def test_resume_stops_when_the_training_data_changed(tmp_path, capsys):
    config = _config(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path)) == 0
    assert M.main(["--mode", "simulate", "--config", config, "--overwrite", "--seed", "7"],
                  runner=Modules(tmp_path)) == 0
    capsys.readouterr()
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config, "--resume", "--seed", "7"], runner=modules) == 1
    captured = capsys.readouterr()
    error = captured.err
    assert modules.calls == [] and "건너뛴다" not in captured.out                  # 멈출 때는 아무것도 건너뛰었다고 하지 않는다
    for mode in ("train", "uplift", "clv"):
        assert f"  {mode}: 학습 데이터(raw.sqlite)" in error
    assert "monitor:" not in error


def test_resume_stops_when_the_monitored_model_was_retrained(tmp_path, capsys):
    config = _config(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path)) == 0
    assert M.main(["--mode", "train", "--config", config, "--overwrite"], runner=Modules(tmp_path, version="v2")) == 0
    capsys.readouterr()
    modules = Modules(tmp_path)
    assert M.main(["--mode", "monitor", "--config", config, "--resume"], runner=modules) == 1 and modules.calls == []
    assert "  monitor: Retention 모델 버전" in capsys.readouterr().err


def test_resume_does_not_keep_a_dataset_made_with_other_settings(tmp_path, capsys):
    config = _config(tmp_path)
    assert M.main(["--mode", "simulate", "--config", config], runner=Modules(tmp_path, fail="cli v4 features")) == 7
    modules = Modules(tmp_path)
    assert M.main(["--mode", "simulate", "--config", config, "--resume", "--seed", "7"], runner=modules) == 1
    assert modules.calls == [] and "  simulate: simulator 설정" in capsys.readouterr().err


def test_resume_accepts_finished_steps_without_a_record(tmp_path, capsys):
    config = _config(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path)) == 0
    (tmp_path / "results" / M.STATE_FILE).unlink()                               # 기록이 생기기 전의 결과
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config, "--resume", "--seed", "7"], runner=modules) == 0
    assert modules.calls == [] and capsys.readouterr().out.count("이미 끝나 건너뛴다") == 5


def test_resume_and_overwrite_cannot_be_combined():
    with pytest.raises(SystemExit) as stopped:
        M.main(["--mode", "all", "--resume", "--overwrite"])
    assert stopped.value.code == 2
