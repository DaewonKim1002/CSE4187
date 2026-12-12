"""통합 진입점(src/main.py): 모듈 명령 구성, 설정 우선순위, 폴더 배치, 다시 실행 규칙, 실행 기록, 결과 내보내기."""
import errno
import hashlib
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


def _optimize(tmp_path, **changes):
    """계획 코호트 폴더가 tmp_path 안인 optimize 섹션. 예산은 주지 않는다(--mode all은 다섯 단계)."""
    return {"dataset_dir": str(tmp_path / "data/plan/dataset"), "feature_dir": str(tmp_path / "data/plan/features"),
            **changes}


def _config(tmp_path, drop=(), **sections):
    """결과 위치가 모두 tmp_path 안인 설정 파일. drop의 섹션은 뺀다."""
    document = {
        "data": {"dataset_dir": str(tmp_path / "data/dataset"), "feature_dir": str(tmp_path / "data/features")},
        "outputs": {"models_dir": str(tmp_path / "models"), "results_dir": str(tmp_path / "results")},
        "uplift": {"output_dir": str(tmp_path / "work/uplift")},
        "retention": {"output_dir": str(tmp_path / "work/retention")},
        "clv": {"seed": 42},
        "monitor": _monitor(tmp_path),
        "optimize": _optimize(tmp_path),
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

    실제 모듈처럼 시뮬레이터, retention train, uplift.train, weekly-plan은 비어 있지 않은 출력 폴더에 쓰지 않는다.
    fail은 명령 이름이나 (명령 이름, 출력 폴더)다. 실패하는 명령은 partial의 파일만 출력 폴더에 쓰고 7로 끝난다.
    gross는 clv run이 모델 카드에 적는 4주 모델 상태, accepted는 weekly-plan의 계획 승인 여부(아니면 2로 끝난다),
    status는 weekly-plan이 budget_summary.json에 적는 상태(보류 이유)다.
    weekly-plan은 실제 명령처럼 --model-declaration-sha256이 선언 파일의 SHA-256과 다르면 1로 끝난다.
    """

    def __init__(self, tmp_path, fail=None, skip=(), partial=(), version="abc123", gross="trained", accepted=True,
                 status=None):
        self.tmp_path, self.fail, self.skip, self.partial, self.version = tmp_path, fail, skip, partial, version
        self.gross, self.accepted = gross, accepted
        self.status = status or ("optimal_numeric" if accepted else "objective_hold")
        self.calls = []

    def __call__(self, argv):
        assert argv[0] == sys.executable
        if argv[1].endswith("model_versions.py"):
            name = "model_versions"
        else:
            assert argv[1] == "-m"
            name = " ".join(argv[2:5 if argv[2] == "cli" else 4 if argv[2] in ("retention", "clv", "final_strategy")
                                 else 3])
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
        if name == "cli v4 generate" and not option("--config").is_file():   # optimize는 설정 사본을 먼저 쓴다
            return 1
        if name == "final_strategy weekly-plan":
            return self._plan(option("--config"), argv[argv.index("--model-declaration-sha256") + 1], output)
        value = lambda flag: argv[argv.index(flag) + 1]
        files = {
            "cli v4 generate": lambda: {
                "raw.sqlite": f"seed {value('--seed')}", "manifest.json": "{}",
                "raw.manifest.json": json.dumps({"database_sha256": f"sha-{value('--seed')}-{value('--n-customers')}",
                                                 "metadata": {"seed": int(value("--seed")),
                                                              "observation_end_at": "2025-12-28T15:00:00+00:00"}})},
            "model_versions": lambda: {"": json.dumps({
                "retention": {"version": self.version, "policy_condition": "observed_experiment_mix"},
                "uplift": {"version": "kit36-purchase28d:0123456789abcdef", "model": "H-learner"}})},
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
                                                                  "xgboost": "clv-0.5.0+xgboost.150492653b2f"},
                     "policy_condition": "control_no_coupon",
                     "gross_4w": {"status": self.gross, "model_version": "clv-0.5.0+xgboost_gross_4w.1"},
                     "files_sha256": dict.fromkeys(["registry.json", "splits.csv", "models/baseline.json",
                                                    "models/xgboost/xgboost_model.json"], "x" * 64)}),
                "models/xgboost/xgboost_model.json": "{}", "reports/evaluation.json": "{}",
                option("--predictions"): "customer_id\n"},
        }.get(name, dict)()
        self._write({output / relative: text for relative, text in files.items()})
        return 0

    def _plan(self, config, digest, output):
        """weekly-plan: 선언의 SHA-256을 확인하고 출력 폴더에 계획 파일을 쓴다. 이미 있는 출력 폴더에는 쓰지 않는다."""
        planning = json.loads(config.read_text(encoding="utf-8"))
        declaration = config.parent / planning["model_declaration"]
        if output.exists() or hashlib.sha256(declaration.read_bytes()).hexdigest() != digest:
            return 1
        amount = planning["budget"]["amount"]
        summary = {"accepted_for_planning": self.accepted, "status": self.status, "dispatch_authorized": False,
                   "official_budget": amount, "planning_budget": amount,
                   "send_count": 3, "expected_cost": "300", "expected_net_value": "900", "expected_roi": "3"}
        self._write({output / name: text for name, text in {
            "segments_6plus.csv": "customer_id,priority_score\n", "segments_6plus_summary.csv": "segment_id\n",
            "segment_summary.csv": "segment,sends\n", "budget_summary.json": json.dumps(summary),
            "budget_what_if.csv": f"scenario_id,official_budget\nbudget_100,{amount}\n", "customers.csv": "x\n",
            "metadata.json": json.dumps({"solver_config": {"time_limit": 120}}),
            "manifest.json": json.dumps({"status": "complete"})}.items()})
        return 0 if self.accepted else 2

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
    # 예산만 코드 기본값이 없다. 공용 설정은 Final Strategy가 확인한 고객 1명당 예산을 정확한 십진수 문자열로 적고,
    # 총예산(budget)은 주석으로만 보여 준다. 총예산은 1명당 예산 x 계획 코호트 고객 수(10,000명)다.
    assert document["optimize"] == {**M.OPTIMIZE_DEFAULTS, "budget_per_customer": "27.60238"}
    assert '# budget: "50000000"' in SHARED.read_text(encoding="utf-8")
    assert (M.OPTIMIZE_DEFAULTS["seed"], M.OPTIMIZE_DEFAULTS["customers"]) == (49, 10000)
    settings = M.load_settings(SHARED)
    assert settings.optimize["budget"] == M.Decimal("276023.8")
    assert M.budget_text(settings.optimize["budget"]) == "276023.8"
    assert settings.optimize["budget_source"] == "optimize.budget_per_customer 27.60238 x optimize.customers 10000"
    assert settings.optimize["dataset_dir"] == ROOT / "data/plan/dataset"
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
    ({"optimize": {"budget": None}}, "optimize 설정에 값이 비어"),
    ({"optimize": {"cohort_seed": 1}}, "알 수 없는 optimize 설정"),
    ({"optimize": {"seed": "44"}}, "optimize.seed는 0 이상의 정수"),
    ({"optimize": {"customers": 0}}, "optimize.customers는 1 이상의 정수"),
    ({"optimize": {"customer_id_prefix": "plan"}}, "optimize.customer_id_prefix"),
    ({"optimize": {"start_at": "2026-01-06T00:00:00+09:00"}}, "월요일 0시"),       # 화요일
    ({"optimize": {"start_at": "2026-01-05T00:00:00+00:00"}}, "월요일 0시"),       # 서울 시각 오전 9시
    ({"optimize": {"start_at": "2026-01-05T00:00:00"}}, "시간대가 있는 시각"),
    ({"optimize": {"start_at": "2024-12-23T00:00:00+09:00"}}, "비용 동결 시각"),  # 기준 시점이 2025-12-29보다 앞선다
    ({"optimize": {"budget": 55204.76}}, r"따옴표 없는 소수\(55204\.76\)"),
    ({"optimize": {"budget": True}}, "optimize.budget: 정수나 따옴표로 감싼 숫자"),
    ({"optimize": {"budget": "50,000,000"}}, "optimize.budget: 숫자가 아니다"),
    ({"optimize": {"budget": "0"}}, "optimize.budget: 0보다 커야 한다"),
    ({"optimize": {"budget": "NaN"}}, "optimize.budget: 0보다 커야 한다"),
    ({"optimize": {"budget_per_customer": None}}, "optimize 설정에 값이 비어"),
    ({"optimize": {"budget_per_customer": 27.60238}}, r"optimize\.budget_per_customer: 따옴표 없는 소수\(27\.60238\)"),
    ({"optimize": {"budget_per_customer": "-1"}}, "optimize.budget_per_customer: 0보다 커야 한다"),
    ({"optimize": {"budget_per_customer": "27,6"}}, "optimize.budget_per_customer: 숫자가 아니다"),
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
    (lambda t: {"optimize": _optimize(t, feature_dir=str(t / "data/monitor/features"))},
     "monitor.feature_dir와 optimize.feature_dir가 같은 폴더다"),
    (lambda t: {"optimize": _optimize(t, dataset_dir=str(t / "results/plan"))},
     "optimize.dataset_dir와 outputs.results_dir가 한쪽이 다른 쪽 안에 있다"),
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
        # -z: 한글 등 비ASCII 경로를 "..." 로 따옴표 처리하지 않고 그대로 받는다
        tracked = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("git 저장소가 아니다")
    folders = {path.split("/")[0] for path in tracked.split("\0") if "/" in path}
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
         "--predictions", path("results/clv_predictions.csv"), "--require-gross-4w"]]
    generate, validate, features, versions, plan = (argv[1:] for argv in M.commands("optimize", settings))
    assert generate == ["-m", "cli", "v4", "generate", "--config", path("results/strategy/planning_simulator.yaml"),
                        "--mode", "full", "--n-customers", "10000", "--weeks", "104", "--seed", "49",
                        "--coupon-mode", "none", "--assets-root", path("simulator/src/simulate/v4/config"),
                        "--customer-id-prefix", "PLAN", "--output", path("data/plan/dataset")]
    assert validate == ["-m", "cli", "v4", "validate", "--data", path("data/plan/dataset/raw.sqlite")]
    assert features == ["-m", "cli", "v4", "features", "--data", path("data/plan/dataset"),
                        "--output", path("data/plan/features")]
    assert versions[0] == path("src/model_versions.py") and versions[versions.index("--output") + 1] == path(
        "results/strategy/model_versions.json")
    assert plan == ["-m", "final_strategy", "weekly-plan", "--config", path("results/strategy/planning.json"),
                    "--model-declaration-sha256", M.DECLARATION_SHA, "--output", path("results/strategy/weekly_plan")]
    assert all(argv[0] == sys.executable for mode in M.MODES for argv in M.commands(mode, settings))


@pytest.mark.parametrize("clv, required", [
    ({}, False),                                                            # 코드 기본값 auto
    ({"gross_4w_final_model": "auto", "final_model": "xgboost_two_part"}, False),
    ({"gross_4w_final_model": "xgboost_gross_4w"}, True),
    ({"gross_4w_final_model": "mean_gross_4w", "final_model": "auto"}, True),
])
def test_clv_requires_the_4_week_model_exactly_when_one_is_configured(tmp_path, clv, required):
    argv = M.commands("clv", M.load_settings(_config(tmp_path, clv={"seed": 42, **clv})))[0]
    assert ("--require-gross-4w" in argv) is required


@pytest.mark.parametrize("clv, hint", [({"gross_4w_final_model": "xgboost_gross_4w"}, True), ({}, False)])
def test_a_failed_clv_run_that_required_the_4_week_model_says_what_to_do(tmp_path, capsys, clv, hint):
    config = _config(tmp_path, clv={"seed": 42, **clv})
    _data(tmp_path)
    assert M.main(["--mode", "clv", "--config", config], runner=Modules(tmp_path, fail="clv run")) == 7
    error = capsys.readouterr().err
    assert ("clv.final_model과 clv.gross_4w_final_model을 auto로 둔다" in error) is hint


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
    # 예산이 설정에도 명령행에도 없으면 optimize를 빼고, 어떻게 실행하는지 한 줄로 알린다.
    out = capsys.readouterr().out
    assert out.count("[optimize]") == 1 and M.OPTIMIZE_SKIPPED in out.splitlines()
    assert not (tmp_path / "data/plan").exists() and not (tmp_path / "results/strategy").exists()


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


@pytest.mark.parametrize("argv", [
    ["--mode", "optimize", "--budget", "0"],
    ["--mode", "optimize", "--budget", "-5"],
    ["--mode", "optimize", "--budget", "many"],
    ["--mode", "all", "--budget", "Infinity"],
    ["--mode", "train", "--budget", "100"],
    ["--mode", "monitor", "--budget", "100"],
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


# --- optimize ---

PLAN_CALLS = ["cli v4 generate", "cli v4 validate", "cli v4 features", "model_versions", "final_strategy weekly-plan"]
PLAN_RESULTS = ["segments_6plus.csv", "segments_6plus_summary.csv", "strategy_budget_summary.json",
                "strategy_budget_what_if.csv", "strategy_segment_summary.csv"]


def _planned(tmp_path, budget="100", **changes):
    """예산을 적은 설정으로 --mode all(여섯 단계)을 실행하고 설정 파일 경로를 돌려준다."""
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget=budget, **changes))
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path)) == 0
    return config


def _results(tmp_path):
    return {path: path.read_bytes() for path in (tmp_path / "results").rglob("*") if path.is_file()}


def test_all_with_a_configured_budget_plans_last_with_the_trained_models(tmp_path, capsys):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="55204.760", customers=500))
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=modules) == 0
    assert modules.calls == ALL_CALLS + PLAN_CALLS
    out = capsys.readouterr().out
    assert M.OPTIMIZE_SKIPPED not in out
    assert ("[optimize] 계획(minor 단위, 예상값): 예산 55204.76 중 계획 한도 55204.76, 발송 3명, 비용 300.00, "
            "순가치 900.00, ROI 3.0000") in out
    results = tmp_path / "results"
    assert all((results / name).is_file() for name in PLAN_RESULTS)
    assert not (results / "customers.csv").exists()                              # 나머지는 계획 폴더에만 있다
    strategy = results / "strategy"
    planning = json.loads((strategy / "planning.json").read_text(encoding="utf-8"))
    assert planning["budget"] == {"amount": "55204.76", "currency": "SOURCE_UNSPECIFIED", "amount_unit": "0.01",
                                  "input_unit": "minor"}
    assert planning["cohort"] == {"seed": 49, "customer_id_prefix": "PLAN", "start_at": "2026-01-05T00:00:00+09:00",
                                  "as_of_at": "2027-01-04T00:00:00+09:00"}
    at = lambda relative: (strategy / relative).resolve()                         # 경로는 planning.json의 폴더 기준이다
    assert at(planning["features"]) == (tmp_path / "data/plan/features").resolve()
    assert at(planning["raw_dataset"]) == (tmp_path / "data/plan/dataset").resolve()
    assert at(planning["policy"]) == (ROOT / "final_strategy/artifacts/policy/00-P0.json").resolve()
    assert at(planning["calibrated_cost"]["model_path"]) == (ROOT / "final_strategy/artifacts/cost/frozen-cost-models.json")
    declaration = json.loads((strategy / planning["model_declaration"]).read_text(encoding="utf-8"))
    models = declaration["models"]
    assert at(models["retention"]["path"]) == (tmp_path / "models/retention/abc123/bundle.joblib").resolve()
    assert models["retention"]["sha256"] == hashlib.sha256(b"bundle").hexdigest()
    assert (models["retention"]["version"], models["retention"]["policy_condition"]) == ("abc123", "observed_experiment_mix")
    # Uplift 버전은 학습 결과의 공통 버전이 아니라 src/model_versions.py가 공개 API로 읽은 값이다.
    assert at(models["uplift"]["path"]) == (tmp_path / "models/uplift/kit36-purchase28d-v1/hlearner.pkl").resolve()
    assert models["uplift"]["version"] == "kit36-purchase28d:0123456789abcdef" and models["uplift"]["feature_set"] == "kit36"
    clv = models["clv"]
    assert at(clv["path"]) == (tmp_path / "models/clv/clv-0.5.0+xgboost.150492653b2f").resolve()
    assert (clv["version"], clv["gross_4w_version"]) == ("clv-0.5.0+xgboost.150492653b2f", "clv-0.5.0+xgboost_gross_4w.1")
    assert sorted(clv["files"]) == ["model_card.json", "models/baseline.json", "models/xgboost/xgboost_model.json",
                                    "registry.json", "splits.csv"]
    assert clv["files"]["splits.csv"] == hashlib.sha256(b"customer_id\n").hexdigest()   # 파일에서 계산한 값
    assert {role: model["sources"] for role, model in models.items()} == dict.fromkeys(models, ["training"])
    cohorts = declaration["protected_cohorts"]
    assert sorted(cohorts) == ["monitor", "training"]
    assert at(cohorts["monitor"]["raw_manifest"]["path"]) == (tmp_path / "data/monitor/dataset/raw.manifest.json")
    assert at(cohorts["training"]["feature_store"]["path"]) == (tmp_path / "data/features/feature_store.parquet")
    record = _state(tmp_path)["optimize"]["built_from"]
    assert record["budget"] == "55204.76" and record["optimize"]["customers"] == 500 and "budget" not in record["optimize"]
    assert record["retention_model_version"] == "abc123" and record["clv_model_version"] == "clv-0.5.0+xgboost.150492653b2f"
    assert record["uplift_model_sha256"] == hashlib.sha256(b"h").hexdigest()
    assert record["simulator"] == {"config": M.SIMULATOR_DEFAULTS["config"], "mode": "full", "weeks": 104}


def test_an_unquoted_start_time_is_read_as_the_same_plan_start(tmp_path):
    start = M.datetime(2026, 1, 5, tzinfo=M.KST)                                  # YAML: start_at: 2026-01-05 00:00:00+09:00
    config = _planned(tmp_path, start_at=start)
    assert "start_at: 2026-01-05 00:00:00+09:00" in Path(config).read_text(encoding="utf-8")
    assert _state(tmp_path)["optimize"]["built_from"]["optimize"]["start_at"] == "2026-01-05T00:00:00+09:00"
    planning = json.loads((tmp_path / "results/strategy/planning.json").read_text(encoding="utf-8"))
    assert planning["cohort"]["start_at"] == "2026-01-05T00:00:00+09:00"
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", _config(tmp_path, optimize=_optimize(tmp_path, budget="100")),
                   "--resume"], runner=modules) == 0 and modules.calls == []   # 따옴표로 감싼 같은 시각


def test_the_monitor_cohort_is_protected_only_when_it_exists(tmp_path):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="100"))
    for mode in ("simulate", "train", "uplift", "clv", "optimize"):
        assert M.main(["--mode", mode, "--config", config], runner=Modules(tmp_path)) == 0
    declaration = json.loads((tmp_path / "results/strategy/model_declaration.json").read_text(encoding="utf-8"))
    assert list(declaration["protected_cohorts"]) == ["training"]


@pytest.mark.parametrize("given, text", [
    ("50000000", "50000000"), (50000000, "50000000"), ("5e7", "50000000"), ("55204.760", "55204.76"),
    ("0.5", "0.5"), ("1E-2", "0.01"), (" 12 ", "12"),
    ("123456789012345678901234567890.01", "123456789012345678901234567890.01"),
])
def test_budget_is_passed_as_an_exact_decimal_string(given, text):
    assert M.budget_text(M.parse_budget(given)) == text


def test_the_command_line_budget_overrides_the_configured_one(tmp_path):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget=50000000))
    assert M.load_settings(config).optimize["budget"] == M.Decimal("50000000")
    assert M.load_settings(config, budget=M.Decimal("7")).optimize["budget"] == M.Decimal("7")
    assert M.load_settings(_config(tmp_path)).optimize["budget"] is None
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--budget", "1234.50", "--config", _config(tmp_path)], runner=modules) == 0
    assert modules.calls == ALL_CALLS + PLAN_CALLS
    planning = json.loads((tmp_path / "results/strategy/planning.json").read_text(encoding="utf-8"))
    assert planning["budget"]["amount"] == "1234.5"


@pytest.mark.parametrize("section, cli, total, source", [
    ({"budget_per_customer": "27.60238"}, None, "276023.8", "optimize.budget_per_customer 27.60238 x optimize.customers 10000"),
    ({"budget_per_customer": "27.60238", "customers": 2000}, None, "55204.76",
     "optimize.budget_per_customer 27.60238 x optimize.customers 2000"),
    ({"budget_per_customer": 3, "customers": 7}, None, "21", "optimize.budget_per_customer 3 x optimize.customers 7"),
    ({"budget_per_customer": "0.000000000000000000000000000001", "customers": 123456789},     # 28자리를 넘는 곱도 정확하다
     None, "0.000000000000000000000123456789", None),
    ({"budget_per_customer": "1.23456789012345678901234567891", "customers": 99999}, None,
     "123455.55444445555544444555554532109", None),
    ({"budget_per_customer": "27.60238", "budget": "1000"}, None, "1000", "optimize.budget"),        # 총예산이 우선한다
    ({"budget_per_customer": "27.60238", "budget": "1000"}, "7", "7", "--budget"),                   # --budget이 가장 우선한다
    ({"budget_per_customer": "27.60238"}, "50000000", "50000000", "--budget"),
    ({}, None, None, None),
])
def test_the_total_budget_is_the_command_line_then_the_total_then_per_customer_times_customers(
        tmp_path, section, cli, total, source):
    settings = M.load_settings(_config(tmp_path, optimize=_optimize(tmp_path, **section)),
                               budget=None if cli is None else M.parse_budget(cli))
    budget = settings.optimize["budget"]
    assert (None if budget is None else M.budget_text(budget)) == total
    if source is not None or total is None:
        assert settings.optimize["budget_source"] == source


def test_the_shared_config_runs_six_steps_and_five_without_either_budget_key(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(M, "RETENTION_PACKAGE", ROOT / "retention")   # 공용 설정의 Retention 폴더(--dry-run은 쓰지 않는다)
    assert M.main(["--mode", "all", "--dry-run"], runner=Modules(tmp_path)) == 0
    out = capsys.readouterr().out
    assert [line for line in out.splitlines() if line.startswith("[")] == [f"[{mode}]" for mode in M.MODES]
    assert ("  총예산 276023.8(minor 단위, optimize.budget_per_customer 27.60238 x optimize.customers 10000)"
            in out.splitlines())
    assert "--n-customers 10000 --weeks 104 --seed 49 --coupon-mode none" in out
    document = yaml.safe_load(SHARED.read_text(encoding="utf-8"))
    del document["optimize"]["budget_per_customer"]
    assert "budget" not in document["optimize"]
    copy = tmp_path / "no-budget.yaml"
    copy.write_text(yaml.safe_dump(document, allow_unicode=True), encoding="utf-8")
    assert M.main(["--mode", "all", "--dry-run", "--config", str(copy)], runner=Modules(tmp_path)) == 0
    out = capsys.readouterr().out
    assert [line for line in out.splitlines() if line.startswith("[")] == [
        *(f"[{mode}]" for mode in M.PIPELINE), M.OPTIMIZE_SKIPPED]


def test_optimize_needs_a_budget_from_the_config_or_the_command_line(tmp_path, capsys):
    modules = Modules(tmp_path)
    for dry_run in ([], ["--dry-run"]):
        assert M.main(["--mode", "optimize", "--config", _config(tmp_path), *dry_run], runner=modules) == 1
        error = capsys.readouterr().err
        assert "optimize에는 예산이 필요하다" in error
        assert all(way in error for way in ("--budget", "optimize.budget(", "optimize.budget_per_customer"))
    assert modules.calls == []


def test_all_plans_with_the_per_customer_budget_times_the_plan_cohort(tmp_path, capsys):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget_per_customer="27.60238", customers=2000))
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config], runner=modules) == 0
    assert modules.calls == ALL_CALLS + PLAN_CALLS
    out = capsys.readouterr().out
    assert ("[optimize] 총예산 55204.76(minor 단위, optimize.budget_per_customer 27.60238 x optimize.customers 2000)"
            in out.splitlines())
    planning = json.loads((tmp_path / "results/strategy/planning.json").read_text(encoding="utf-8"))
    assert planning["budget"]["amount"] == "55204.76"
    record = _state(tmp_path)["optimize"]["built_from"]
    assert record["budget"] == "55204.76" and not set(M.BUDGET_KEYS) & set(record["optimize"])


def test_the_plan_summary_says_the_declaration_is_not_an_independent_approval(tmp_path, capsys):
    _planned(tmp_path)
    lines = capsys.readouterr().out.splitlines()
    summary = next(index for index, line in enumerate(lines) if line.startswith("[optimize] 계획(minor 단위"))
    notice = lines[summary + 1]
    assert notice.startswith("[optimize] 모델 선언(results/strategy/model_declaration.json)은 이 실행이")
    assert "독립된 승인이 아니다" in notice and notice.endswith("(dispatch_authorized: false).")


def test_dry_run_shows_the_plan_commands_and_writes_nothing(tmp_path, capsys):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="100"))
    assert M.main(["--mode", "all", "--dry-run", "--config", config], runner=Modules(tmp_path)) == 0
    out = capsys.readouterr().out
    assert "[optimize]" in out and M.OPTIMIZE_SKIPPED not in out and not (tmp_path / "results").exists()
    assert "  총예산 100(minor 단위, optimize.budget)" in out.splitlines()
    assert f"--model-declaration-sha256 '{M.DECLARATION_SHA}'" in out and "--customer-id-prefix PLAN" in out
    assert "-> " + str(tmp_path / "results/segments_6plus.csv") in out


@pytest.mark.parametrize("seed, message", [
    (42, "optimize.seed는 simulator.seed와 달라야 한다(둘 다 42)"),
    (43, "optimize.seed는 monitor.seed와 달라야 한다(둘 다 43)"),
])
def test_optimize_seed_differs_from_the_training_and_monitor_seeds(tmp_path, capsys, seed, message):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="100", seed=seed))
    for argv in (["--mode", "all"], ["--mode", "all", "--dry-run"], ["--mode", "optimize"]):
        modules = Modules(tmp_path)
        assert M.main([*argv, "--config", config], runner=modules) == 1 and modules.calls == []
        assert message in capsys.readouterr().err


def test_optimize_seed_is_compared_with_the_existing_cohorts(tmp_path, capsys):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="100", seed=45))
    assert M.main(["--mode", "simulate", "--config", config, "--seed", "45"], runner=Modules(tmp_path)) == 0
    capsys.readouterr()
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", config], runner=modules) == 1 and modules.calls == []
    assert "optimize.seed는 학습 데이터의 생성 seed" in capsys.readouterr().err
    manifest = tmp_path / "data/monitor/dataset/raw.manifest.json"            # monitor.seed(43)와 다른 seed로 만든 데이터
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"metadata": {"seed": 46}}), encoding="utf-8")
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="100", seed=46))
    assert M.main(["--mode", "optimize", "--config", config], runner=modules) == 1 and modules.calls == []
    assert "optimize.seed는 monitor 데이터의 생성 seed" in capsys.readouterr().err


def test_plan_cutoff_must_not_precede_the_end_of_the_training_data(tmp_path, capsys):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="100", start_at="2025-12-29T00:00:00+09:00"))
    assert M.main(["--mode", "simulate", "--config", config], runner=Modules(tmp_path)) == 0
    manifest = tmp_path / "data/dataset/raw.manifest.json"
    document = json.loads(manifest.read_text(encoding="utf-8"))
    document["metadata"]["observation_end_at"] = "2026-12-28T15:00:00+00:00"   # 2026-12-29 서울 0시
    manifest.write_text(json.dumps(document), encoding="utf-8")
    capsys.readouterr()
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", config], runner=modules) == 1 and modules.calls == []
    assert ("계획 기준 시점(optimize.start_at의 52주 뒤, 2026-12-28T00:00:00+09:00)이 학습 데이터의 관측 종료 시각"
            "(2026-12-29T00:00:00+09:00)보다 앞선다") in capsys.readouterr().err


def test_optimize_stops_before_planning_when_the_trained_models_cannot_be_used(tmp_path, capsys):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="100"))
    _data(tmp_path)
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", config], runner=modules) == 1 and modules.calls == []
    error = capsys.readouterr().err
    assert "optimize에 쓸 모델이 없다" in error and str(Path("retention/<버전>/bundle.joblib")) in error
    shutil.rmtree(tmp_path / "data")
    # CLV가 4주 구매액 모델을 학습하지 못한 실행(수백 명): 다섯 단계를 마치고 계획 코호트를 만들기 전에 멈춘다.
    status = "failed: 4-week models need at least 20 train buyers and 2 validation buyers (got 8 and 2)"
    modules = Modules(tmp_path, gross=status)
    assert M.main(["--mode", "all", "--config", config], runner=modules) == 1 and modules.calls == ALL_CALLS
    error = capsys.readouterr().err
    assert f"CLV 모델에 학습된 4주 구매액 모델이 없다(gross_4w.status: {status})" in error
    assert "simulator.customers를 늘려" in error and "Traceback" not in error
    assert not (tmp_path / "data/plan").exists() and not (tmp_path / "results/strategy").exists()
    assert "optimize" not in _state(tmp_path)
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", config], runner=modules) == 1 and modules.calls == []
    assert "gross_4w.status" in capsys.readouterr().err
    card_path = next((tmp_path / "models/clv").glob("*/model_card.json"))
    card = json.loads(card_path.read_text(encoding="utf-8"))
    card["gross_4w"]["status"] = "trained"
    card_path.write_text(json.dumps({**card, "policy_condition": "observed_experiment_mix"}), encoding="utf-8")
    assert M.main(["--mode", "optimize", "--config", config], runner=modules) == 1 and modules.calls == []
    assert "학습 모집단이 control_no_coupon이 아니다(observed_experiment_mix)" in capsys.readouterr().err
    card_path.write_text(json.dumps(card), encoding="utf-8")
    (card_path.parent / "models/baseline.json").unlink()                         # 카드가 적은 파일이 내보내기에 없다
    assert M.main(["--mode", "optimize", "--config", config], runner=modules) == 1 and modules.calls == []
    assert "모델 카드가 적은 파일이 없다: ['models/baseline.json']" in capsys.readouterr().err


def test_existing_plan_results_stop_a_new_plan(tmp_path, capsys):
    config = _planned(tmp_path)
    capsys.readouterr()
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", config], runner=modules) == 1 and modules.calls == []
    assert "이미 결과가 있어 멈춘다(optimize)" in capsys.readouterr().err


def test_resume_skips_a_finished_plan_and_stops_when_its_inputs_changed(tmp_path, capsys):
    config = _planned(tmp_path)
    before = _results(tmp_path)
    capsys.readouterr()
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config, "--resume"], runner=modules) == 0 and modules.calls == []
    out = capsys.readouterr().out
    assert out.count("이미 끝나 건너뛴다") == 6 and "[optimize] 이미 끝나 건너뛴다" in out
    changed = lambda **section: _config(tmp_path, optimize=_optimize(tmp_path, **section))   # 같은 설정 파일을 바꾼다
    changes = [(lambda: ["--mode", "all", "--budget", "200"], "  optimize: 예산"),
               (lambda: ["--mode", "optimize", "--budget", "200"], "  optimize: 예산"),
               (lambda: ["--mode", "optimize", "--config", changed(budget="300")], "  optimize: 예산"),
               (lambda: ["--mode", "all", "--config", changed(budget="100", customers=10)], "  optimize: optimize 설정"),
               (lambda: ["--mode", "optimize", "--config", changed(budget="100", budget_per_customer="1")], None),
               (lambda: ["--mode", "optimize", "--config", changed(budget="100")], None)]
    for argv, label in changes:
        argv = argv()
        argv = argv if "--config" in argv else [*argv, "--config", config]
        modules = Modules(tmp_path)
        code = M.main([*argv, "--resume"], runner=modules)
        captured = capsys.readouterr()
        assert modules.calls == [] and _results(tmp_path) == before                # 아무것도 바꾸지 않았다
        if label is None:                                                           # 같은 설정이면 건너뛴다
            assert code == 0 and "[optimize] 이미 끝나 건너뛴다" in captured.out
        else:
            assert code == 1 and label in captured.err and "--overwrite" in captured.err
    (tmp_path / "work/uplift/hlearner.pkl").write_text("retrained by hand")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", config, "--resume"], runner=modules) == 1 and modules.calls == []
    assert "  optimize: Uplift 모델(hlearner.pkl)" in capsys.readouterr().err
    assert M.main(["--mode", "train", "--config", config, "--overwrite"], runner=Modules(tmp_path, version="v2")) == 0
    capsys.readouterr()
    assert M.main(["--mode", "optimize", "--config", config, "--resume"], runner=modules) == 1 and modules.calls == []
    assert "Retention 모델 버전" in capsys.readouterr().err.split("  optimize:")[1]


def test_resume_stops_when_the_per_customer_budget_or_the_plan_cohort_size_changed(tmp_path, capsys):
    per_customer = lambda value, customers=4: _config(
        tmp_path, optimize=_optimize(tmp_path, budget_per_customer=value, customers=customers))
    config = per_customer("2.5")
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path)) == 0
    assert _state(tmp_path)["optimize"]["built_from"]["budget"] == "10"
    before = _results(tmp_path)
    capsys.readouterr()
    # 같은 설정 파일을 고쳐 쓰므로 실행 직전에 쓴다.
    for argv, labels in ((lambda: ["--config", per_customer("3")], ["예산(총액)"]),
                         (lambda: ["--config", per_customer("2.5", customers=5)],
                          ["예산(총액)", "optimize 설정(계획 코호트)"]),   # 고객 수는 코호트와 총예산을 함께 바꾼다
                         (lambda: ["--config", per_customer("2.5"), "--budget", "10"], None),   # 같은 총예산이면 그대로
                         (lambda: ["--config", per_customer("2.5")], None)):
        modules = Modules(tmp_path)
        code = M.main(["--mode", "all", "--resume", *argv()], runner=modules)
        captured = capsys.readouterr()
        assert modules.calls == [] and _results(tmp_path) == before
        if labels is None:
            assert code == 0 and captured.out.count("이미 끝나 건너뛴다") == 6
        else:
            assert code == 1 and f"  optimize: {', '.join(labels)}" in captured.err.splitlines()


def test_resume_keeps_the_plan_cohort_and_plans_again_with_a_new_budget(tmp_path, capsys):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="100"))
    failed = Modules(tmp_path, fail="final_strategy weekly-plan")
    assert M.main(["--mode", "all", "--config", config], runner=failed) == 7
    assert failed.calls == ALL_CALLS + PLAN_CALLS and not (tmp_path / "results/segments_6plus.csv").exists()
    capsys.readouterr()
    # 계획 코호트는 예산과 무관해 남기고, 예산을 바꿔도 모델 버전과 계획만 다시 만든다.
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", config, "--resume", "--budget", "250"], runner=modules) == 0
    assert modules.calls == ["model_versions", "final_strategy weekly-plan"]
    out = capsys.readouterr().out
    assert "[optimize] 끝난 데이터셋을 그대로 쓴다" in out and "[optimize] 끝난 피처를 그대로 쓴다" in out
    summary = json.loads((tmp_path / "results/strategy_budget_summary.json").read_text(encoding="utf-8"))
    assert summary["official_budget"] == "250" and _state(tmp_path)["optimize"]["built_from"]["budget"] == "250"


def test_a_new_budget_reuses_the_plan_cohort_once_the_old_plan_is_removed(tmp_path, capsys):
    config = _planned(tmp_path)
    shutil.rmtree(tmp_path / "results/strategy/weekly_plan")                     # README: 예산만 바꿔 다시 계획
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", config, "--resume", "--budget", "250"], runner=modules) == 0
    assert modules.calls == ["model_versions", "final_strategy weekly-plan"]
    summary = json.loads((tmp_path / "results/strategy_budget_summary.json").read_text(encoding="utf-8"))
    assert summary["official_budget"] == "250" and _state(tmp_path)["optimize"]["built_from"]["budget"] == "250"


@pytest.mark.parametrize("status, skip, limit", [
    ("limit_feasible", (), "시간 제한(120초)"), ("limit_no_incumbent", (), "시간 제한(120초)"), ("objective_hold", (), None),
    ("limit_feasible", ("results/strategy/weekly_plan/metadata.json",), "시간 제한"),     # 제한 값을 몰라도 안내
    ("limit_feasible", ("results/strategy/weekly_plan/budget_summary.json",), None),    # 파일이 없어도 일반 안내
])
def test_a_plan_held_by_the_solver_time_limit_says_to_lower_the_plan_cohort(tmp_path, capsys, status, skip, limit):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="100"))
    modules = Modules(tmp_path, accepted=False, status=status, skip=skip)
    assert M.main(["--mode", "all", "--config", config], runner=modules) == 2
    error = capsys.readouterr().err
    assert "[optimize] weekly-plan이 계획을 보류했다(accepted_for_planning: false)" in error
    assert ("MILP가" in error) is (limit is not None)
    assert limit is None or f"[optimize] 상태 {status}: MILP가 {limit} 안에 최적임을 증명하지 못했다" in error
    assert ("optimize.customers를 줄이고 python src/main.py --mode optimize --overwrite" in error) is (limit is not None)


@pytest.mark.parametrize("value, text", [
    (120, "시간 제한(120초)"), (120.0, "시간 제한(120초)"), (30, "시간 제한(30초)"),
    ("120", "시간 제한"), (True, "시간 제한"), (None, "시간 제한"), (-1, "시간 제한"), (10 ** 400, "시간 제한"),
])
def test_the_held_plan_hint_shows_the_time_limit_weekly_plan_recorded(tmp_path, value, text):
    (tmp_path / "metadata.json").write_text(json.dumps({"solver_config": {"time_limit": value}}), encoding="utf-8")
    assert M._plan_time_limit(tmp_path) == text
    (tmp_path / "metadata.json").write_text('{"solver_config": {"time_limit": NaN}}', encoding="utf-8")
    assert M._plan_time_limit(tmp_path) == "시간 제한"


def test_a_held_plan_with_an_unreadable_summary_still_gets_the_general_hint(tmp_path, capsys):
    settings = M.load_settings(_config(tmp_path, optimize=_optimize(tmp_path, budget="100")))
    summary = M.work_dir("optimize", settings) / M.PLAN_OUTPUT / "budget_summary.json"
    summary.parent.mkdir(parents=True)
    argv = [sys.executable, "-m", "final_strategy", "weekly-plan"]
    for text in ("{not json", json.dumps({"status": 7}), json.dumps([])):
        summary.write_text(text, encoding="utf-8")
        hint = M._failure_hint("optimize", argv, 2, settings)
        assert hint.startswith("weekly-plan이 계획을 보류했다") and "MILP" not in hint


def test_a_held_plan_is_not_published_or_treated_as_finished(tmp_path, capsys):
    config = _config(tmp_path, optimize=_optimize(tmp_path, budget="100"))
    assert M.main(["--mode", "all", "--config", config], runner=Modules(tmp_path, accepted=False)) == 2
    assert "[optimize] weekly-plan이 계획을 보류했다(accepted_for_planning: false)" in capsys.readouterr().err
    assert (tmp_path / "results/strategy/weekly_plan/manifest.json").is_file()
    assert not any((tmp_path / "results" / name).exists() for name in PLAN_RESULTS)
    assert "budget" not in _state(tmp_path)["optimize"]["built_from"]              # 계획 코호트의 기록만 있다
    modules = Modules(tmp_path)
    assert M.main(["--mode", "all", "--config", config, "--resume"], runner=modules) == 0
    assert modules.calls == ["model_versions", "final_strategy weekly-plan"]
    assert all((tmp_path / "results" / name).is_file() for name in PLAN_RESULTS)


def test_resume_copies_the_results_of_a_finished_plan(tmp_path, capsys):
    config = _planned(tmp_path)
    (tmp_path / "results/segments_6plus.csv").unlink()                            # 복사하다 멈췄다
    capsys.readouterr()
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", config, "--resume"], runner=modules) == 0 and modules.calls == []
    assert "[optimize] 승인된 계획에서 결과만 복사한다" in capsys.readouterr().out
    assert (tmp_path / "results/segments_6plus.csv").is_file()


def test_overwrite_rebuilds_the_plan_cohort_and_the_plan_only(tmp_path):
    config = _planned(tmp_path)
    for leftover in ("results/strategy/weekly_plan/leftover.txt", "data/plan/dataset/leftover.txt",
                     "data/plan/features/leftover.txt"):
        (tmp_path / leftover).write_text("old")
    modules = Modules(tmp_path)
    assert M.main(["--mode", "optimize", "--config", config, "--overwrite", "--budget", "250"], runner=modules) == 0
    assert modules.calls == PLAN_CALLS and not list(tmp_path.rglob("leftover.txt"))
    summary = json.loads((tmp_path / "results/strategy_budget_summary.json").read_text(encoding="utf-8"))
    assert summary["official_budget"] == "250" and _state(tmp_path)["optimize"]["built_from"]["budget"] == "250"
    assert (tmp_path / "results/uplift_predictions.csv").is_file() and (tmp_path / "models/retention/abc123").is_dir()
    assert (tmp_path / "data/monitor/dataset/raw.sqlite").is_file()


def test_the_plan_cohort_uses_a_copy_of_the_simulator_config_with_the_plan_start(tmp_path):
    settings = M.load_settings(_config(tmp_path, optimize=_optimize(tmp_path, start_at="2026-02-02T00:00:00+09:00")))
    M.work_dir("optimize", settings).mkdir(parents=True)
    M._write_plan_simulator(settings)
    source = ROOT / M.SIMULATOR_DEFAULTS["config"]
    original = yaml.safe_load(source.read_text(encoding="utf-8"))
    copy = yaml.safe_load((tmp_path / "results/strategy/planning_simulator.yaml").read_text(encoding="utf-8"))
    assert copy["simulation"] == {**original["simulation"], "start_at": "2026-02-02T00:00:00+09:00"}
    # 모형 파일은 --assets-root(원본의 폴더)를 기준으로 읽고, toy의 파일은 사본 폴더 기준이라 절대 경로로 바꾼다.
    assert copy["source_simulation"] == original["source_simulation"]
    assert {key: Path(value).name for key, value in copy["toy"].items()} == original["toy"]
    assert all(Path(value).is_absolute() and Path(value).is_file() for value in copy["toy"].values())
    assert {key: value for key, value in copy.items() if key not in ("simulation", "toy")} == \
        {key: value for key, value in original.items() if key not in ("simulation", "toy")}
    generate = M.commands("optimize", settings)[0]
    assert generate[generate.index("--assets-root") + 1] == str(Path("simulator/src/simulate/v4/config"))
    assert all((source.parent / name).is_file() for key, name in original["source_simulation"].items()
               if key.endswith("_path") and name)


def test_frozen_policy_and_cost_files_match_the_repository_checksums():
    sums = dict(reversed(line.split()) for line in (M.FROZEN / "SHA256SUMS").read_text().splitlines() if line.strip())
    assert sums[M.PLAN_POLICY.relative_to(M.FROZEN).as_posix()] == hashlib.sha256(M.PLAN_POLICY.read_bytes()).hexdigest()
    for name in ("model", "calibration"):
        path = M.PLAN_COST[f"{name}_path"]
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        assert sums[path.relative_to(M.FROZEN).as_posix()] == M.PLAN_COST[f"{name}_file_sha256"] == digest
        assert M.PLAN_COST[f"{name}_sha256"] in (M.FROZEN / "readme.md").read_text(encoding="utf-8")
