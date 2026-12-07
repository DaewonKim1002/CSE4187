"""통합 실행 진입점. 설정 파일 하나(config/config.yaml)로 각 모듈의 기존 명령을 실행한다.

    python src/main.py --mode simulate    # 시뮬레이터 데이터 생성, 검증, 피처
    python src/main.py --mode train       # Retention(이탈 예측) 학습
    python src/main.py --mode uplift      # Uplift 학습과 4분면 분류
    python src/main.py --mode clv         # CLV 학습, 평가, 예측
    python src/main.py --mode monitor     # 독립 실행으로 Retention 평가, 분포 변화(PSI/KS) 점검
    python src/main.py --mode optimize --budget 50000000
    python src/main.py --mode all         # simulate, train, uplift, clv, monitor 순서

이미 결과가 있으면 실행하지 않는다. --resume은 끝난 단계를 건너뛰고 이어서 실행하고, --overwrite는 지우고 다시 만든다.

모델 로직은 여기에 없다. 모드마다 모듈의 명령(python -m ...)을 저장소 루트에서 실행하고, 모듈이 만든 파일을
models/와 results/로 복사한다. 값의 우선순위는 명령행 인자 > 설정 파일 > 아래 기본값이다.

종료 코드: 0 완료, 1 이 파일이 멈춤(설정 오류, 이미 있는 결과, 없는 입력), 3 연결되지 않은 모드,
모듈 명령이 실패하면 그 명령의 종료 코드.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"
PIPELINE = ("simulate", "train", "uplift", "clv", "monitor")   # --mode all의 실행 순서
MODES = (*PIPELINE, "optimize")
NOT_CONNECTED = 3

# 설정 파일이 생략했을 때의 값. config/config.yaml의 simulator, monitor, outputs 섹션과 같다(테스트가 확인한다).
SIMULATOR_DEFAULTS = {
    "config": "simulator/src/simulate/v4/config/population.yaml",
    "mode": "full",
    "customers": 20000,
    "weeks": 104,
    "seed": 42,
    "coupon_mode": "auto",
}
COUPON_ASSIGN_KEYS = ("coupon_ratio", "coupon_assignment_seed")   # coupon_mode: assign일 때만 쓴다
# monitor는 학습에 쓰지 않은 실행을 새로 만들어 Retention 모델을 평가한다(retention evaluate). 나머지 생성 조건은 simulator와 같다.
MONITOR_DEFAULTS = {
    "seed": 43,
    "customers": 10000,
    "dataset_dir": "data/monitor/dataset",
    "feature_dir": "data/monitor/features",
    "output_dir": "retention/artifacts/monitor",
}
OUTPUT_DEFAULTS = {"models_dir": "models", "results_dir": "results"}

# 모드별로 내보내는 파일. models는 models/<module>/<버전>/으로, results는 results/의 새 이름으로 복사한다.
EXPORTS = {
    "train": {
        "module": "retention",
        "models": ("bundle.joblib", "run_status.json"),
        "results": {"metrics.json": "retention_metrics.json", "comparison.md": "retention_comparison.md",
                    "shap_summary.png": "shap_summary.png", "shap_importance.csv": "shap_importance.csv"},
    },
    "uplift": {
        "module": "uplift",
        "models": ("tlearner.pkl", "xlearner.pkl", "hlearner.pkl"),
        "results": {"uplift_predictions.csv": "uplift_predictions.csv", "evaluation.csv": "uplift_evaluation.csv",
                    "qini_curve.csv": "uplift_qini_curve.csv", "qini_decile_curve.csv": "uplift_qini_decile_curve.csv"},
    },
    # CLV는 results/clv에 학습하고 results/clv_predictions.csv를 직접 쓴다. 번들만 models/로 복사한다.
    "clv": {
        "module": "clv",
        "models": ("registry.json", "splits.csv", "model_card.json", "models"),
        "results": {},
    },
    # 모델을 새로 만들지 않는다. 평가 보고서만 results/로 복사한다.
    "monitor": {
        "module": "retention",
        "models": (),
        "results": {"monitoring_report.json": "monitoring_report.json",
                    "evaluation.json": "retention_independent_evaluation.json",
                    "ab_test_report.json": "ab_test_report.json", "ab_test_report.md": "ab_test_report.md"},
    },
}
# --overwrite가 지워도 되는 폴더인지 확인하는 파일. 하나라도 있어야 그 단계의 이전 결과로 본다.
MARKERS = {
    "dataset": ("raw.sqlite", "raw.manifest.json"),
    "features": ("feature_store.parquet", "manifest.json"),
    "train": ("run_status.json",),
    "uplift": ("dataset.parquet", "evaluation.csv"),
    "clv": ("registry.json", "model_card.json"),
    "monitor": ("monitoring_report.json", "evaluation.json", "evaluated_predictions.parquet"),
}

OPTIMIZE_NOT_CONNECTED = """\
optimize는 아직 연결되지 않았다. 최종 전략(final_strategy)은 이 프로그램이 학습한 모델과 시뮬레이터 데이터만으로는 실행할 수 없다.
  - 공식 실행(weekly-v2)은 공식 모델 파일의 SHA-256과 버전을 코드에 고정해 두어, 새로 학습한 모델을 받지 않는다
    (final_strategy/weekly_v2.py의 MODEL_FILES, MODEL_VERSIONS).
  - 발송 대상은 학습에 쓰지 않은 새 시뮬레이터 실행이어야 한다(final_strategy/weekly_prediction_adapter.py).
  - 고객별 쿠폰 비용 모형과 보정표, P0 정책, 적격성·쿠폰·사용 이력 표는 저장소에 없고 팀에서 받아야 한다
    (final_strategy/readme.md "실행 방법과 Dashboard 출력").
  - --budget의 금액 단위가 정해지지 않았다. 시뮬레이터 금액은 통화 SOURCE_UNSPECIFIED, 단위 0.01이다.
공식 자료를 받았다면 최종 전략의 명령으로 실행한다.
  python -m final_strategy weekly-v2 --config <weekly-v2.json> --output <새 폴더>"""


class MainError(Exception):
    """메시지만 보여 주고 멈추는 오류."""


@dataclass(frozen=True)
class Settings:
    """설정 파일과 명령행 인자를 합친 실행 설정. 경로는 모두 절대 경로다."""

    config: Path
    dataset_dir: Path
    feature_dir: Path
    simulator: dict
    retention_dir: Path | None
    uplift_dir: Path
    monitor: dict
    models_dir: Path
    results_dir: Path


def _absolute(path) -> Path:
    """설정 파일의 경로는 저장소 루트 기준이다."""
    return Path(os.path.normpath(ROOT / Path(path)))


def _shown(path: Path) -> str:
    """명령과 메시지에 쓰는 경로. 저장소 안이면 루트 기준 상대 경로다(모듈 명령은 루트에서 실행한다)."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _section(document: dict, name: str, allowed) -> dict:
    section = document.get(name) or {}
    if not isinstance(section, dict):
        raise MainError(f"설정의 {name} 섹션은 '항목: 값' 형태여야 한다")
    unknown = sorted(set(section) - set(allowed))
    if unknown:
        raise MainError(f"알 수 없는 {name} 설정: {unknown}")
    return section


def load_settings(config_path=DEFAULT_CONFIG, *, customers=None, seed=None, models_dir=None,
                  results_dir=None) -> Settings:
    """설정 파일을 읽고 명령행 인자로 덮어쓴다. 모듈 자기 섹션의 값은 각 모듈이 같은 파일에서 직접 읽는다."""
    import yaml

    config_path = Path(config_path).resolve()
    if not config_path.is_file():
        raise MainError(f"설정 파일이 없다: {config_path}")
    document = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
    if not isinstance(document, dict):
        raise MainError(f"설정 파일의 형식이 잘못됐다: {config_path}")

    simulator = {**SIMULATOR_DEFAULTS,
                 **_section(document, "simulator", (*SIMULATOR_DEFAULTS, *COUPON_ASSIGN_KEYS))}
    for key, value in (("customers", customers), ("seed", seed)):
        if value is not None:
            simulator[key] = value
    if simulator["mode"] not in ("small", "full"):
        raise MainError("simulator.mode는 small 또는 full이다")
    if simulator["coupon_mode"] not in ("auto", "none", "assign"):
        raise MainError("simulator.coupon_mode는 auto, none, assign 중 하나다")
    if simulator["coupon_mode"] == "assign" and simulator.get("coupon_ratio") is None:
        raise MainError("simulator.coupon_mode가 assign이면 simulator.coupon_ratio가 필요하다")
    if simulator["coupon_mode"] != "assign" and any(key in simulator for key in COUPON_ASSIGN_KEYS):
        raise MainError(f"{', '.join(COUPON_ASSIGN_KEYS)}는 simulator.coupon_mode가 assign일 때만 쓴다")

    monitor = {**MONITOR_DEFAULTS, **_section(document, "monitor", MONITOR_DEFAULTS)}
    monitor.update({key: _absolute(monitor[key]) for key in ("dataset_dir", "feature_dir", "output_dir")})
    outputs = {**OUTPUT_DEFAULTS, **_section(document, "outputs", OUTPUT_DEFAULTS)}
    for key, value in (("models_dir", models_dir), ("results_dir", results_dir)):
        if value is not None:
            outputs[key] = Path(value).resolve()   # 명령행의 경로는 현재 폴더 기준
    data = document.get("data") or {}
    if not data.get("dataset_dir") or not data.get("feature_dir"):
        raise MainError(f"{_shown(config_path)}에 data.dataset_dir와 data.feature_dir가 필요하다")
    retention_dir = (document.get("retention") or {}).get("output_dir")
    uplift_dir = (document.get("uplift") or {}).get("output_dir", "uplift/artifacts")
    settings = Settings(
        config=config_path, dataset_dir=_absolute(data["dataset_dir"]), feature_dir=_absolute(data["feature_dir"]),
        simulator=simulator, retention_dir=_absolute(retention_dir) if retention_dir else None,
        uplift_dir=_absolute(uplift_dir), monitor=monitor, models_dir=_absolute(outputs["models_dir"]),
        results_dir=_absolute(outputs["results_dir"]))
    for name in ("models_dir", "results_dir"):
        if ROOT.is_relative_to(getattr(settings, name)):
            raise MainError(f"outputs.{name}는 저장소 루트나 그 상위 폴더가 될 수 없다")
    return settings


def work_dir(mode: str, settings: Settings) -> Path:
    """모듈이 학습 결과를 쓰는 폴더."""
    if mode == "train":
        if settings.retention_dir is None:
            raise MainError("설정에 retention.output_dir가 필요하다")
        return settings.retention_dir
    if mode == "monitor":
        return settings.monitor["output_dir"]
    return settings.uplift_dir if mode == "uplift" else settings.results_dir / "clv"


def data_dirs(mode: str, settings: Settings) -> tuple:
    """모드가 시뮬레이터로 새로 만드는 (데이터셋, 피처) 폴더."""
    if mode == "simulate":
        return settings.dataset_dir, settings.feature_dir
    if mode == "monitor":
        return settings.monitor["dataset_dir"], settings.monitor["feature_dir"]
    return ()


def _simulate_commands(simulator: dict, dataset_dir: Path, feature_dir: Path) -> list[list[str]]:
    python = sys.executable
    generate = [python, "-m", "cli", "v4", "generate", "--config", _shown(_absolute(simulator["config"])),
                "--mode", str(simulator["mode"]), "--n-customers", str(simulator["customers"]),
                "--weeks", str(simulator["weeks"]), "--seed", str(simulator["seed"]),
                "--coupon-mode", str(simulator["coupon_mode"])]
    if simulator["coupon_mode"] == "assign":
        generate += ["--coupon-ratio", str(simulator["coupon_ratio"])]
        if simulator.get("coupon_assignment_seed") is not None:
            generate += ["--coupon-assignment-seed", str(simulator["coupon_assignment_seed"])]
    generate += ["--output", _shown(dataset_dir)]
    return [generate,
            [python, "-m", "cli", "v4", "validate", "--data", _shown(dataset_dir / "raw.sqlite")],
            [python, "-m", "cli", "v4", "features", "--data", _shown(dataset_dir), "--output", _shown(feature_dir)]]


def commands(mode: str, settings: Settings) -> list[list[str]]:
    """모드가 실행하는 모듈 명령. 각 모듈 readme에 있는 명령과 같다."""
    python, config = sys.executable, _shown(settings.config)
    if mode == "simulate":
        return _simulate_commands(settings.simulator, settings.dataset_dir, settings.feature_dir)
    output = _shown(work_dir(mode, settings))
    if mode == "train":
        return [[python, "-m", "retention", "train", "--config", config, "--output", output]]
    if mode == "uplift":
        return [[python, "-m", "uplift.train", "--config", config, "--out", output]]
    if mode == "clv":
        return [[python, "-m", "clv", "run", "--config", config, "--output", output,
                 "--predictions", _shown(settings.results_dir / "clv_predictions.csv")]]
    if mode == "monitor":
        monitor = settings.monitor
        cohort = {**settings.simulator, "seed": monitor["seed"], "customers": monitor["customers"]}
        return [*_simulate_commands(cohort, monitor["dataset_dir"], monitor["feature_dir"]),
                [python, "-m", "retention", "evaluate",
                 "--bundle", _shown(work_dir("train", settings) / "bundle.joblib"),
                 "--input", _shown(monitor["dataset_dir"]), "--features", _shown(monitor["feature_dir"]),
                 "--output", output]]
    raise ValueError(mode)


def result_files(mode: str, settings: Settings) -> list[Path]:
    """모드가 results/에 남기는 파일."""
    files = [settings.results_dir / name for name in EXPORTS[mode]["results"].values()]
    if mode == "clv":
        files.append(settings.results_dir / "clv_predictions.csv")
    return files


def outputs(mode: str, settings: Settings) -> list[Path]:
    """모드가 만드는 폴더와 파일. 하나라도 이미 있으면 --resume이나 --overwrite 없이는 실행하지 않는다."""
    paths = list(data_dirs(mode, settings))
    if mode in EXPORTS:
        paths.append(work_dir(mode, settings))
        if EXPORTS[mode]["models"]:
            paths.append(settings.models_dir / EXPORTS[mode]["module"])
        paths += result_files(mode, settings)
    return paths


def _present(path: Path) -> bool:
    return path.is_file() or path.is_dir() and any(path.iterdir())


def _removal_plan(mode: str, settings: Settings) -> list[Path]:
    """--overwrite가 지울 대상. 이 모드의 이전 결과로 보이지 않는 폴더가 있으면 아무것도 지우지 않고 멈춘다."""
    def recognised(folder, markers):
        if not _present(folder):
            return []
        if not folder.is_dir() or not any((folder / name).exists() for name in markers):
            raise MainError(f"{_shown(folder)}: {mode}의 이전 결과로 보이지 않아 지우지 않는다. "
                            "내용을 확인해 직접 지우거나 설정의 경로를 바꾼다")
        return [folder]

    plan = []
    if data_dirs(mode, settings):
        dataset_dir, feature_dir = data_dirs(mode, settings)
        plan += recognised(dataset_dir, MARKERS["dataset"]) + recognised(feature_dir, MARKERS["features"])
    if mode not in EXPORTS:
        return plan
    spec = EXPORTS[mode]
    plan += recognised(work_dir(mode, settings), MARKERS[mode])
    versions = settings.models_dir / spec["module"]
    if spec["models"] and versions.is_file():
        raise MainError(f"{_shown(versions)}: 폴더가 아니다")
    for folder in sorted(versions.iterdir()) if spec["models"] and versions.is_dir() else []:
        plan += recognised(folder, spec["models"])
    return plan + [path for path in result_files(mode, settings) if path.is_file()]


def _model_version(mode: str, folder: Path) -> str:
    """모듈이 자기 결과에 적은 모델 버전."""
    if mode == "train":
        version = json.loads((folder / "run_status.json").read_text(encoding="utf-8"))["model_version"]
    elif mode == "uplift":
        with (folder / "uplift_predictions.csv").open(encoding="utf-8", newline="") as stream:
            version = next(csv.DictReader(stream))["model_version"]
    else:
        card = json.loads((folder / "model_card.json").read_text(encoding="utf-8"))
        version = card["model_versions"][card["final_model"]]
    name = re.sub(r"[^A-Za-z0-9._+-]", "_", str(version))
    if not name.strip("._"):
        raise MainError(f"{_shown(folder)}: 모델 버전을 읽지 못했다")
    return name


def export_plan(mode: str, settings: Settings) -> list[tuple[Path, Path]]:
    """학습이 끝난 작업 폴더에서 (원본, 복사할 위치) 목록을 만든다. 모듈이 만들지 않은 파일이 있으면 멈춘다."""
    spec, folder, plan = EXPORTS[mode], work_dir(mode, settings), []
    if spec["models"]:
        try:
            version = _model_version(mode, folder)
        except (OSError, KeyError, StopIteration, ValueError) as error:
            raise MainError(f"{_shown(folder)}: 모델 버전을 읽지 못했다({error!r})") from error
        model_dir = settings.models_dir / spec["module"] / version
        plan = [(folder / name, model_dir / name) for name in spec["models"]]
    plan += [(folder / source, settings.results_dir / target) for source, target in spec["results"].items()]
    missing = [_shown(source) for source, _ in plan if not source.exists()]
    if missing:
        raise MainError(f"모듈이 만들지 않은 파일이 있다({spec['module']}): {missing}")
    return plan


def export(mode: str, settings: Settings) -> list[Path]:
    copied = []
    for source, target in export_plan(mode, settings):
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target)
        else:
            shutil.copy2(source, target)
        copied.append(target)
    return copied


def module_environment() -> dict:
    """모듈 명령의 환경. 시뮬레이터 소스와 저장소 루트를 PYTHONPATH 앞에 둔다."""
    environment = dict(os.environ)
    paths = [str(ROOT / "simulator" / "src"), str(ROOT)]
    if environment.get("PYTHONPATH"):
        paths.append(environment["PYTHONPATH"])
    environment["PYTHONPATH"] = os.pathsep.join(paths)
    return environment


def run_command(argv: list[str]) -> int:
    return subprocess.run(argv, cwd=ROOT, env=module_environment()).returncode


def _command_text(argv: list[str]) -> str:
    return shlex.join(["python", *argv[1:]])


def _check_inputs(modes, settings: Settings) -> None:
    """실행할 모드가 앞 단계의 결과를 읽을 수 있는지 확인한다. 같은 실행에서 만들 결과는 확인하지 않는다."""
    if "simulate" not in modes and any(mode in ("train", "uplift", "clv") for mode in modes):
        missing = [path for path in (settings.dataset_dir / "raw.sqlite", settings.feature_dir / "feature_store.parquet")
                   if not path.is_file()]
        if missing:
            raise MainError("시뮬레이터 데이터가 없다: " + ", ".join(map(_shown, missing))
                            + "\n먼저 python src/main.py --mode simulate를 실행하거나 설정의 data 경로를 맞춘다.")
    if "monitor" in modes:
        if settings.monitor["seed"] == settings.simulator["seed"]:
            raise MainError("monitor.seed는 simulator.seed와 달라야 한다. 학습에 쓰지 않은 실행으로 평가한다.")
        bundle = work_dir("train", settings) / "bundle.joblib"
        if "train" not in modes and not bundle.is_file():
            raise MainError(f"Retention 모델이 없다: {_shown(bundle)}\n먼저 python src/main.py --mode train을 실행한다.")


def complete(mode: str, settings: Settings) -> bool:
    """이 모드가 끝까지 실행돼 결과가 모두 있는가(--resume이 건너뛰는 조건)."""
    if data_dirs(mode, settings):
        dataset_dir, feature_dir = data_dirs(mode, settings)
        if not all((dataset_dir / name).is_file() for name in MARKERS["dataset"]) \
                or not all((feature_dir / name).is_file() for name in MARKERS["features"]):
            return False
    if mode not in EXPORTS:
        return True
    try:
        targets = [target for _, target in export_plan(mode, settings)]
    except MainError:
        return False
    return all(path.exists() for path in (*targets, *result_files(mode, settings)))


def run(modes, settings: Settings, *, overwrite=False, resume=False, dry_run=False, runner=run_command) -> int:
    """모드를 순서대로 실행한다. 시작 전에 모든 모드의 결과 위치와 입력을 확인하고, 첫 실패에서 멈춘다."""
    if dry_run:
        for mode in modes:
            print(f"[{mode}]")
            for argv in commands(mode, settings):
                print("  $ " + _command_text(argv))
            for path in outputs(mode, settings):
                print("  -> " + _shown(path) + ("/<버전>/" if path.parent == settings.models_dir else ""))
        return 0
    todo = []
    for mode in modes:
        # --resume: 끝난 단계는 건너뛴다. 끝나지 않은 단계부터는 뒤 단계도 그 결과를 읽으므로 모두 다시 만든다.
        if resume and not todo and complete(mode, settings):
            print(f"[{mode}] 이미 끝나 건너뛴다", flush=True)
            continue
        existing = [path for path in outputs(mode, settings) if _present(path)]
        if existing and not (overwrite or resume):
            raise MainError(f"이미 결과가 있어 멈춘다({mode}):\n" + "\n".join("  " + _shown(path) for path in existing)
                            + "\n이어서 실행하려면 --resume, 지우고 다시 만들려면 --overwrite를 붙이거나 설정의 경로를 바꾼다.")
        _removal_plan(mode, settings)   # 지울 수 없는 폴더가 있으면 아무것도 실행하기 전에 멈춘다
        todo.append(mode)
    _check_inputs(todo, settings)
    for mode in todo:
        for path in _removal_plan(mode, settings) if overwrite or resume else []:
            shutil.rmtree(path) if path.is_dir() else path.unlink()
        for argv in commands(mode, settings):
            print(f"[{mode}] $ {_command_text(argv)}", flush=True)
            code = runner(argv)
            if code:
                print(f"[{mode}] 실패(종료 코드 {code}): {_command_text(argv)}", file=sys.stderr)
                return code
        if mode in EXPORTS:
            copied = export(mode, settings)
            if mode == "clv":
                copied.append(settings.results_dir / "clv_predictions.csv")
            print(f"[{mode}] 결과:\n" + "\n".join("  " + _shown(path) for path in copied), flush=True)
    return 0


def _budget(text: str) -> Decimal:
    try:
        value = Decimal(text)
    except InvalidOperation:
        raise argparse.ArgumentTypeError("예산은 숫자여야 한다") from None
    if not value.is_finite() or value <= 0:
        raise argparse.ArgumentTypeError("예산은 0보다 커야 한다")
    return value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python src/main.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=(*MODES, "all"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="기본값: config/config.yaml")
    parser.add_argument("--budget", type=_budget, help="optimize의 총예산")
    again = parser.add_mutually_exclusive_group()
    again.add_argument("--resume", action="store_true",
                       help="끝난 단계는 건너뛰고, 끝나지 않은 단계부터 다시 만든다")
    again.add_argument("--overwrite", action="store_true", help="이 모드의 이전 결과를 지우고 다시 만든다")
    parser.add_argument("--dry-run", action="store_true", help="실행할 명령과 결과 위치만 보여 준다")
    parser.add_argument("--customers", type=int, help="simulate의 고객 수(설정의 simulator.customers)")
    parser.add_argument("--seed", type=int, help="simulate의 생성 seed(설정의 simulator.seed)")
    parser.add_argument("--models-dir", type=Path, help="설정의 outputs.models_dir")
    parser.add_argument("--results-dir", type=Path, help="설정의 outputs.results_dir")
    return parser


def main(argv=None, runner=run_command) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")   # 한글을 못 쓰는 콘솔에서도 멈추지 않는다
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.mode not in ("simulate", "all") and (args.customers is not None or args.seed is not None):
        parser.error("--customers와 --seed는 simulate(또는 all)에서만 쓴다")
    if args.mode != "optimize" and args.budget is not None:
        parser.error("--budget은 optimize에서만 쓴다")
    if args.mode == "optimize":
        if args.budget is None:
            parser.error("optimize에는 --budget이 필요하다")
        print(OPTIMIZE_NOT_CONNECTED, file=sys.stderr)
        return NOT_CONNECTED
    try:
        settings = load_settings(args.config, customers=args.customers, seed=args.seed,
                                 models_dir=args.models_dir, results_dir=args.results_dir)
        code = run(PIPELINE if args.mode == "all" else (args.mode,), settings, overwrite=args.overwrite,
                   resume=args.resume, dry_run=args.dry_run, runner=runner)
    except MainError as error:
        print(error, file=sys.stderr)
        return 1
    if code == 0 and args.mode == "all" and not args.dry_run:
        print("[optimize] 연결되지 않아 실행하지 않았다. 이유: python src/main.py --mode optimize --budget <예산>")
    return code


if __name__ == "__main__":
    sys.exit(main())
