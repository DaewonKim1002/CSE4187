"""통합 실행 진입점. 설정 파일 하나(config/config.yaml)로 각 모듈의 기존 명령을 실행한다.

    python src/main.py --mode simulate    # 시뮬레이터 데이터 생성, 검증, 피처
    python src/main.py --mode train       # Retention(이탈 예측) 학습
    python src/main.py --mode uplift      # Uplift 학습과 4분면 분류
    python src/main.py --mode clv         # CLV 학습, 평가, 예측
    python src/main.py --mode monitor     # 독립 실행으로 Retention 평가, 분포 변화(PSI/KS) 점검
    python src/main.py --mode optimize    # 계획 코호트 생성, 학습한 모델로 Final Strategy 계획(weekly-plan)
    python src/main.py --mode all         # simulate, train, uplift, clv, monitor, 예산이 있으면 optimize 순서

optimize의 총예산은 --budget > 설정의 optimize.budget(총예산) > optimize.budget_per_customer x optimize.customers
순서로 정한다. 시뮬레이터 금액의 최소 단위(minor, 단위 0.01, 통화 SOURCE_UNSPECIFIED)다. 예: 50000000은 표시 단위
500,000이다. 기본 설정은 고객 1명당 27.60238이라 계획 코호트 10,000명이면 276023.8이다. 세 곳 어디에도 예산이 없으면
all은 optimize를 빼고 실행한다.

이미 결과가 있으면 실행하지 않는다. --resume은 끝난 단계를 건너뛰고 이어서 실행하고, --overwrite는 지우고 다시 만든다.
끝난 단계마다 무엇으로 만들었는지(설정과 데이터)를 <results_dir>/pipeline_state.json에 적는다. --resume은 끝난 단계의
설정이나 데이터가 그 뒤로 바뀌었으면 아무것도 실행하지 않고 멈춘다.

모델 로직은 여기에 없다. 모드마다 모듈의 명령(python -m ...)을 저장소 루트에서 실행하고, 모듈이 만든 파일을
models/와 results/로 복사한다. 값의 우선순위는 명령행 인자 > 설정 파일 > 아래 기본값이다.
--dry-run은 설정만 검사하고(폴더 배치, 필요한 섹션, monitor와 optimize의 seed) 실행할 명령과 결과 위치를 보여 준다.

종료 코드: 0 완료, 1 이 파일이 멈춤(설정 오류, 이미 있는 결과, 없는 입력, 설정이 바뀐 결과, 계획에 쓸 수 없는 모델),
2 명령행 사용 오류, 모듈 명령이 실패하면 그 명령의 종료 코드(weekly-plan의 2는 계획 보류다).
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from decimal import Context, Decimal, Inexact, InvalidOperation, localcontext
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = ROOT / "config" / "config.yaml"
PIPELINE = ("simulate", "train", "uplift", "clv", "monitor")   # --mode all의 실행 순서. 예산이 있으면 optimize가 뒤따른다
MODES = (*PIPELINE, "optimize")
STATE_FILE = "pipeline_state.json"   # <results_dir>/에 두는 실행 기록
# 저장소 파일이 있는 최상위 폴더. main.py가 쓰고 지우는 폴더는 이 폴더나 그 상위 폴더가 될 수 없다(테스트가 목록을 확인한다).
REPOSITORY_DIRS = (".git", ".github", "clv", "common", "config", "dashboard", "data", "docs", "features",
                   "final_strategy", "retention", "simulator", "src", "tests", "uplift")
RETENTION_PACKAGE = ROOT / "retention"   # Retention은 이 폴더 안에만 쓴다(retention/pipeline.py의 local_output)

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
# optimize는 학습과 monitor에 쓰지 않은 계획 코호트를 새로 만들어(쿠폰 미발송, 104주) 학습한 모델로 Final Strategy의
# weekly-plan을 실행한다. 나머지 생성 조건(simulator.config, mode, weeks)은 simulator와 같다.
# 예산(budget, budget_per_customer)은 기본값이 없다. 항목이 없으면 예산도 없다.
OPTIMIZE_DEFAULTS = {
    "seed": 49,          # retention/readme.md의 기존 대표 모델이 학습(42, 44, 45, 47, 48)과 독립 평가(43, 46)에 쓴 seed를 피한다
    "customers": 10000,  # weekly-plan은 코호트 전체를 MILP 하나로 시간 제한 안에 풀어야 승인한다. 10,000명은 확인된 크기다
    "customer_id_prefix": "PLAN",
    "start_at": "2026-01-05T00:00:00+09:00",   # Final Strategy 담당자가 확인한 값. 계획 기준 시점은 52주 뒤(2027-01-04)
    "dataset_dir": "data/plan/dataset",
    "feature_dir": "data/plan/features",
}
BUDGET_KEYS = ("budget", "budget_per_customer")   # 총예산, 고객 1명당 예산(optimize.customers를 곱한다)
OPTIMIZE_KEYS = (*OPTIMIZE_DEFAULTS, *BUDGET_KEYS)

# --- Final Strategy 계획(final_strategy/weekly_plan_handoff.md) ---
KST = timezone(timedelta(hours=9))
PLAN_CUTOFF = timedelta(weeks=52)                     # 기준 시점은 생성 시작 52주 뒤, 관측은 104주
COST_FROZEN_AT = datetime(2025, 12, 29, tzinfo=KST)   # 비용 동결 시각. 계획 기준 시점은 이 시각과 같거나 뒤여야 한다
PREFIX_PATTERN = r"[A-Z][A-Z0-9]*(-[A-Z0-9]+)*"     # 시뮬레이터의 customer_id_prefix 규칙(32자 이하)
# 계획 작업 폴더 <results_dir>/strategy의 파일. weekly-plan은 이미 있는 출력 폴더에 쓰지 않는다.
PLAN_SIMULATOR = "planning_simulator.yaml"   # 생성 시작 시각만 바꾼 simulator.config 사본
PLAN_VERSIONS = "model_versions.json"        # src/model_versions.py가 읽은 Retention, Uplift 버전
PLAN_DECLARATION = "model_declaration.json"  # 이번 실행이 학습한 모델과 보호 코호트의 선언
PLAN_CONFIG = "planning.json"
PLAN_OUTPUT = "weekly_plan"
DECLARATION_SHA = "<모델 선언의 SHA-256>"     # --dry-run이 보여 주는 자리. 실행할 때 선언을 쓰고 그 SHA-256으로 바꾼다
# 저장소의 동결 정책과 비용 파일(final_strategy/artifacts/SHA256SUMS). 지문은 weekly-plan이 확인하는 값과 같다.
FROZEN = ROOT / "final_strategy" / "artifacts"
PLAN_POLICY = FROZEN / "policy" / "00-P0.json"
PLAN_COST = {
    "version": "calibrated_customer_cost_v2",
    "family": "extended_linear",
    "model_path": FROZEN / "cost" / "frozen-cost-models.json",
    "calibration_path": FROZEN / "cost" / "calibrators.json",
    "model_file_sha256": "6be579ef5c3bf8cf9bcf1a5172039e66b8776e537153545900d410ee4c752552",
    "calibration_file_sha256": "d981575abb49fae2a31b12fa33034ddba514751f676bbf0a3687a10b142443ba",
    "model_sha256": "75a3ed6e148743ba3e7720927dd7b0b064961a5d76405df1fde671a8206baa27",
    "calibration_sha256": "fdab55982115656ccad20075d1e491ac76d4368f64c379105f114dd92d203160",
}
PLAN_BUDGET_UNIT = {"currency": "SOURCE_UNSPECIFIED", "amount_unit": "0.01", "input_unit": "minor"}
# 계획이 쓰는 모델: train, uplift, clv가 models/<모듈>/<버전>/에 내보낸 파일(clv는 폴더 전체)
PLAN_MODELS = {"train": "bundle.joblib", "uplift": "hlearner.pkl", "clv": "model_card.json"}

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
    # weekly-plan의 출력(<results_dir>/strategy/weekly_plan/)에서 고객별 세그먼트와 예산 결과만 복사한다.
    # 나머지(고객별 발송 결정, 감사, 그래프)는 출력 폴더에 그대로 있다.
    "optimize": {
        "module": "final_strategy",
        "models": (),
        "results": {f"{PLAN_OUTPUT}/segments_6plus.csv": "segments_6plus.csv",
                    f"{PLAN_OUTPUT}/segments_6plus_summary.csv": "segments_6plus_summary.csv",
                    f"{PLAN_OUTPUT}/segment_summary.csv": "strategy_segment_summary.csv",
                    f"{PLAN_OUTPUT}/budget_summary.json": "strategy_budget_summary.json",
                    f"{PLAN_OUTPUT}/budget_what_if.csv": "strategy_budget_what_if.csv"},
    },
}
# 폴더가 이 모드의 이전 결과인지(--overwrite와 --resume이 지워도 되는지) 확인하는 파일. 하나라도 있어야 한다.
# 중간에 멈춘 실행이 남긴 폴더도 알아보도록 모듈이 처음 쓰는 파일을 넣고, 모듈 밖에서 흔한 이름은 넣지 않는다.
MARKERS = {
    # generate와 features는 임시 폴더에 모두 쓴 뒤 폴더 이름을 바꿔 내놓는다. 멈춘 실행은 이 폴더에 아무것도 남기지 않는다.
    "dataset": ("raw.sqlite", "raw.manifest.json"),
    "features": ("feature_store.parquet", "manifest.json"),
    # retention train도 임시 폴더에서 학습하고 끝나면 출력 폴더와 바꾼다. 멈춘 실행은 빈 출력 폴더만 남긴다.
    "train": ("run_status.json",),
    # uplift.train은 dataset.parquet을 처음 쓰고 모델, 예측 CSV, evaluation.csv 순서로 쓴다.
    "uplift": ("dataset.parquet", "evaluation.csv"),
    # clv run은 항상 학습하는 기준 모델(models/baseline.json)을 처음 쓰고 나머지 모델, reports/, splits.csv,
    # registry.json, model_card.json 순서로 쓴다(clv/pipeline.py의 train).
    "clv": ("registry.json", "model_card.json", "models/baseline.json"),
    # retention evaluate는 evaluated_predictions.parquet을 처음 쓴다(retention/api.py의 evaluate_retention).
    "monitor": ("monitoring_report.json", "evaluation.json", "evaluated_predictions.parquet"),
    # optimize는 생성 설정 사본(데이터셋을 새로 만들 때), 모델 버전, 선언과 planning.json 순서로 쓴 뒤 weekly-plan을 실행한다.
    "optimize": (PLAN_SIMULATOR, PLAN_VERSIONS, PLAN_DECLARATION, PLAN_CONFIG),
}
# 모드의 명령이 만드는 부분. validate는 피처를 만들기 전에 데이터셋을 확인하므로 features와 함께 다시 실행한다.
PARTS = {"simulate": ("dataset", "features", "features"), "train": ("work",), "uplift": ("work",), "clv": ("work",),
         "monitor": ("dataset", "features", "features", "work"),
         "optimize": ("dataset", "features", "features", "work", "work")}
KEPT = {"dataset": "[{mode}] 끝난 데이터셋을 그대로 쓴다: {folder}",
        "features": "[{mode}] 끝난 피처를 그대로 쓴다: {folder}",
        "work": "[{mode}] 학습이 끝난 작업 폴더에서 결과만 복사한다: {folder}",
        "plan": "[{mode}] 승인된 계획에서 결과만 복사한다: {folder}"}
# 예산이 없어 --mode all이 optimize를 빼고 실행했을 때 알리는 줄. CI가 이 줄을 찾는다(.github/workflows/smoke.yml).
OPTIMIZE_SKIPPED = ("[optimize] 예산이 없어 실행하지 않았다. 설정의 optimize.budget_per_customer(고객 1명당)나 "
                    "optimize.budget(총예산)에 적거나 python src/main.py --mode optimize --budget <총예산>으로 실행한다")
# 계획을 승인한 뒤 요약 다음에 알리는 줄. 모델 선언과 그 SHA-256은 이 실행이 스스로 쓰고 넘긴다.
PLAN_NOTICE = ("[optimize] 모델 선언(results/strategy/model_declaration.json)은 이 실행이 학습한 모델로 직접 쓰고 그 SHA-256을 "
               "스스로 넘겼다. 독립된 승인이 아니다. weekly-plan의 모델 확인은 그대로 했고, 계획은 발송을 승인하지 않는다"
               "(dispatch_authorized: {dispatch}).")

# 실행 기록(pipeline_state.json)에 적는 값과 --resume이 바뀐 것을 알릴 때의 이름.
CHANGE_LABELS = {"simulator": "simulator 설정", "monitor": "monitor 설정", "data": "data 설정",
                 "dataset_sha256": "학습 데이터(raw.sqlite)", "retention": "retention 설정", "uplift": "uplift 설정",
                 "clv": "clv 설정", "retention_model_version": "Retention 모델 버전",
                 "optimize": "optimize 설정(계획 코호트)", "budget": "예산(총액)",
                 "uplift_model_sha256": "Uplift 모델(hlearner.pkl)", "clv_model_version": "CLV 모델 버전"}
MODULE_SECTIONS = {"train": "retention", "uplift": "uplift", "clv": "clv"}
# 데이터셋과 피처를 정하는 값
DATA_KEYS = {"simulate": ("simulator",), "monitor": ("monitor", "simulator"), "optimize": ("optimize", "simulator")}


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
    optimize: dict   # budget은 이번 실행의 총예산(Decimal)이거나 None, budget_source는 그 출처
    models_dir: Path
    results_dir: Path
    sections: dict   # 설정 파일의 data, monitor, optimize, retention, uplift, clv 섹션 그대로. 파일에 없는 섹션은 키가 없다


def _absolute(path) -> Path:
    """설정 파일의 경로는 저장소 루트 기준이다."""
    return Path(os.path.normpath(ROOT / Path(path)))


def _shown(path: Path) -> str:
    """명령과 메시지에 쓰는 경로. 저장소 안이면 루트 기준 상대 경로다(모듈 명령은 루트에서 실행한다)."""
    try:
        return str(path.relative_to(ROOT))
    except ValueError:
        return str(path)


def _real(path: Path) -> Path:
    """링크를 따라간 실제 경로. 두 폴더가 같거나 겹치는지 비교할 때 쓴다."""
    return Path(os.path.normcase(os.path.realpath(path)))


def _section(document: dict, name: str, allowed) -> dict:
    section = document.get(name) or {}
    if not isinstance(section, dict):
        raise MainError(f"설정의 {name} 섹션은 '항목: 값' 형태여야 한다")
    unknown = sorted(set(section) - set(allowed))
    if unknown:
        raise MainError(f"알 수 없는 {name} 설정: {unknown}")
    empty = sorted(key for key, value in section.items() if value is None)
    if empty:
        raise MainError(f"{name} 설정에 값이 비어 있는 항목이 있다: {empty}. 기본값을 쓰려면 항목을 지운다")
    return section


def parse_budget(value) -> Decimal:
    """예산(minor 단위)을 Decimal로 읽는다. 정수나 숫자 문자열만 받는다(YAML의 따옴표 없는 소수는 float라 받지 않는다)."""
    if isinstance(value, float):
        raise ValueError(f"따옴표 없는 소수({value!r})는 YAML이 부동소수점으로 읽어 금액이 정확하지 않을 수 있다. "
                         f"따옴표로 감싼다(예: \"{value!r}\")")
    if isinstance(value, bool) or not isinstance(value, (int, str)):
        raise ValueError(f"정수나 따옴표로 감싼 숫자여야 한다: {value!r}")
    try:
        amount = Decimal(str(value).strip())
    except InvalidOperation:
        raise ValueError(f"숫자가 아니다: {value!r}") from None
    if not amount.is_finite() or amount <= 0:
        raise ValueError(f"0보다 커야 한다: {value!r}")
    return amount


def budget_text(amount: Decimal) -> str:
    """planning.json과 실행 기록에 적는 예산. 지수 표기 없는 십진수이고 소수점 아래 끝의 0을 뺀다(50000000, 55204.76).

    Decimal.normalize()는 유효 자릿수(기본 28자리)에서 반올림하므로 쓰지 않는다.
    """
    text = format(amount, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text


def _total_budget(optimize: dict, budget) -> tuple:
    """(총예산, 출처). --budget > optimize.budget > optimize.budget_per_customer x optimize.customers 순서다.
    곱은 반올림하지 않은 정확한 값이다. 어디에도 없으면 (None, None)."""
    if budget is not None:
        return budget, "--budget"
    if "budget" in optimize:
        return optimize["budget"], "optimize.budget"
    per_customer = optimize.get("budget_per_customer")
    if per_customer is None:
        return None, None
    customers = optimize["customers"]
    digits = len(per_customer.as_tuple().digits) + len(str(customers)) + 1
    with localcontext(Context(prec=digits, traps=[Inexact])):
        total = per_customer * customers
    return total, (f"optimize.budget_per_customer {budget_text(per_customer)} x optimize.customers {customers}")


def plan_dates(start_at) -> tuple[datetime, datetime]:
    """optimize.start_at(서울 월요일 0시)과 계획 기준 시점(52주 뒤)."""
    try:
        start = start_at if isinstance(start_at, datetime) else datetime.fromisoformat(str(start_at))
    except ValueError:
        start = None
    if start is None or start.tzinfo is None:
        raise MainError(f"optimize.start_at은 시간대가 있는 시각이어야 한다(예: \"2026-01-05T00:00:00+09:00\"): {start_at!r}")
    start = start.astimezone(KST)
    if start.weekday() != 0 or (start.hour, start.minute, start.second, start.microsecond) != (0, 0, 0, 0):
        raise MainError(f"optimize.start_at은 서울 시각 월요일 0시여야 한다: {start_at!r}")
    return start, start + PLAN_CUTOFF


def load_settings(config_path=DEFAULT_CONFIG, *, customers=None, seed=None, models_dir=None,
                  results_dir=None, budget=None) -> Settings:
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
    optimize = {**OPTIMIZE_DEFAULTS, **_section(document, "optimize", OPTIMIZE_KEYS)}
    optimize.update({key: _absolute(optimize[key]) for key in ("dataset_dir", "feature_dir")})
    for key, minimum in (("seed", 0), ("customers", 1)):
        if isinstance(optimize[key], bool) or not isinstance(optimize[key], int) or optimize[key] < minimum:
            raise MainError(f"optimize.{key}는 {minimum} 이상의 정수다: {optimize[key]!r}")
    prefix = optimize["customer_id_prefix"]
    if not isinstance(prefix, str) or len(prefix) > 32 or not re.fullmatch(PREFIX_PATTERN, prefix):
        raise MainError(f"optimize.customer_id_prefix는 대문자로 시작하는 32자 이하의 대문자, 숫자, '-' 묶음이다"
                        f"(예: PLAN, PLAN-2026): {prefix!r}")
    if plan_dates(optimize["start_at"])[1] < COST_FROZEN_AT:
        raise MainError(f"optimize.start_at의 52주 뒤(계획 기준 시점)가 비용 동결 시각 {COST_FROZEN_AT.isoformat()}보다 "
                        f"앞선다: {optimize['start_at']}")
    for key in BUDGET_KEYS:
        if key in optimize:
            try:
                optimize[key] = parse_budget(optimize[key])
            except ValueError as error:
                raise MainError(f"optimize.{key}: {error}") from None
    optimize["budget"], optimize["budget_source"] = _total_budget(optimize, budget)
    outputs = {**OUTPUT_DEFAULTS, **_section(document, "outputs", OUTPUT_DEFAULTS)}
    for key, value in (("models_dir", models_dir), ("results_dir", results_dir)):
        if value is not None:
            outputs[key] = Path(value).resolve()   # 명령행의 경로는 현재 폴더 기준
    data = document.get("data") or {}
    if not isinstance(data, dict) or not data.get("dataset_dir") or not data.get("feature_dir"):
        raise MainError(f"{_shown(config_path)}에 data.dataset_dir와 data.feature_dir가 필요하다")
    for name in ("retention", "uplift", "clv"):
        if document.get(name) is not None and not isinstance(document[name], dict):
            raise MainError(f"설정의 {name} 섹션은 '항목: 값' 형태여야 한다")
    retention_dir = (document.get("retention") or {}).get("output_dir")
    uplift_dir = (document.get("uplift") or {}).get("output_dir", "uplift/artifacts")
    if not uplift_dir:
        raise MainError("uplift.output_dir가 비어 있다. 기본값(uplift/artifacts)을 쓰려면 항목을 지운다")
    settings = Settings(
        config=config_path, dataset_dir=_absolute(data["dataset_dir"]), feature_dir=_absolute(data["feature_dir"]),
        simulator=simulator, retention_dir=_absolute(retention_dir) if retention_dir else None,
        uplift_dir=_absolute(uplift_dir), monitor=monitor, optimize=optimize, models_dir=_absolute(outputs["models_dir"]),
        results_dir=_absolute(outputs["results_dir"]),
        sections={name: document[name] for name in ("data", "monitor", "optimize", "retention", "uplift", "clv")
                  if name in document})
    _check_layout(settings)
    return settings


def owned_folders(settings: Settings) -> dict:
    """main.py와 모듈이 쓰고 --overwrite, --resume이 지울 수 있는 폴더(설정 항목: 경로).

    CLV와 optimize의 작업 폴더(<results_dir>/clv, <results_dir>/strategy)는 results_dir 안이라 따로 적지 않는다.
    """
    folders = {"data.dataset_dir": settings.dataset_dir, "data.feature_dir": settings.feature_dir,
               "monitor.dataset_dir": settings.monitor["dataset_dir"],
               "monitor.feature_dir": settings.monitor["feature_dir"],
               "monitor.output_dir": settings.monitor["output_dir"],
               "optimize.dataset_dir": settings.optimize["dataset_dir"],
               "optimize.feature_dir": settings.optimize["feature_dir"], "retention.output_dir": settings.retention_dir,
               "uplift.output_dir": settings.uplift_dir, "outputs.models_dir": settings.models_dir,
               "outputs.results_dir": settings.results_dir}
    return {name: path for name, path in folders.items() if path is not None}


def _check_layout(settings: Settings) -> None:
    """main.py가 쓰고 지우는 폴더가 서로 겹치거나 저장소 파일을 덮지 않는지 확인한다.

    겹치면 한 모드의 --overwrite가 다른 모드의 결과나 저장소의 코드를 지울 수 있다.
    """
    root, folders = _real(ROOT), owned_folders(settings)
    real = {name: _real(path) for name, path in folders.items()}
    for name, folder in real.items():
        if root.is_relative_to(folder):
            raise MainError(f"{name}는 저장소 루트나 그 상위 폴더가 될 수 없다: {folders[name]}")
        for repository_dir in REPOSITORY_DIRS:
            if (root / repository_dir).is_relative_to(folder):
                raise MainError(f"{name}는 저장소의 {repository_dir} 폴더나 그 상위 폴더가 될 수 없다: "
                                f"{_shown(folders[name])}")
        if folder.is_relative_to(root) and folder.is_dir() and next(folder.rglob("*.py"), None):
            raise MainError(f"{name}에 소스 코드(.py)가 있다: {_shown(folders[name])}. 결과만 두는 폴더를 적는다")
    names = list(real)
    for index, first in enumerate(names):
        for second in names[index + 1:]:
            if real[first].is_relative_to(real[second]) or real[second].is_relative_to(real[first]):
                relation = "같은 폴더다" if real[first] == real[second] else "한쪽이 다른 쪽 안에 있다"
                raise MainError(f"{first}와 {second}가 {relation}: {_shown(folders[first])}, {_shown(folders[second])}\n"
                                "한 단계를 다시 만들 때 다른 단계의 결과를 지우지 않도록 겹치지 않는 폴더를 적는다.")


def work_dir(mode: str, settings: Settings) -> Path:
    """모듈이 학습 결과를 쓰는 폴더."""
    if mode == "train":
        if settings.retention_dir is None:
            raise MainError("설정에 retention.output_dir가 필요하다")
        return settings.retention_dir
    if mode == "monitor":
        return settings.monitor["output_dir"]
    if mode == "optimize":
        return settings.results_dir / "strategy"
    return settings.uplift_dir if mode == "uplift" else settings.results_dir / "clv"


def data_dirs(mode: str, settings: Settings) -> tuple:
    """모드가 시뮬레이터로 새로 만드는 (데이터셋, 피처) 폴더."""
    if mode == "simulate":
        return settings.dataset_dir, settings.feature_dir
    if mode in ("monitor", "optimize"):
        section = getattr(settings, mode)
        return section["dataset_dir"], section["feature_dir"]
    return ()


def _simulator_assets(config: Path) -> Path:
    """시뮬레이터가 설정 파일의 상대 경로(학습한 모형 파일)를 읽는 기준 폴더. 사본을 쓸 때 --assets-root로 준다.

    시뮬레이터는 패키지에 든 기본 설정이면 그 폴더, 다른 설정이면 현재 폴더(저장소 루트)를 기준으로 읽는다
    (simulator/src/simulate/v4/configuration.py의 load_config).
    """
    bundled = ROOT / "simulator" / "src" / "simulate" / "v4" / "config" / "population.yaml"
    return config.parent if _real(config) == _real(bundled) else ROOT


def _simulate_commands(simulator: dict, dataset_dir: Path, feature_dir: Path, config=None, extra=()) -> list[list[str]]:
    """데이터셋 생성, 검증, 피처 명령. optimize는 생성 설정 사본(config)과 추가 인자(extra)를 준다."""
    python = sys.executable
    generate = [python, "-m", "cli", "v4", "generate", "--config", _shown(config or _absolute(simulator["config"])),
                "--mode", str(simulator["mode"]), "--n-customers", str(simulator["customers"]),
                "--weeks", str(simulator["weeks"]), "--seed", str(simulator["seed"]),
                "--coupon-mode", str(simulator["coupon_mode"])]
    if simulator["coupon_mode"] == "assign":
        generate += ["--coupon-ratio", str(simulator["coupon_ratio"])]
        if simulator.get("coupon_assignment_seed") is not None:
            generate += ["--coupon-assignment-seed", str(simulator["coupon_assignment_seed"])]
    generate += [*extra, "--output", _shown(dataset_dir)]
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
        argv = [python, "-m", "clv", "run", "--config", config, "--output", output,
                "--predictions", _shown(settings.results_dir / "clv_predictions.csv")]
        # 4주 구매액 모델을 지정했으면(auto가 아니면) 그 모델을 학습하지 못했을 때 아무것도 저장하지 않고 멈추게 한다.
        if (settings.sections.get("clv") or {}).get("gross_4w_final_model", "auto") != "auto":
            argv.append("--require-gross-4w")
        return [argv]
    if mode == "monitor":
        monitor = settings.monitor
        cohort = {**settings.simulator, "seed": monitor["seed"], "customers": monitor["customers"]}
        return [*_simulate_commands(cohort, monitor["dataset_dir"], monitor["feature_dir"]),
                [python, "-m", "retention", "evaluate",
                 "--bundle", _shown(work_dir("train", settings) / "bundle.joblib"),
                 "--input", _shown(monitor["dataset_dir"]), "--features", _shown(monitor["feature_dir"]),
                 "--output", output]]
    if mode == "optimize":
        plan, strategy, models = settings.optimize, work_dir(mode, settings), plan_models(settings, check=False)
        # 계획 코호트: 학습과 monitor에 쓰지 않은 seed, 고객 ID 접두어, 쿠폰 미발송. 생성 시작 시각은 설정 사본에 적는다.
        cohort = {**{key: value for key, value in settings.simulator.items() if key not in COUPON_ASSIGN_KEYS},
                  "seed": plan["seed"], "customers": plan["customers"], "coupon_mode": "none"}
        extra = ["--assets-root", _shown(_simulator_assets(_absolute(settings.simulator["config"]))),
                 "--customer-id-prefix", plan["customer_id_prefix"]]
        return [*_simulate_commands(cohort, plan["dataset_dir"], plan["feature_dir"], strategy / PLAN_SIMULATOR, extra),
                # 모델 선언에 적을 버전: weekly-plan처럼 새 프로세스에서 Retention 번들을 먼저 읽고 Uplift 공개 API를 부른다
                [python, _shown(ROOT / "src" / "model_versions.py"),
                 "--retention-bundle", _shown(models["train"]), "--uplift-model", _shown(models["uplift"]),
                 "--features", _shown(plan["feature_dir"]), "--ledger", _shown(plan["dataset_dir"]),
                 "--output", _shown(strategy / PLAN_VERSIONS)],
                [python, "-m", "final_strategy", "weekly-plan", "--config", _shown(strategy / PLAN_CONFIG),
                 "--model-declaration-sha256", DECLARATION_SHA, "--output", _shown(strategy / PLAN_OUTPUT)]]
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


def _check_deletable(path: Path) -> None:
    """지우기 전에 확인한다. 링크는 가리키는 곳을 지울 수 있고, 소스 코드나 .git이 있는 폴더는 결과 폴더가 아니다."""
    if path.is_symlink() or path.is_junction():
        raise MainError(f"{_shown(path)}: 링크라서 지우지 않는다. 링크가 가리키는 곳을 확인해 직접 정리한다")
    if path.is_dir() and (next(path.glob("*.py"), None) or (path / ".git").exists()):
        raise MainError(f"{_shown(path)}: 소스 코드나 .git이 있는 폴더라서 지우지 않는다")


def _delete(path: Path) -> None:
    """이전 결과 하나를 지운다. 폴더는 안을 모두 지운 뒤 폴더 자체를 지운다."""
    _check_deletable(path)
    if not path.is_dir():
        path.unlink()
        return

    def keep_mount_point(function, failed, error):
        # Docker의 bind mount 같은 마운트 지점은 안을 비워도 폴더 자체는 지울 수 없다. 빈 폴더로 두면 모듈이 그대로 쓴다.
        # 안의 파일이나 폴더를 지우지 못하면 멈춘다.
        if function is not os.rmdir or Path(failed) != path:
            raise error

    shutil.rmtree(path, onexc=keep_mount_point)


def _removal_plan(mode: str, settings: Settings, keep=frozenset()) -> list[Path]:
    """--overwrite와 --resume이 지울 대상(keep의 부분은 남긴다). 이 모드의 이전 결과로 보이지 않거나 지울 수 없는
    폴더가 있으면 아무것도 지우지 않고 멈춘다."""
    def recognised(folder, markers):
        if not _present(folder):
            return []
        if not folder.is_dir() or not any((folder / name).exists() for name in markers):
            raise MainError(f"{_shown(folder)}: {mode}의 이전 결과로 보이지 않아 지우지 않는다. "
                            "내용을 확인해 직접 지우거나 설정의 경로를 바꾼다")
        _check_deletable(folder)
        return [folder]

    plan = []
    if data_dirs(mode, settings):
        dataset_dir, feature_dir = data_dirs(mode, settings)
        plan += [] if "dataset" in keep else recognised(dataset_dir, MARKERS["dataset"])
        plan += [] if "features" in keep else recognised(feature_dir, MARKERS["features"])
    if mode not in EXPORTS:
        return plan
    spec = EXPORTS[mode]
    plan += [] if "work" in keep else recognised(work_dir(mode, settings), MARKERS[mode])
    versions = settings.models_dir / spec["module"]
    if spec["models"] and versions.is_file():
        raise MainError(f"{_shown(versions)}: 폴더가 아니다")
    for folder in sorted(versions.iterdir()) if spec["models"] and versions.is_dir() else []:
        plan += recognised(folder, spec["models"])
    files = [path for path in result_files(mode, settings) if path.is_file()]
    for path in files:
        _check_deletable(path)
    return plan + files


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


def _work_version(mode: str, settings: Settings) -> str | None:
    """작업 폴더의 모델 버전. 읽을 수 없으면 None."""
    try:
        return _model_version(mode, work_dir(mode, settings))
    except (OSError, KeyError, StopIteration, ValueError, TypeError, MainError):
        return None


def export_plan(mode: str, settings: Settings) -> list[tuple[Path, Path]]:
    """학습이 끝난 작업 폴더에서 (원본, 복사할 위치) 목록을 만든다. 모듈이 만들지 않은 파일이 있으면 멈춘다."""
    spec, folder, plan = EXPORTS[mode], work_dir(mode, settings), []
    if spec["models"]:
        try:
            version = _model_version(mode, folder)
        except (OSError, KeyError, StopIteration, ValueError, TypeError) as error:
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


# --- optimize: 계획 입력(final_strategy/weekly_plan_handoff.md) ---

def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def plan_models(settings: Settings, check=True) -> dict:
    """계획에 쓰는 모델: train, uplift, clv가 models/<모듈>/<버전>/에 내보낸 Retention 번들, H-learner, CLV 폴더.

    check이면 weekly-plan이 받는 모델인지 미리 확인한다. 4주 구매액 모델이 없는 CLV 번들(고객 수가 적은 실행)은
    weekly-plan이 거절하므로, 계획 코호트를 만들기 전에 할 일을 알려 주고 멈춘다.
    """
    paths, missing = {}, []
    for mode, name in PLAN_MODELS.items():
        folder = settings.models_dir / EXPORTS[mode]["module"] / (_work_version(mode, settings) or "<버전>")
        paths[mode] = folder if mode == "clv" else folder / name
        if not (folder / name).is_file():
            missing.append(f"  {mode}: {_shown(folder / name)}")
    if not check:
        return paths
    if missing:
        raise MainError("optimize에 쓸 모델이 없다:\n" + "\n".join(missing) + "\n먼저 python src/main.py --mode train, "
                        "--mode uplift, --mode clv를 실행한다(--mode all은 모두 실행한다).")
    clv = paths["clv"]
    try:
        card = _read_json(clv / "model_card.json")
        status, policy, files = card["gross_4w"]["status"], card["policy_condition"], list(card["files_sha256"])
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise MainError(f"{_shown(clv / 'model_card.json')}를 읽지 못했다({error!r})") from error
    if status != "trained":
        raise MainError(f"CLV 모델에 학습된 4주 구매액 모델이 없다(gross_4w.status: {status}). 계획은 고객별 4주 구매액을 "
                        "이 모델로 예측한다.\n고객 수가 적으면 4주 안에 구매한 학습 고객이 모자라 이 모델을 학습하지 못한다. "
                        "simulator.customers를 늘려(확인한 크기는 2,000명) python src/main.py --mode all --overwrite로 "
                        "다시 만든다.")
    if policy != "control_no_coupon":
        raise MainError(f"CLV 모델의 학습 모집단이 control_no_coupon이 아니다({policy}). 계획은 쿠폰을 받지 않은 고객으로 "
                        "학습한 CLV 모델을 쓴다. clv.population_policy를 control_no_coupon으로 두고 python src/main.py "
                        "--mode clv --overwrite로 다시 학습한다.")
    absent = [name for name in files if not (clv / name).is_file()]
    if absent:
        raise MainError(f"{_shown(clv)}에 모델 카드가 적은 파일이 없다: {absent}\n"
                        "python src/main.py --mode clv --overwrite로 다시 만든다.")
    return paths


def _relative(path: Path, folder: Path) -> str:
    """planning.json과 모델 선언의 경로. 그 파일이 있는 폴더 기준이라 폴더째 옮겨도(Docker의 /app) 그대로 읽힌다."""
    try:
        return Path(os.path.relpath(path, folder)).as_posix()
    except ValueError:   # Windows에서 드라이브가 다르면 절대 경로
        return str(path)


def _write_json(path: Path, value) -> None:
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def _write_plan_simulator(settings: Settings) -> None:
    """생성 시작 시각만 optimize.start_at으로 바꾼 simulator.config 사본을 쓴다. 시뮬레이터는 시작 시각을 설정
    파일에서만 읽는다. 사본의 상대 경로는 원본 기준이 아니게 되므로, 모형 파일은 --assets-root로 원본 기준 폴더를 주고
    toy의 파일 경로는 절대 경로로 바꾼다(simulator/src/simulate/v4/configuration.py의 load_config)."""
    import yaml

    source = _absolute(settings.simulator["config"])
    document = yaml.safe_load(source.read_text(encoding="utf-8"))
    document.setdefault("simulation", {})["start_at"] = plan_dates(settings.optimize["start_at"])[0].isoformat()
    toy = document.get("toy") or {}
    for key, value in toy.items():
        if key.endswith("_path") and value and not Path(value).expanduser().is_absolute():
            toy[key] = str(source.parent / value)
    path = work_dir("optimize", settings) / PLAN_SIMULATOR
    path.write_text(yaml.safe_dump(document, sort_keys=False, allow_unicode=True), encoding="utf-8")


def _cohort(dataset_dir: Path, feature_dir: Path, folder: Path) -> dict:
    """모델 선언의 보호 코호트 하나: 원장 manifest와 Feature 명부의 경로와 SHA-256."""
    return {"raw_manifest": {"path": _relative(dataset_dir / "raw.manifest.json", folder),
                             "sha256": _sha256(dataset_dir / "raw.manifest.json")},
            "feature_store": {"path": _relative(feature_dir / "feature_store.parquet", folder),
                              "sha256": _sha256(feature_dir / "feature_store.parquet")}}


def _write_plan_inputs(settings: Settings) -> str:
    """모델 선언과 planning.json을 쓰고 선언의 SHA-256을 돌려준다.

    선언은 이 실행이 학습해 models/에 내보낸 파일과 src/model_versions.py가 읽은 버전을 적는다. 보호 코호트는 학습 데이터와,
    있으면 monitor 데이터다. 이 SHA-256은 계획이 어떤 파일을 썼는지 기록할 뿐 독립된 승인이 아니다
    (승인 절차는 final_strategy/weekly_plan_handoff.md).
    """
    strategy, plan = work_dir("optimize", settings), settings.optimize
    models = plan_models(settings)
    try:
        versions = _read_json(strategy / PLAN_VERSIONS)
        card = _read_json(models["clv"] / "model_card.json")
        clv_version = card["model_versions"][card["final_model"]]
        gross_version = card["gross_4w"]["model_version"]
        retention, uplift = versions["retention"], versions["uplift"]
        uplift_feature_set = uplift["version"].split("-purchase28d:")[0]
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as error:
        raise MainError(f"모델 선언에 적을 버전을 읽지 못했다({error!r})") from error
    cohorts = {"training": _cohort(settings.dataset_dir, settings.feature_dir, strategy)}
    monitor = settings.monitor
    if (monitor["dataset_dir"] / "raw.manifest.json").is_file() \
            and (monitor["feature_dir"] / "feature_store.parquet").is_file():
        cohorts["monitor"] = _cohort(monitor["dataset_dir"], monitor["feature_dir"], strategy)
    clv = models["clv"]
    declaration = {"schema_version": 1, "models": {
        "retention": {"path": _relative(models["train"], strategy), "sha256": _sha256(models["train"]),
                      "version": retention["version"], "policy_condition": retention["policy_condition"],
                      "sources": ["training"]},
        "uplift": {"path": _relative(models["uplift"], strategy), "sha256": _sha256(models["uplift"]),
                   "version": uplift["version"], "learner": "H-learner", "feature_set": uplift_feature_set,
                   "sources": ["training"]},
        # files: 모델 카드와 카드가 적은 모든 파일(CLV 폴더 기준 경로)
        "clv": {"path": _relative(clv, strategy), "version": clv_version, "gross_4w_version": gross_version,
                "sources": ["training"],
                "files": {name: _sha256(clv / name) for name in ("model_card.json", *card["files_sha256"])}},
    }, "protected_cohorts": cohorts}
    start, cutoff = plan_dates(plan["start_at"])
    config = {
        "schema_version": 1,
        "features": _relative(plan["feature_dir"], strategy),
        "raw_dataset": _relative(plan["dataset_dir"], strategy),
        "cohort": {"seed": plan["seed"], "customer_id_prefix": plan["customer_id_prefix"],
                   "start_at": start.isoformat(), "as_of_at": cutoff.isoformat()},
        "model_declaration": PLAN_DECLARATION,
        "policy": _relative(PLAN_POLICY, strategy),
        "calibrated_cost": {key: _relative(value, strategy) if isinstance(value, Path) else value
                            for key, value in PLAN_COST.items()},
        "budget": {"amount": budget_text(plan["budget"]), **PLAN_BUDGET_UNIT},
    }
    _write_json(strategy / PLAN_DECLARATION, declaration)
    _write_json(strategy / PLAN_CONFIG, config)
    return _sha256(strategy / PLAN_DECLARATION)


def _plan_accepted(settings: Settings) -> bool:
    """weekly-plan이 계획을 끝까지 쓰고 승인했는가. manifest.json(complete)을 마지막에 쓰고, 보류한 계획(종료 코드 2)도
    manifest를 쓰므로 budget_summary.json의 accepted_for_planning까지 본다(final_strategy/pipeline.py의 write_outputs)."""
    output = work_dir("optimize", settings) / PLAN_OUTPUT
    try:
        return (_read_json(output / "manifest.json")["status"] == "complete"
                and _read_json(output / "budget_summary.json")["accepted_for_planning"] is True)
    except (OSError, ValueError, KeyError, TypeError):
        return False


def _budget_line(settings: Settings) -> str:
    """이번 계획의 총예산과 그 출처(--budget, optimize.budget, optimize.budget_per_customer x optimize.customers)."""
    plan = settings.optimize
    return f"[optimize] 총예산 {budget_text(plan['budget'])}(minor 단위, {plan['budget_source']})"


def _plan_summary(settings: Settings) -> str:
    """승인된 계획의 요약(weekly-plan의 budget_summary.json)과 승인이 아니라는 알림. 금액은 minor 단위의 예상값이다."""
    try:
        summary = _read_json(work_dir("optimize", settings) / PLAN_OUTPUT / "budget_summary.json")
        amount = lambda key: f"{Decimal(str(summary[key])):.2f}"
        roi = summary.get("expected_roi")
        roi = f"{Decimal(str(roi)):.4f}" if roi not in (None, "") else f"없음({summary.get('roi_reason')})"
        line = (f"[optimize] 계획(minor 단위, 예상값): 예산 {summary['official_budget']} 중 계획 한도 "
                f"{amount('planning_budget')}, 발송 {summary['send_count']}명, 비용 {amount('expected_cost')}, "
                f"순가치 {amount('expected_net_value')}, ROI {roi}")
        dispatch = json.dumps(summary.get("dispatch_authorized"))
    except (OSError, ValueError, KeyError, TypeError, InvalidOperation) as error:
        line, dispatch = f"[optimize] 계획 요약을 읽지 못했다({error!r})", "읽지 못함"
    return line + "\n" + PLAN_NOTICE.format(dispatch=dispatch)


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


# --- 실행 전 확인 ---

def _check_modes(modes, settings: Settings) -> None:
    """설정만 보고 알 수 있는 문제를 실행 전에 찾는다. --dry-run도 이 확인을 한다."""
    for mode, section in (("train", "retention"), ("monitor", "retention"), ("clv", "clv")):
        # Retention은 retention 섹션이 없으면 파일 전체를, CLV는 clv 섹션이 없으면 파일 전체를 자기 설정으로 읽어
        # 실행 중에 멈춘다. Uplift는 uplift 섹션이 없으면 코드 기본값으로 실행하므로 확인하지 않는다.
        if mode in modes and section not in settings.sections:
            raise MainError(f"{_shown(settings.config)}에 {section} 섹션이 없다. {mode}에 필요하다.")
    if any(mode in modes for mode in ("train", "monitor")) and settings.retention_dir is None:
        raise MainError("설정에 retention.output_dir가 필요하다")
    for mode, name, folder in (("train", "retention.output_dir", settings.retention_dir),
                               ("monitor", "monitor.output_dir", settings.monitor["output_dir"])):
        if mode in modes and not _real(folder).is_relative_to(_real(RETENTION_PACKAGE)):
            raise MainError(f"{name}는 retention/ 안이어야 한다: {_shown(folder)}. Retention 모듈은 retention/ 안에만 쓴다.")
    if "optimize" in modes and settings.optimize["budget"] is None:
        raise MainError("optimize에는 예산이 필요하다(minor 단위). 다음 중 하나로 준다: --budget <총예산>"
                        "(예: --budget 50000000), 설정의 optimize.budget(총예산), 설정의 optimize.budget_per_customer"
                        "(고객 1명당 예산. optimize.customers를 곱한다).")


def _manifest_metadata(dataset_dir: Path) -> dict:
    manifest = dataset_dir / "raw.manifest.json"
    try:
        return _read_json(manifest)["metadata"]
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise MainError(f"{_shown(manifest)}를 읽지 못했다({error!r})") from error


def _generated_seed(dataset_dir: Path, configured: int, setting: str, label: str, rebuilt: bool) -> tuple:
    """(생성 seed, 메시지에 쓰는 출처). 이번 실행이 데이터를 새로 만들거나 데이터가 아직 없으면 설정 값이고,
    아니면 지금 있는 데이터의 manifest에 적힌 seed다."""
    manifest = dataset_dir / "raw.manifest.json"
    if rebuilt or not manifest.is_file():
        return configured, setting
    try:
        return _manifest_metadata(dataset_dir)["seed"], f"{label}의 생성 seed({_shown(manifest)})"
    except KeyError as error:
        raise MainError(f"{_shown(manifest)}에서 생성 seed를 읽지 못했다({error!r})") from error


def _check_seed(modes, settings: Settings) -> None:
    """monitor와 optimize가 학습에 쓰지 않은 seed로 데이터를 만드는지 확인한다. optimize는 monitor와도 달라야 한다.

    이번 실행이 데이터를 새로 만들지 않으면 지금 있는 데이터의 manifest에 적힌 seed와 비교한다.
    """
    if "monitor" not in modes and "optimize" not in modes:
        return
    training = _generated_seed(settings.dataset_dir, settings.simulator["seed"], "simulator.seed", "학습 데이터",
                               "simulate" in modes)
    if "monitor" in modes and settings.monitor["seed"] == training[0]:
        raise MainError(f"monitor.seed는 {training[1]}와 달라야 한다(둘 다 {training[0]}). "
                        "학습에 쓰지 않은 실행으로 평가한다.")
    if "optimize" not in modes:
        return
    seed = settings.optimize["seed"]
    others = [training, (settings.monitor["seed"], "monitor.seed")]
    if "monitor" not in modes and (settings.monitor["dataset_dir"] / "raw.manifest.json").is_file():
        others.append(_generated_seed(settings.monitor["dataset_dir"], None, "", "monitor 데이터", False))
    for other, source in others:
        if seed == other:
            raise MainError(f"optimize.seed는 {source}와 달라야 한다(둘 다 {seed}). "
                            "계획은 학습과 monitor에 쓰지 않은 고객으로 한다.")


def _check_plan_cutoff(settings: Settings) -> None:
    """계획 기준 시점이 학습 데이터의 관측 종료 시각과 같거나 뒤인지 확인한다(학습 데이터가 있을 때)."""
    if not (settings.dataset_dir / "raw.manifest.json").is_file():
        return
    try:
        end = datetime.fromisoformat(_manifest_metadata(settings.dataset_dir)["observation_end_at"])
    except (KeyError, TypeError, ValueError) as error:
        raise MainError(f"{_shown(settings.dataset_dir / 'raw.manifest.json')}에서 관측 종료 시각을 읽지 못했다"
                        f"({error!r})") from error
    cutoff = plan_dates(settings.optimize["start_at"])[1]
    if cutoff < end:
        raise MainError(f"계획 기준 시점(optimize.start_at의 52주 뒤, {cutoff.isoformat()})이 학습 데이터의 관측 종료 시각"
                        f"({end.astimezone(KST).isoformat()})보다 앞선다. optimize.start_at을 늦춘다.")


def _retention_lock(settings: Settings) -> Path:
    """retention train이 학습하는 동안 두는 잠금 파일(retention/pipeline.py의 train: <output_dir>.lock)."""
    out = Path(os.path.realpath(settings.retention_dir))
    return out.parent / (out.name + ".lock")


def _check_inputs(plan, settings: Settings) -> None:
    """실행할 모드가 앞 단계의 결과를 읽을 수 있는지 확인한다. 같은 실행에서 만들 결과는 확인하지 않는다."""
    todo = {mode: keep for mode, keep, _ in plan}
    if "simulate" not in todo and any(mode in todo for mode in ("train", "uplift", "clv", "optimize")):
        missing = [path for path in (settings.dataset_dir / "raw.sqlite", settings.feature_dir / "feature_store.parquet")
                   if not path.is_file()]
        if missing:
            raise MainError("시뮬레이터 데이터가 없다: " + ", ".join(map(_shown, missing))
                            + "\n먼저 python src/main.py --mode simulate를 실행하거나 설정의 data 경로를 맞춘다.")
    if "optimize" in todo and "work" not in todo["optimize"]:   # 승인된 계획을 복사만 할 때는 확인하지 않는다
        if "simulate" not in todo:
            _check_plan_cutoff(settings)
        if not any(mode in todo for mode in ("train", "uplift", "clv")):   # 같은 실행에서 학습하면 optimize 직전에 확인한다
            plan_models(settings)
    bundle = work_dir("train", settings) / "bundle.joblib" if "monitor" in todo else None
    if bundle and "train" not in todo and not bundle.is_file():
        raise MainError(f"Retention 모델이 없다: {_shown(bundle)}\n먼저 python src/main.py --mode train을 실행한다.")
    if "train" in todo and "work" not in todo["train"] and _retention_lock(settings).exists():
        raise MainError(f"Retention 학습의 잠금 파일이 있다: {_shown(_retention_lock(settings))}\n"
                        "학습이 중간에 멈추면 이 파일이 남는다. 다른 학습이 실행 중이 아니면 이 파일을 지우고 다시 실행한다.")


# --- 끝난 단계와 실행 기록 ---

def finished_parts(mode: str, settings: Settings) -> set:
    """모듈이 마지막 파일까지 쓴 것이 파일만으로 확인되는 부분. --resume은 이 부분을 다시 만들지 않는다."""
    done = set()
    if data_dirs(mode, settings):
        dataset_dir, feature_dir = data_dirs(mode, settings)
        # generate와 features는 임시 폴더에 다 쓴 뒤 폴더 이름을 바꿔 내놓는다(simulator/src/simulate/v4의
        # simulator/engine.py save, storage.py materialize_features). 파일이 있으면 끝난 폴더다.
        if all((dataset_dir / name).is_file() for name in MARKERS["dataset"]):
            done.add("dataset")
            if all((feature_dir / name).is_file() for name in MARKERS["features"]):
                done.add("features")
    if mode == "train":
        # retention train은 임시 폴더에 run_status.json(complete)까지 쓰고 나서 출력 폴더와 바꾼다(retention/pipeline.py).
        try:
            status = json.loads((work_dir(mode, settings) / "run_status.json").read_text(encoding="utf-8"))
            if status["status"] == "complete":
                done.add("work")
        except (OSError, ValueError, KeyError, TypeError):
            pass
    if mode == "optimize" and _plan_accepted(settings):
        done.add("work")
    # uplift.train(evaluation.csv), clv run(clv_predictions.csv), retention evaluate(ab_test_report.md)는 마지막 파일을
    # 제자리에 바로 쓴다. 쓰다가 멈추면 일부만 쓴 마지막 파일이 남을 수 있어 끝났는지 파일로 알 수 없다. 다시 만든다.
    return done


def complete(mode: str, settings: Settings) -> bool:
    """이 모드가 끝까지 실행돼 결과가 모두 있는가(--resume이 건너뛰는 조건)."""
    # optimize는 보류된 계획(weekly-plan 종료 코드 2)도 결과 파일을 남기므로 계획이 승인됐는지까지 본다.
    if not set(PARTS[mode]) - ({"work"} if mode != "optimize" else set()) <= finished_parts(mode, settings):
        return False
    if mode not in EXPORTS:
        return True
    try:
        targets = [target for _, target in export_plan(mode, settings)]
    except MainError:
        return False
    return all(path.exists() for path in (*targets, *result_files(mode, settings)))


def built_from(mode: str, settings: Settings) -> dict:
    """이 단계의 결과를 정하는 값. 단계가 끝나면 pipeline_state.json에 적고, --resume이 지금 값과 비교한다."""
    sections = settings.sections
    if mode == "simulate":
        value = {"simulator": settings.simulator}
    elif mode == "monitor":
        value = {"monitor": {**MONITOR_DEFAULTS, **(sections.get("monitor") or {})},
                 "simulator": {key: item for key, item in settings.simulator.items()
                               if key not in ("seed", "customers")},
                 "retention_model_version": _work_version("train", settings)}
    elif mode == "optimize":
        # 계획 코호트는 optimize 설정(예산 제외)과 simulator의 생성 조건(seed, 고객 수, 쿠폰 배정 제외)으로 정해진다.
        # Uplift의 모델 버전(kit36-purchase28d-v1 등)은 학습마다 같아서 모델 파일의 SHA-256을 적는다.
        # 예산 항목은 빼고 실제로 쓴 총예산(budget)만 적는다. 어느 예산 항목을 바꿔도 "예산"으로 알린다.
        section = {key: item for key, item in (sections.get("optimize") or {}).items() if key not in BUDGET_KEYS}
        if "start_at" in section:   # 따옴표 없이 적은 시각은 YAML이 datetime으로 읽는다
            section["start_at"] = plan_dates(section["start_at"])[0].isoformat()
        budget = settings.optimize["budget"]
        hlearner = settings.uplift_dir / PLAN_MODELS["uplift"]
        value = {"optimize": {**OPTIMIZE_DEFAULTS, **section},
                 "simulator": {key: settings.simulator[key] for key in ("config", "mode", "weeks")},
                 "budget": None if budget is None else budget_text(budget),
                 "retention_model_version": _work_version("train", settings),
                 "uplift_model_sha256": _sha256(hlearner) if hlearner.is_file() else None,
                 "clv_model_version": _work_version("clv", settings)}
    else:
        try:   # 학습 데이터의 식별값: 시뮬레이터가 raw.manifest.json에 적은 raw.sqlite의 SHA-256
            manifest = json.loads((settings.dataset_dir / "raw.manifest.json").read_text(encoding="utf-8"))
            dataset = manifest["database_sha256"]
        except (OSError, ValueError, KeyError, TypeError):
            dataset = None
        section = MODULE_SECTIONS[mode]
        value = {"dataset_sha256": dataset, "data": sections.get("data"), section: sections.get(section)}
    return json.loads(json.dumps(value, sort_keys=True, default=str))


def read_state(settings: Settings) -> dict:
    path = settings.results_dir / STATE_FILE
    if not path.exists():
        return {}
    try:
        state = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as error:
        state = error
    if not isinstance(state, dict):
        raise MainError(f"실행 기록을 읽지 못했다: {_shown(path)}. 이 파일을 지우면 기록이 없는 결과로 다룬다")
    return state


def _save_state(settings: Settings, mode: str, built: dict | None = None, **extra) -> None:
    """이 단계의 기록을 바꾼다. built가 비어 있으면 기록을 지운다."""
    path = settings.results_dir / STATE_FILE
    state = read_state(settings)
    if built:
        state[mode] = {"built_from": built, **extra}
    elif state.pop(mode, None) is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(state, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _record(mode: str, settings: Settings, state: dict) -> dict | None:
    """지금 결과에 해당하는 기록. 기록이 없거나 다른 결과의 기록이면 None."""
    entry = state.get(mode)
    if not isinstance(entry, dict) or not isinstance(entry.get("built_from"), dict):
        return None
    # Retention 모델 버전은 학습마다 새로 정해진다. 버전이 다르면 작업 폴더는 이 기록 뒤에 따로 학습한 결과다.
    if mode == "train" and entry.get("model_version") != _work_version("train", settings):
        return None
    return entry["built_from"]


def _kept_keys(mode: str, keep, current: dict) -> tuple:
    """남겨 두는 부분을 정하는 기록 항목."""
    if "work" in keep:
        return tuple(current)
    return DATA_KEYS[mode] if "dataset" in keep else ()


def _changed(record: dict | None, current: dict, keys=None) -> list[str]:
    """기록과 지금 값이 다른 항목의 이름. 기록에 없는 항목은 비교하지 않는다."""
    if record is None:
        return []
    return [CHANGE_LABELS[key] for key in (current if keys is None else keys)
            if key in record and record[key] != current[key]]


def _plan(modes, settings: Settings, *, overwrite: bool, resume: bool):
    """실행할 단계, 각 단계에서 남길 부분과 그 기록을 정한다. 멈출 이유는 아무것도 실행하기 전에 모두 확인한다."""
    state, plan, skipped, stale = read_state(settings), [], [], []
    for mode in modes:
        keep, record = frozenset(), _record(mode, settings, state)
        # --resume: 끝난 단계는 건너뛴다. 끝나지 않은 첫 단계는 끝난 부분(데이터셋, 피처, 학습이 끝난 Retention 작업
        # 폴더)을 두고 나머지만 실행한다. 그 뒤 단계는 앞 단계의 결과를 읽으므로 모두 다시 만든다.
        # 끝난 부분이 기록과 다른 설정이나 데이터로 만들어졌으면 다시 만들지 않고 멈춘다.
        if resume and not plan:
            current = built_from(mode, settings)
            if complete(mode, settings):
                changed = _changed(record, current)
                (stale if changed else skipped).append((mode, changed))
                continue
            keep = frozenset(finished_parts(mode, settings))
            changed = _changed(record, current, _kept_keys(mode, keep, current))
            if changed:
                stale.append((mode, changed))
        existing = [path for path in outputs(mode, settings) if _present(path)]
        if existing and not (overwrite or resume):
            raise MainError(f"이미 결과가 있어 멈춘다({mode}):\n" + "\n".join("  " + _shown(path) for path in existing)
                            + "\n이어서 실행하려면 --resume, 지우고 다시 만들려면 --overwrite를 붙이거나 설정의 경로를 바꾼다.")
        _removal_plan(mode, settings, keep)   # 지울 수 없는 폴더가 있으면 아무것도 실행하기 전에 멈춘다
        plan.append((mode, keep, record))
    if stale:
        raise MainError("끝난 단계의 결과가 지금과 다른 설정이나 데이터로 만들어져 이어서 실행하지 않는다(--resume). "
                        "단계별로 바뀐 것:\n" + "\n".join(f"  {mode}: {', '.join(changed)}" for mode, changed in stale)
                        + f"\n기록: {_shown(settings.results_dir / STATE_FILE)}\n"
                        "다시 만들려면 그 모드를 --overwrite로 실행하고(--mode all --overwrite는 모든 단계를 다시 만든다), "
                        "이전 결과를 쓰려면 바뀐 설정을 되돌린다.")
    return plan, [mode for mode, _ in skipped]


def _plan_time_limit(output: Path) -> str:
    """weekly-plan이 이번 계획에 쓴 MILP 시간 제한. 값은 final_strategy/weekly_v2.py의 SOLVER가 정하고 weekly-plan이
    metadata.json의 solver_config.time_limit(예산 시나리오당 초)에 적는다. 읽지 못하면 숫자 없이 쓴다."""
    try:
        limit = _read_json(output / "metadata.json")["solver_config"]["time_limit"]
        if isinstance(limit, bool) or not isinstance(limit, (int, float)) or not 0 <= limit < float("inf"):
            return "시간 제한"
        return f"시간 제한({float(limit):g}초)"
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return "시간 제한"


def _failure_hint(mode: str, argv, code: int, settings: Settings):
    """실패한 모듈 명령 다음에 보여 줄 할 일. 모듈의 오류 메시지는 그대로 두고 덧붙인다."""
    if mode == "clv" and "--require-gross-4w" in argv:
        return ("CLV가 4주 구매액 모델을 학습하지 못해 멈췄다면(위 오류의 require_gross_4w) 아무것도 저장하지 않았다. "
                "고객이 수백 명인 실행은 학습 분할의 구매 고객이 모자라므로 config의 clv.final_model과 "
                "clv.gross_4w_final_model을 auto로 둔다(config/readme.md).")
    if mode == "optimize" and argv[1:4] == ["-m", "final_strategy", "weekly-plan"] and code == 2:
        output = work_dir(mode, settings) / PLAN_OUTPUT
        hint = (f"weekly-plan이 계획을 보류했다(accepted_for_planning: false). 이유는 {_shown(output)}의 "
                "budget_summary.json과 manifest.json에 있다. results/에는 복사하지 않았다.")
        try:
            status = _read_json(output / "budget_summary.json")["status"]
        except (OSError, ValueError, KeyError, TypeError):
            status = None
        if isinstance(status, str) and status.startswith("limit_"):
            hint += (f"\n[{mode}] 상태 {status}: MILP가 {_plan_time_limit(output)} 안에 최적임을 증명하지 못했다. 계획 코호트가 "
                     "클수록 오래 걸린다. optimize.customers를 줄이고 python src/main.py --mode optimize --overwrite로 "
                     "다시 만든다(확인된 크기는 10,000명).")
        return hint
    return None


def _run_mode(mode: str, keep, record, settings: Settings, again: bool, runner) -> int:
    if mode == "optimize" and "work" not in keep:
        # 같은 실행에서 학습한 모델도 이전 결과를 지우거나 계획 코호트를 만들기 전에 확인한다.
        _check_plan_cutoff(settings)
        plan_models(settings)
    if not keep:
        _save_state(settings, mode)   # 지우고 다시 만드는 단계의 이전 기록은 지운다
    for path in _removal_plan(mode, settings, keep) if again else []:
        try:
            _delete(path)
        except OSError as error:
            raise MainError(f"{_shown(path)}: 지우지 못해 멈춘다({error})") from error
    folders = dict(zip(("dataset", "features"), data_dirs(mode, settings)))
    for part in ("dataset", "features", "work"):
        if part in keep:
            folder = folders.get(part) or work_dir(mode, settings)
            message = KEPT["plan" if mode == "optimize" and part == "work" else part]
            print(message.format(mode=mode, folder=_shown(folder)), flush=True)
    if mode == "optimize" and "work" not in keep:
        work_dir(mode, settings).mkdir(parents=True, exist_ok=True)
        print(_budget_line(settings), flush=True)
    for part, argv in zip(PARTS[mode], commands(mode, settings)):
        if part in keep:
            continue
        if mode == "optimize" and part == "dataset":
            _write_plan_simulator(settings)
        if DECLARATION_SHA in argv:   # 모델 버전을 읽은 뒤에 선언을 쓰고 그 SHA-256을 weekly-plan에 준다
            digest = _write_plan_inputs(settings)
            argv = [digest if item == DECLARATION_SHA else item for item in argv]
        print(f"[{mode}] $ {_command_text(argv)}", flush=True)
        code = runner(argv)
        if code:
            print(f"[{mode}] 실패(종료 코드 {code}): {_command_text(argv)}", file=sys.stderr)
            hint = _failure_hint(mode, argv, code, settings)
            if hint:
                print(f"[{mode}] {hint}", file=sys.stderr)
            return code
        if part == "dataset":   # 피처에서 멈춰도 --resume이 남길 데이터셋이 무엇으로 만들어졌는지 안다
            current = built_from(mode, settings)
            _save_state(settings, mode, {key: current[key] for key in DATA_KEYS[mode]})
    extra = {}
    if mode in EXPORTS:
        copied = export(mode, settings)
        if mode == "clv":
            copied.append(settings.results_dir / "clv_predictions.csv")
        print(f"[{mode}] 결과:\n" + "\n".join("  " + _shown(path) for path in copied), flush=True)
        if mode == "optimize":
            print(_plan_summary(settings), flush=True)
        if mode == "train":
            extra["model_version"] = _work_version(mode, settings)
    built = built_from(mode, settings)
    for key in _kept_keys(mode, keep, built) if record is None else ():
        built.pop(key)   # 기록 없이 받아들인 부분은 무엇으로 만들었는지 모르므로 적지 않는다
    _save_state(settings, mode, built, **extra)
    return 0


def run(modes, settings: Settings, *, overwrite=False, resume=False, dry_run=False, runner=run_command) -> int:
    """모드를 순서대로 실행한다. 시작 전에 모든 모드의 설정, 결과 위치와 입력을 확인하고, 첫 실패에서 멈춘다."""
    _check_modes(modes, settings)
    if dry_run:
        _check_seed(modes, settings)
        for mode in modes:
            print(f"[{mode}]")
            if mode == "optimize":
                print("  " + _budget_line(settings).removeprefix("[optimize] "))
            for argv in commands(mode, settings):
                print("  $ " + _command_text(argv))
            for path in outputs(mode, settings):
                print("  -> " + _shown(path) + ("/<버전>/" if path.parent == settings.models_dir else ""))
        return 0
    plan, skipped = _plan(modes, settings, overwrite=overwrite, resume=resume)
    _check_seed([mode for mode, _, _ in plan], settings)
    _check_inputs(plan, settings)
    for mode in skipped:
        print(f"[{mode}] 이미 끝나 건너뛴다", flush=True)
    for mode, keep, record in plan:
        code = _run_mode(mode, keep, record, settings, overwrite or resume, runner)
        if code:
            return code
    return 0


def _budget(text: str) -> Decimal:
    try:
        return parse_budget(text)
    except ValueError as error:
        raise argparse.ArgumentTypeError(f"예산은 0보다 큰 숫자여야 한다: {error}") from None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python src/main.py", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--mode", required=True, choices=(*MODES, "all"))
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG, help="기본값: config/config.yaml")
    parser.add_argument("--budget", type=_budget,
                        help="optimize의 총예산. 설정의 optimize.budget과 optimize.budget_per_customer(고객 1명당)보다 "
                             "우선한다. 시뮬레이터 금액의 최소 단위(minor, 단위 0.01, 통화 SOURCE_UNSPECIFIED)다. "
                             "예: 50000000은 표시 단위 500,000이다")
    again = parser.add_mutually_exclusive_group()
    again.add_argument("--resume", action="store_true",
                       help="끝난 단계는 건너뛰고, 끝나지 않은 단계부터 다시 만든다. 끝난 단계의 설정이나 데이터가 "
                            "바뀌었으면 멈춘다")
    again.add_argument("--overwrite", action="store_true", help="이 모드의 이전 결과를 지우고 다시 만든다")
    parser.add_argument("--dry-run", action="store_true", help="설정을 검사하고 실행할 명령과 결과 위치만 보여 준다")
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
    if args.mode not in ("optimize", "all") and args.budget is not None:
        parser.error("--budget은 optimize(또는 all)에서만 쓴다")
    modes = (args.mode,)
    try:
        settings = load_settings(args.config, customers=args.customers, seed=args.seed, models_dir=args.models_dir,
                                 results_dir=args.results_dir, budget=args.budget)
        if args.mode == "all":   # 총예산(--budget, optimize.budget, optimize.budget_per_customer)이 있으면 optimize까지
            modes = (*PIPELINE, "optimize") if settings.optimize["budget"] is not None else PIPELINE
        code = run(modes, settings, overwrite=args.overwrite, resume=args.resume, dry_run=args.dry_run, runner=runner)
    except MainError as error:
        print(error, file=sys.stderr)
        return 1
    if code == 0 and args.mode == "all" and "optimize" not in modes:
        print(OPTIMIZE_SKIPPED)
    return code


if __name__ == "__main__":
    sys.exit(main())
