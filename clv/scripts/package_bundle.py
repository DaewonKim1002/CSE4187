"""학습 출력 번들을 저장소의 후보 번들(``clv/artifacts/<이름>``)로 패키징한다.

usage: python -m clv.scripts.package_bundle <학습 번들> <대상 디렉터리> [--simulator-commit SHA]
           [--data 용도=실행 디렉터리 ...] [--holdout-eval JSON] [--base-eval JSON] [--compare JSON]

- 체크섬 대상 파일(``model_card.json``의 ``files_sha256``), ``model_card.json``, ``reports/evaluation.json``만 복사한다.
  고객별 예측 CSV 같은 나머지 보고서는 학습 출력에 남긴다.
- ``--holdout-eval``·``--base-eval``·``--compare``는 ``reports/verification/``에 정해진 이름으로 넣고,
  ``--data``(예: ``학습=<seed 42 실행>``)는 각 실행의 ``features/manifest.json``·``validate.json``에서 데이터 출처를 모아
  ``reports/verification/data.json``으로 쓴다.
- 수치만 옮긴 ``README.md``를 만든다. 해석과 전달 여부는 사람이 덧붙인다.
- 대상 디렉터리가 이미 있으면 멈춘다(덮어쓰지 않음). ``--data`` 실행 중 하나는 번들의 학습 데이터
  (``raw_database_sha256``)여야 한다. 임시 디렉터리에 만든 뒤 체크섬 대조와 모든 모델 로드를 통과해야
  대상 이름으로 옮긴다. 전달 번들(``HANDOFF_BUNDLE``)은 바꾸지 않는다.
"""
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

from clv.bundle import CARD_NAME, HANDOFF_BUNDLE, gross_models, read_model_card
from clv.inference import CLVModel
from clv.io import read_json, write_json

VERIFICATION = {"holdout_eval": "evaluate_holdout.json", "base_eval": "evaluate_base_holdout.json",
                "compare": "compare_base_vs_bundle_holdout.json"}


def _data_sources(data: dict[str, Path], simulator_commit: str | None) -> dict:
    runs = {}
    for label, run in data.items():
        manifest = read_json(run / "features" / "manifest.json")
        validate = run / "validate.json"
        runs[label] = {"run": run.name, "dataset_id": manifest["dataset_id"],
                       "raw_database_sha256": manifest["raw_database_sha256"],
                       "valid": read_json(validate).get("valid") if validate.is_file() else None}
    return {"simulator_commit": simulator_commit, "runs": runs}


def _number(value, digits=0) -> str:
    return "–" if value is None else f"{value:,.{digits}f}"


def _flag(value, yes: str, no: str, unknown: str) -> str:
    return unknown if value is None else (yes if value else no)


def _final_rule(registry: dict) -> str:
    """README에 쓰는 52주 최종 모델 선택 규칙 한 줄."""
    selection = registry.get("final_selection") or {"rule": registry.get("selection")}
    metric = (selection.get("metric") or registry["config"].get("selection_metric", "rmse")).upper()
    if selection.get("rule") == "configured":
        return "설정으로 지정"
    if selection.get("table") and selection.get("draws"):
        return (f"Validation {metric}가 가장 낮은 모델과 고객 단위 bootstrap {selection['draws']:,}회로 구분되지 않는 "
                f"모델 중 Validation Spearman 최고, `registry.json`의 `final_selection`")
    return f"Validation {metric} 최저"


def _readme(name: str, card: dict, registry: dict, sources: dict | None, holdout: dict | None, base: dict | None,
            compare: dict | None) -> str:
    code, data, gross = card["code"], card["training_data"], registry.get("gross_4w") or {}
    split, policy = registry["split_counts"], card["policy_condition"]
    skipped = registry.get("skipped_feature_groups") or []
    lines = [
        f"# {'전달' if HANDOFF_BUNDLE.name == name else '후보'} 번들 `{name}`", "",
        "이 문서는 `clv/scripts/package_bundle.py`가 만들었다. 수치는 `model_card.json`, `registry.json`, "
        "`reports/verification/`에서 그대로 옮긴 것이고, 해석과 전달 여부는 사람이 따로 적는다.", "",
        (f"**상태: 전달 번들.** `clv.api.HANDOFF_BUNDLE`이 이 디렉터리다." if HANDOFF_BUNDLE.name == name else
         f"**상태: 후보.** 전달 번들(`clv.api.HANDOFF_BUNDLE` = `artifacts/{HANDOFF_BUNDLE.name}`)은 바꾸지 않았다. "
         "지금 쓰려면 `model_dir`로 이 디렉터리를 직접 넘긴다."), "",
        "```python",
        "from clv.api import predict_for_strategy",
        f'result = predict_for_strategy(FEATURES, ledger=DATASET, model_dir="clv/artifacts/{name}",',
        "                              require_gross_4w=True, require_control_only=True)",
        "```", "",
        "## 데이터", "",
    ]
    if sources:
        lines += [f"시뮬레이터 커밋 `{(sources['simulator_commit'] or '?')[:7]}`의 실행이다.", "",
                  "| 용도 | 실행 | 검증 | `raw_database_sha256` | `dataset_id` |", "|---|---|---|---|---|"]
        lines += [f"| {label} | `{run['run']}` | {_flag(run['valid'], '통과', '실패', '확인 안 함')} | "
                  f"`{run['raw_database_sha256']}` | `{run['dataset_id']}` |"
                  for label, run in sources["runs"].items()]
    else:
        lines += [f"학습 데이터 `{data['dataset_id']}`, `raw_database_sha256` `{data['raw_database_sha256']}`."]
    lines += [
        "", "## 학습", "",
        f"- 학습 코드 clv {code['clv_version']}, 커밋 `{(code['git_commit'] or '?')[:7]}`"
        f"(clv 미커밋 변경 {_flag(code['clv_dirty'], '있음', '없음', '확인 불가')}), "
        f"번들 형식 {card['bundle_schema_version']}",
        f"- 기준 시각 t0 = {data['reference_week']}, 학습 정책 `{policy}`",
        f"- 예측 변수 {len(registry['predictors'])}개(`feature_set: {registry['config'].get('feature_set', 'base')}`), "
        f"빠진 묶음: {', '.join(skipped) if skipped else '없음'}",
        f"- 고객 분할 Train {split['train']:,}명, Validation {split['validation']:,}명, Test {split['test']:,}명",
        f"- 52주 최종 모델 `{registry['final_model']}`({_final_rule(registry)})",
        "- 환경 " + ", ".join(f"{key} {value}" for key, value in card["environment"].items()),
    ]
    if holdout:
        lines += ["", "## 52주 평가(학습에 쓰지 않은 데이터, 전체 고객)", "",
                  f"고객 {holdout['customers']:,}명, 정답 평균 {_number(holdout['actual_distribution']['mean'])}, "
                  f"정답 0원 비율 {holdout['actual_distribution']['share_zero']:.1%}.", ""]
        reports = {"이 번들": holdout, **({"기본 피처 번들": base} if base else {})}
        lines += ["| 번들 | 모델 | RMSE | MAE | Spearman | 예측 평균 / 실제 평균 |", "|---|---|---|---|---|---|"]
        for label, report in reports.items():
            for model, metrics in report["models"].items():
                ratio = (metrics["mean_predicted"] / metrics["mean_actual"]
                         if metrics.get("mean_actual") and metrics.get("mean_predicted") is not None else None)
                lines.append(f"| {label} | `{model}` | {_number(metrics['rmse'])} | {_number(metrics['mae'])} | "
                             f"{_number(metrics.get('spearman'), 3)} | {_number(ratio, 2)} |")
    if compare:
        pairs = {key: value for key, value in compare["clv_52w"].items() if " - " in key}
        lines += ["", "## 기본 피처 번들과 비교(같은 고객, 고객 단위 bootstrap 95% 구간)", "",
                  "음수면 이 번들의 오차가 작다. `new` = 이 번들, `old` = 기본 피처 번들.", "",
                  "| 비교 | MAE 차이 | 95% 구간 | RMSE 차이 | 95% 구간 |", "|---|---|---|---|---|"]
        lines += [f"| `{key}` | {_number(value['mae_diff'])} | [{_number(value['mae_diff_ci95'][0])}, "
                  f"{_number(value['mae_diff_ci95'][1])}] | {_number(value['rmse_diff'])} | "
                  f"[{_number(value['rmse_diff_ci95'][0])}, {_number(value['rmse_diff_ci95'][1])}] |"
                  for key, value in pairs.items()]
    final = registry.get("final_selection") or {}
    if final.get("draws") and final.get("table"):
        metric, column = final["metric"].upper(), f"validation_{final['metric']}"
        # 모델 이름 뒤에 조사를 붙이지 않게 문장을 짠다(을/를이 이름마다 달라진다).
        choice = (f"{metric}가 가장 낮은 모델이 같은 수준인 모델 가운데 Spearman도 가장 높아 그대로 골랐다"
                  if final["chosen"] == final["best"] else
                  f"그중 Spearman이 가장 높은 모델(`{final['chosen']}`)을 골랐다")
        lines += ["", "## 52주 최종 모델 선택(Validation 고객)", "",
                  f"Validation {final['customers']:,}명. {metric}가 가장 낮은 모델(`{final['best']}`)과의 차이를 고객 단위 "
                  f"bootstrap {final['draws']:,}회로 계산해 95% 구간에 0이 들어가면 같은 수준으로 본다. "
                  f"{choice}(`registry.json`의 `final_selection`).", "",
                  f"| 모델 | Validation {metric} | 차이 | 95% 구간 | 같은 수준 | Spearman | 예측 평균 / 실제 평균 | 선택 |",
                  "|---|---|---|---|---|---|---|---|"]
        lines += [f"| `{row['model']}` | {_number(row[column])} | {_number(row['minus_best'])} | "
                  f"[{_number(row['difference_ci95'][0])}, {_number(row['difference_ci95'][1])}] | "
                  f"{'예' if row['tied_with_best'] else '아니오'} | {_number(row.get('spearman'), 3)} | "
                  f"{_number(row.get('mean_predicted_over_actual'), 2)} | {'기본' if row['selected'] else ''} |"
                  for row in final["table"]]
    selection = gross.get("selection") or {}
    if selection.get("table"):
        lines += ["", "## 4주 조건부 총구매액 기본 모델", "",
                  f"기본 모델은 `{selection['chosen']}`다. Train + Validation 구매 고객 {selection['customers']:,}명으로 "
                  f"고객 단위 {selection['folds']}겹 교차검증을 {selection['repeats']}번 반복하고 1-표준오차 규칙으로 "
                  "골랐다(`registry.json`의 `gross_4w.selection`). 다른 후보를 쓰려면 `gross_4w_model=`에 이름을 준다.", "",
                  "| 후보(단순한 순서) | 교차검증 RMSE | 최선과의 MSE 차이 | 차이의 표준오차 | 1-SE 안 | 선택 |",
                  "|---|---|---|---|---|---|"]
        lines += [f"| `{row['model']}` | {_number(row['cv_rmse'])} | {_number(row['mse_minus_best'])} | "
                  f"{_number(row['se_of_difference'])} | {'예' if row['within_one_se'] else '아니오'} | "
                  f"{'기본' if row['selected'] else ''} |" for row in selection["table"]]
    if holdout and (holdout.get("gross_4w") or {}).get("all"):
        metrics = holdout["gross_4w"]["all"]
        lines += ["", f"학습에 쓰지 않은 데이터의 4주 구매 고객 {metrics['n']:,}명에서 기본 모델 MAE "
                      f"{_number(metrics['mae'])}, RMSE {_number(metrics['rmse'])}, Spearman "
                      f"{_number(metrics.get('spearman'), 3)}."]
    lines += ["", "## 파일", "",
              f"- 체크섬 대상 {len(card['files_sha256'])}개(`model_card.json`의 `files_sha256`), `model_card.json`, "
              "`reports/evaluation.json`(학습 데이터 Validation·Test 평가)",
              "- `reports/verification/`: 학습에 쓰지 않은 데이터 평가·비교와 데이터 출처",
              "- 패키징할 때 체크섬 대조와 52주·4주 모든 모델 로드를 확인했다.", ""]
    return "\n".join(lines)


def package(source: str | Path, destination: str | Path, *, simulator_commit: str | None = None,
            data: dict[str, Path] | None = None, holdout_eval=None, base_eval=None, compare=None) -> Path:
    """``source`` 번들을 ``destination``으로 패키징하고 검증한 경로를 돌려준다."""
    source, destination = Path(source), Path(destination)
    if destination.exists():
        raise FileExistsError(f"{destination} already exists: choose a new name (existing bundles are never overwritten)")
    card = read_model_card(source, verify=True)
    registry = read_json(source / "registry.json")
    staging = destination.parent / f".{destination.name}.packaging"
    if staging.exists():
        shutil.rmtree(staging)  # 이전에 중단된 패키징의 임시 디렉터리
    try:
        for relative in [*card["files_sha256"], CARD_NAME, "reports/evaluation.json"]:
            target = staging / relative
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / relative, target)
        reports = {}
        for key, path in (("holdout_eval", holdout_eval), ("base_eval", base_eval), ("compare", compare)):
            if path is not None:
                reports[key] = read_json(path)
                target = staging / "reports" / "verification" / VERIFICATION[key]
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(path, target)
        sources = _data_sources(data, simulator_commit) if data else None
        if sources:
            # README가 이 번들의 학습 데이터가 아닌 실행을 적지 않게 한다.
            trained_on = card["training_data"]["raw_database_sha256"]
            if trained_on not in {run["raw_database_sha256"] for run in sources["runs"].values()}:
                raise ValueError(f"no --data run is this bundle's training data (raw_database_sha256 {trained_on})")
            write_json(staging / "reports" / "verification" / "data.json", sources)
        (staging / "README.md").write_text(_readme(destination.name, card, registry, sources, reports.get("holdout_eval"),
                                                   reports.get("base_eval"), reports.get("compare")), encoding="utf-8")
        read_model_card(staging, verify=True)
        for model in registry["trained_models"]:
            CLVModel(staging, model)
        for model in gross_models(registry):
            CLVModel(staging, gross_4w_model=model)
        staging.rename(destination)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    return destination


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--simulator-commit")
    parser.add_argument("--data", action="append", default=[], metavar="LABEL=RUN_DIR")
    parser.add_argument("--holdout-eval")
    parser.add_argument("--base-eval")
    parser.add_argument("--compare")
    args = parser.parse_args(argv)
    data = {}
    for item in args.data:
        label, separator, run = item.partition("=")
        if not separator or not label or not run:
            parser.error(f"--data expects LABEL=RUN_DIR, got {item!r}")
        data[label] = Path(run)
    path = package(args.source, args.destination, simulator_commit=args.simulator_commit, data=data,
                   holdout_eval=args.holdout_eval, base_eval=args.base_eval, compare=args.compare)
    print(path)


if __name__ == "__main__":
    main()
