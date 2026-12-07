"""시뮬레이터 데이터로 T/X/H의 28일 구매 효과를 학습하고 CSV로 내보낸다."""

import argparse
import inspect
from functools import partial
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

from .common import schema as S
from .common.base import _GBM, make_classifier, make_regressor
from .common.evaluate import against_truth, ate, purchase_roc_auc, qini_area, qini_curve, qini_decile_curve
from .common.features import build_dataset
from .common.raw import load_raw
from .common.simulator import load_feature_dataset
from .common.synthetic import make_synthetic
from .Hlearner import HLearner
from .Tlearner import TLearner
from .Xlearner import XLearner

LEARNERS = {"tlearner": TLearner, "xlearner": XLearner, "hlearner": HLearner}
MODEL_VERSION = "kit36-purchase28d-v1"
FEATURE_SETS = ("kit36", S.SHOPPING_FEATURE_SET)
# 명령행 인자와 설정 파일(config/config.yaml의 uplift 섹션)이 모두 생략했을 때의 값.
DEFAULTS = {"feature_set": "kit36", "seed": 0, "output_dir": "uplift/artifacts", "test_size": 0.3}
HLEARNER_SETTINGS = tuple(name for name in inspect.signature(HLearner.__init__).parameters
                          if name not in ("self", "make_model"))


def read_config(path):
    """공용 설정 파일에서 data 섹션과 uplift 섹션을 읽는다. 경로가 없으면 둘 다 빈 dict."""
    if path is None:
        return {}, {}
    import yaml

    document = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    data, section = document.get("data") or {}, document.get("uplift") or {}
    unknown_data = set(data) - {"dataset_dir", "feature_dir"}
    if unknown_data:
        raise ValueError(f"알 수 없는 data 설정: {sorted(unknown_data)}")
    unknown = (set(section) - {*DEFAULTS, "base_model", "hlearner"}
               | set(section.get("base_model") or {}) - set(_GBM)
               | set(section.get("hlearner") or {}) - set(HLEARNER_SETTINGS))
    if unknown:
        raise ValueError(f"알 수 없는 uplift 설정: {sorted(unknown)}")
    return data, section


def learner_params(section):
    """uplift 섹션의 base_model, hlearner 값을 learner별 생성자 인자로 바꾼다.

    base_model은 코드 기본값과 다른 항목만 넘긴다. 기본값 그대로면 learner는 지금까지와 같은 객체로 저장된다.
    """
    base = {name: value for name, value in (section.get("base_model") or {}).items() if _GBM[name] != value}
    params = {key: {} for key in LEARNERS}
    if base:
        classifier, regressor = partial(make_classifier, **base), partial(make_regressor, **base)
        params = {"tlearner": {"make_model": classifier},
                  "xlearner": {"make_model": classifier, "make_effect_model": regressor},
                  "hlearner": {"make_model": classifier}}
    params["hlearner"].update(section.get("hlearner") or {})
    return params


def load_training_input(path, n, seed, *, ledger=None, feature_set=None):
    """SQLite 피처 저장소, 기존 raw 실행 디렉터리 또는 합성 예제를 읽는다."""
    truth = None
    if path is not None and ((path / "features.sqlite").is_file() or (path / "feature_store.parquet").is_file()
            or (path.is_file() and path.name != S.RAW_DATABASE)):
        return load_feature_dataset(path, ledger=ledger, feature_set=feature_set), truth
    if feature_set is not None:
        raise ValueError("Shopping funnel features require --data pointing to a weekly retail Feature Store")
    if path is None:
        print("합성 예제의 수치는 파이프라인 점검용입니다.")
        raw, truth = make_synthetic(n, seed)
        truth = truth.set_index(S.CUSTOMER_ID)["uplift"]
    else:
        raw = load_raw(path.parent if path.is_file() else path)
    if not raw.assignments.assignment_probability.eq(0.5).all():
        raise ValueError("고정 1:1 실험의 배정 확률은 0.5여야 한다")
    data = build_dataset(raw)
    data["dataset_id"] = raw.metadata.get("dataset_id")
    data.attrs = {"dataset_id": raw.metadata.get("dataset_id"), "assignment_probability": 0.5,
                  "input_contract": {"feature_version": "kit39-review-cart-v3", "time_spec": "legacy_calendar"}}
    return data, truth


def response_segment(pred):
    """프로젝트의 점수·기본 유지확률 기준에 따른 추정 세그먼트."""
    return np.select(
        [pred.uplift_score < 0, pred.p0 >= 0.5, pred.uplift_score > 0.05],
        ["Sleeping Dogs", "Sure Things", "Persuadables"],
        default="Lost Causes",
    )


def train_and_export(data, out, seed, truth=None, *, learner=None, learner_params=None, test_size=0.3):
    """같은 분할로 모델을 학습하고 전체 고객 점수와 평가 고객 지표를 저장한다."""
    learners = LEARNERS if learner is None else {learner: LEARNERS[learner]}
    contract = data.attrs["input_contract"]
    features = S.features_for_contract(contract)
    feature_set = contract.get("uplift_feature_set")
    model_version = MODEL_VERSION if feature_set is None else f"{feature_set}-purchase28d"
    mature = data.dropna(subset=[S.LABEL])
    if mature.empty:
        raise ValueError("28일간 성과가 관측된 적격 고객이 없다")
    if set(mature[S.TREATMENT]) != {0, 1} or not mature[S.LABEL].isin([0, 1]).all():
        raise ValueError("Mature randomized purchase training requires both treatment arms and binary outcomes")
    propensity = data.attrs.get("assignment_probability", 0.5)
    if propensity is None or not 0 < propensity < 1:
        raise ValueError("Purchase Uplift fitting requires randomized overlap in (0,1)")
    train, test = train_test_split(mature, test_size=test_size, stratify=mature[S.TREATMENT],
                                   random_state=seed)
    test_ate = ate(test[S.TREATMENT], test[S.LABEL])
    print(f"train {len(train)}명, test {len(test)}명, test ATE {test_ate:+.4f}")

    out = Path(out)
    if out.exists() and any(out.iterdir()):
        raise FileExistsError(f"Uplift output must be new or empty: {out}")
    out.mkdir(parents=True, exist_ok=True)
    data.to_parquet(out / "dataset.parquet", index=False)
    keys = data[["dataset_id", S.CUSTOMER_ID, S.T0]].copy()
    keys["split"] = "unobserved"
    keys.loc[train.index, "split"] = "train"
    keys.loc[test.index, "split"] = "test"
    rows, curves, decile_curves, predictions = [], [], [], []
    for key, cls in learners.items():
        model = cls(**(learner_params or {}).get(key, {})).fit(train[features], train[S.TREATMENT], train[S.LABEL],
                                                              propensity)
        from .api import bind_training_contract
        bind_training_contract(model, train)
        model.save(out / f"{key}.pkl")
        pred = model.predict(data[features])
        predictions.append(keys.join(pred).assign(model=model.name, model_version=model_version,
                                                  segment=response_segment(pred)))
        test_pred = pred.loc[test.index]
        score = test_pred["uplift_score"]
        curve = qini_curve(score, test[S.TREATMENT], test[S.LABEL])
        decile_curve = qini_decile_curve(score, test[S.TREATMENT], test[S.LABEL])
        curves.append(curve.assign(model=model.name))
        decile_curves.append(decile_curve.assign(model=model.name))
        row = {"model": model.name, "n_test": len(test), "ate": test_ate,
               "qini": qini_area(curve), "qini_decile": qini_area(decile_curve),
               "roc_auc": purchase_roc_auc(test_pred, test[S.TREATMENT], test[S.LABEL]),
               "mean_uplift": score.mean()}
        if truth is not None:
            row.update(against_truth(score, truth.loc[test[S.CUSTOMER_ID]]))
        if key == "hlearner":
            print(f"H-learner: lambda = {model.lambda_}, 반복 {model.n_rounds_}회")
        rows.append(row)

    pd.concat(predictions).to_csv(out / "uplift_predictions.csv", index=False)
    pd.concat(curves).to_csv(out / "qini_curve.csv", index=False)
    pd.concat(decile_curves).to_csv(out / "qini_decile_curve.csv", index=False)
    result = pd.DataFrame(rows)
    result.to_csv(out / "evaluation.csv", index=False)
    return result


def build_parser():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", type=Path, help="공용 설정 파일(config/config.yaml). 명령행 인자가 설정 파일보다 우선한다")
    ap.add_argument("--data", type=Path, help="features.sqlite 또는 시뮬레이터의 features/raw 출력 디렉터리 "
                                              "(설정 파일의 data.feature_dir)")
    ap.add_argument("--ledger", type=Path, help="별도 features 출력의 원본 raw.sqlite 또는 데이터 디렉터리 "
                                                "(설정 파일의 data.dataset_dir)")
    ap.add_argument("--feature-set", choices=FEATURE_SETS, help=f"기본값: {DEFAULTS['feature_set']}")
    ap.add_argument("--learner", choices=LEARNERS, help="선택한 모델만 학습 (기본값: 세 모델)")
    ap.add_argument("--n", type=int, default=2000, help="입력 생략 시 합성 예제의 고객 수")
    ap.add_argument("--out", type=Path, help=f"모델 및 CSV 출력 디렉터리 (기본값: {DEFAULTS['output_dir']})")
    ap.add_argument("--seed", type=int, help=f"학습·평가 분할 시드 (기본값: {DEFAULTS['seed']})")
    return ap


def resolve_settings(args):
    """명령행 인자 > 설정 파일 > 코드 기본값 순서로 실행 설정을 정한다."""
    data, section = read_config(args.config)
    settings = {key: section.get(key, default) for key, default in DEFAULTS.items()}
    for key, value in (("feature_set", args.feature_set), ("seed", args.seed), ("output_dir", args.out)):
        if value is not None:
            settings[key] = value
    if settings["feature_set"] not in FEATURE_SETS:
        raise ValueError(f"feature_set은 {FEATURE_SETS} 중 하나여야 한다")
    settings["output_dir"] = Path(settings["output_dir"])
    # data 섹션은 한 쌍으로 쓴다: --data를 명령행에 주면 원장은 --ledger로만 받는다.
    settings["data"], settings["ledger"] = args.data, args.ledger
    if args.data is None and args.config is not None:
        if not data.get("feature_dir"):
            raise ValueError(f"{args.config}에 data.feature_dir가 없다. --data로 입력을 주거나, "
                             "합성 예제로 학습하려면 --config 없이 실행한다")
        settings["data"] = Path(data["feature_dir"])
        if args.ledger is None and data.get("dataset_dir"):
            settings["ledger"] = Path(data["dataset_dir"])
    settings["learner_params"] = learner_params(section)
    return settings


def main(argv=None):
    args = build_parser().parse_args(argv)
    settings = resolve_settings(args)
    feature_set = None if settings["feature_set"] == "kit36" else settings["feature_set"]
    data, truth = load_training_input(settings["data"], args.n, settings["seed"], ledger=settings["ledger"],
                                      feature_set=feature_set)
    result = train_and_export(data, settings["output_dir"], settings["seed"], truth, learner=args.learner,
                              learner_params=settings["learner_params"], test_size=settings["test_size"])
    print(result.to_string(index=False, float_format=lambda v: f"{v:.4f}"))


if __name__ == "__main__":
    main()
