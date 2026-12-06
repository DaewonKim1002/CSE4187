"""한 번들 안의 모델끼리 학습에 쓰지 않은 같은 고객으로 비교한다(고객 단위 paired bootstrap 95% 구간).

usage: python -m clv.scripts.compare_models <features 디렉터리> <dataset 디렉터리> <번들> <출력 JSON>

- 52주: 52주 정답 구간이 완전한 학습 모집단 고객(``control_no_coupon``이면 Control) 전원. 모델마다 MAE, RMSE,
  Spearman, 예측 평균을 내고, 번들의 기본 모델과의 차이(다른 모델 - 기본 모델)에 95% 구간을 붙인다.
- 4주: 같은 고객 중 4주 안에 구매한 고객. 후보마다 같은 지표와 기본 후보와의 차이를 낸다.
- 차이 구간은 같은 고객을 다시 뽑은 표본에서 두 모델의 지표를 함께 계산해 만든다. 구간에 0이 없으면 차이가 있다고 본다.
- 번들의 학습 데이터는 거절한다. ``raw_database_sha256``이나 ``dataset_id``가 같은 데이터, 그리고 seed와 시뮬레이터
  코드가 같아 학습 고객이 다시 만들어진 데이터다(``predict_for_strategy``와 같은 기준). 학습·선택에 쓴 고객이 섞인다.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from clv import pipeline
from clv.bundle import gross_final, gross_models
from clv.gross4w import score_gross
from clv.inference import CLVModel
from clv.io import jsonable, read_json
from clv.schema import GROSS_COMPLETE_COLUMN, GROSS_LABEL_COLUMN, LABEL_COLUMN

B, SEED = 2000, 20261126
METRICS = ("mae", "rmse", "spearman")


def _spearman(actual: np.ndarray, actual_ranks: np.ndarray, predicted: np.ndarray) -> float | None:
    # 예측이 모두 같으면(평균 모델) 순위 상관이 정의되지 않는다. 동점은 평균 순위(pandas와 같다).
    if np.ptp(predicted) == 0 or np.ptp(actual) == 0:
        return None
    return float(np.corrcoef(actual_ranks, rankdata(predicted))[0, 1])


def _metrics(actual: np.ndarray, predicted: np.ndarray, actual_ranks: np.ndarray | None = None) -> dict:
    error = predicted - actual
    ranks = rankdata(actual) if actual_ranks is None else actual_ranks
    return {"mae": float(np.abs(error).mean()), "rmse": float(np.sqrt((error ** 2).mean())),
            "spearman": _spearman(actual, ranks, predicted), "mean_predicted": float(predicted.mean())}


def compare(actual, predictions: dict, reference: str) -> dict:
    """모델별 지표와 ``reference``와의 paired bootstrap 차이(모델 - reference)."""
    actual = np.asarray(actual, dtype=float)
    predictions = {name: np.asarray(values, dtype=float) for name, values in predictions.items()}
    point = {name: _metrics(actual, values) for name, values in predictions.items()}
    draws = {name: {metric: np.empty(B) for metric in METRICS} for name in predictions}
    rng = np.random.default_rng(SEED)
    for draw in range(B):
        index = rng.integers(0, len(actual), len(actual))
        sample, ranks = actual[index], rankdata(actual[index])
        for name, values in predictions.items():
            for metric, value in _metrics(sample, values[index], ranks).items():
                if metric in METRICS:
                    draws[name][metric][draw] = np.nan if value is None else value
    models = {}
    for name in predictions:
        row = dict(point[name])
        if name != reference:
            for metric in METRICS:
                difference = draws[name][metric] - draws[reference][metric]
                if point[name][metric] is None or point[reference][metric] is None or np.isnan(difference).any():
                    row[f"{metric}_minus_reference"] = row[f"{metric}_minus_reference_ci95"] = None
                    continue
                row[f"{metric}_minus_reference"] = point[name][metric] - point[reference][metric]
                row[f"{metric}_minus_reference_ci95"] = np.percentile(difference, [2.5, 97.5]).tolist()
        models[name] = row
    return {"customers": int(len(actual)), "mean_actual": float(actual.mean()),
            "share_zero": float((actual == 0).mean()), "reference": reference, "models": models}


def main(features, dataset, bundle, output) -> dict:
    bundle = Path(bundle)
    model = CLVModel(bundle)   # 파일 체크섬을 대조한다
    registry = model.registry
    manifest = read_json(Path(features) / "manifest.json")
    dataset_id, raw_sha = manifest["dataset_id"], manifest["raw_database_sha256"]
    if model.same_dataset(dataset_id, raw_sha):
        raise SystemExit("this is the bundle's training data; compare models on data generated with another seed")
    panel, orders, _ = pipeline.prepare_inputs(features, dataset)
    pipeline._check_units(panel, registry)
    if model._regenerated_training_data(dataset_id, panel, orders, raw_sha):
        raise SystemExit("same seed and simulator code as the bundle's training data, so its customers are the "
                         "training customers regenerated; compare models on data generated with another seed")
    _, t0, customers = pipeline._labelled_frame(panel, orders, registry, None, "all", bundle)

    # 52주: 정답 구간이 완전한 학습 모집단 고객 전원(evaluate --population all의 기본 지표와 같은 고객)
    labelled = customers.loc[customers["label_window_complete"].astype(bool) & customers["policy_eligible"].astype(bool)
                             & customers["training_population"].astype(bool)].reset_index(drop=True)
    scores = {name: pipeline._score(model, labelled, orders, t0)
              for name, model in pipeline._models_for(bundle, registry["trained_models"]).items()}
    report = {"bundle": bundle.name, "dataset_id": manifest["dataset_id"],
              "raw_database_sha256": manifest["raw_database_sha256"], "reference_week": t0.isoformat(),
              "bootstrap": {"B": B, "seed": SEED, "unit": "customer", "interval": "percentile 95%"},
              "clv_52w": compare(labelled[LABEL_COLUMN], scores, registry["final_model"])}

    # 4주: 4주 관측이 완전한 학습 모집단 고객 중 구매 고객(evaluate --population all의 후보 지표와 같은 고객)
    if gross_final(registry) is not None:
        gross = pipeline._gross_frame(customers)
        complete = customers.loc[customers[GROSS_COMPLETE_COLUMN].astype(bool)].reset_index(drop=True)
        for name, model in pipeline._models_for(bundle, gross_models(registry)).items():
            gross[f"pred_{name}"] = score_gross(model, complete, orders, t0)
        buyers = gross.loc[gross["training_population"].astype(bool) & gross[GROSS_LABEL_COLUMN].notna()]
        report["gross_4w"] = compare(buyers[GROSS_LABEL_COLUMN],
                                     {name: buyers[f"pred_{name}"] for name in gross_models(registry)},
                                     gross_final(registry))
    Path(output).write_text(json.dumps(jsonable(report), ensure_ascii=False, indent=2) + "\n")
    return report


if __name__ == "__main__":
    if len(sys.argv) != 5:
        raise SystemExit(__doc__)
    main(*sys.argv[1:5])
