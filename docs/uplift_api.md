# Uplift 모델 API 인계

10% 쿠폰 발송 배정이 고객의 향후 28일 내 구매 확률을 얼마나 바꾸는지 추정한다. 점수 `0.05`는 구매 확률 5%p 증가를, 음수는 구매 확률 감소를 뜻한다.

## 1. 학습 및 CSV 생성

저장소 루트에서 실행한다. 학습 데이터에는 고객당 한 번의 1:1 무작위 배정(`treatment=1` 발송군, `0` 미발송군)과 배정 후 28일 구매 결과가 필요하다.

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt   # 프로젝트 공통 환경
python -m uplift.train --data data/features --out uplift/artifacts --seed 0
```

전체 파이프라인에서는 `python src/main.py --mode uplift`가 같은 학습을 실행한다. `--config config/config.yaml`을 주면 `uplift` 섹션의 값을 읽고 명령행 인자가 그보다 우선한다. `--out` 디렉터리는 새 디렉터리이거나 비어 있어야 한다.

`--data`에는 시뮬레이터 `v4 features`의 출력 디렉터리를 지정한다. 주간 데이터에서는 그 안의 `feature_store.parquet`, `labels.parquet`, `treatments.parquet`을 읽어 `manifest.json`과 대조한다. 과거 형식인 `features.sqlite`(또는 그 디렉터리)도 받는다. 주간 생성은 최소 고객 이력을 13주(91일) 이상으로 맞추므로 YAML의 `source_simulation.min_customer_history_days`가 그보다 작아도 91일이 적용된다. [시뮬레이터 실행 안내](../simulator/README.md)

| 출력 파일 | 사용 방법 |
| --- | --- |
| `uplift_predictions.csv` | `model`에서 확정한 모델 하나(`T-learner`, `X-learner`, `H-learner`)를 선택하고, `dataset_id`, `customer_id`, `t0`(배정 기준 시각, UTC)로 같은 실행의 다른 모델 결과와 연결한다. 고객·시각·모델당 한 행이며 `segment`에 추정 세그먼트가, `split`에 학습·평가 구분이, `model_version`에 모델 버전이 담긴다. |
| `evaluation.csv` | 모델별 `qini`, `qini_decile`, `roc_auc`, `n_test` 등을 확인한다. Qini는 타기팅 순위를, ROC AUC는 실제 배정군에서의 구매 확률 예측을 평가한다. |
| `qini_curve.csv`, `qini_decile_curve.csv` | 모델별 Qini 곡선의 좌표다. |
| `tlearner.pkl`, `xlearner.pkl`, `hlearner.pkl` | 선택한 모델을 저장해 새 고객에 적용한다. |
| `dataset.parquet` | 학습과 평가에 쓴 고객 표다. |

## 2. 새 고객 점수 계산

저장한 모델로 새 코호트의 점수를 계산할 때는 `predict_for_strategy`를 쓴다. 피처 디렉터리를 직접 읽어 모델이 학습 때 쓴 피처 이름과 순서에 맞춘다. [피처 사전](../uplift/feature.md)

```python
from uplift.api import predict_for_strategy

result = predict_for_strategy("uplift/artifacts/hlearner.pkl", "data/plan/features")
scores = result.frame          # 고객 키와 p0, p1, uplift_score
```

같은 일을 명령으로 하면 다음과 같다. 출력 디렉터리에 `predictions.parquet`과 `prediction_batches.json`이 생긴다.

```bash
python -m uplift.predict --model uplift/artifacts/hlearner.pkl \
  --features data/plan/features --output uplift/artifacts/plan_predictions
```

- 점수를 계산할 코호트에 이 모델의 학습·선택 고객이 섞여 있으면 거절한다. 개발 중 점검에만 `allow_training_customers=True`(`--allow-training-customers`)를 쓴다.
- `shopping-funnel-v2` 피처로 학습한 모델은 원본 원장이 필요하다. `ledger=`(`--ledger`)에 `raw.sqlite` 또는 그 디렉터리를 준다.
- `model_file_sha256=`에 모델 파일의 SHA-256을 주면 `result.metadata["model_version"]`이 그 값의 앞 16자리로 정해진다(`kit36-purchase28d:<16자리>`). 같은 파일이면 버전이 항상 같고, 모델을 경로로 주면 읽기 전에 파일을 그 값과 대조한다. 주지 않으면 모델을 다시 직렬화한 값의 해시를 쓰는데 이 값은 같은 파일에서도 프로세스에 따라 달라질 수 있다. `python src/main.py --mode optimize`와 최종 전략의 `weekly-plan`은 SHA-256을 준다.
- `uplift.common.schema.FEATURES`는 과거 일 단위 이름(`_30d`, `_90d`)이다. 주간 Feature Store는 `_4w`, `_13w` 이름을 쓰므로 `model.predict(batch[FEATURES])`처럼 직접 고르지 않는다.

세 모델의 점수는 같은 행 순서로 다음 값을 갖는다.

| 컬럼 | 의미 |
| --- | --- |
| `p0` | 미발송 배정 시 28일 내 구매 확률 |
| `p1` | 발송 배정 시 28일 내 구매 확률 |
| `uplift_score` | `p1 - p0`. Uplift 기준 타기팅은 값이 큰 고객부터 선정한다. |

## 3. 최종 전략 A/B 테스트

- 모델 자체의 비교 지표는 `evaluation.csv`에 있다. 대응하는 예측 행은 `split=test`이고, `split=unobserved`는 28일 결과 관측이 완료되지 않은 고객이다.
- 최종 전략 비교에는 학습·튜닝에 쓰지 않은 별도 고객을 사용한다. 모델과 발송 정책을 고정한 후 사전 피처로 점수를 계산하고 전략군에 무작위 배정해 실제 관측 결과를 비교한다. [프로젝트 요구사항](request_summary.md)
