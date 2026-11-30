# CLV 전달 문서: 모델 파일·추론 API·입력 데이터·버전

전략·예산 최적화(`final_strategy`)와 대시보드가 CLV 예측을 같은 평가 고객에 대해 직접 만들 수 있도록 정리한 문서다.
설치·학습 방법과 모델 설명은 [readme.md](readme.md), 예측 대상과 Uplift 담당과의 합의는 [model_spec.md](model_spec.md)에 있다.

## 0. 요약

| 요청 항목 | CLV가 제공하는 것 | 위치 |
| --- | --- | --- |
| 학습된 모델 파일 | 체크섬이 기록된 번들(52주 모델 4종, 4주 후보 4종, registry, 고객 분할, 모델 카드, 검증 보고서) | [`artifacts/population-104w-n20000-seed42-none-37cc4f0/`](artifacts/population-104w-n20000-seed42-none-37cc4f0/README.md) |
| 추론 API | `clv.api.predict_for_strategy`, `clv.api.load_model`, CLI `python -m clv strategy` | [api.py](api.py), [inference.py](inference.py) |
| 입력 데이터 | 시뮬레이터 `features/`(Feature Store + 주간 패널)와 `dataset/raw.sqlite`, 재생성 명령과 체크섬 | [7장](#7-입력-데이터와-재현) |
| 버전 정보 | `model_card.json`, `PredictionMetadata` 5항목, `producer_metadata` | [6장](#6-번들-구조와-버전-정보) |

- 예측 대상은 기준 시각부터 **52주(364일)** 동안의 고객별 결제액 합이다. 열 이름 `predicted_clv_12m`은 전략 모듈
  계약과의 호환 때문에 유지하는 이름일 뿐이며, 달력 12개월이 아니다. 공식 요구사항의 '12개월' 표현과 다르게 52주로
  구현한 것은 팀 합의에 따른 의도된 설계다([model_spec.md 0장](model_spec.md#0-문서의-성격)).
- 최종 전략 평가는 CLV 학습에 쓰지 않은 고객으로 해야 한다. 전달한 번들은 seed 42 데이터셋으로 학습했으므로,
  평가용 Feature Store는 **다른 seed의 데이터셋**(예: seed 43)이 기본이다([3장](#3-평가-고객과-학습-고객)).
- 학습·평가 데이터셋은 요구사항의 최소 규모인 20,000명이다(104주, 쿠폰 미발송, 시뮬레이터 `main` 37cc4f0).
- 같은 고객·같은 기준 시각의 **4주 조건부 총구매액**(`predicted_gross_4w_if_purchase`)을 별도 batch로 함께 준다.
  전달 번들에는 4주 후보 넷이 모두 있고, 기본은 교차검증 1-표준오차 규칙으로 고른 `gamma_gamma_gross_4w`다(4·8장).
- 전달 번들은 쿠폰 미발송 데이터(전원 Control)로 학습한 `control_no_coupon` 번들이고, 확장 피처 38개를 쓴다.
  그래서 예측할 때 원장(`dataset` 디렉터리)과 같은 데이터셋의 `feature_store.parquet`이 필요하다(2장).
- 이전 전달 번들(`artifacts/population-24m-n20000-seed42`, 배정군 혼합 `observed_experiment_mix`, 기본 17개, 4주 모델 없음)은
  호환 확인용으로 남겨 둔다. 쓰려면 `model_dir`로 직접 넘긴다.

## 1. 예측 대상 계약

| 항목 | 값 |
| --- | --- |
| 기준 시각 `t0` | Feature Store의 `as_of_at`. 서울 월요일 00:00이어야 한다(시뮬레이터 실험 시각이 그렇다) |
| 입력 구간 | `[t0 - 13주, t0)`의 주간 집계. `t0` 이후 행은 쓰지 않는다 |
| 예측 구간 | `[t0, t0 + 52주)`. `prediction_end_at = as_of_at + 52주` |
| 예측값 | 고객별 결제액 합 = `gross_revenue - redemption_discount_cost`. 쿠폰 발송비는 빼지 않는다 |
| 값의 성질 | 0 이상의 유한한 금액(`nonnegative_amount`). 모든 모델이 음수 예측을 0으로 자른다 |
| 금액 단위 | 원천 최소 단위 그대로. 현재 데이터는 `currency=SOURCE_UNSPECIFIED`, `amount_unit=0.01`이며 KRW로 환산하지 않는다 |
| 정책 조건 | 번들의 `policy_condition`. 새 학습과 현재 전달 번들은 `control_no_coupon`(쿠폰을 보내지 않았을 때의 값), 이전 전달 번들은 `observed_experiment_mix`(학습 정답 구간에 실험 쿠폰 발송이 섞임) |
| 대상 정의 ID | `clv_paid_amount_52w_v1`. 정의가 바뀌면 번호를 올린다 |

4주 조건부 총구매액(같은 `customer_id`·같은 `t0`)의 계약은 다음과 같다.

| 항목 | 값 |
| --- | --- |
| 예측 구간 | `[t0, t0 + 4주)` = 28일. `prediction_end_at = as_of_at + 4주` |
| 예측값 | 4주 안에 한 번 이상 구매한다면 기대되는 할인 전 총구매액(`gross_revenue` 합, 반복 주문 포함). 할인액·발송비 미차감 |
| 학습 모집단 | Control 중 4주 관측이 완전하고 4주 안에 구매한 고객 |
| 대상 정의 ID | `gross_amount_4w_if_purchase_v1` |
| 모델이 없을 때 | 값을 만들지 않는다. 0이나 52주 값으로 채우지 않고 상태(`not_trained`)로 알린다 |

Uplift 담당과 합의한 내용([model_spec.md](model_spec.md))을 요약하면 다음과 같다.

1. 52주 CLV는 Control(쿠폰 미발송군)만으로 학습한다.
2. 52주 CLV는 쿠폰을 보내지 않았을 때의 예상 실결제액이다.
3. 4주 금액 모델은 Control 고객 중 4주 안에 구매한 고객만으로 학습한다.
4. 4주 금액은 구매한다면 기대되는 할인 전 총구매액이다.
5. 4주 금액에는 반복 주문이 포함된다.
6. 두 모델은 같은 `customer_id`와 같은 `t0`를 쓴다.
7. Uplift 담당은 같은 고객·같은 `t0`의 `p0`(미발송 시 4주 구매 확률), `p1`(발송 시), `uplift_4w = p1 - p0`를 준다.
8. 최종 전략은 `uplift_4w × predicted_gross_4w_if_purchase - 예상 쿠폰 비용`을 근사적인 발송 가치로 쓴다.
9. 발송군과 미발송군의 구매자당 금액은 다를 수 있다. 그래서 학습 보고서의 배정군 진단(`gross_4w.assignment_diagnostic`)으로
   이 가정을 확인한다.
10. 52주 CLV(할인 후 실결제액)와 4주 금액(할인 전 총구매액, 구매 조건부)은 서로 다른 지표다.

`PredictionMetadata`의 52주 `target_definition_id`(`clv_paid_amount_52w_v1`)는 두 정책에서 같다. 어떤 정책으로 학습한
번들인지는 `producer_metadata["policy_condition"]`(또는 `model_card.json`)으로 확인한다. Uplift와 결합할 batch는
`predict_for_strategy(..., require_control_only=True)`(CLI `--require-control-only`)로 만들면 `control_no_coupon` 번들이
아닐 때 오류가 난다.

## 2. 빠른 시작

### 전략 모듈 입력 batch

저장소 루트에서 실행한다. `simulator/src`와 `final_strategy`를 import할 수 있어야 한다.

```python
from clv.api import HANDOFF_BUNDLE, predict_for_strategy   # HANDOFF_BUNDLE = clv/artifacts/population-104w-n20000-seed42-none-37cc4f0
from final_strategy.inputs import PredictionBatch, load_feature_store
from final_strategy.validation import PredictionMetadata

DATA = "results/retrain-main/simulator-37cc4f0/population-104w-n20000-seed43-none"   # 학습에 쓰지 않은 데이터셋(7장)

clv = predict_for_strategy(
    f"{DATA}/features",                   # feature_store.parquet과 weekly_panel.parquet이 있는 디렉터리
    ledger=f"{DATA}/dataset",             # raw.sqlite: 원장 피처와 Feature Store의 raw_database_sha256 대조
    model_dir=HANDOFF_BUNDLE,             # 생략하면 results/clv(직접 학습한 번들)를 찾는다
)
batch = PredictionBatch(clv.frame, PredictionMetadata(**clv.metadata))
features = load_feature_store(f"{DATA}/features")
# integrate_inputs(features, {"churn": ..., "uplift": ..., "clv": batch})
```

- `clv.frame`은 Feature Store의 모든 `(dataset_id, customer_id, as_of_at)`을 같은 순서로 정확히 한 번씩 덮는다.
  고객을 빼거나 0으로 채우지 않는다.
- `clv.metadata`는 `PredictionMetadata`와 필드 이름이 같은 dict다. CLV는 `final_strategy`를 import하지 않는다.
- 기존 17개 번들은 `ledger`를 생략해도 최종 모델(XGBoost)로 예측할 수 있다. 다만 원장과의 체크섬 대조는 빠지고,
  Feature Store manifest와의 대조만 남는다. 확장 피처(`feature_set: extended`)로 학습한 번들은 원장 피처
  (`basket`, `long_history`) 때문에 `ledger`가 필요하고, `cart_state` 때문에 `weekly` 옆에 같은 데이터셋의
  `feature_store.parquet`이 있어야 한다([readme](readme.md#확장-피처-기본-설정-feature_set-extended-38개)).
- 4주 모델이 있는 번들이면 `clv.gross_4w`가 같은 행·같은 키의 4주 batch이고, `clv.gross_4w_metadata`가 그
  `PredictionMetadata` 5항목(4주, `gross_amount_4w_if_purchase_v1`)이다. 없으면 둘 다 None이고 `clv.gross_4w_status`가
  `not_trained`다. 4주 값이 반드시 필요하면 `require_gross_4w=True`로 호출해 없을 때 오류를 받는다.
  `final_strategy`도 저장한 batch의 `_gross_4w.parquet`을 함께 읽는다.

### 명령행과 파일 전달

```bash
python -m clv strategy \
  --features results/retrain-main/simulator-37cc4f0/population-104w-n20000-seed43-none/features \
  --ledger   results/retrain-main/simulator-37cc4f0/population-104w-n20000-seed43-none/dataset \
  --model-dir clv/artifacts/population-104w-n20000-seed42-none-37cc4f0 \
  --output   results/clv_strategy_predictions.parquet
```

출력은 세 파일이다.

- `clv_strategy_predictions.parquet`: frame
- `clv_strategy_predictions_metadata.json`: 메타데이터와 체크섬
- `clv_strategy_predictions_audit.csv`: 감사용 표
- 4주 모델이 있으면 `clv_strategy_predictions_gross_4w.parquet`: 4주 batch

다시 읽을 때는 `clv.api.load_strategy_predictions(path)`를 쓴다. 체크섬을 대조한 뒤 같은 `StrategyPredictions`를 돌려준다.

### 대시보드·분석용 고객별 예측

```python
from clv.api import HANDOFF_BUNDLE, load_model
model = load_model(HANDOFF_BUNDLE)
table = model.predict(f"{DATA}/features", f"{DATA}/dataset", reference_week="2024-12-30")   # 이력이 있는 모든 고객
top = model.predict(f"{DATA}/features", f"{DATA}/dataset", reference_week="2024-12-30", customers=["U0000001", "U0000002"])
```

`customers`를 주면 그 고객만 예측한다. 상위 20% 표시와 순위는 반환되는 고객들 안에서 다시 정한다.
같은 행에 `predicted_gross_4w_if_purchase`와 `gross_4w_status`가 붙는다(4주 모델이 없으면 값은 결측).
전달 번들은 장바구니 상태(`cart_state`)를 쓰므로 Feature Store의 `as_of_at`(2024-12-30) 시각에서만 예측한다.

## 3. 평가 고객과 학습 고객

요구사항([docs/request.md](../docs/request.md))상 최종 전략 평가는 모델 학습·튜닝에 쓰지 않은 고객으로 해야 한다.

전달 번들은 쿠폰 미발송 seed 42 데이터셋의 20,000명 전원을 기준 시각 2024-12-30에서 고객 단위로 나눠 학습했다.

| 분할 | 인원 | 역할 |
| --- | --- | --- |
| train | 12,000 | 적합 |
| validation | 4,000 | 모델 선택 |
| test | 4,000 | 보고 |

`predict_for_strategy`는 고객마다 `clv_training_role`을 계산한다.

| `clv_training_role` | 의미 | 기본 동작 |
| --- | --- | --- |
| `train` | CLV 적합에 쓴 고객 | **오류** |
| `validation` | CLV 모델 선택(하이퍼파라미터·최종 모델)에 쓴 고객 | **오류** |
| `test` | 학습 데이터셋의 보고용 고객. 적합·선택에는 쓰지 않음 | 허용 |
| `unused` | 이 모델이 본 적 없는 고객(다른 데이터셋이면 전원) | 허용 |

- 같은 데이터셋(seed 42)의 Feature Store를 그대로 넣으면 16,000명이 `train`·`validation`이므로 오류가 난다.
- 권장 1: 전략 평가용으로 다른 seed의 데이터셋을 생성해 쓴다. 고객 ID(`U0000001` 등)는 데이터셋마다 다시 매겨지지만
  `dataset_id`가 다르므로 학습 고객과 섞이지 않는다.
- 권장 2: seed 42를 꼭 써야 하면 Test 고객 4,000명만 고른다. 고른 표는 manifest 행 수와 달라 `load_feature_store`를
  다시 통과하지 못하므로, 전략 모듈도 같은 고객으로 Feature Store를 걸러 써야 한다. 다른 모델(Churn·Uplift)의 학습
  고객과 겹치지 않는지는 각 모델이 따로 확인해야 한다.

  ```python
  import pandas as pd
  from clv.api import HANDOFF_BUNDLE, load_model, predict_for_strategy
  DATA42 = "results/retrain-main/simulator-37cc4f0/population-104w-n20000-seed42-none"
  store = pd.read_parquet(f"{DATA42}/features/feature_store.parquet")
  roles = load_model(HANDOFF_BUNDLE).training_roles(store["dataset_id"].iloc[0], store["customer_id"])
  test_only = store.loc[roles.eq("test").to_numpy()]
  clv = predict_for_strategy(test_only, weekly=f"{DATA42}/features", ledger=f"{DATA42}/dataset",
                             model_dir=HANDOFF_BUNDLE)   # DataFrame이면 weekly 필수
  ```
- `control_no_coupon` 번들에서는 학습 데이터셋의 Treatment 고객이 분할되지 않아 `unused`다. 모델이 본 적 없는 고객이라
  허용된다.
- `allow_training_customers=True`(CLI `--allow-training-customers`)는 개발 중 배선 확인용이다. 결과를 만들되
  `producer_metadata["warnings"]`에 겹친 인원을 남긴다.
- 한계: 학습 고객 판정은 `dataset_id`가 같은지로 한다. seed 42로 설정만 바꿔 다시 만든 데이터셋은 `dataset_id`가 달라
  모두 `unused`가 되지만 학습 고객을 다시 만든 것일 수 있다. 이 경우 입력 seed가 학습 seed와 같다는 경고를 남기므로,
  평가용 데이터셋은 seed부터 다르게 만든다.

## 4. API

모두 `clv.api`에서 import한다.

| 함수·클래스 | 용도 | 반환 |
| --- | --- | --- |
| `predict_for_strategy(features, weekly=None, ledger=None, model_dir="results/clv", model=None, output=None, allow_training_customers=False, require_gross_4w=False, require_control_only=False, gross_4w_model=None)` | 전략 모듈 입력 batch(4주 batch 포함) | `StrategyPredictions` |
| `load_strategy_predictions(path)` | 저장한 batch를 체크섬 대조 후 읽기 | `StrategyPredictions` |
| `load_model(model_dir="results/clv", model=None, gross_4w_model=None)` | 번들을 체크섬 대조 후 불러오기 | `CLVModel` |
| `model_info(model_dir, model=None, gross_4w_model=None)` | 모델·버전·학습 데이터·Test 지표, 4주 후보·선택 규칙 요약 | dict |
| `predict_clv(weekly, ledger=None, model_dir=..., reference_week=None, model=None, output=None, customers=None, require_gross_4w=False, gross_4w_model=None)` | 고객별 52주·4주 예측(CSV 선택) | DataFrame |
| `load_clv_predictions(path)` | `results/clv_predictions.csv`를 자료형 맞춰 읽기 | DataFrame |
| `train_clv`, `evaluate_clv`, `run_clv` | 학습·평가·일괄 실행. 이미 번들이 있는 디렉터리에는 `overwrite=True` 없이 쓰지 않는다. `train_clv(..., require_gross_4w=True)`는 4주 모델이 없으면 저장하지 않는다 | dict |

인자 설명:

- `features`: `feature_store.parquet`, 그 디렉터리, 또는 키 8열(`STRATEGY_KEY_COLUMNS`)이 있는 DataFrame.
- `weekly`: 생략하면 `features` 디렉터리의 `weekly_panel.parquet`을 쓴다. `features`가 DataFrame이면 필수다.
- `model`: 생략하면 registry의 최종 모델(현재 `xgboost`)이다. 다른 이름은 `baseline`, `bgnbd_gg`, `xgboost_two_part`이다.
  기존 17개 번들에서는 `bgnbd_gg`만 예측에 `ledger`가 필요하다(확장 피처 번들은 모든 모델이 필요).
- `gross_4w_model`: 4주 후보 이름. 생략하면 번들의 4주 기본 모델이다(교차검증 1-표준오차 규칙으로 고름,
  [model_spec.md](model_spec.md) 3장). 후보는 `mean_gross_4w`, `gamma_gamma_gross_4w`(예측에 `ledger` 필요),
  `xgboost_gross_4w`, `xgboost_gamma_gross_4w`다(`GROSS_CANDIDATES`). CLI는 `--gross-4w-model`이다.
  기본이 아닌 후보는 민감도 분석·비교용이다. 전략 결과를 보고 후보를 고르면 평가가 편향되므로 기본 모델을 먼저 쓴다.

`CLVModel`의 주요 속성·메서드는 다음과 같다.

- 속성: `name`, `model_version`, `metadata`, `needs_ledger`, `training_reference_week`, `card`(모델 카드), `registry`,
  `policy_condition`, `has_gross_4w`, `gross_4w_status`, `gross_4w_version`, `gross_4w_metadata`,
  `gross_4w_name`(쓰는 4주 후보), `gross_4w_default`(번들의 4주 기본 모델), `gross_4w_models`(저장된 후보)
- 메서드: `predict(...)`, `predict_for_strategy(...)`, `info()`, `training_roles(dataset_id, customer_ids)`

### 거절하는 입력

모두 `ValueError`(번들 파일 없음은 `FileNotFoundError`)이며, 조용히 보정하지 않는다.

| 상황 | 이유 |
| --- | --- |
| 모델 카드가 없거나 번들 파일이 학습 후 바뀜 | 검증되지 않은 모델 사용 방지 |
| 학습 때와 `currency`·`amount_unit`이 다름 | 금액 단위가 섞이지 않게 함 |
| Feature Store와 주간 패널·원장의 `dataset_id` 또는 `raw_database_sha256`이 다름 | 다른 데이터셋을 섞지 않음 |
| `weekly_panel.parquet`·`feature_store.parquet`이 각 manifest 체크섬과 다름 | 출처 보장 |
| `as_of_at`이 서울 월요일 00:00이 아님, 시간대 없음 | 주 단위 입력과 기준 시각이 어긋남 |
| 키 중복, 한 batch에 여러 데이터셋·통화·단위 | 전략 모듈 계약과 같음 |
| 기준 시각 직전 13주에 관측 주가 하나도 없는 고객 | 이력을 지어내지 않음 |
| `train`·`validation` 고객 포함(기본) | 3장 |
| `require_gross_4w=True`인데 번들에 4주 모델이 없음 | 4주 값을 지어내지 않음 |
| `gross_4w_model`이 번들에 없는 이름 | 학습하지 않은 후보를 쓰지 않음 |
| 4주 후보가 `gamma_gamma_gross_4w`인데 `ledger`가 없음 | 주문 원장 없이 계산할 수 없음(대체값을 만들지 않음) |
| 번들이 학습한 확장 피처의 입력이 없음(원장, Feature Store 장바구니, 주간 조회·장바구니 열) | 빠진 피처를 결측으로 채워 예측하지 않음 |
| `require_control_only=True`(CLI `--require-control-only`)인데 번들 정책이 `control_no_coupon`이 아님 | Uplift 결합에 혼합 번들을 쓰지 않음. 기본(False)은 혼합 번들도 추론한다 |
| 학습 출력 디렉터리에 이미 번들이 있음(`FileExistsError`) | 기존 번들 보호(`overwrite=True`로만 교체) |

## 5. 출력 형식

### 전략 batch frame (`StrategyPredictions.frame`)

열 순서까지 고정이며, 이 밖의 열은 없다.

| 열 | 자료형 | 내용 |
| --- | --- | --- |
| `dataset_id` | str | Feature Store 값 그대로 |
| `customer_id` | str | Feature Store 값 그대로 |
| `as_of_at` | `datetime64[ns, UTC]` | 기준 시각 |
| `reference_week` | str | Feature Store 값 그대로(서울 월요일 날짜) |
| `snapshot_id` | str | Feature Store 값 그대로 |
| `currency`, `amount_unit` | str | Feature Store 값 그대로 |
| `raw_database_sha256` | str | Feature Store 값 그대로 |
| `input_cutoff_at` | `datetime64[ns, UTC]` | 입력 관측 상한(배타적). `as_of_at`과 같다 |
| `prediction_end_at` | `datetime64[ns, UTC]` | `as_of_at + 52주` |
| `predicted_clv_12m` | float64 | 52주 예상 결제액(원천 최소 단위, 0 이상) |

### 4주 batch (`StrategyPredictions.gross_4w`)

`frame`과 같은 행·같은 순서다. 열은 키 8열, `input_cutoff_at`, `prediction_end_at`(`as_of_at + 4주`),
`predicted_gross_4w_if_purchase`(float64, 0 이상, 원천 최소 단위)다. 4주 모델이 없는 번들이면 None이다.
`gross_4w_metadata`는 `model_version`(`clv-<버전>+<4주 후보>.<12자>`), `target_definition_id`
(`gross_amount_4w_if_purchase_v1`), `horizon_value`·`horizon_unit`(`4`, `"weeks"`), `value_semantics`(`"nonnegative_amount"`)다.

### `metadata`

| 키 | 값(현재 번들) |
| --- | --- |
| `model_version` | `clv-0.4.0+xgboost.7bfc87326bf5`(현재 전달 번들). 번들마다 다르며 `model_card.json`에 있다 |
| `target_definition_id` | `clv_paid_amount_52w_v1` |
| `horizon_value`, `horizon_unit` | `52`, `"weeks"` |
| `value_semantics` | `"nonnegative_amount"` |

### `audit`

키 3열(`dataset_id`, `customer_id`, `as_of_at`)에 다음 열이 붙는다. 두 파트 모델이면 구매 확률과 구매 시 기대 결제액도 있다.

- `history_complete`: 13주를 모두 관측했는지
- `history_weeks_13w`: 관측한 주 수(부분 관측 주는 비율)
- `clv_training_role`

13주 이력이 일부만 있는 고객도 예측한다. 현재 데이터(seed 43)에는 없다(실험 적격 조건이 91일 이상 이력).

### `producer_metadata`

| 키 | 내용 |
| --- | --- |
| `model_name`, `model_version`, `bundle` | 사용한 모델과 번들 위치 |
| `code`, `inference_code` | 학습 당시와 이번 추론 때의 `clv_version`, `git_commit`, `clv_dirty`. 버전이 다르면 경고 |
| `training_environment`, `inference_environment` | 학습 때와 추론 때의 라이브러리 버전. XGBoost 버전이 다르면 경고 |
| `target`, `policy_condition` | 1장 계약 |
| `training` | 학습 기준시점, 학습 `dataset_id`·`raw_database_sha256`, 학습 정답 구간 끝 |
| `inputs` | 예측 입력 `dataset_id`, `raw_database_sha256`, 대조에 성공한 출처, 주간 파일 경로·체크섬, 원장 경로 |
| `snapshots` | 기준 시각별 `input_cutoff_at`, `prediction_end_at`, 고객 수 |
| `customers`, `history_incomplete_customers` | 인원 |
| `training_overlap` | 같은 데이터셋 여부, 역할별 인원, 허용 여부 |
| `gross_4w` | 쓴 4주 후보 이름(`model_name`), 번들의 기본 후보(`default_model`), 상태·버전·대상 정의 |
| `warnings`, `created_at` | 경고와 생성 시각 |

`raw_database_sha256_verified_by`에는 파일 해시까지 확인한 출처만 들어간다. 값은 `weekly_manifest`(features manifest)와
`ledger_manifest`(raw.sqlite manifest)다. `verify_checksum=False`(CLI `--skip-checksum`)이면 이 목록은 비고,
manifest 값이 일치한 출처만 `raw_database_sha256_matched`에 남는다. 이때 `checksums_skipped=true`와 경고도 함께 남는다.

### 고객별 예측 CSV (`results/clv_predictions.csv`)

앞 4열은 계약 열이다.

- `customer_id`
- `reference_week`(서울 시각)
- `predicted_clv_12m`
- `is_high_value_customer`(상위 20%, `ceil(0.2 × N)`명, 동점은 ID 오름차순)

뒤에 보조 열이 붙는다.

- `clv_rank`, `model_name`, `model_version`
- `horizon_weeks`(52), `prediction_end_at`
- `history_complete`, `history_weeks_13w`
- `currency`, `amount_unit`, `dataset_id`
- 두 파트 모델이면 `purchase_probability_52w`, `expected_amount_if_purchase`
- `predicted_gross_4w_if_purchase`(4주 모델이 없으면 빈 값), `gross_4w_status`, `gross_4w_model_version`,
  `gross_4w_prediction_end_at`

## 6. 번들 구조와 버전 정보

```text
artifacts/population-104w-n20000-seed42-none-37cc4f0/
  README.md            데이터 출처·학습 설정·평가 수치(clv/scripts/package_bundle.py가 만든 요약)
  model_card.json      버전·코드·라이브러리·학습 데이터 출처·파일 체크섬
  registry.json        기준시점, 계약, 설정, 예측 변수, 모델 상태·진단, 최종 모델, 지표, 4주 후보와 교차검증 표
  splits.csv           customer_id -> train/validation/test/unused, 배정·정책 대상 열(학습 고객 역할 판정에 사용)
  models/              52주: baseline.json, bgnbd_gg.json, xgboost/, xgboost_two_part/
                       4주: mean_gross_4w.json, gamma_gamma_gross_4w.json, xgboost_gross_4w/, xgboost_gamma_gross_4w/
  reports/evaluation.json   seed 42 Validation·Test 지표(4주 지표와 배정군 진단 포함)
  reports/verification/     seed 43(학습 미사용) 평가, 기본 17개 번들과의 비교, 두 데이터셋의 출처(data.json)
```

전달 번들은 형식 3이다(4주 후보 넷을 모두 저장). 이전 전달 번들 `artifacts/population-24m-n20000-seed42/`는 형식 1이라
4주 모델과 `reports/verification/`이 없고, 형식 2는 4주 모델이 `models/xgboost_gross_4w/` 하나다.
`clv/scripts/retrain_on_simulator.sh`가 시뮬레이터가 바뀔 때 같은 구조의 번들을
`artifacts/population-104w-n20000-seed42-none-<시뮬레이터 커밋>`으로 새로 만든다(기존 번들은 덮어쓰지 않음).

기존 모델 파일과 모델 카드의 정책 표시는 바꾸지 않는다.

`model_card.json`의 주요 항목은 다음과 같다.

| 항목 | 내용 |
| --- | --- |
| `model_versions` | 모델별 버전. `clv-<CLV 버전>+<모델>.<registry·splits·모델 파일 체크섬 요약>`이므로 파일이 하나라도 바뀌면 달라진다 |
| `final_model` | 52주 기본 모델. 선택 규칙은 [readme 모델 절](readme.md#모델-wbs-4445), 선택 표는 `registry.json`의 `final_selection`(규칙 변경 뒤 학습한 번들) |
| `target`, `policy_condition` | 1장 계약. `policy_condition`은 학습 모집단 정책이다 |
| `gross_4w` | 4주 기본 모델 이름·상태(`trained`, `failed: ...`)·버전·대상·Test 지표(형식 2부터), 후보별 버전·상태와 선택 규칙(형식 3) |
| `code` | 학습 당시 CLV 버전, git 커밋, `clv/` 미커밋 변경 여부 |
| `environment` | Python·numpy·pandas·scipy·xgboost·pyarrow 버전 |
| `training_data` | 학습 기준시점, `dataset_id`, `raw_database_sha256`, 주간 파일 체크섬, 시뮬레이터 manifest 일부(seed, months, 버전, 설정·코드 체크섬, 실험 시각, 최소 이력 일수 등), 분할 인원 |
| `files_sha256` | registry, splits, 모델 파일(4주 모델 포함)의 SHA256. `load_model`이 불러올 때마다 대조한다 |

`artifacts/.gitattributes`가 줄바꿈 변환을 끈다. 그래서 Windows에서 받아도 체크섬이 유지된다.
`python -m clv info --model-dir <번들>`로 요약을 볼 수 있다.

## 7. 입력 데이터와 재현

입력 데이터(seed마다 raw.sqlite 약 580MiB, features 약 1.3GiB)는 저장소에 올리지 않는다. 같은 명령으로 다시 만들고 체크섬으로 확인한다.
루트 `.gitignore`에는 아직 `results/`가 없다(팀 공용 파일이라 CLV 작업에서 바꾸지 않았다). `git add .`로 올리지 않도록 주의하거나
각자 `.git/info/exclude`에 `/results/`를 추가한다.
이 문서의 수치는 `main` 37cc4f0의 시뮬레이터 코드로 만들었다(`population.yaml`, 104주, `--coupon-mode none`).

한 번에 만들고 학습·평가·패키징까지 하려면 재학습 스크립트를 쓴다(시드당 생성 약 40분, tmux 권장, 이어 달리기).

```bash
PYTHON=python clv/scripts/retrain_on_simulator.sh <시뮬레이터 checkout>/simulator results/retrain-main
```

데이터만 만들 때는 다음과 같다.

```bash
cd simulator
for SEED in 42 43; do
  OUT=../results/retrain-main/simulator-37cc4f0/population-104w-n20000-seed$SEED-none
  PYTHONPATH=src python -m cli v4 generate --config src/simulate/v4/config/population.yaml --mode full \
    --n-customers 20000 --weeks 104 --seed $SEED --coupon-mode none --output $OUT/dataset
  PYTHONPATH=src python -m cli v4 validate --data $OUT/dataset/raw.sqlite
  PYTHONPATH=src python -m cli v4 features --data $OUT/dataset --output $OUT/features
done
```

| seed | 용도 | `raw_database_sha256` | `dataset_id` 끝부분 |
| --- | --- | --- | --- |
| 42 | CLV 학습(전달 번들) | `bc70b2794cf736cc78a3f13a56e297b9a9612b3fe48bf8eff377024fa93ff2cc` | `...-104w-seed42-n20000-5f2cbd6cf275e166-completion-b11992eb…` |
| 43 | 평가(학습 미사용) | `93d5077d167fbf73fa78e6b1e05614740d25977c0fb7f3d8ac88ae03bbb1ab2e` | `...-104w-seed43-n20000-1d77097f627b4d38-completion-ec491a5a…` |

생성 데이터의 `raw.manifest.json`에 있는 `database_sha256`이 위 값과 같아야 한다. 시뮬레이터는 설정·seed가 같으면
같은 raw SQLite를 만들도록 되어 있다(이 기계에서 두 seed의 체크섬이 PR #17 브랜치 5ab849c와 `main` 37cc4f0에서 같았다).
`dataset_id`에는 시뮬레이터 코드 지문이 들어가 커밋마다 달라진다. 다른 환경에서 체크섬이 달라지면 번들은 그대로 쓰고,
그 데이터셋의 체크섬이 Feature Store·원장 사이에서만 일치하면 된다.

공통 조건은 다음과 같다.

- 실험 기준 시각: `as_of_at = 2024-12-29T15:00:00Z`(서울 2024-12-30 월요일 00:00)
- 관측 기간: 2023-12-31T15:00Z ~ 2025-12-28T15:00Z(기준 시각 전후 52주)
- 고객 수: 데이터셋마다 20,000명(요구사항 최소 규모), 전원 쿠폰 미발송. 실험 적격: 91일 이상 이력, 배정 직전 28일 내 세션

번들만 다시 학습하려면 다음 명령을 쓴다(약 30초). 기본 정책은 `control_no_coupon`, 기본 피처는 확장 38개다.
기본 17개만 쓰려면 `--config clv/configs/base_features.json`, 이전 전달 번들과 같은 배정군 혼합 학습은
`--config clv/configs/observed_experiment_mix.json`을 더한다. 이미 번들이 있는 `--output`에는 쓰지 않는다.
`--require-gross-4w`는 4주 모델을 학습하지 못하면 아무것도 저장하지 않게 한다.

```bash
python -m clv train --weekly results/retrain-main/simulator-37cc4f0/population-104w-n20000-seed42-none/features \
  --ledger results/retrain-main/simulator-37cc4f0/population-104w-n20000-seed42-none/dataset \
  --require-gross-4w --output results/clv
```

다시 학습하면 `model_version`이 바뀐다. 전략 결과에는 사용한 `model_version`을 함께 기록한다.

## 8. 현재 번들 성능

모두 실제로 실행한 결과다(`artifacts/population-104w-n20000-seed42-none-37cc4f0/reports/`). 금액은 원천 최소 단위이며,
실제 52주 결제액은 고객 약 85%가 0원이다.

**seed 42 Test 4,000명**(학습 데이터셋의 보고용 고객, 평균 실제값 1,717)

| 모델 | MAE | RMSE | R² | Spearman | 상위 20% 일치율 | 상위 20% 포착 가치 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 7,824 | 32,564 | -16.3 | 0.16 | 0.34 | 0.38 |
| BG/NBD + GG | 2,517 | 8,334 | -0.13 | 0.16 | 0.34 | 0.38 |
| **XGBoost (최종)** | 2,575 | 7,664 | 0.04 | 0.24 | 0.35 | 0.51 |
| 두 파트 XGBoost | 2,677 | 7,675 | 0.04 | 0.25 | 0.36 | 0.53 |

**seed 43 전체 20,000명**(학습에 쓰지 않은 데이터셋, 평균 실제값 1,694)

| 모델 | MAE | RMSE | R² | Spearman | 상위 20% 일치율 | 상위 20% 포착 가치 | 평균 예측 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 8,126 | 34,164 | -11.8 | 0.19 | 0.33 | 0.40 | 7,594 |
| BG/NBD + GG | 2,445 | 9,804 | -0.05 | 0.19 | 0.33 | 0.40 | 1,327 |
| **XGBoost (최종)** | 2,508 | 9,350 | 0.04 | 0.24 | 0.34 | 0.52 | 1,426 |
| 두 파트 XGBoost | 2,606 | 9,313 | 0.05 | 0.26 | 0.35 | 0.52 | 1,598 |

**확장 38개 vs 기본 17개**(seed 43 같은 고객, 고객 단위 bootstrap 2,000회 95% 구간): 최종 모델끼리
MAE -154(-166 ~ -141), RMSE -115(-149 ~ -80)로 확장 번들의 오차가 작다. Spearman은 0.205 → 0.242다.

**4주 조건부 총구매액, seed 43 구매 고객 1,211명**(평균 실제값 8,333)

| 후보 | MAE | RMSE | Spearman | 평균 예측 |
| --- | ---: | ---: | ---: | ---: |
| `mean_gross_4w` | 6,593 | 26,698 | – | 7,538 |
| **`gamma_gamma_gross_4w` (기본)** | 6,394 | 26,571 | 0.18 | 7,592 |
| `xgboost_gross_4w` | 6,145 | 26,383 | 0.34 | 7,530 |
| `xgboost_gamma_gross_4w` | 5,883 | 26,434 | 0.40 | 6,809 |

기본 모델은 seed 42 Train + Validation 구매 고객 969명의 5겹×3회 교차검증으로 골랐다(교차검증 RMSE: 평균 11,454,
Gamma-Gamma 11,184, XGBoost 11,106(최선), XGBoost gamma 11,227). Gamma-Gamma가 최선과 1표준오차 안이라 더 단순한
쪽을 골랐다(`registry.json → gross_4w.selection`).

해석:

- 52주 최종 모델은 이전 규칙(Validation RMSE 최저)으로 고른 XGBoost다. Validation RMSE는 XGBoost 6,742, 두 파트
  6,748로 고객 단위 bootstrap 95% 구간(두 파트 − XGBoost −18 ~ +32)에서 구분되지 않고, Validation 순위는 두 파트가
  높다(Spearman 0.245 vs 0.231). 다음 학습부터는 이런 경우 순위가 높은 모델을 고른다([readme 모델 절](readme.md#모델-wbs-4445)).
  이 번들은 평가 데이터를 본 뒤 바꾸지 않았으며, 두 파트가 필요하면 `model="xgboost_two_part"`로 고른다.
- XGBoost는 평균을 낮게 예측한다(예측 평균/실제 평균: Train 0.88, Validation 0.92, Test 0.83, seed 43 0.84). 두 파트는
  0.99, 1.01, 0.93, 0.94다. 최종 전략은 예산 안에서 `uplift × CLV` 합을 최대화하고 상위 20%를 순위로 정하므로 전체 배율은
  결과를 바꾸지 않지만, CLV를 금액 그대로 읽으면 실제보다 16% 정도 적다.
- R²는 0.05 수준이다. t0 이전 이력(13주 활동, 52주 주문)으로 52주 금액을 맞추는 정확도는 낮으므로 점수는 순위·규모
  신호로 해석한다.
- MAE는 BG/NBD가 가장 낮지만 평균 예측이 실제보다 22% 적다. 실제값 대부분이 0원이라 MAE는 작게 예측할수록 유리하다.
- Baseline(직전 13주 결제를 52주로 늘린 값)은 평균을 4.5배 과대 예측한다. 이 시뮬레이터에서는 기준 시각 직전이 고객 활동이
  가장 많은 구간이다.
- 4주 기본 모델 Gamma-Gamma는 평균을 잘 맞추지만 순위(Spearman 0.18)는 XGBoost(0.34)보다 약하다. RMSE 구간은 고가 구매자
  몇 명 때문에 넓게 겹친다. 순위가 중요한 분석은 `gross_4w_model="xgboost_gross_4w"`로 민감도를 확인한다.
- `xgboost_gamma_gross_4w`는 평균을 10~18% 낮게 예측한다(seed 42 Test 6,913 vs 7,944, seed 43 6,809 vs 8,333).
  `uplift_4w × 4주 금액`처럼 금액 크기를 그대로 쓰는 계산에는 보정 없이 쓰지 않는다.

## 9. 제한과 합의가 필요한 점

- 한 batch는 한 데이터셋이다. 기준 시각은 서울 월요일 00:00만 지원한다(현재 시뮬레이터 실험 시각과 같다).
- 전달 번들은 장바구니 상태(`cart_state`)를 쓰므로 Feature Store의 `as_of_at` 시각에서만 예측할 수 있다. 다른 기준 시각이
  필요하면 기본 17개로 학습한 번들을 쓴다(`--config clv/configs/base_features.json`).
- 학습 기준시점(2024-12-30)과 다른 데이터셋·시각에서는 학습 분포와 달라질 수 있어 성능이 위 표와 다를 수 있다.
- 시뮬레이터 구매 행동이 버전마다 크게 바뀌었다(52주 안 구매 고객 비율: PR #15 전 31.5%, PR #15 후 21.3%, 현재 15%).
  시뮬레이터가 바뀌면 `clv/scripts/retrain_on_simulator.sh`로 다시 학습한다.
- `is_high_value_customer`는 CLV 내부 이름이다. 전략 모듈의 Segmentation은 상위 비율을 스스로 다시 계산한다.
- 금액은 시뮬레이터 원천 단위 그대로다(`currency=SOURCE_UNSPECIFIED`, `amount_unit=0.01`, KRW 아님). KRW 환산과 원화
  예산과의 정합성은 팀 결정으로 CLV 범위에서 제외했으며, 필요하면 예산 최적화 통합 단계에서 다룬다.
