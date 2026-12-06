# CLV 전달 문서

전략·예산 최적화(`final_strategy`)와 대시보드에서 CLV 예측을 만들 때 필요한 내용을 모았다. 모델 구조와 학습 방법은
[readme.md](readme.md), Uplift 담당과 합의한 예측 대상은 [model_spec.md](model_spec.md)에 있다. 전체 흐름 그림은
[pipeline.md](pipeline.md), 모델 비교와 선택 근거는 [model_comparison.md](model_comparison.md)에 있다.

## 0. 요약

- 전달 번들: [`artifacts/population-104w-n20000-seed42-none-5bbc3f3/`](artifacts/population-104w-n20000-seed42-none-5bbc3f3/README.md) (`clv.api.HANDOFF_BUNDLE`).
  최종 시뮬레이터(`main` 5bbc3f3)로 만든 쿠폰 미발송 데이터 seed 42, 20,000명, 104주로 학습했다.
- 고객마다 두 값을 낸다.
  - `predicted_clv_12m`: 기준 시각부터 **52주** 동안의 결제액(할인 후). 열 이름의 `12m`은 기존 계약과 맞추려고
    남겨 둔 것이고, 기간은 달력 12개월이 아니라 52주다(팀 합의, [model_spec.md 0장](model_spec.md#0-문서의-성격)).
  - `predicted_gross_4w_if_purchase`: 4주 안에 구매하는 경우의 할인 전 총구매액 기댓값. 별도 batch로 준다.
- 쿠폰을 보내지 않은 고객(Control)만으로 학습했다(`policy_condition = control_no_coupon`). 예측값은 "쿠폰을 보내지
  않았을 때"의 값이다.
- 예측에는 같은 데이터셋의 `features/`(Feature Store와 주간 패널)와 `dataset/`(raw.sqlite)가 모두 필요하다.
- 최종 전략 평가는 CLV가 학습에 쓰지 않은 고객으로 한다. 평가 데이터는 seed 42가 아닌 다른 seed로 만든다(3장).
- 학습에 쓰지 않은 seed 43 데이터에서 52주 기본 모델(`xgboost_two_part`)의 성능은 8장에 있다.

## 1. 예측 대상

| 항목 | 52주 CLV | 4주 조건부 총구매액 |
| --- | --- | --- |
| 열 | `predicted_clv_12m` | `predicted_gross_4w_if_purchase` |
| 기준 시각 `t0` | Feature Store `as_of_at`(서울 월요일 00:00) | 같음 |
| 입력 | `t0` 직전 13주 주간 집계, 장바구니 스냅숏, 직전 52주 주문 | 같음 |
| 예측 구간 | `[t0, t0 + 52주)` | `[t0, t0 + 4주)` = 28일 |
| 금액 | `gross_revenue - redemption_discount_cost`(할인 후 실결제액). 쿠폰 발송비는 빼지 않는다 | 4주 안 구매 금액 합(할인 전, 반복 주문 포함) |
| 조건 | 없음. 구매하지 않을 가능성까지 반영한 기댓값 | 4주 안에 1회 이상 구매한다는 조건부 기댓값 |
| 대상 정의 ID | `clv_paid_amount_52w_v1` | `gross_amount_4w_if_purchase_v1` |
| 값 | 0 이상의 금액(`nonnegative_amount`) | 같음 |

- 금액은 시뮬레이터 원천 단위 그대로다(`currency=SOURCE_UNSPECIFIED`, `amount_unit=0.01`). KRW로 바꾸지 않는다.
- 두 값은 다른 지표라서 더하거나 직접 비교하지 않는다.
- 최종 전략의 쿠폰 발송 가치는 `uplift_4w × predicted_gross_4w_if_purchase - 예상 쿠폰 비용`이다. `uplift_4w`는
  Uplift 담당이 같은 고객·같은 `t0`로 준다. 근거와 가정은 [model_spec.md 5장](model_spec.md#5-uplift최종-전략과의-연결)에 있다.
- 4주 모델이 없는 번들은 4주 값을 0이나 52주 값으로 채우지 않는다. 값은 비워 두고 `gross_4w_status`에 이유를 남긴다.

## 2. 빠른 시작

저장소 루트에서 실행한다. `simulator/src`와 `final_strategy`를 import할 수 있어야 한다.

### 전략 모듈 입력 batch

```python
from clv.api import HANDOFF_BUNDLE, predict_for_strategy
from final_strategy import PredictionBatch, load_feature_store

DATA = "results/retrain-main/simulator-5bbc3f3/population-104w-n20000-seed43-none"   # 학습에 쓰지 않은 데이터(7장)

clv = predict_for_strategy(f"{DATA}/features", ledger=f"{DATA}/dataset", model_dir=HANDOFF_BUNDLE,
                           require_control_only=True, require_gross_4w=True)
features = load_feature_store(f"{DATA}/features")
predictions = {   # churn·uplift batch를 더해 final_strategy.build_decisions(features, predictions, config)에 넘긴다
    "clv": PredictionBatch(clv.frame, clv.metadata, clv.producer_metadata),
    "gross_4w": PredictionBatch(clv.gross_4w, clv.gross_4w_metadata, clv.producer_metadata),
}
```

- `clv.frame`에는 Feature Store의 `(dataset_id, customer_id, as_of_at)` 행이 빠짐없이, 같은 순서로 한 번씩 들어 있다.
  고객을 빼거나 값을 0으로 채우지 않는다.
- `clv.gross_4w`는 같은 행·같은 키의 4주 batch이고, 그 메타데이터는 `clv.gross_4w_metadata`다.
- `require_control_only=True`는 Control-only 번들이 아니면 멈춘다. `require_gross_4w=True`는 4주 모델이 없으면 멈춘다.
- `final_strategy/weekly_prediction_adapter.py`는 `require_control_only=True`로 이 함수를 부른다.

### 명령행

```bash
DATA=results/retrain-main/simulator-5bbc3f3/population-104w-n20000-seed43-none
python -m clv strategy --features $DATA/features --ledger $DATA/dataset \
  --model-dir clv/artifacts/population-104w-n20000-seed42-none-5bbc3f3 --require-control-only \
  --output results/clv_strategy_predictions.parquet
```

CLI에는 `--require-gross-4w`가 없다. 4주 batch가 만들어졌는지는 출력의 `gross_4w_status`로 확인한다.

`results/clv_strategy_predictions.parquet`(frame), `_metadata.json`(메타데이터·체크섬), `_audit.csv`,
`_gross_4w.parquet`(4주 batch)가 생긴다. 다시 읽을 때는 `clv.api.load_strategy_predictions(path)`를 쓴다(체크섬 대조).

### 대시보드·분석용 고객별 표

```python
from clv.api import HANDOFF_BUNDLE, load_model
model = load_model(HANDOFF_BUNDLE)
table = model.predict(f"{DATA}/features", f"{DATA}/dataset")                          # 이력이 있는 모든 고객
some = model.predict(f"{DATA}/features", f"{DATA}/dataset", customers=["U0000001", "U0000002"])
```

52주 값, 순위, 상위 20% 표시, 4주 값이 한 행에 나온다(5장). `customers`를 주면 순위와 상위 20%는 그 고객들 안에서
다시 정한다. 전달 번들은 장바구니 스냅숏을 쓰므로 Feature Store의 `as_of_at`(2024-12-30)에서만 예측한다.

## 3. 평가 고객과 학습 고객

요구사항([docs/request.md](../docs/request.md))에 따라 최종 전략은 모델이 학습·튜닝에 쓰지 않은 고객으로 평가한다.
전달 번들은 seed 42 데이터셋 20,000명을 고객 단위로 Train 12,000명, Validation 4,000명, Test 4,000명으로 나눴다.
`predict_for_strategy`는 고객마다 `clv_training_role`을 붙인다.

| `clv_training_role` | 의미 | 기본 동작 |
| --- | --- | --- |
| `train` | 모델 적합에 쓴 고객 | 오류 |
| `validation` | 설정·최종 모델 선택에 쓴 고객 | 오류 |
| `test` | 학습 데이터셋의 보고용 고객 | 허용 |
| `unused` | 이 모델이 본 적 없는 고객(다른 데이터셋이면 전원) | 허용 |

- 평가 데이터는 **seed를 바꿔** 만든다(예: seed 43). 고객 ID는 데이터셋마다 다시 매겨지지만 `dataset_id`로 구분된다.
- seed 42 데이터밖에 쓸 수 없으면 Test 고객만 골라 넘긴다. 이렇게 줄인 표는 manifest와 행 수가 달라
  `load_feature_store`로 다시 읽을 수 없으니, 전략 모듈에서도 Feature Store를 같은 고객으로 걸러서 쓴다.

  ```python
  import pandas as pd
  from clv.api import HANDOFF_BUNDLE, load_model, predict_for_strategy
  D42 = "results/retrain-main/simulator-5bbc3f3/population-104w-n20000-seed42-none"
  store = pd.read_parquet(f"{D42}/features/feature_store.parquet")
  roles = load_model(HANDOFF_BUNDLE).training_roles(store["dataset_id"].iloc[0], store["customer_id"],
                                                    raw_database_sha256=store["raw_database_sha256"].iloc[0])
  clv = predict_for_strategy(store.loc[roles.eq("test").to_numpy()], weekly=f"{D42}/features",
                             ledger=f"{D42}/dataset", model_dir=HANDOFF_BUNDLE)   # DataFrame이면 weekly 필수
  ```
- 학습 데이터셋인지는 `dataset_id`와 `raw_database_sha256` 중 하나라도 학습 데이터와 같은지로 판단한다. `dataset_id`에는
  시뮬레이터 checkout 경로가 반영돼, 같은 데이터를 다른 경로에서 다시 만들면 ID만 달라진다.
- 둘 다 달라도 seed와 시뮬레이터 코드가 학습 데이터와 같으면 학습 고객의 이력이 그대로 다시 만들어진 것이다(고객 수,
  쿠폰 방식, 고객 ID 접두어만 바꾼 경우). 역할 표로는 전원 `unused`로 보이므로 이때도 오류를 낸다.
- `allow_training_customers=True`(CLI `--allow-training-customers`)는 개발 중 배선 확인용이다. 결과는 만들지만
  `producer_metadata["warnings"]`에 겹친 내용을 남긴다.
- `model.predict`, `predict_clv`, `python -m clv predict`는 학습 고객인지 확인하지 않고 `clv_training_role`도 붙이지
  않는다. 대시보드·분석용이다. 전략 평가에 넣을 예측은 `predict_for_strategy`로 만든다.
- Churn·Uplift 모델의 학습 고객과 겹치는지는 각 모델이 따로 확인한다.

## 4. API

모두 `clv.api`에서 import한다.

| 함수 | 용도 | 반환 |
| --- | --- | --- |
| `predict_for_strategy(features, weekly=None, ledger=None, model_dir="results/clv", model=None, output=None, allow_training_customers=False, require_gross_4w=False, require_control_only=False, gross_4w_model=None, **options)` | 전략 모듈 입력 batch(4주 batch 포함) | `StrategyPredictions` |
| `load_strategy_predictions(path)` | 저장한 batch를 체크섬 대조 후 읽기 | `StrategyPredictions` |
| `load_model(model_dir="results/clv", model=None, gross_4w_model=None)` | 번들을 체크섬 대조 후 불러오기 | `CLVModel` |
| `model_info(model_dir, model=None, gross_4w_model=None)` | 모델·버전·학습 데이터·지표·선택 규칙 요약 | dict |
| `predict_clv(weekly, ledger=None, model_dir="results/clv", reference_week=None, model=None, output=None, customers=None, require_gross_4w=False, gross_4w_model=None, **options)` | 고객별 52주·4주 예측(CSV 저장 선택) | DataFrame |
| `load_clv_predictions(path)` | 예측 CSV를 자료형 맞춰 읽기 | DataFrame |
| `train_clv`, `evaluate_clv`, `run_clv` | 학습·평가·일괄 실행. 번들이 이미 있는 곳에는 `overwrite=True` 없이 쓰지 않는다 | dict |

- `model_dir` 뒤의 인자는 이름으로 넘긴다. `**options`는 `verify_checksum`, `currency`, `amount_unit`, `strict`다.
- `features`: `feature_store.parquet`, 그 디렉터리, 또는 키 8열(`STRATEGY_KEY_COLUMNS`)이 있는 DataFrame.
- `weekly`: 생략하면 `features` 디렉터리의 `weekly_panel.parquet`. `features`가 DataFrame이면 꼭 넘긴다.
- `ledger`: `dataset` 디렉터리나 `raw.sqlite`. 전달 번들은 주문 피처 때문에 반드시 필요하다.
- `model`: 52주 모델. 생략하면 번들의 기본 모델(`xgboost_two_part`)이고, `baseline`, `bgnbd_gg`, `xgboost`,
  `xgboost_two_part` 중 하나를 고를 수 있다.
- `gross_4w_model`: 4주 후보. 생략하면 번들의 4주 기본 모델(`xgboost_gross_4w`)이고, `mean_gross_4w`,
  `gamma_gamma_gross_4w`, `xgboost_gross_4w`, `xgboost_gamma_gross_4w` 중 하나를 고를 수 있다. 기본이 아닌 후보는
  민감도 확인용이다. 전략 결과를 보고 후보를 고르면 평가가 편향된다.

`CLVModel`에서 자주 쓰는 것:

- 속성: `name`, `model_version`, `metadata`, `policy_condition`, `needs_ledger`, `training_reference_week`, `card`,
  `registry`, `gross_4w_name`, `gross_4w_default`, `gross_4w_models`, `gross_4w_status`, `gross_4w_metadata`
- 메서드: `predict(...)`, `predict_for_strategy(...)`, `info()`, `training_roles(dataset_id, customer_ids, raw_database_sha256=None)`

### 멈추는 경우

모두 `ValueError`다(번들 파일이 없으면 `FileNotFoundError`). 값을 조용히 고쳐 쓰지 않는다.

| 상황 | 이유 |
| --- | --- |
| 모델 카드가 없거나 번들 파일이 학습 뒤에 바뀜 | 검증하지 않은 모델을 쓰지 않는다 |
| `currency`·`amount_unit`이 학습 때와 다름 | 금액 단위가 섞이지 않게 |
| Feature Store, 주간 패널, 원장의 `dataset_id`나 `raw_database_sha256`이 서로 다름 | 다른 데이터셋을 섞지 않게 |
| `weekly_panel.parquet`·`feature_store.parquet`이 manifest 체크섬과 다름 | 출처 확인 |
| `as_of_at`이 서울 월요일 00:00이 아니거나 시간대가 없음 | 주 단위 입력과 기준 시각이 어긋난다 |
| 키 중복, 한 batch에 데이터셋·통화·단위가 여럿 | 전략 모듈 계약 |
| 기준 시각 직전 13주에 관측된 주가 하나도 없는 고객 | 이력을 지어내지 않는다 |
| 번들이 학습한 피처의 입력이 없음(원장, 장바구니 스냅숏, 주간 조회·장바구니 열) | 빠진 피처를 결측으로 채우지 않는다 |
| `train`·`validation` 고객, 또는 학습 데이터를 다시 생성한 데이터셋(3장) | 평가 고객 규칙 |
| `require_control_only=True`인데 Control-only 번들이 아님 | Uplift 결합에 혼합 번들을 쓰지 않는다 |
| `require_gross_4w=True`인데 4주 모델이 없음, 번들에 없는 `gross_4w_model` | 4주 값을 지어내지 않는다 |
| `gamma_gamma_gross_4w`, `bgnbd_gg`를 쓰는데 `ledger`가 없음 | 주문 원장으로만 계산할 수 있다 |
| 학습 출력 경로에 이미 번들이 있음(`FileExistsError`) | 기존 번들 보호 |

### 경고만 하는 경우

결과는 만들고 `producer_metadata["warnings"]`에 남긴다.

- 입력 원장의 시뮬레이터 코드 해시(`simulator_code_sha256`)가 학습 데이터와 다름. 다른 시뮬레이터로 만든 데이터라는
  뜻이므로, 그 시뮬레이터로 다시 학습한 번들을 쓴다. 엔진 파일 내용으로 만든 해시라 작은 수정에도 바뀌어서 막지는 않는다.
  설정 해시(`configuration_sha256`)는 비교하지 않는다. checkout 절대 경로가 들어가 같은 커밋이라도 경로마다 값이 다르다.
- 입력 데이터셋의 seed가 학습 데이터와 같음(시뮬레이터 코드가 다르거나 확인할 수 없어 오류까지는 아닌 경우).
- 학습 때와 다른 CLV 버전이나 xgboost 버전으로 추론함.
- `verify_checksum=False`(CLI `--skip-checksum`)로 파일 해시를 건너뜀.

## 5. 출력 형식

### 전략 batch `frame`

열 순서까지 고정이고 다른 열은 없다. 순서는 `clv.api.STRATEGY_COLUMNS`와 같다: `dataset_id`, `customer_id`,
`as_of_at`, `reference_week`, `snapshot_id`, `currency`, `amount_unit`, `raw_database_sha256`, `input_cutoff_at`,
`prediction_end_at`, `predicted_clv_12m`. 아래 표는 자료형별로 묶은 것이다.

| 열 | 자료형 | 내용 |
| --- | --- | --- |
| `dataset_id`, `customer_id`, `reference_week`, `snapshot_id`, `currency`, `amount_unit`, `raw_database_sha256` | str | Feature Store 값 그대로 |
| `as_of_at` | `datetime64[ns, UTC]` | 기준 시각 |
| `input_cutoff_at` | `datetime64[ns, UTC]` | 입력을 본 마지막 시각(이 시각 미포함). `as_of_at`과 같다 |
| `prediction_end_at` | `datetime64[ns, UTC]` | `as_of_at + 52주` |
| `predicted_clv_12m` | float64 | 52주 예상 결제액(0 이상) |

`gross_4w`는 같은 행·같은 순서이고, 키 8열과 `input_cutoff_at`, `prediction_end_at`(`as_of_at + 4주`),
`predicted_gross_4w_if_purchase`(float64)가 있다.

### 메타데이터

`metadata`와 `gross_4w_metadata`는 `final_strategy`의 `PredictionMetadata`와 필드가 같다.

| 키 | 52주 | 4주 |
| --- | --- | --- |
| `model_version` | `clv-0.5.0+xgboost_two_part.36a485dcac94` | `clv-0.5.0+xgboost_gross_4w.12edf7230749` |
| `target_definition_id` | `clv_paid_amount_52w_v1` | `gross_amount_4w_if_purchase_v1` |
| `horizon_value`, `horizon_unit` | `52`, `"weeks"` | `4`, `"weeks"` |
| `value_semantics` | `"nonnegative_amount"` | 같음 |

`model_version`은 `clv-<CLV 버전>+<모델>.<체크섬 12자>` 형식이라 번들 파일이 하나라도 바뀌면 달라진다. 전략 결과에
함께 기록한다.

### `audit`

키 3열(`dataset_id`, `customer_id`, `as_of_at`)에 `history_complete`(13주를 모두 관측했는지),
`history_weeks_13w`(관측한 주 수), `clv_training_role`이 붙는다. 두 파트 모델이면 `purchase_probability_52w`와
`expected_amount_if_purchase`도 있다. 13주 이력이 일부만 있는 고객도 예측한다(현재 데이터는 실험 적격 조건이
91일 이상 이력이라 없다).

### `producer_metadata`

| 키 | 내용 |
| --- | --- |
| `model_name`, `model_version`, `bundle` | 쓴 모델과 번들 위치 |
| `code`, `inference_code` | 학습 때와 추론 때의 CLV 버전, git 커밋, `clv/` 미커밋 변경 여부 |
| `training_environment`, `inference_environment` | 학습 때와 추론 때의 라이브러리 버전 |
| `target`, `policy_condition` | 1장 계약과 학습 정책 |
| `training` | 학습 기준 시각, 학습 `dataset_id`·`raw_database_sha256`, 학습 정답 구간 끝 |
| `inputs` | 입력 `dataset_id`, `raw_database_sha256`, 해시까지 확인한 출처(`raw_database_sha256_verified_by`), 주간 파일·원장 경로 |
| `snapshots`, `customers`, `history_incomplete_customers` | 기준 시각별 고객 수와 인원 |
| `training_overlap` | 같은 데이터셋 여부, 역할별 인원, 학습 데이터 재생성 여부(`regenerated_training_data`), 허용 여부 |
| `gross_4w` | 쓴 4주 후보, 번들의 기본 후보, 상태·버전·대상 정의 |
| `warnings`, `created_at` | 경고와 생성 시각 |

### 고객별 예측 CSV(`predict_clv(..., output=...)`, `python -m clv predict`)

앞 4열이 계약 열이다: `customer_id`, `reference_week`(예측 기준 시각, 서울), `predicted_clv_12m`,
`is_high_value_customer`(예측 상위 20%, `ceil(0.2 × N)`명, 동점은 ID 오름차순). 뒤에 `clv_rank`, `model_name`,
`model_version`, `horizon_weeks`, `prediction_end_at`, `history_complete`, `history_weeks_13w`, `currency`,
`amount_unit`, `dataset_id`, 4주 값(`predicted_gross_4w_if_purchase`, `gross_4w_status`, `gross_4w_model_version`,
`gross_4w_prediction_end_at`)이 붙는다. 두 파트 모델이면 `purchase_probability_52w`, `expected_amount_if_purchase`도 있다.
`is_high_value_customer`는 CLV 안에서 쓰는 이름이다. 전략 모듈의 Segmentation은 상위 비율을 따로 계산한다.

## 6. 번들 구조와 버전

```text
artifacts/population-104w-n20000-seed42-none-5bbc3f3/
  README.md          데이터 출처, 학습 설정, 평가 수치 요약(package_bundle.py가 만듦)
  model_card.json    버전, 코드 커밋, 라이브러리, 학습 데이터 출처, 파일 체크섬
  registry.json      설정, 예측 변수, 모델별 상태·세부값, 52주 최종 모델 선택 표, 4주 후보와 교차검증 표, 지표
  splits.csv         customer_id별 train/validation/test/unused(학습 고객 판정에 씀)
  models/            52주: baseline.json, bgnbd_gg.json, xgboost/, xgboost_two_part/
                     4주: mean_gross_4w.json, gamma_gamma_gross_4w.json, xgboost_gross_4w/, xgboost_gamma_gross_4w/
  reports/evaluation.json    seed 42 Validation·Test 지표
  reports/verification/      seed 43 평가, 기본 17개 피처 번들과의 비교, 두 데이터셋 출처(data.json)
```

- `load_model`은 불러올 때마다 `model_card.json`의 `files_sha256`과 파일을 대조한다. `artifacts/.gitattributes`가
  줄바꿈 변환을 꺼서 Windows에서 받아도 체크섬이 유지된다.
- `model_card.json`의 `training_data.simulator`에 학습 데이터의 시뮬레이터 버전, 설정·코드 해시, seed, 실험 시각이 있다.
- 52주 기본 모델을 어떻게 골랐는지는 `registry.json`의 `final_selection`에 표로 남는다(규칙은 [readme 모델 절](readme.md#모델)).
- `python -m clv info --model-dir <번들>`로 요약을 본다.
- 이전 번들도 그대로 둔다. 쓰려면 `model_dir`로 직접 넘긴다.

| 번들 | 데이터 | 비고 |
| --- | --- | --- |
| `population-104w-n20000-seed42-none-5bbc3f3` | 최종 시뮬레이터 5bbc3f3, 쿠폰 미발송 seed 42 20,000명 | **전달 번들**. 확장 피처 38개, 52주 기본 두 파트 XGBoost |
| `population-104w-n20000-seed42-none-37cc4f0` | 시뮬레이터 37cc4f0, 같은 조건 | 이전 전달 번들. 52주 기본 XGBoost |
| `population-104w-n20000-seed42-none` | 시뮬레이터 d1992c4, 같은 조건 | 첫 Control-only 후보. 기본 17개 |
| `population-24m-n20000-seed42` | 24개월, 배정군 혼합(`observed_experiment_mix`) | 첫 전달 번들. 4주 모델 없음, 번들 형식 1 |

## 7. 데이터 재현

입력 데이터는 seed마다 raw.sqlite 약 0.8GB, features 약 1.3GB라 저장소에 올리지 않는다. 같은 명령으로
다시 만들고 체크섬으로 확인한다. 루트 `.gitignore`에 `results/`가 없으니 `git add .`를 하지 않거나 각자
`.git/info/exclude`에 `/results/`를 넣는다.

데이터 생성부터 검증·학습·평가까지 한 번에 하려면 재학습 스크립트를 쓴다. 두 seed를 동시에 만들어 4시간 40분쯤
걸렸으니 tmux에서 돌린다. 중간에 끊겨도 다시 실행하면 끝난 단계는 건너뛴다.

```bash
git worktree add ../CSE4187-sim-5bbc3f3 5bbc3f3        # 시뮬레이터를 이 커밋으로 고정
PACKAGE=0 PYTHON=python clv/scripts/retrain_on_simulator.sh ../CSE4187-sim-5bbc3f3/simulator results/retrain-main
```

5bbc3f3 번들은 이미 저장소에 있으므로 `PACKAGE=0`으로 패키징을 건너뛴다. 빼면 같은 이름의 번들을 덮어쓰지 않으려고
시작하자마자 멈춘다. 새 시뮬레이터 커밋으로 번들을 만들 때만 뺀다.

데이터만 만들 때(시뮬레이터 5bbc3f3 checkout의 `simulator/`에서):

```bash
for SEED in 42 43; do
  OUT=<저장소>/results/retrain-main/simulator-5bbc3f3/population-104w-n20000-seed$SEED-none
  PYTHONPATH=src python -m cli v4 generate --config src/simulate/v4/config/population.yaml --mode full \
    --n-customers 20000 --weeks 104 --seed $SEED --coupon-mode none --output $OUT/dataset
  PYTHONPATH=src python -m cli v4 validate --data $OUT/dataset/raw.sqlite
  PYTHONPATH=src python -m cli v4 features --data $OUT/dataset --output $OUT/features
done
```

| seed | 용도 | `raw_database_sha256` |
| --- | --- | --- |
| 42 | 학습(전달 번들) | `e66b7631a836121100d3d69b215e7e8e36cb5ddaec7858612d70f8e682d503c8` |
| 43 | 평가(학습 미사용) | `076efe22e896e122ebb8a3b8cd1df7d5b73c1af7a6458461c52f6718f7d7876e` |

- 만든 데이터의 `dataset/raw.manifest.json`에 적힌 `database_sha256`이 위 값과 같은지 확인한다. 커밋, seed, 생성
  옵션이 같으면 시뮬레이터는 같은 raw.sqlite를 만든다.
- `dataset_id`와 `configuration_sha256`은 맞춰 보지 않는다. checkout 경로가 섞여 들어가 같은 데이터라도 경로마다 다르다.
- 같은 커밋인데 다른 기계에서 체크섬만 다르면 번들은 그대로 쓴다. 이때도 Feature Store와 원장의 체크섬은 서로 맞아야 한다.
- 시뮬레이터 엔진 코드가 다르면 4장의 경고가 뜬다. 그 시뮬레이터로 스크립트를 다시 돌려 새 번들을 만든다
  (`artifacts/population-104w-n20000-seed42-none-<시뮬레이터 커밋>`, 기존 번들은 덮어쓰지 않는다).
- 공통 조건: 실험 기준 시각 `as_of_at = 2024-12-29T15:00:00Z`(서울 2024-12-30 월요일 00:00), 관측 기간
  2023-12-31T15:00Z ~ 2025-12-28T15:00Z(기준 시각 앞뒤 52주), 20,000명 전원 쿠폰 미발송, 실험 적격은 91일 이상 이력과
  기준 시각 전 28일 안의 세션.

번들만 다시 학습할 때(약 1분):

```bash
D42=results/retrain-main/simulator-5bbc3f3/population-104w-n20000-seed42-none
python -m clv train --weekly $D42/features --ledger $D42/dataset --require-gross-4w --output results/clv
```

기본 설정은 Control-only, 확장 피처 38개다. 기본 17개만 쓰려면 `--config clv/configs/base_features.json`을 붙인다.
`--require-gross-4w`는 4주 모델을 만들지 못하면 아무것도 저장하지 않는다.

## 8. 성능

모두 실제로 돌린 결과다(번들의 `reports/`). 금액은 원천 단위이고, 실제 52주 결제액은 고객 약 80%가 0이다.

### 52주 CLV

학습 데이터셋(seed 42)의 Test 고객 4,000명이다. 실제 평균 4,282, 0원 비율 81.0%.

| 모델 | MAE | RMSE | R² | Spearman | 상위 20% 일치율 | 상위 20% 포착 가치 | 예측 평균 / 실제 평균 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 16,437 | 90,874 | -26.7 | 0.371 | 0.46 | 0.58 | 3.74 |
| BG/NBD + GG | 6,197 | 18,008 | -0.09 | 0.367 | 0.46 | 0.55 | 1.04 |
| XGBoost | 6,274 | 16,262 | 0.11 | 0.394 | 0.49 | 0.65 | 1.07 |
| **두 파트 XGBoost(기본)** | 6,210 | 16,255 | 0.11 | 0.401 | 0.49 | 0.63 | 1.07 |

학습에 쓰지 않은 seed 43 데이터셋 20,000명 전체다. 실제 평균 4,791, 0원 비율 80.0%.

| 모델 | MAE | RMSE | R² | Spearman | 상위 20% 일치율 | 상위 20% 포착 가치 | 예측 평균 / 실제 평균 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 15,195 | 61,448 | -6.8 | 0.353 | 0.46 | 0.57 | 3.03 |
| BG/NBD + GG | 6,729 | 21,727 | 0.02 | 0.349 | 0.45 | 0.54 | 0.95 |
| XGBoost | 6,686 | 20,639 | 0.12 | 0.405 | 0.50 | 0.66 | 0.97 |
| **두 파트 XGBoost(기본)** | 6,600 | 20,660 | 0.12 | 0.415 | 0.50 | 0.68 | 0.96 |

- 상위 20% 일치율은 예측 상위 20%와 실제 상위 20%가 겹치는 비율, 포착 가치는 예측 상위 20%가 실제 결제액 합에서
  차지하는 비율이다.
- 기본 모델은 Validation 고객 4,000명으로 골랐다(아래 표). 두 파트 XGBoost가 RMSE도 가장 낮았고, XGBoost는 RMSE 차이가
  bootstrap 구간에서 0을 포함해 같은 수준이었지만 Spearman이 낮았다. 이 규칙은 5bbc3f3 데이터를 만들기 전에 정했다.

  | 모델 | Validation RMSE | 기본과의 차이(95% 구간) | Spearman | 예측 평균 / 실제 평균 |
  | --- | ---: | --- | ---: | ---: |
  | Baseline | 79,240 | 59,482 (35,596 ~ 86,242) | 0.351 | 3.23 |
  | BG/NBD + GG | 20,898 | 1,139 (389 ~ 1,927) | 0.349 | 0.95 |
  | XGBoost | 20,091 | 332 (-24 ~ 745), 같은 수준 | 0.411 | 0.91 |
  | **두 파트 XGBoost** | 19,759 | 0 | 0.418 | 0.90 |
- 확장 피처 38개 번들이 기본 17개 번들보다 낫다. seed 43 같은 고객으로 기본 모델끼리 비교하면(고객 단위 bootstrap
  2,000회) MAE -244(-300 ~ -187), RMSE -352(-532 ~ -179)이고 Spearman은 0.378에서 0.415로 올랐다.
- R²가 0.12 정도라 고객 한 명의 금액을 맞히는 힘은 약하다. 순위와 규모를 보는 신호로 쓴다.
- 예측 평균은 실제의 0.96(seed 43)이다. 금액 크기도 크게 어긋나지 않는다.
- MAE만 보면 BG/NBD도 비슷하지만, 고객 80%가 0원이라 MAE는 작게 예측할수록 유리하다. RMSE와 순위는 XGBoost 계열이 낫다.
- Baseline(직전 13주 결제액을 52주로 늘린 값)은 평균을 3배 넘게 크게 잡는다. 이 시뮬레이터에서는 기준 시각 직전이 활동이
  가장 많은 구간이다.

### 4주 조건부 총구매액

seed 43에서 4주 안에 구매한 고객 1,681명이다. 실제 평균 12,163.

| 후보 | MAE | RMSE | Spearman | 예측 평균 |
| --- | ---: | ---: | ---: | ---: |
| `mean_gross_4w` | 10,842 | 23,356 | – | 10,396 |
| `gamma_gamma_gross_4w` | 10,381 | 22,504 | 0.242 | 10,468 |
| **`xgboost_gross_4w`(기본)** | 9,914 | 22,340 | 0.413 | 10,482 |
| `xgboost_gamma_gross_4w` | 9,324 | 22,504 | 0.445 | 8,753 |

- 기본 모델은 seed 42 Train + Validation 구매 고객 1,357명의 5겹 교차검증 3회 반복으로 골랐다. 교차검증 RMSE는 평균
  17,570, Gamma-Gamma 17,137, XGBoost 16,927, XGBoost gamma 16,867(최저)이다. XGBoost가 최저와 1표준오차 안이고 더
  단순해서 기본이 됐다(`registry.json`의 `gross_4w.selection`).
- seed 42 Test 구매 고객 328명에서는 기본 모델 MAE 9,012, RMSE 15,648, 예측 평균 10,198(실제 10,682)이다.
- seed 43 구매 고객의 실제 평균(12,163)이 학습 구매 고객(10,378)보다 높아 기본 모델 예측 평균이 실제의 0.86이다.
  같은 시뮬레이터에서도 seed에 따라 구매자 금액 평균이 이 정도 흔들린다.
- `xgboost_gamma_gross_4w`는 순위는 가장 좋지만 평균을 낮게 잡는다(교차검증 8,349 vs 실제 10,378, seed 43 8,753 vs 12,163).
  `uplift_4w × 4주 금액`처럼 금액을 그대로 쓰는 계산에는 쓰지 않는다.

## 9. 한계

- 한 batch는 한 데이터셋이다. 기준 시각은 여럿이어도 되고(모두 서울 월요일 00:00) 시각별로 따로 예측한다. 다만
  `final_strategy` 주간 어댑터는 기준 시각이 하나인 batch만 받는다.
- 전달 번들은 장바구니 스냅숏을 쓰므로 Feature Store `as_of_at`에서만 예측한다. 다른 시각이 필요하면 기본 17개
  피처로 다시 학습한다.
- Control-only 번들은 쿠폰을 받지 않은 이력으로 학습했다. 쿠폰 발송 뒤의 시각을 `reference_week`로 직접 넘기면 발송군
  고객의 입력에 쿠폰 방문·할인이 섞여 학습 때 없던 값이 된다. 기준 시각은 배정 시각(`as_of_at`) 이전이어야 한다.
- 성능은 학습 기준 시각(2024-12-30)과 같은 시뮬레이터 데이터에서 잰 값이다. 다른 데이터셋이나 시각에서는 달라질 수 있다.
- R²가 낮다(8장). 개별 고객 금액보다 순위와 규모 신호로 쓴다.
