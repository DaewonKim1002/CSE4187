# CLV 파이프라인

CLV 모듈이 시뮬레이터 출력에서 예측값을 만들어 최종 전략(`final_strategy`)에 넘기기까지의 흐름이다. 그림의 인원과
모델 이름은 전달 번들 [`artifacts/population-104w-n20000-seed42-none-5bbc3f3`](artifacts/population-104w-n20000-seed42-none-5bbc3f3/README.md)
기준이다. 사용법은 [api.md](api.md), 모델 비교와 선택 근거는 [model_comparison.md](model_comparison.md)에 있다.

CLV는 고객마다 두 값을 낸다.

- **52주 CLV**(`predicted_clv_12m`): 쿠폰을 보내지 않았을 때 기준 시각 `t0`부터 52주 동안의 결제액(할인 후).
- **4주 조건부 총구매액**(`predicted_gross_4w_if_purchase`): 쿠폰을 보내지 않았을 때 `t0`부터 4주 안에 구매하는
  경우의 할인 전 총구매액 기댓값.

두 값은 입력 준비와 고객 분할까지 같은 과정을 거치고, 모델 학습과 선택은 따로 한다.

## 1. 전체 흐름

```mermaid
flowchart TD
    SIM["시뮬레이터 출력<br/>dataset/raw.sqlite: 주문, 주문 상품<br/>features/: weekly_panel, feature_store"]
    IN["입력 읽기와 검증<br/>adapter.py, validation.py<br/>manifest 체크섬, 금액 단위, 주 경계"]
    DS["기준 시각 t0의 고객 표<br/>dataset.py, features.py<br/>예측 변수 38개와 52주, 4주 정답"]
    POP["학습 모집단 control_no_coupon<br/>population.py<br/>쿠폰이 발송되지 않은 Control 20,000명"]
    SPLIT["고객 단위 분할 60:20:20<br/>Train 12,000 / Validation 4,000 / Test 4,000"]
    M52["52주 모델 4종 학습<br/>Validation으로 기본 모델 선택"]
    M4["4주 후보 4종 학습<br/>교차검증으로 기본 후보 선택"]
    BUNDLE["번들 저장<br/>models, registry.json, splits.csv<br/>model_card.json 파일 체크섬"]
    INF["추론 predict_for_strategy<br/>inference.py"]
    FS["final_strategy<br/>52주 batch와 4주 batch"]
    SIM --> IN --> DS --> POP --> SPLIT
    SPLIT --> M52 --> BUNDLE
    SPLIT --> M4 --> BUNDLE
    BUNDLE --> INF --> FS
```

| 단계 | 하는 일 | 코드 |
| --- | --- | --- |
| 입력 읽기 | 주간 패널, Feature Store, 주문 원장을 CLV 이름으로 바꾸고 manifest 체크섬, 단위, 서울 월요일 주 경계를 확인한다 | `adapter.py`, `validation.py` |
| 고객 표 | `t0` 직전 13주에 관측 주가 하나라도 있는 고객마다 예측 변수와 정답을 만든다. 정답은 주문 원장 합계와 고객별로 대조하고, 다르면 멈춘다 | `dataset.build_dataset`, `features.build_features` |
| 학습 모집단 | `treatment == 0`이고 52주 정답 구간에 쿠폰이 발송되지 않은 고객만 학습, 선택, 평가에 쓴다 | `population.policy_mask` |
| 분할 | 고객 단위로 한 번 나누고 52주와 4주가 같은 분할을 쓴다 | `dataset.split_customers` |
| 학습과 선택 | 2장, 3장 | `pipeline.train` |
| 번들 | 모델 파일, `registry.json`(설정, 선택 표, 지표), `splits.csv`(고객별 역할)를 저장하고 그 체크섬을 `model_card.json`에 남긴다. 평가 보고서는 `reports/` | `pipeline.train`, `bundle.write_model_card` |
| 추론 | 4장 | `inference.CLVModel.predict_for_strategy` |

### 기간

```text
t0-52w             t0-13w                t0     t0+4w                        t0+52w
  |-------------------|-------------------|-------|-----------------------------|
  [================== A ==================]
                      [======== B ========]
                                          ^ C
                                          [== D ==]
                                          [================= E =================]
```

- A: 원장 직전 52주(`long_history`), B: 주간 패널과 원장 주문 상품 13주(`base`, `activity`, `basket`),
  C: 장바구니 스냅숏(`cart_state`, `as_of_at = t0`), D: 4주 정답, E: 52주 정답.
- `t0`는 Feature Store의 `as_of_at`이고 서울 월요일 00:00이다(전달 번들은 2024-12-30).
- 예측 변수는 `t0` 이전 자료만 쓴다. 정답은 `t0` 이후 구간에서 따로 계산하므로 정답이 입력으로 새지 않는다.
- 예측 변수 38개는 다섯 묶음이다.

| 묶음 | 개수 | 입력 | 예 |
| --- | ---: | --- | --- |
| base | 17 | 주간 패널 13주 | 4·13주 구매 수, 세션 수, 결제액, 마지막 구매 뒤 지난 주 수, 추세 |
| activity | 7 | 주간 패널 13주 | 4·13주 조회 수, 장바구니 담기·빼기 |
| cart_state | 3 | Feature Store 스냅숏 | `t0` 시각 장바구니 수량, 상품 수, 금액 |
| basket | 7 | 원장 주문 상품 13주 | 구매 수량, 주문당 수량, 상품 종류 수, 평균 단가 |
| long_history | 4 | 원장 직전 52주 | 구매 횟수, 주문당 총구매액, 평균 단가, 주문당 수량 |

## 2. 52주 CLV

```mermaid
flowchart TD
    D["학습 모집단 20,000명<br/>정답 actual_clv_12m: t0부터 52주 결제액"]
    D --> B0["Baseline<br/>직전 13주 결제액 / 13 x 52"]
    D --> B1["BG/NBD + Gamma-Gamma<br/>Train 고객의 주문 원장으로 적합<br/>보정 기간은 입력 구간과 같은 13주<br/>13주 안 구매가 없으면 0"]
    D --> B2["XGBoost 회귀<br/>Train으로 학습, Validation RMSE로 설정 선택<br/>트리 수는 조기 종료로 결정"]
    D --> B3["두 파트 XGBoost<br/>52주 안 구매 확률: Train 12,000명 분류<br/>구매 시 결제액: Train 구매 고객 2,358명 회귀<br/>예측 = 확률 x 결제액"]
    B0 & B1 & B2 & B3 --> S["기본 모델 선택, Validation 4,000명<br/>1. RMSE가 가장 낮은 모델을 기준으로<br/>2. 기준과의 RMSE 차이를 고객 bootstrap 2,000회로 계산<br/>구간에 0이 있으면 같은 수준<br/>3. 같은 수준 중 Spearman 최고"]
    S --> R["기본 모델: xgboost_two_part<br/>Test 4,000명은 보고에만 사용"]
```

- 네 모델을 Train으로 적합하고(Baseline은 적합할 모수가 없다), XGBoost 계열만 Validation으로 설정과 트리 수를 고른다.
  네 모델을 모두 번들에 저장하고 기본 모델은 `registry.json`의 `final_model`에 적는다.
- 모든 모델을 같은 고객, 같은 정답으로 평가한다(`reports/evaluation.json`).
- Validation 고객이 1,000명보다 적으면 2, 3단계 없이 RMSE 최저 모델을 쓴다.
- 이번 번들은 두 파트 XGBoost가 RMSE도 가장 낮고 Spearman도 가장 높아 그대로 골랐다. XGBoost는 RMSE가 같은 수준이었지만 Spearman이 낮았다. 수치는 [model_comparison.md 2장](model_comparison.md#2-52주-clv).

## 3. 4주 조건부 총구매액

```mermaid
flowchart TD
    D["학습 모집단 중 4주 안에 1번 이상 구매한 고객<br/>Train 1,015 / Validation 342 / Test 328<br/>정답: t0부터 4주 할인 전 총구매액"]
    D --> C0["mean_gross_4w<br/>Train 구매 고객 평균"]
    D --> C1["gamma_gamma_gross_4w<br/>Train 고객 원장으로 Gamma-Gamma 적합<br/>Train 구매 고객 4주 금액으로 배율 보정"]
    D --> C2["xgboost_gross_4w<br/>제곱오차 XGBoost"]
    D --> C3["xgboost_gamma_gross_4w<br/>gamma 손실 XGBoost"]
    C0 & C1 & C2 & C3 --> CV["기본 후보 선택<br/>Train + Validation 구매 고객 1,357명<br/>고객 단위 5겹 교차검증 3회 반복<br/>최선 후보와 1 표준오차 안이면서 가장 단순한 후보"]
    CV --> R["기본 후보: xgboost_gross_4w<br/>Test 구매 고객 328명은 보고에만 사용"]
```

- 후보는 Train 구매 고객으로 학습한다. XGBoost 후보는 Validation 구매 고객으로 설정과 트리 수를 고른다.
- 교차검증은 기본 후보를 고를 때만 쓰고, 저장하는 모델은 Train으로 학습한 모델이다.
- 후보의 단순한 순서는 평균, Gamma-Gamma, XGBoost, XGBoost gamma다. 두 XGBoost는 손실만 다르므로 이 둘의 순서는
  미리 정한 약속이다.
- 52주 모델의 정답이나 금액 파트를 잘라 쓰지 않는다. 4주 정답으로 따로 학습한다.
- 예측은 구매 여부와 상관없이 모든 고객에게 낸다. "구매하는 경우"의 금액이라 구매 확률은 곱하지 않는다. 쿠폰으로
  달라지는 4주 구매 확률(`p1 - p0`)은 Uplift 모델이 낸다.

## 4. 추론과 전달

```mermaid
flowchart TD
    A["번들 불러오기<br/>model_card.json의 파일 체크섬 대조<br/>require_control_only면 Control-only 번들인지 확인"]
    B["입력 확인<br/>Feature Store와 주간 패널의 dataset_id 일치<br/>세 입력의 raw SQLite 체크섬 일치<br/>manifest 체크섬, 금액 단위, as_of_at이 서울 월요일 00:00"]
    C["학습 고객 확인<br/>학습 데이터셋: raw 체크섬이나 dataset_id가 같으면 splits.csv 역할 사용<br/>train, validation 고객이 있으면 중단<br/>같은 seed와 시뮬레이터 코드로 다시 만든 데이터도 중단"]
    E["예측<br/>52주: 기본 모델 xgboost_two_part<br/>4주: 기본 후보 xgboost_gross_4w"]
    F["StrategyPredictions<br/>frame, metadata: 52주 batch<br/>gross_4w, gross_4w_metadata: 같은 행의 4주 batch<br/>producer_metadata, audit"]
    A --> B --> C --> E --> F
```

- Feature Store의 모든 `(dataset_id, customer_id, as_of_at)` 행을 같은 순서로 한 번씩 예측한다. 빠지는 고객이나 0으로
  채운 값은 없다.
- raw SQLite 체크섬을 하나도 대조하지 못하면 멈추지 않고 경고를 남긴다. 멈추는 경우와 경고만 하는 경우의 전체 목록은
  [api.md 4장](api.md#4-api)에 있다.
- `final_strategy/weekly_prediction_adapter.py`가 `require_control_only=True`로 이 함수를 부른다.

### 최종 전략에서 쓰이는 곳

`final_strategy`(main 8c6a987 기준)는 두 batch를 `(dataset_id, customer_id, as_of_at)` 키로 결합해 다음과 같이 쓴다.

```mermaid
flowchart LR
    C52["52주 CLV<br/>predicted_clv_12m"]
    G4["4주 조건부 총구매액<br/>predicted_gross_4w_if_purchase"]
    U["Uplift<br/>uplift_score = p1 - p0"]
    SEG["고가치 구분<br/>업무 세그먼트: CLV가 high_value_threshold 이상<br/>내부 분류: 기준 시각별 CLV 상위 20%"]
    PRI["우선순위 점수<br/>uplift x CLV"]
    REV["기대 증분 매출<br/>uplift x 4주 금액"]
    NET["기대 순가치<br/>증분 매출 - 쿠폰 비용"]
    C52 --> SEG
    C52 --> PRI
    U --> PRI
    U --> REV
    G4 --> REV --> NET
```

- 52주 CLV는 고가치 구분과 우선순위에 쓰인다.
  - 업무 세그먼트(`pipeline.build_decisions`): CLV가 `high_value_threshold` 이상이면 고가치다.
  - 내부 분류와 profile gate(`segmentation.py`): 기준 시각별 CLV 상위 `ceil(20%)`명이 고가치다.
  - 우선순위 점수: `build_decisions`는 `max(uplift, 0) × CLV`, 예산 배분의 기존 목적식은 `uplift × CLV`다.
- 4주 금액은 기대 증분 매출 `uplift × predicted_gross_4w_if_purchase`와 기대 순가치(증분 매출 − 발송비 − 기대 할인액)에
  쓰인다. `build_decisions`는 순가치가 0보다 큰 고객만 후보로 두고, 그 안에서 우선순위 점수 순으로 예산을 채운다.
- 예산 배분 목적식은 두 가지다. 기존 목적식(`uplift_x_clv_52w_v1`, 지정하지 않으면 이것)은 `uplift × CLV`를 쓰고,
  공식 실험(Run Spec schema 2)의 4주 순가치 목적식(`expected_net_value_4w_v1`)은 적격 고객의 양수 기대 순가치 합을
  최대화한다. 자세한 내용은 [final_strategy/readme.md](../final_strategy/readme.md#공식-실험의-4주-예상-순가치)와
  [docs/run_spec.md](../docs/run_spec.md)에 있다.
