# CLV (Customer Lifetime Value)

시뮬레이터 데이터로 고객마다 두 값을 예측한다. 둘 다 같은 고객, 같은 기준 시각 `t0`를 쓴다.

- **52주 CLV**(`predicted_clv_12m`): `t0`부터 52주 동안의 할인 후 결제액. Baseline, BG/NBD + Gamma-Gamma, XGBoost,
  두 파트 XGBoost를 학습하고 그중 하나를 기본으로 쓴다.
- **4주 조건부 총구매액**(`predicted_gross_4w_if_purchase`): 4주 안에 구매하는 경우의 할인 전 총구매액 기댓값. 후보
  넷을 학습하고 그중 하나를 기본으로 쓴다.

> **CLV 예측을 가져다 쓰는 사람은 [api.md](api.md)부터 본다.** 전달 번들, `predict_for_strategy`, 평가 고객 규칙,
> 출력 형식, 데이터 재현, 성능이 있다. 예측 대상과 Uplift 담당과의 합의는 [model_spec.md](model_spec.md)에 있다.
>
> 기간은 52주(364일)다. `predicted_clv_12m`은 기존 계약의 열 이름이라 그대로 두었을 뿐 달력 12개월이 아니다(팀 합의).
> 전달 번들은 [`artifacts/population-104w-n20000-seed42-none-5bbc3f3`](artifacts/population-104w-n20000-seed42-none-5bbc3f3/README.md)다(최종 시뮬레이터 `main` 5bbc3f3,
> 쿠폰 미발송 seed 42 20,000명, Control-only, 확장 피처 38개).

## 파일 구성

| 파일 | 하는 일 |
| --- | --- |
| `adapter.py`, `schema.py`, `validation.py` | 시뮬레이터 출력 읽기, 열 이름 매핑, 스키마·결측·금액식·통화 검사, 원장과 주간 패널 대조 (WBS 4.1) |
| `dataset.py`, `population.py` | 기준 시각 탐색, 52주·4주 정답, 학습 모집단 정책, 고객 단위 분할 (WBS 4.2) |
| `features.py` | 예측 변수 17개 + 확장 21개 (WBS 4.3) |
| `baseline.py`, `probabilistic.py` | 평균 Baseline, BG/NBD + Gamma-Gamma (WBS 4.4) |
| `xgboost_model.py`, `gross4w.py` | XGBoost, 두 파트 XGBoost, 4주 후보와 교차검증 선택 (WBS 4.5) |
| `evaluation.py` | 지표, 상위 20% 일치율, 52주 최종 모델 선택 (WBS 4.6) |
| `pipeline.py`, `inference.py`, `bundle.py`, `api.py`, `cli.py` | 학습·평가·추론, 모델 카드·체크섬, 외부 API, 명령행 (WBS 4.7) |
| `config.py`, `configs/` | 설정(`CLVConfig`)과 미리 만든 설정 파일 |
| `scripts/` | 재학습 스크립트, 번들 패키징·비교 |
| `artifacts/` | 저장소에 넣은 학습 번들 |

## 설치

저장소 루트에서 프로젝트 공통 환경을 설치한다([README](../README.md#설치)).

```bash
python -m pip install -r requirements.txt -c requirements-lock.txt
```

- CLV가 직접 쓰는 라이브러리는 numpy, pandas 2.x, pyarrow, scipy, xgboost, PyYAML, pytest다.
- 전달 번들은 xgboost 3.4.1로 학습했다. `requirements-lock.txt`가 이 버전으로 고정한다. 학습 때보다 오래된
  xgboost는 금액을 잘못 읽을 수 있어 XGBoost 모델을 불러올 때 오류와 설치 명령을 낸다.
- pandas 3.x에서는 시뮬레이터 `fit_shopping`이 copy-on-write 때문에 실패한다. pandas 2.x를 쓴다.
- xgboost가 없으면 XGBoost 계열 모델만 `skipped`로 남기고 나머지는 학습한다.

## 실행

입력은 시뮬레이터 출력 두 가지다. `--weekly`는 `cli v4 features` 출력 디렉터리(또는 `weekly_panel.parquet`),
`--ledger`는 `cli v4 generate` 출력 디렉터리(또는 `raw.sqlite`)다. 아래 `$D`는 데이터셋 하나의 경로다
(예: `results/retrain-main/simulator-5bbc3f3/population-104w-n20000-seed42-none`).

```bash
python -m clv validate --weekly $D/features --ledger $D/dataset
python -m clv cutoffs  --weekly $D/features                        # 13 + 52주가 들어가는 기준 시각 목록
python -m clv train    --weekly $D/features --ledger $D/dataset --require-gross-4w --output results/clv
python -m clv evaluate --weekly $D/features --ledger $D/dataset --model-dir results/clv
python -m clv predict  --weekly $D/features --ledger $D/dataset --model-dir results/clv --output results/clv_predictions.csv
python -m clv strategy --features $D/features --ledger $D/dataset --model-dir results/clv --output results/clv_strategy.parquet
python -m clv info     --model-dir results/clv
python -m clv run      --weekly $D/features --ledger $D/dataset --output results/clv --predictions results/clv_predictions.csv
```

- `run`은 학습·평가·예측을 한 번에 한다.
- `predict --customers ids.txt`(한 줄에 ID 하나, 또는 `customer_id` 열이 있는 CSV)로 일부 고객만 예측한다.

- `train --cutoff`로 기준 시각, `--config`로 JSON/YAML 설정(`clv:` 절 허용)을 정한다.
- 공용 설정 파일은 [config/config.yaml](../config/config.yaml)이다([설명](../config/readme.md)). `train`, `run`에
  `--config config/config.yaml`을 주면 `clv` 섹션의 설정을 쓰고, `--weekly`를 생략하면 `data`의 `feature_dir`를,
  이때 `--ledger`도 생략하면 `dataset_dir`를 읽는다. `--weekly`를 명령행에 주면 원장은 `--ledger`로만 받는다.
- 미리 만든 설정: `configs/base_features.json`(기본 17개 피처), `configs/observed_experiment_mix.json`(배정군을 섞어
  학습한 예전 방식), `configs/complete_history_only.json`(13주를 모두 관측한 고객만 학습).
- 번들이 이미 있는 `--output`에는 쓰지 않는다. 바꾸려면 `--overwrite`.
- Python에서는 `clv.api`의 `train_clv`, `predict_clv`, `predict_for_strategy` 등을 쓴다([api.md 4장](api.md#4-api)).

## 입력과 Adapter

| CLV 이름 | 시뮬레이터 `weekly_panel` 열 |
| --- | --- |
| `customer_id` | `customer_id` |
| `week` | `reference_week`(그 주의 시작, 서울 월요일 00:00) |
| `sessions`, `purchases`, `views`, `cart_adds`, `cart_removes` | 같은 이름 |
| `gross_revenue` | `gross_revenue_minor` |
| `redemption_discount_cost` | `redemption_discount_cost_minor` |
| `coupons` | `coupons_sent` |
| `coupon_action` | `coupon_actions`(주간 발송 결정 건수) |
| `treatment` | `treatment`(0 = Control). `group`이 있으면 `"control"`과 맞아야 한다 |

- 결제액은 `paid_amount = gross_revenue - redemption_discount_cost`이고, 시뮬레이터 `net_revenue_minor`와 주마다 맞는지
  확인한다. 쿠폰 발송비(`marketing_send_cost_minor`)는 읽지 않는다.
- 금액은 원천 단위 그대로 쓰고 `currency`·`amount_unit`을 따라 넘긴다. 통화가 없으면 오류, `SOURCE_UNSPECIFIED`면 경고만 한다.
- `observed_week`가 False인 주(가입 전, 관측 밖)와 행이 없는 주는 미관측이다. 0으로 채우지 않는다.
  `partial_coverage` 주는 관측은 됐지만 완전 관측은 아니다.
- 주문 원장은 `raw.sqlite`의 `orders`를 구매 `events.event_at`과 조인해 읽고, `order_items`로 수량·상품 수·단가를 만든다.
  manifest 체크섬을 확인한다. 주간 집계에서 주문을 거꾸로 만들지 않는다.
- 배정 규약이 바뀌면 `schema.py`(`ASSIGNMENT_COLUMN`, `CONTROL_CODE`)와 `adapter.py`만 고친다.

## 기간과 정답

- 기준 시각 `t0`는 서울 월요일 00:00이다. 출력의 `reference_week`는 예측 기준 시각이고, 주간 패널의 `reference_week`(주의
  시작)와 다르다.
- 입력은 `[t0 - 13주, t0)`(확장 피처 `long_history`만 원장의 직전 52주), 52주 정답 `actual_clv_12m`은 `[t0, t0 + 52주)`의
  결제액 합이다. 52주가 모두 완전 관측일 때만 정답을 만든다.
- 4주 정답은 `[t0, t0 + 4주)`의 할인 전 총구매액(반복 주문 포함)이다. 4주가 완전 관측이고 한 번 이상 구매한 고객만
  `actual_gross_4w_if_purchase`가 있고, 구매하지 않은 고객은 0이 아니라 결측이다.
- 기본 학습 시각은 실험 기준 시각 `as_of_at`(104주 데이터에서 2024-12-30)이다. 그래야 4주 구간이 쿠폰 유효기간·Uplift
  구간과 같다. 다른 시각으로 학습하면 `registry.json`에 경고를 남긴다.
- 학습 모집단 정책은 고객을 나누기 **전에** 적용한다. 기본 `control_no_coupon`은 Control이면서 정답 구간에 쿠폰이
  발송되지 않은 고객만 쓰고, Treatment는 `unused`로 둔다. `observed_experiment_mix`는 배정과 상관없이 모두 쓴다.
- 정책 대상 중 정답이 있는 고객을 Train/Validation/Test(0.6/0.2/0.2, seed 42)로 나눈다. 52주와 4주 모델이 같은 분할을 쓴다.
- 52주 정답, 4주 구매 횟수, 4주 총구매액은 원장 합계와 고객별로 대조하고, 다르면 멈춘다.
- 시뮬레이터의 `future_revenue_12m`(달력 12개월)은 쓰지 않는다.

## 피처

기본 17개(`schema.PREDICTOR_FEATURES`, 모두 float64):

- 필수: `purchase_count_4w/13w`, `session_count_4w/13w`, `net_spend_4w/13w`, `weeks_since_last_purchase`
- 권장: `purchase_active_weeks_13w`, `zero_purchase_streak`, `purchase_trend`, `spend_trend`, `purchase_per_session_13w`,
  `weeks_since_last_session`, `session_active_weeks_13w`, `session_trend`
- 보조: `avg_paid_per_purchase_13w`, `coupon_sent_13w`

확장 21개(`schema.FEATURE_GROUPS`, 기본 설정 `feature_set: extended`로 모두 38개):

| 묶음 | 피처 | 입력 |
| --- | --- | --- |
| `activity` | `views_4w/13w`, `cart_adds_4w/13w`, `cart_removes_4w/13w`, `net_cart_13w` | 주간 패널 |
| `cart_state` | `cart_qty_current`, `cart_sku_current`, `cart_gross_value_current` | `feature_store.parquet`의 `as_of_at == t0` 스냅숏 |
| `basket` | `purchased_qty_4w/13w`, `mean_basket_qty_4w/13w`, `unique_products_4w/13w`, `mean_unit_price_13w` | 원장 `order_items` |
| `long_history` | `purchase_count_52w`, `avg_gross_per_purchase_52w`, `mean_unit_price_52w`, `mean_basket_qty_52w` | 원장 `orders`, `order_items`(직전 52주) |

- 관측된 주만 더한다. 관측됐는데 활동이 없으면 0, 분모가 0인 비율·평균은 NaN이다(XGBoost가 결측 분기로 처리).
- `weeks_since_last_*`는 직전 주 활동이면 1, 13주 안에 활동이 없으면 14다. `zero_purchase_streak`은 최근부터 이어진 관측
  무구매 주 수다. 추세는 최근 4주 주당 평균에서 이전 9주 주당 평균을 뺀 값이다.
- 고객 ID, 절대 주차, 정답, 실험 배정·사후 결과, `t0` 이후 기록은 쓰지 않는다(`schema.check_predictors`가 막는다).
- `cart_state`는 Feature Store 시각에서만 알 수 있어 다른 `t0`에서는 만들지 않는다.
- 입력이 없는 묶음은 빼고 학습하고 `registry.json`의 `skipped_feature_groups`에 남긴다. 예측할 때 번들이 학습한 피처의
  입력이 없으면 멈춘다.
- 이 네 묶음을 고른 근거: 시뮬레이터 세 버전(`d1992c4`, `5ed518a`, `4587ea9`)에서 seed 42 교차검증으로 묶음 조합을 비교하고
  seed 43으로 확인했다. 세션 길이·방문 간격·리뷰 묶음은 세 번 모두 나아지지 않아 뺐다. 최종 시뮬레이터에서 확장 번들과
  기본 17개 번들을 비교한 결과는 [api.md 8장](api.md#8-성능)에 있다.

## 모델

- **Baseline**: `(net_spend_13w / 13) × 52`. 이력이 일부만 있는 고객은 관측 주 수로 나눈다.
- **BG/NBD + Gamma-Gamma**: Train 고객의 주문 원장으로 적합한다. 거래 단위는 서울 날짜 기준 하루치 주문 묶음, 시간
  단위는 주다. 보정 기간은 다른 모델의 입력 구간과 같은 13주다(`calibration="feature_window"`).
  - 두 최적화가 수렴하지 않거나 모수가 양수가 아니거나 `q ≤ 1`이거나 수치 오류 고객이 1%를 넘으면 `rejected`로 남기고
    선택에서 뺀다. `a + b > 1000`, |corr(빈도, 금액)| > 0.3, 반복 구매 고객 30명 미만은 경고만 한다
    (`registry.json`의 `model_details.bgnbd_gg`).
  - 보정 기간에 구매가 없는 고객은 0(`no_purchase_fallback="zero"`)이고, 반복 구매가 없는 고객은 Gamma-Gamma 모집단
    평균을 받는다.
  - 벌점 0, 0.001, 0.01, 0.1로 다시 적합한 민감도 표를 `reports/bgnbd_sensitivity.csv`에 남긴다(보고용).
  - Lifetimes 0.11.3과 모수·기대 구매 수가 2% 안에서 맞는지 테스트한다(설치된 경우).
- **XGBoost**: `objective`(squarederror, tweedie), `max_depth`, `min_child_weight`를 Validation RMSE로 고르고 조기 종료로
  트리 수를 정한 뒤 Train으로 다시 학습한다. seed와 `n_jobs=1`을 고정해 같은 입력이면 같은 예측이 나온다. 음수 예측은 0으로 자른다.
- **두 파트 XGBoost**(`xgboost_two_part`): 52주 안에 구매할 확률 × 구매하는 경우의 결제액 기댓값. 1파트는 학습 고객 전체로
  구매 여부를 분류하고(Validation 로그 손실로 선택), 2파트는 구매한 학습 고객만으로 금액을 회귀한다.
- **52주 최종 모델**(`final_model="auto"`): Validation 고객만으로 고른다. Test는 보고에만 쓴다.
  1. Validation RMSE가 가장 낮은 모델을 기준으로 삼는다.
  2. 다른 모델과의 RMSE 차이를 같은 고객을 다시 뽑는 bootstrap(2,000회, `final_tie_bootstrap`)으로 계산한다. 95% 구간에
     0이 들어가면 기준 모델과 같은 수준으로 본다.
  3. 같은 수준인 모델 중 Validation Spearman이 가장 높은 모델을 고른다(같으면 RMSE가 낮은 쪽).
  - 금액 오차는 RMSE로 본다. 최종 전략의 우선순위 점수(`priority_score = uplift × predicted_clv_12m`)가 CLV 금액을
    그대로 곱해 쓰기 때문이다. Spearman은 RMSE로 우열이 갈리지 않는 모델 사이에서만 본다. 그래야 표본이 달라져도 같은
    모델이 뽑히고, 순위로 정하는 상위 20% 구분과도 맞는다.
  - Validation 고객이 1,000명보다 적으면 2·3단계를 건너뛰고 RMSE가 가장 낮은 모델을 고른다. 표본이 작으면 구간이
    넓어져, 300명 표본에서는 오차가 10% 큰 BG/NBD까지 같은 수준으로 잡혔다.
  - 4주 모델의 1-표준오차 규칙은 같은 수준이면 단순한 후보를 고르는데, 여기서는 Spearman이 높은 모델을 고른다. 4주
    쪽은 잡음 수준의 차이라면 단순한 후보를 쓰려는 것이고, 여기는 표본이 바뀌어도 같은 모델이 뽑히게 하려는 것이라
    기준이 다르다.
  - 선택 표(모델별 Validation RMSE, 기준과의 차이와 95% 구간, Spearman, 예측 평균/실제 평균)는 `registry.json`의
    `final_selection`에 있다. `final_tie_bootstrap: 0`이면 RMSE 최저만 본다. 이 설정 전에 만든 번들은 모두 그렇게 골랐다.
- **4주 후보 넷**: Control 중 4주 안에 구매한 고객으로 학습한다. 52주 모델과 따로 학습하고 52주 값을 잘라 쓰지 않는다.
  - `mean_gross_4w`(Train 구매 고객 평균), `gamma_gamma_gross_4w`(원장 필요), `xgboost_gross_4w`(제곱오차),
    `xgboost_gamma_gross_4w`(gamma 손실, 금액 0인 구매 고객이 있으면 `skipped`).
  - 기본 모델은 Train + Validation 구매 고객의 5겹 교차검증 3회 반복과 1-표준오차 규칙으로 고른다. 최선과 잡음 수준으로
    차이 나는 후보 중 가장 단순한 것이다([model_spec.md 3장](model_spec.md#3-4주-조건부-총구매액)).
  - 학습 구매 고객이 20명보다 적으면 4주 후보 모두 `failed`로 남기고 52주 모델은 저장한다. `--require-gross-4w`를 주면
    이때 아무것도 저장하지 않는다. `observed_experiment_mix`에서는 학습하지 않는다(`skipped`).

## 평가

- 52주: 모든 모델을 같은 Test 고객, 같은 정답으로 평가한다(`reports/evaluation.json`). MAE, RMSE, 편향, 총액, R²,
  Spearman, 분위수, 10분위표(`deciles_test.csv`), Top-20(`top20_test.csv`), 상위 20% 일치율과 포착 가치 비율, Baseline 대비
  비율을 낸다. 13주 이력 완전/미완전 고객을 따로 본 결과는 `by_history`에 있다.
- 4주: Control Validation·Test 중 실제로 구매한 고객으로 후보마다 MAE, RMSE, 실제·예측 평균, bootstrap 95% 구간을 낸다.
- 배정군 진단(`gross_4w.assignment_diagnostic`): 쿠폰을 보낸 데이터에서 Treatment와 Control의 구매자당 4주 총구매액을
  비교한다. `uplift_4w × 4주 금액` 결합식의 가정을 확인하는 용도이고, Treatment는 여기에만 쓴다.
- 학습에 쓰지 않은 데이터셋(seed 43) 평가는 `python -m clv evaluate --population all`과 `scripts/compare_bundles.py`로 한다.

## 출력

- 예측 CSV(`python -m clv predict`)와 전략 batch의 열은 [api.md 5장](api.md#5-출력-형식)에 있다. 상위 20%는
  `ceil(0.2 × N)`명이고 동점은 `customer_id` 오름차순이다.
- 학습 번들: `model_card.json`, `registry.json`, `splits.csv`, `models/`(52주 4종, 4주 후보 4종), `reports/`
  (`validation.json`, `eligible_cutoffs.csv`, `evaluation.json`, `bgnbd_sensitivity.csv`, `deciles_test.csv`, `top20_test.csv`,
  `labelled_predictions.csv`, `gross_4w_labelled_predictions.csv`). `artifacts/`에 넣는 번들은 체크섬 대상 파일과 평가
  보고서만 담는다([api.md 6장](api.md#6-번들-구조와-버전)).

## 시뮬레이터가 바뀌었을 때

```bash
PYTHON=python clv/scripts/retrain_on_simulator.sh <시뮬레이터 checkout>/simulator results/retrain-main
```

seed 42·43 데이터 생성과 검증, 확장·기본 번들 학습, seed 43 평가와 비교, `artifacts/population-104w-n20000-seed42-none-<시뮬레이터 커밋>`
패키징까지 한 번에 한다. tmux에서 돌리고, 끊기면 다시 실행해 이어 간다. 같은 이름의 번들이 있으면 덮어쓰지 않고
시작할 때 멈춘다. 이미 패키징된 커밋으로 다시 돌릴 때는 `PACKAGE=0`을 붙여 패키징을 건너뛴다. 시뮬레이터는 `main`
5bbc3f3으로 확정했다.

새 번들을 전달 번들로 바꾸려면 `bundle.py`의 `HANDOFF_BUNDLE`, 그 이름과 기본 모델을 확인하는 테스트
(`test_control_gross.py`, `test_simulator_integration.py`), 새 번들과 이전 번들 README의 상태 줄, 세 문서의 번들 이름과
수치를 함께 고친다.

## 테스트

```bash
python -m pytest clv/tests -q
```

- 작은 합성 Fixture로 계약·계산을 확인하고, `test_simulator_integration.py`는 저장소의 시뮬레이터로 60명 데이터를 만들어
  생성 → `raw.sqlite` → `features` → 학습·추론 전 과정을 돌린다. 표본이 작아 형식·금액·관측 계약만 확인하며 성능 근거가
  아니다.
- `test_control_gross.py`는 Control-only 분할(Treatment 금액을 바꿔도 모델 파일이 같음), 4주 정답과 모델, 이전 번들의
  호환성과 예측값 회귀를 확인한다.

## 협의·주의 사항

- 출력 열 `is_high_value_customer`와 `reference_week`(예측 기준 시각)는 CLV 쪽에서 붙인 이름이다. 전략·대시보드 담당과
  아직 맞추지 않았다.
- 금액은 원천 단위다. KRW 환산과 원화 예산과의 정합성은 팀 결정으로 CLV 범위 밖이다(예산 최적화 통합 단계에서 다룬다).
- `simulator.yaml`(원천 고객별 프로필, `data/models` 필요)로 만든 데이터에서는 돌려 보지 않았다.
- BG/NBD의 `a`, `b`는 표본에 따라 크게 흔들리지만 `a/(a+b)`는 안정적이다. 벌점을 바꿔도 Validation 예측 순위는 거의 같다.
- 예전 기록: 처음 기본값을 정할 때(24개월, 5,000명)는 정답이 있는 고객 전체로 학습한 쪽이 13주 완전 이력 고객만 학습한
  쪽보다 두 이력 구간 모두에서 MAE가 낮아 `require_complete_history=False`를 기본으로 했다.
