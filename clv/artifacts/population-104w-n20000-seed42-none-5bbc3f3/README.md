# 전달 번들 `population-104w-n20000-seed42-none-5bbc3f3`

이 문서는 `clv/scripts/package_bundle.py`가 만들었다. 수치는 `model_card.json`, `registry.json`, `reports/verification/`에서 그대로 옮긴 것이고, 해석과 전달 여부는 사람이 따로 적는다.

**상태: 전달 번들.** `clv.api.HANDOFF_BUNDLE`이 이 디렉터리다. 최종 시뮬레이터(`main` 5bbc3f3)로 학습했다.

```python
from clv.api import predict_for_strategy
result = predict_for_strategy(FEATURES, ledger=DATASET, model_dir="clv/artifacts/population-104w-n20000-seed42-none-5bbc3f3",
                              require_gross_4w=True, require_control_only=True)
```

## 데이터

시뮬레이터 커밋 `5bbc3f3`의 실행이다.

| 용도 | 실행 | 검증 | `raw_database_sha256` | `dataset_id` |
|---|---|---|---|---|
| 학습 | `population-104w-n20000-seed42-none` | 통과 | `e66b7631a836121100d3d69b215e7e8e36cb5ddaec7858612d70f8e682d503c8` | `cosmetics-source-v15-six-event-checkout-items-tianchi-joint-timing-population-irl-canonical-persistent-spending-gmm-return-full-104w-seed42-n20000-041df107d87b563b-completion-8de9e6bc8e8f25c12b46949b2687a7d5fdda92be6c183a407adfa899baac059d` |
| 평가 | `population-104w-n20000-seed43-none` | 통과 | `076efe22e896e122ebb8a3b8cd1df7d5b73c1af7a6458461c52f6718f7d7876e` | `cosmetics-source-v15-six-event-checkout-items-tianchi-joint-timing-population-irl-canonical-persistent-spending-gmm-return-full-104w-seed43-n20000-22d34d78775969f4-completion-acddea6aee542b857061c3f27496145e5c911477e72135f94f9b986003389284` |

## 학습

- 학습 코드 clv 0.5.0, 커밋 `c3ef1b7`(clv 미커밋 변경 없음), 번들 형식 3
- 기준 시각 t0 = 2024-12-30T00:00:00+09:00, 학습 정책 `control_no_coupon`
- 예측 변수 38개(`feature_set: extended`), 빠진 묶음: 없음
- 고객 분할 Train 12,000명, Validation 4,000명, Test 4,000명
- 52주 최종 모델 `xgboost_two_part`(Validation RMSE가 가장 낮은 모델과 고객 단위 bootstrap 2,000회로 구분되지 않는 모델 중 Validation Spearman 최고, `registry.json`의 `final_selection`)
- 환경 python 3.12.3, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, xgboost 3.4.1, pyarrow 26.0.1

## 52주 평가(학습에 쓰지 않은 데이터, 전체 고객)

고객 20,000명, 정답 평균 4,791, 정답 0원 비율 80.0%.

| 번들 | 모델 | RMSE | MAE | Spearman | 예측 평균 / 실제 평균 |
|---|---|---|---|---|---|
| 이 번들 | `baseline` | 61,448 | 15,195 | 0.353 | 3.03 |
| 이 번들 | `bgnbd_gg` | 21,727 | 6,729 | 0.349 | 0.95 |
| 이 번들 | `xgboost` | 20,639 | 6,686 | 0.405 | 0.97 |
| 이 번들 | `xgboost_two_part` | 20,660 | 6,600 | 0.415 | 0.96 |
| 기본 피처 번들 | `baseline` | 61,448 | 15,195 | 0.353 | 3.03 |
| 기본 피처 번들 | `bgnbd_gg` | 21,727 | 6,729 | 0.349 | 0.95 |
| 기본 피처 번들 | `xgboost` | 21,057 | 6,905 | 0.372 | 0.96 |
| 기본 피처 번들 | `xgboost_two_part` | 21,012 | 6,844 | 0.378 | 0.95 |

## 기본 피처 번들과 비교(같은 고객, 고객 단위 bootstrap 95% 구간)

음수면 이 번들의 오차가 작다. `new` = 이 번들, `old` = 기본 피처 번들.

| 비교 | MAE 차이 | 95% 구간 | RMSE 차이 | 95% 구간 |
|---|---|---|---|---|
| `new:xgboost_two_part - old:xgboost_two_part` | -244 | [-300, -187] | -352 | [-532, -179] |
| `new:baseline - old:baseline` | 0 | [0, 0] | 0 | [0, 0] |
| `new:bgnbd_gg - old:bgnbd_gg` | 0 | [0, 0] | 0 | [0, 0] |
| `new:xgboost - old:xgboost` | -220 | [-271, -167] | -418 | [-582, -262] |

## 52주 최종 모델 선택(Validation 고객)

Validation 4,000명. RMSE가 가장 낮은 모델(`xgboost_two_part`)과의 차이를 고객 단위 bootstrap 2,000회로 계산해 95% 구간에 0이 들어가면 같은 수준으로 본다. RMSE가 가장 낮은 모델이 같은 수준인 모델 가운데 Spearman도 가장 높아 그대로 골랐다(`registry.json`의 `final_selection`).

| 모델 | Validation RMSE | 차이 | 95% 구간 | 같은 수준 | Spearman | 예측 평균 / 실제 평균 | 선택 |
|---|---|---|---|---|---|---|---|
| `baseline` | 79,240 | 59,482 | [35,596, 86,242] | 아니오 | 0.351 | 3.23 |  |
| `bgnbd_gg` | 20,898 | 1,139 | [389, 1,927] | 아니오 | 0.349 | 0.95 |  |
| `xgboost` | 20,091 | 332 | [-24, 745] | 예 | 0.411 | 0.91 |  |
| `xgboost_two_part` | 19,759 | 0 | [0, 0] | 예 | 0.418 | 0.90 | 기본 |

## 4주 조건부 총구매액 기본 모델

기본 모델은 `xgboost_gross_4w`다. Train + Validation 구매 고객 1,357명으로 고객 단위 5겹 교차검증을 3번 반복하고 1-표준오차 규칙으로 골랐다(`registry.json`의 `gross_4w.selection`). 다른 후보를 쓰려면 `gross_4w_model=`에 이름을 준다.

| 후보(단순한 순서) | 교차검증 RMSE | 최선과의 MSE 차이 | 차이의 표준오차 | 1-SE 안 | 선택 |
|---|---|---|---|---|---|
| `mean_gross_4w` | 17,570 | 24,213,765 | 4,280,646 | 아니오 |  |
| `gamma_gamma_gross_4w` | 17,137 | 9,168,057 | 4,798,511 | 아니오 |  |
| `xgboost_gross_4w` | 16,927 | 2,012,301 | 4,032,919 | 예 | 기본 |
| `xgboost_gamma_gross_4w` | 16,867 | 0 | 0 | 예 |  |

학습에 쓰지 않은 데이터의 4주 구매 고객 1,681명에서 기본 모델 MAE 9,914, RMSE 22,340, Spearman 0.413.

## 파일

- 체크섬 대상 15개(`model_card.json`의 `files_sha256`), `model_card.json`, `reports/evaluation.json`(학습 데이터 Validation·Test 평가)
- `reports/verification/`: 학습에 쓰지 않은 데이터 평가·비교와 데이터 출처
- 패키징할 때 체크섬 대조와 52주·4주 모든 모델 로드를 확인했다.
