# 이전 전달 번들 `population-104w-n20000-seed42-none-37cc4f0`

`clv/scripts/package_bundle.py`가 만든 문서다. 수치는 `model_card.json`, `registry.json`, `reports/verification/`에서 그대로 옮겼다. 해석과 전달 여부는 사람이 판단해 덧붙인다.

**상태: 이전 전달 번들.** 시뮬레이터 37cc4f0 데이터로 학습했다. 지금 전달 번들은 최종 시뮬레이터로 학습한 `artifacts/population-104w-n20000-seed42-none-5bbc3f3`이다. 이 번들은 호환 확인용으로 남겨 둔다.

```python
from clv.api import predict_for_strategy
result = predict_for_strategy(FEATURES, ledger=DATASET, model_dir="clv/artifacts/population-104w-n20000-seed42-none-37cc4f0",
                              require_gross_4w=True, require_control_only=True)
```

## 데이터

시뮬레이터 커밋 `37cc4f0`의 실행이다.

| 용도 | 실행 | 검증 | `raw_database_sha256` | `dataset_id` |
|---|---|---|---|---|
| 학습 | `population-104w-n20000-seed42-none` | True | `bc70b2794cf736cc78a3f13a56e297b9a9612b3fe48bf8eff377024fa93ff2cc` | `cosmetics-source-v15-six-event-checkout-tianchi-joint-timing-population-irl-canonical-persistent-spending-gmm-return-full-104w-seed42-n20000-5f2cbd6cf275e166-completion-b11992ebfdb011df4f88d7b19c88dfeea1cf98e985eff9ba497ffa737cdd0e1f` |
| 평가 | `population-104w-n20000-seed43-none` | True | `93d5077d167fbf73fa78e6b1e05614740d25977c0fb7f3d8ac88ae03bbb1ab2e` | `cosmetics-source-v15-six-event-checkout-tianchi-joint-timing-population-irl-canonical-persistent-spending-gmm-return-full-104w-seed43-n20000-1d77097f627b4d38-completion-ec491a5a9ad77380e423c9690946a325d7064bf9cb875cd219a3c52a36a2cdf0` |

## 학습

- 학습 코드 clv 0.4.0, 커밋 `f136cc3`(clv 미커밋 변경 False), 번들 형식 3
- 기준시점 t0 = 2024-12-30T00:00:00+09:00, 학습 정책 `control_no_coupon`
- 예측 변수 38개(`feature_set: extended`), 빠진 묶음: 없음
- 고객 분할 Train 12,000명, Validation 4,000명, Test 4,000명
- 52주 최종 모델 `xgboost`(Validation RMSE 기준)
- 환경 python 3.12.3, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, xgboost 3.4.1, pyarrow 26.0.1

## 52주 평가(학습에 쓰지 않은 데이터, 전체 고객)

고객 20,000명, 정답 평균 1,694, 정답 0원 비율 84.7%.

| 번들 | 모델 | RMSE | MAE | Spearman |
|---|---|---|---|---|
| 이 번들 | `baseline` | 34,164 | 8,126 | 0.191 |
| 이 번들 | `bgnbd_gg` | 9,804 | 2,445 | 0.191 |
| 이 번들 | `xgboost` | 9,350 | 2,508 | 0.242 |
| 이 번들 | `xgboost_two_part` | 9,313 | 2,606 | 0.255 |
| 기본 피처 번들 | `baseline` | 34,164 | 8,126 | 0.191 |
| 기본 피처 번들 | `bgnbd_gg` | 9,804 | 2,445 | 0.191 |
| 기본 피처 번들 | `xgboost` | 9,445 | 2,633 | 0.197 |
| 기본 피처 번들 | `xgboost_two_part` | 9,466 | 2,661 | 0.205 |

## 기본 피처 번들과 비교(같은 고객, 고객 단위 bootstrap 95% 구간)

음수면 이 번들의 오차가 작다. `new` = 이 번들, `old` = 기본 피처 번들.

| 비교 | MAE 차이 | 95% 구간 | RMSE 차이 | 95% 구간 |
|---|---|---|---|---|
| `new:xgboost - old:xgboost_two_part` | -154 | [-166, -141] | -115 | [-149, -80] |
| `new:baseline - old:baseline` | 0 | [0, 0] | 0 | [0, 0] |
| `new:bgnbd_gg - old:bgnbd_gg` | 0 | [0, 0] | 0 | [0, 0] |
| `new:xgboost - old:xgboost` | -125 | [-137, -114] | -94 | [-135, -47] |
| `new:xgboost_two_part - old:xgboost_two_part` | -55 | [-69, -41] | -153 | [-205, -107] |

## 4주 조건부 총구매액 기본 모델

기본 모델 `gamma_gamma_gross_4w`. Train + Validation 구매 고객 969명으로 고객 단위 5겹 교차검증을 3번 반복한 1-표준오차 규칙이다(`registry.json`의 `gross_4w.selection`). 다른 후보는 `gross_4w_model=`로 고른다.

| 후보(단순한 순서) | 교차검증 RMSE | 최선과의 MSE 차이 | 차이의 표준오차 | 1-SE 안 | 선택 |
|---|---|---|---|---|---|
| `mean_gross_4w` | 11,454 | 7,838,162 | 3,532,636 | 아니오 |  |
| `gamma_gamma_gross_4w` | 11,184 | 1,742,868 | 5,119,121 | 예 | 기본 |
| `xgboost_gross_4w` | 11,106 | 0 | 0 | 예 |  |
| `xgboost_gamma_gross_4w` | 11,227 | 2,700,465 | 2,375,509 | 아니오 |  |

학습에 쓰지 않은 데이터의 4주 구매 고객 1,211명에서 기본 모델 MAE 6,394, RMSE 26,571, Spearman 0.176.

## 파일

- 체크섬 대상 15개(`model_card.json`의 `files_sha256`), `model_card.json`, `reports/evaluation.json`(학습 데이터 Test 분할 평가)
- `reports/verification/`: 학습에 쓰지 않은 데이터 평가·비교와 데이터 출처
- 패키징할 때 체크섬 대조와 52주·4주 모든 모델 로드를 확인했다.
