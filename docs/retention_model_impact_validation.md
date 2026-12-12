# Retention 모델 교체에 따른 Final Strategy 영향도 검증

**기존 공식 V2 50,000명 실험 결과를 유지한다.** FINAL-EVAL B01에서 Retention을 Stack에서 Logistic Regression으로 교체하자 10,000명 중 159명의 위험군이 바뀌었다. 그러나 현재 P0에서 발송 후보와 알고리즘별 최종 선정 고객, 예상 비용, 예상 순가치는 모두 같았다.

## 1. 검증 배경

Retention 담당자가 보고한 AUC 감소폭은 약 0.0003이었다. AUC만으로는 위험군 경계를 넘는 고객이나 쿠폰 대상 변경을 알 수 없다. 이에 동일 고객의 이탈 확률, 정책과 업무 세그먼트, 비용, 후보 집합, 최적화 입력과 선정 결과를 순서대로 대조했다.

## 2. 모델과 검증 방법

| 구분 | 기존 Stack | 신규 Logistic Regression |
|---|---|---|
| Release | [20261204](https://github.com/DaewonKim1002/CSE4187/releases/tag/20261204) | [20261211](https://github.com/DaewonKim1002/CSE4187/releases/tag/20261211) |
| 모델 버전 | `232e2575bcac49e9baf29a909c243f66` | `c243f1d75c33466d8965b9d5f6aa71bd` |
| 번들 SHA-256 | `f6b5075bd49f14d4dd653a1b0b2c202b144681099958e0c5c847646180fd5128` | `390311c4bc9e65f6cadebb61cbe23ea55a2d0785769d5f1888104ae89ad364d9` |

- FINAL-EVAL B01(Seed `17104`)의 기존 104주 Baseline을 사용했다. 공식 D2 배정 고객 2,000명은 B01 전체 10,000명에 포함된다. 두 표본을 합산하지 않는다.
- 두 모델은 [retention/api.py](../retention/api.py)의 `predict_for_strategy()`와 `kit39-weekly-4-8-13w-v2` 계약을 공유한다. 기존 D2와 Weekly-v2의 저장된 확률을 각각 사용하고, 신규 모델만 같은 원천 및 기준 시각으로 추론했다. 10,000명 전원이 채점됐고 제외는 없었다.
- 고객 ID로 정렬하고 배정표·라벨의 snapshot을 대조했다. AUC에는 쿠폰 개입 전 Baseline 시나리오의 향후 4주 무세션 라벨(`future_no_session_28d_active28d`)을 사용했다. 검열 고객은 없었다.
- Uplift, 52주 CLV, 구매 시 4주 총구매액 예측과 검증된 고객별 비용표를 재사용했다. 적격성·쿠폰 이력에 따른 기존 제약과 P0, 예비비 45%, 예산, 정렬 기준을 고정했다. 모델 재학습, Simulator 생성, Replay는 수행하지 않았다.
- D2의 CLV 등급은 2,000명 내에서 새로 나누지 않고 공식 블록 전체의 `segmentation_reference.parquet`를 적용했다. 신규 추론은 `predict.log`, D2 최종 대조는 `reference.log`, 전체 최적화는 `verify.log`에 기록했다.

## 3. 이탈 확률 및 분류 변화

High는 이탈 확률 0.5 이상이다. MAE와 최대 절대 차이는 두 모델 간 확률 차이로 계산했다. 분류 일치율의 분모는 각 표의 전체 고객 수다.

### D2 배정 고객 2,000명

| 지표 | Stack | Logistic Regression | 교체 전후 비교 |
|---|---:|---:|---:|
| AUC | 0.801294 | 0.800939 | −0.000355 |
| High 고객 수 | 1,100 | 1,095 | −5명 |
| 확률 MAE / 최대 절대 차이 | — | — | 0.012372 / 0.076886 |
| Pearson 상관계수 | — | — | 0.997885 |
| 위험군 변경 | — | — | 27명 (High → Low 16명, 역방향 11명) |
| 12개 정책 세그먼트 일치율 | — | — | 98.65% |
| 6개 업무 세그먼트 변경 | — | — | 27명 |

### B01 전체 10,000명

| 지표 | Stack | Logistic Regression | 교체 전후 비교 |
|---|---:|---:|---:|
| AUC | 0.819397 | 0.819157 | −0.000240 |
| High 고객 수 | 5,351 | 5,344 | −7명 |
| 확률 MAE / 최대 절대 차이 | — | — | 0.012195 / 0.112144 |
| Pearson 상관계수 | — | — | 0.997966 |
| 위험군 변경 | — | — | 159명 (High → Low 83명, 역방향 76명) |
| 12개 정책 세그먼트 일치율 | — | — | 98.41% |
| 6개 업무 세그먼트 변경 | — | — | 154명 |

## 4. 발송 후보 및 최적화 결과

금액은 minor 단위다. D2의 공식 예산은 55,204.76, 계획 한도는 30,362.618이다. B01 전체의 공식 예산은 276,023.80, 계획 한도는 151,813.09다. 표의 값은 모델 교체 전후에 공통이다.

| 대상 | 알고리즘 | 후보 | 선정 | 선정 ID 일치율 | 예상 비용 | 예상 순가치 | 예상 ROI 대리지표 |
|---|---|---:|---:|---:|---:|---:|---:|
| D2 | Greedy | 1,938 | 197 | 100% | 30,305.404007 | 374,032.474965 | 12.342105 |
| D2 | MILP | 1,938 | 197 | 100% | 30,361.494036 | 374,458.717766 | 12.333343 |
| B01 전체 | Greedy | 9,600 | 981 | 100% | 151,742.559014 | 1,842,578.447543 | 12.142793 |
| B01 전체 | MILP | 9,600 | 981 | 100% | 151,812.610051 | 1,843,116.842753 | 12.140736 |

각 알고리즘에서 교체 전후 선정 ID의 대칭차는 0명이고 Jaccard 유사도는 1이다. Greedy와 MILP 사이에는 D2에서 4명, B01 전체에서 2명의 대칭차가 있었다. MILP 선정자 중 위험군이 바뀐 고객은 각각 5명과 27명이다.

고객별 예상 비용과 예상 순가치 차이는 0이고 목적함수 변화율도 0%였다. 두 알고리즘 모두 Decimal 계획 예산을 준수했다. 예상 ROI 대리지표는 예상 순가치를 예상 비용으로 나눈 값이다. 상품 원가와 실현 이익을 반영한 기업 순이익 ROI로 해석할 수 없다.

| 대상 | 당시 MILP 제한 | Stack 실행 시간 | Logistic Regression 실행 시간 | 양쪽 승인 상태 | 원시 Gap |
|---|---:|---:|---:|---|---:|
| D2 | 10초 | 1.245초 | 1.491초 | `optimal_numeric` | 0 |
| B01 전체 | 30초 | 16.530초 | 17.067초 | `optimal_numeric` | 0 |

시간은 Solver 측정값이다. Greedy는 모두 `baseline_feasible`로 승인됐다. MILP의 수치적 승인과 [정확한 전역 최적성 증명](final_strategy_exact_optimality.md)은 구분한다.

후보 ID, 고객별 비용·순가치의 지문을 각각 비교했다. 정수화한 예산·비용 계수와 순서가 고정된 후보 ID·원본 Decimal 목적함수 값으로 계산한 최적화 입력 SHA-256도 교체 전후 일치했다.

| 대상 | 비교용 최적화 입력 SHA-256 |
|---|---|
| D2 | `15150b5a2076545bfcb0d9f74f9274f8dbc8e2f8c8d839f70ba2c59e0bb9850e` |
| B01 전체 | `4bcff5601a076ceadaac28a87f04067aa4fbef259a47029d7fd255ff5db1c8b0` |

## 5. 최종 결정이 유지된 이유

1. **분류와 우선순위**. [segmentation.py](../final_strategy/segmentation.py)의 `segment_customers()`는 이탈 위험, Uplift, CLV를 조합해 12개 정책 세그먼트를 만든다. Priority Score는 Uplift × 52주 CLV다. [pipeline.py](../final_strategy/pipeline.py)의 `_segments()`는 위험군을 포함한 별도 기준으로 6개 업무 그룹을 표시한다.
2. **후보 선정**. [동결 P0](../final_strategy/artifacts/policy/00-P0.json)의 12개 규칙은 모두 `allow_candidate=true`, `min_uplift=0`, 발송 지연 0이다. [retention_strategy.py](../final_strategy/retention_strategy.py)의 `_build_retention_strategy()`는 Uplift가 0을 초과해야 정책 후보로 인정한다. 위험군이 달라져도 이 조건은 같다. 적격성·이력 검사와 양의 순가치 조건은 별도로 적용된다.
3. **비용**. [experiment_sources.py](../final_strategy/experiment_sources.py)의 `reproduce_costs()`와 [coupon_cost_calibration.py](../final_strategy/coupon_cost_calibration.py)의 `apply_discount_calibration()`을 확인했다. 동결 `extended_linear`는 사용 확률에 4·13주 구매 횟수, 4주 세션 수, 구매 경과 주수를 사용한다. 조건부 할인액에는 4·13주 평균 순주문액과 마지막 세션의 최대 조회 가격을 사용한다. 이탈 확률과 위험군은 이 입력과 할인비용 구간 보정에 포함되지 않는다.
4. **목적함수와 정렬**. [allocation_objective.py](../final_strategy/allocation_objective.py)의 `incremental_revenue()`와 `net_after_cost()`가 계산하는 `expected_net_value_4w_v1`은 **4주 Uplift × 구매 시 4주 총구매액 − 예상 비용**이다. [budget.py](../final_strategy/budget.py)의 `_prepare_allocation()`은 이 순가치와 비용을 사용한다. `_execute()`의 Greedy는 순가치/비용 내림차순, 순가치 내림차순, 고객 ID 오름차순으로 정렬한다. `_solve_milp()`에 전달되는 목적함수와 예산 제약에도 이탈 확률은 들어가지 않는다.

## 6. 공식 V2 결과 유지 결정

공식 V2에 실제 사용한 모델은 20261204 Stack이다. [기존 블록 실험](final_strategy_blocked_experiment.md)의 50,000명 결과, 동결 비용 모델·보정표, 예비비 45%, Greedy·MILP 비교와 [weekly-v2](../final_strategy/weekly_v2.py)의 모델 지문 및 재현 경로를 유지한다. 신규 모델의 운영 적용에는 [weekly-plan](../final_strategy/weekly_plan_handoff.md)에서 번들 버전·SHA-256과 학습 출처를 선언하고 검증하는 경로를 사용할 수 있다.

## 7. 범위와 한계

검증 범위는 B01의 10,000명까지다. B02~B05의 신규 추론과 개입 이후 구매·비용·경제적 성과 재측정은 수행하지 않았다. 별도 스크립트에서 저장된 입력과 기존 Solver를 사용했으며, 신규 번들로 전체 `weekly-plan` CLI를 실행하지 않았다. 이 결과로 모델의 통계적 동등성을 주장할 수 없다. 위험군별 발송 조건이 달라지거나 이탈 확률을 비용·목적함수에 넣는 경우에는 다시 검증해야 한다.

## 8. 결론

현재 P0와 목적함수에서 Retention 단일화는 검증 대상 고객의 최종 발송 결정과 예상 경제적 가치를 바꾸지 않았다. 따라서 이번 교체를 이유로 Final Strategy 코드를 변경하거나 대규모 공식 실험을 다시 수행하지 않는다.
