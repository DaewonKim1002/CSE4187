# Dashboard 출력 필드 해석

이 문서는 기준 커밋의 **기존 산출물 읽기 계약**이다. `output-fields.json`의 헤더와 예시는 실제 저장 파일에서 확인했다. 인계 묶음의 JSON 발췌에는 내부 검증 객체를 생략했고, 고객 테이블 세 개는 같은 세 예시 고객 키로 치환했다. 실제 계획의 승인·무결성 확인에는 운영 원본의 `manifest.json`과 `budget_summary.json`을 사용한다.

## 공통 읽기 규칙

- CSV UTF-8, 쉼표 구분, 첫 행은 열 이름이다. CSV에 자체 자료형이 없으므로 고객 ID·지문·UTC 시각을 문자열로 읽고 출력별 타입 안내에 맞춰 파싱한다. CSV의 `True/False`는 문자열이며 JSON에서는 Boolean이다.
- **금액**은 snapshot의 `currency`, `amount_unit` 기준 원천 금액이다. 예시 B01의 `currency=SOURCE_UNSPECIFIED`, `amount_unit=0.01`로 표시 통화를 추정하지 않는다. 계획 Decimal 값은 CSV 텍스트 및 JSON Decimal 문자열로 보존한다. Solver 내부 Decimal 비용 정밀도 6자리는 화폐 표시 단위와 구분한다.
- CSV 빈 칸, JSON `null`, 미제공 보조 필드는 각각 문서의 의미대로 표시한다. 숫자 0으로 공통 변환하지 않는다. 빈 세그먼트의 평균과 0 비용 ROI는 산출 불가다. `output-fields.json`의 `role`은 이 인계에서 정한 **화면 핵심/보조 필드** 구분이다. 운영 출력에 보조 키가 항상 표시된다는 가정은 피한다.
- 고객 명부 연결은 `customer_id`를 문자열로 유지하고, 서로 다른 실행을 한 화면에서 비교할 때는 `dataset_id`, `as_of_at`, `snapshot_id`를 감사 또는 identity 파일에서 확인한다. `customers.csv`는 해당 실행 안의 유일한 고객 ID를 전제로 만든 간단한 뷰다.

## Weekly 운영 화면

| 운영 출력·생성 위치 | 행 단위와 주 용도 | 주요 필드·분모·주의점 |
| --- | --- | --- |
| `customers.csv` · `pipeline.write_outputs()` | 고객 1행 | `customer_id`, `churn_prob`, `p0`, `p1`, `uplift_score`, `clv`, `priority_score`, `segment`, `send`, `expected_net_value`가 실제 10개 헤더다. `p0/p1`은 무처치/처치 4주 구매 확률, `clv`는 52주 금액이다. `segment`는 업무 세그먼트다. |
| `policy_segment_summary.csv` · Segmentation 결과를 Weekly가 내보냄 | 정책 세그먼트 12행 | `segment_id`, `churn_band`, `uplift_band`, `clv_band`, `customer_count`, `customer_ratio`. 분모 `population_count`는 채점 고객이다. `mean_churn_probability`, `mean_uplift_score`, `mean_predicted_clv_12m`, `mean_priority_score`는 군 내 평균이다. |
| `segment_summary.csv` · Weekly `_outputs()` | 업무 세그먼트 6행 | `segment`, `customers`, `share`, `mean_churn_prob`, `mean_clv`, `mean_uplift`, `sends`. `share` 분모는 모델 제외를 포함한 전체 명부다. 미분류가 있으면 합이 1 미만일 수 있다. 계획 보류 때 `sends`는 빈 칸이다. |
| `decision_audit.csv` · Weekly `_outputs()` | 고객 1행, 기본 100% 계획 | `segment_id`는 정책군, `segment`와 `business_segment`는 업무군. `declared_expected_cost`는 고객별 제시 보정 비용, `expected_cost`는 배분 행의 비용이다. `status`·`row_state`·`plan_state`, `selected`·`send`와 `selection_reason`, `configuration_fingerprint`를 함께 제공한다. |
| `availability.csv` · 감사 표 일부 | 고객 1행 | 고객의 snapshot, `status`, `row_state`, `plan_state`, `model_exclusion_stage/reason`, `eligibility_reason`, `policy_exclusion_reason`를 표시한다. 상류 제외나 보류를 총계 0명 선정으로 해석하지 않는다. |
| `budget_summary.json` · Weekly 100% 기본 요약 | 실행 1객체 | `official_budget`·`planning_budget`·`reserved_amount`·`remaining_budget`는 금액이다. 예시 공식 276023.800000 → 계획 151813.090000 → 예상 비용 151812.610051 → 잔액 0.479949. `send_count=981`, `status=optimal_numeric`, `optimality_gap=0.0`이다. `objective_value_exact`를 원본 정밀도 표시와 대조에 사용한다. |
| `budget_what_if.csv` · Weekly `run_what_if()` 결과 투영 | 시나리오 3행 | `budget_050/100/200` 3행. 각 공식 예산에 45%를 적용해 계획 한도를 계산한다. `total_budget`은 계획 한도 별칭이다. `remaining_planning_budget`, `expected_cost`, `expected_net_value`, `expected_roi` 및 승인 상태를 시나리오별로 표시한다. `marginal_net_value_per_additional_expected_cost`는 연속 두 행이 승인되고 예상 비용이 증가할 때만 계산된다. |
| `metadata.json` · Weekly 아티팩트 증거 | 실행 1객체 | `roster_count`, `analyzed_count`, `model_excluded_count`, `allocation_objective`, `solver_config`, `reserve_percentage`, `cost_metadata`, `configuration_fingerprint`, `scenarios`, 아티팩트 증거. 내부 증거·원천 정보는 저장소 측 확인용이며 전부 UI에 전달할 필요가 없다. |
| `manifest.json` · 마지막으로 기록 | 실행 1객체 | `status=complete`는 파일 작성 완료 상태, `customers`는 메인 고객 행 수, `customer_columns`은 헤더, `file_sha256`은 출력 상대 경로와 해시다. 이 묶음의 `source_manifest.excerpt.json`은 원본 집계 파일 3개의 해시만 발췌했다. |

그 밖에 `customer_identity.parquet`는 운영 고객의 키와 출처 결합용이며 인계 묶음에서 제외했다. `graph_data/budget_roi.csv`는 What-if용 그래프 데이터다. `graphs/`에는 기존 PNG·PDF가 있고 `graph_data/qini_status.json`, `strategy_status.json`은 사실 관측 평가가 제공됐는지 설명한다. 계획 산출물의 빈 Qini·전략 집계를 실험 결과로 표시하지 않는다.

### 상태 표시

| 조건 | 화면에서 표시할 내용 |
| --- | --- |
| `accepted_for_planning=true`, `send_count=0` | 승인 · 0명. 비용은 0일 수 있고 ROI 대리지표는 비워 둔다. |
| `accepted_for_planning=false`, 예: `limit_no_incumbent` | 계획 보류. Solver 상태·사유·보고된 Gap을 표시하고 선정·비용·ROI를 산출 불가로 표시한다. |
| `row_state=model_unavailable` | 모델 제외. 해당 고객의 미발송 0은 계획 실패와 구분한다. |
| `dispatch_authorized=false` | 계획 조회 전용. 발송 버튼 또는 발송 API 호출과 연결하지 않는다. |
| MILP `optimal_numeric`, `decimal_optimality_proven=false` | 기존 Solver 승인 통과. 정확 Decimal 전역 최적성은 별도 벤치마크 탐색 결과에서만 표시한다. |

`weekly/examples/`는 선정·후보 미선정·정책 제외 대표 행을 표시한다. 이들 고객 ID 및 snapshot 텍스트는 치환됐고, 원래 계획 지문을 재계산하는 입력으로 사용할 수 없다. 집계 파일은 원본 10,000명 범위이므로 세 행 예시를 집계 분모로 사용하지 않는다.

## 공식 V2 A/B 집계

기준 원본은 블록 통합 `blocked-experiment-report.json`과 `realized-budget-gate.json`이다. `run report`가 생성하는 단일 실험 `arms.csv`, `comparisons.csv`, `summary.json`, `metrics.png`와 구분한다. 이 묶음의 `ab/v2-aggregate.json`은 **기존 집계 투영**이며 표본수·검정·경제지표를 다시 계산하지 않았다.

| 화면 데이터 | 기존 필드 |
| --- | --- |
| 군별 ITT·구매·무세션 | `by_arm[arm].n_itt`, `purchase_customers_observed`, `purchase_rate_itt`, `churn_customers_observed`, `churn_rate_itt`. V2에는 검열 0명. 무세션의 생산자 정의는 기존 보고서에서 확인 대기 상태다. |
| 결제·마케팅 비용·공식 예산 | `by_arm[arm].money.itt_paid_minor`, `send_cost_minor`, `itt_coupon_discount_minor`, `realized_spend_minor`, `budget_minor`, `planning_budget_minor`. 실제 마케팅 비용은 발송비와 할인액의 합이다. |
| 증분과 효율 | `economic_metrics[arm].incremental_paid_vs_a_minor`, `incremental_paid_per_cost`, `official_budget_utilization`, `incremental_paid_less_incremental_send_fee_minor`. A군은 비용과 예산이 0이라 효율과 사용률은 `null`이다. 실현 순이익 ROI는 보류 상태다. |
| 블록별 예산 | `block_budget_cells[].block/arm/official_budget/realized_spend/known_excess/status/verified_within`. B·C·D1·D2 각각 다섯 블록, 총 20개 모두 준수. |
| 주 비교 | `primary_comparisons[].baseline_arm/comparison_arm/absolute_difference/confidence_interval/raw_p_value/adjusted_p_value/confirmatory_decision`. 위험차와 CI는 확률 차이로 저장하므로 화면에서는 ×100한 %p를 적용한다. CI는 명목 95%, p값은 B–D2·C–D2 두 비교에 Holm 보정. 두 주 비교의 보정 p값은 약 0.4271이며 유의하지 않다. |
| 표본수 참고 | `power_design`, `power_reference.assumptions/results`. B 대리 구매율 9.248%, C 10.37%, MDE +2.0%p, 가족 알파 0.05, 설계 비교별 알파 0.025, 목표 검정력 비교별 80%. 관측된 효과나 신규 모집단의 검정력 보장으로 해석하지 않는다. |

V2는 기존 Baseline을 재사용한 비교다. `confirmatory_approved`는 false이고, 공식 결론을 신규 독립 검증으로 바꾸어 표시하지 않는다. 주 비교와 `exploratory_purchase`·`exploratory_no_session`의 탐색 비교를 분리한다.

## 최적성 벤치마크

`benchmark/algorithm-comparison.json`에서 `summary_by_budget`은 동일 입력 30건의 예산별 집계다. Greedy·MILP 원래 실행시간 중앙값은 약 **0.048초·1.395초**이며 2,000명 단위 비교의 시간이다. `separate_scaling_diagnostic_b01_100pct`는 10,000명 단위의 별도 결과다. Greedy 초기 해의 약 0.328초와 정확 탐색의 약 0.272초를 합한 0.600초는 준비된 입력을 사용한 두 측정값의 합이다. 전체 운영 실행시간이나 구현된 Hybrid의 성능으로 표시하지 않는다.
