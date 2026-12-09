# Final Strategy Dashboard 개발 인계

기준 GitHub `main`은 `ac9fa0f8efb4e8c701d6752d50a4e802f40bb10f`다. 이 자료는 화면 개발용 로컬 복사본이다. 운영 입력과 승인 근거는 게시된 원본을 사용한다.

## 화면을 연결하는 순서

| 화면 | 먼저 읽을 파일 | 핵심 필드 |
| --- | --- | --- |
| Segmentation | `weekly/policy_segment_summary.csv`, `weekly/segment_summary.csv` | 정책 세그먼트는 `segment_id`, `customer_count`, `customer_ratio`. 업무 세그먼트는 `segment`, `customers`, `share`. 두 분모를 각 차트에 표시한다. |
| Retention Strategy | 운영 `customers.csv`, `decision_audit.csv`, `availability.csv`; 개발용은 `weekly/examples/` | `customer_id`, `priority_score`, `send`, `row_state`, `plan_state`, 각 제외 사유, `configuration_fingerprint`. 고객 행은 승인된 접근 범위에서만 로딩한다. |
| Budget Optimization | `weekly/budget_summary.excerpt.json` | `official_budget`, `planning_budget`, `expected_cost`, `remaining_budget`, `send_count`, `expected_net_value`, `expected_roi`, `accepted_for_planning`. |
| What-if | `weekly/budget_what_if.csv` | `scenario_id`, `budget_ratio`, `official_budget`, `planning_budget`, `send_count`, `expected_net_value`, `expected_roi`, `marginal_net_value_per_additional_expected_cost`. 기본 카드는 `budget_100`과 일치한다. |
| A/B Test | `ab/v2-aggregate.json` | `by_arm`, `economic_metrics`, `primary_comparisons`, `block_budget_cells`, `power_reference`. 다섯 실험군은 `arm_labels` 순서로 표시한다. |
| Algorithm Comparison | `benchmark/algorithm-comparison.json` | `summary_by_budget.all`, `numeric_vs_exact`, `production_selection`. 10,000명 확장성 진단은 별도 객체다. |

`SCHEMA.md`는 필드 해석과 상태 처리를 설명한다. `output-fields.json`에는 실제 CSV 헤더 전체, 출력 JSON 최상위 필드, 필드별 타입·단위·예시가 있다. `SHA256SUMS`는 이 인계 묶음 자체의 파일 체크섬이다.

## Weekly 운영 실행

Final Strategy는 동결된 Retention·Uplift·52주 CLV·4주 조건부 총구매액 모델을 결합하고, 12개 정책 세그먼트와 P0·보정 고객별 비용을 적용한다. 4주 예상 순가치 `expected_net_value_4w_v1`를 MILP로 최대화하고 50%·100%·200% 예산 계획과 감사 자료를 저장한다.

Repository 루트에서 Python 3.12.3 공식 모델 환경을 사용한다.

```bash
PYTHONPATH=simulator/src:. python -m final_strategy weekly-v2 \
  --config /deployment/weekly-v2.json --output /output/new-run-id
```

경로는 배포 환경의 예시다. `config.example.json`은 전체 설정 필드를 담은 템플릿이며, 경로·원천 식별자·cutoff·테이블 체크섬의 자리표시자를 실제 값으로 교체해야 실행할 수 있다. 상대 입력 경로는 설정 JSON 디렉터리 기준이다. `runtime-artifacts.json`에는 공식 모델 버전, Python 및 동결 패키지 버전, 파일 지문이 있다. 배포 시 프로젝트의 Simulator 패키지와 `retention/requirements.txt`, `uplift/requirements.txt`, `clv/requirements.txt`를 사용하고 공식 런타임 핀과 대조한다. Retention·Uplift·CLV 런타임에는 각각의 모델 의존성이 필요하며, 승인된 실제 실행은 WSL Python에서 검증됐다.

| 입력 | 필요한 내용과 준비 책임 |
| --- | --- |
| `features`, `raw_dataset` | 같은 cutoff의 Weekly Feature 게시본. `feature_store.parquet`, `clv_weekly_inputs.parquet`와 manifest, schema 6 `raw.sqlite`와 raw manifest를 준비한다. |
| `models` | `retention_bundle`, `uplift_model`, `clv_model_dir`. 팀 모델 소유자로부터 동결 원본을 받는다. CLV 디렉터리는 레지스트리, 분할명부, 52주·4주 모델을 함께 배포한다. |
| `policy`, `calibrated_cost` | 외부 동결 `00-P0.json`, `frozen-cost-models.json`, `calibrators.json`. `extended_linear` 및 파일·모델·보정 지문을 유지하고 배포 경로만 변경한다. |
| `eligibility`, `coupons`, `redemptions`, `history_context` | 동일 snapshot의 명부·cutoff 이전 쿠폰 및 사용 이력 Parquet 경로와 SHA-256. 적격성은 모델 제외 고객까지 포함한 전체 Feature 명부를 덮는다. `history_context`는 데이터셋, 원장 해시, UTC cutoff 및 게시자 버전을 선언한다. |
| `budget` | 사용자가 설정하는 공식 예산 `amount`는 Decimal 문자열로 전달한다. `currency`와 `amount_unit`은 게시본에서 가져온다. 예시 예산 276023.800000은 B01 전원 검증값이다. |
| `--output` | 입력 디렉터리와 겹치지 않는 새 경로를 실행마다 사용한다. 실패한 실행도 별도 경로에 보존하고, 재시도에는 새 실행 ID를 부여한다. |

대시보드가 변경할 운영 값은 공식 예산 및 호출별 입력·출력 참조다. 모델 버전, P0, 비용 보정, 45% 예비비, 시나리오당 MILP 120초, 상대 Gap 0, 미승인 해 보류는 현재 Weekly V2 계약이다. UI에서 정책이나 Solver 설정을 바꿀 제어를 노출하려면 별도 계약이 필요하다.

- 종료 **0**은 100% 기본 계획이 승인됐다는 뜻이다. 정상 0명 선정도 포함한다. 다른 What-if 행은 각각의 `accepted_for_planning`으로 확인한다.
- 종료 **1**은 잡힌 입력·아티팩트 오류이며 stderr에 사유가 표시된다. 명령 인자 오류는 argparse가 종료 **2**와 함께 usage를 출력할 수 있다.
- 종료 **2**와 보류 산출물이 함께 있으면 Solver·목적함수·비용 보류 여부를 `budget_summary.json`에서 확인한다. `manifest.status=complete`는 파일 저장 상태다. 예기치 않은 오류는 로그 및 비정상 종료로 전달하고, 완성 manifest가 없는 경로를 신규 승인 화면으로 전환하지 않는다.
- `dispatch_authorized=false`를 유지한다. Dashboard는 파일 조회·계획 표시까지만 연결한다.

## 예산 슬라이더와 예측 재사용

| 사용 사례 | 현재 연결 가능 범위 |
| --- | --- |
| 50%·100%·200% 빠른 전환 | 기존 `budget_what_if.csv`의 세 행을 UI 상태에서 바꿔 표시한다. 새 실행이 없다. |
| 임의 공식 예산으로 전체 운영 계획 실행 | 설정 JSON의 `budget.amount`를 바꾸고 `weekly-v2`를 새 출력 경로로 실행한다. 이 CLI는 매번 공식 모델 API를 호출한다. |
| 같은 snapshot에서 임의 예산만 다시 최적화 | Python에서는 이미 검증해 보존한 계산 입력을 사용해 `run_what_if(segmentation, costs, base_budget, cost_metadata, *, dataset_id, as_of_at, config=SolverConfig(time_limit=120), algorithm="milp", net_value=..., official_reserve_percentage=45)`를 호출할 수 있다. 동일 입력의 적격성과 출처가 먼저 검증돼야 하며 `net_value`는 기존 `prepare_net_value(handoff, retention)`가 제공하는 자료형이다. 이 API 결과는 `WhatIfResult`이며, 전체 Weekly CLI의 내보내기 계약을 자동으로 생성하지 않는다. |
| 사전 배치 파일 연결 | 기존 `--engine-plan`은 `--predictions`를 소비하는 일반 경로다. 현재 V2 동결 비용 재계산, 예비비, 4주 순가치를 묶어 실행하는 대체 CLI로 사용할 수 없다. |
| 운영 파일을 읽어 Slider에서 임의 예산을 즉시 재최적화 | 현재 `weekly-v2`에 캐시 로더나 배분 전용 CLI·서비스는 없다. 이 묶음에도 재계산용 전체 고객 예측·비용 자료는 포함되지 않는다. 팀이 Snapshot 단위 보존·검증·재사용 인터페이스를 합의해야 한다. |

`weekly/metadata.excerpt.json`의 `solver_config.time_limit`은 현재 설정 예시다. 아래 실측 및 출처 manifest는 제한 변경 전 B01 기록이다. 실측 B01 전원 10,000명에서 전체 CLI는 **474.86초(7분 55초)**였다. 이 값에는 모델 추론, 검증, 비용 산정, 세 계획 및 저장이 포함된다. 개별 MILP 호출은 50% **11.27초**, 100% **12.64초**, 200% **19.20초**였다. 페이지 요청 경로에서 전체 CLI를 동기 실행하는 응답시간으로 가정하지 않는다.

## 숫자의 출처를 구분하는 규칙

- **운영 계획**은 현재 snapshot의 예상 효과·예상 비용이다. `expected_roi`는 예상 순가치 ÷ 예상 비용이며, 0 비용에서는 비워 둔다. 45% 예비비와 예상비용 제약은 실현 지출 상한을 보장하지 않는다.
- **A/B Test**는 기존 Simulator V2 고정 Baseline 재사용 실험의 관측 결과다. 총 ITT 50,000명, 군별 10,000명이다. 이미 할인 반영된 결제액에서 할인액을 중복 차감하지 않는다. 비용당 증분 결제액의 미발송군 값은 산출 불가다. 실제 순이익 ROI는 상품 원가 부재로 보류한다.
- **알고리즘 벤치마크**는 고객과 예산이 동일한 30개 문제의 계획 품질·성능 비교다. 정확 증명 30/30, 기존 MILP 정확 일치 29/30과 수치적 승인 29/30은 별개 지표다. Greedy 평균 달성률은 99.89952%, 최저 99.62750%다. 운영 기본은 예상 순가치를 우선하는 MILP이며, Greedy와 정확 분기 한정 결합은 후속 연구다.

## 팀 협의 사항

1. 대시보드 서버에서 파일만 소비할지, 별도 WSL·Linux 계획 Worker를 호출할지와 실행·오류 전달 규약을 확정한다. 종료 코드, stderr, 승인 상태와 마지막 성공 계획을 분리한다.
2. 모델·Feature·원장·이력의 공용 저장 위치와 배포 책임을 지정한다. P0·비용 모델·보정표·경량 실험 집계는 내용 변경 없이 버전과 해시가 함께 배포돼야 한다.
3. 임의 예산을 실시간 조작해야 한다면 추론과 배분을 분리하는 방향을 합의한다. 입력의 동결·만료·snapshot 재검증·보류 처리를 포함하고, 동결 운영 설정을 UI 슬라이더로 임의 변경하지 않는다.
4. 고객별 감사 행은 권한을 가진 담당자만 조회하도록 하고, 일반 화면은 집계 위주로 제공한다. 팀 Docker, 비동기 실행 또는 API는 현재 Repository에서 확인된 운영 계약이 없다.

공식 코드 계약은 기준 커밋의 [Weekly 인계 문서](../weekly_handoff.md)와 [최적성 검증 문서](../../docs/final_strategy_exact_optimality.md)를 따른다.
