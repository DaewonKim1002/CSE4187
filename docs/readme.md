# 개발 문서

파일 이름은 `<영역>_<주제>.md`로 짓는다. 전체 구조와 빠른 시작은 저장소 루트의 [README.md](../README.md)에 있다.

| 영역 | 문서 | 내용 |
|---|---|---|
| 전체 | [pipeline.md](pipeline.md) | 세부 파이프라인 그림과 시뮬레이터 EDA |
| | [run_guide.md](run_guide.md) | 설치, 설정, 실행 옵션, Docker, 대시보드 상세 |
| 요구사항 | [request.md](request.md) | 요구사항 원문과 조정안 |
| | [request_summary.md](request_summary.md) | 회의용 요약 |
| | [project_wbs.md](project_wbs.md) | WBS와 업무 분장 |
| 시뮬레이터 | [simulator_erd.md](simulator_erd.md) | 원장 스키마(ERD) |
| | [KIT_feature_simulator_design_v5_daewon.pdf](KIT_feature_simulator_design_v5_daewon.pdf) | 피처·시뮬레이터 설계서 v5 |
| Uplift | [uplift_api.md](uplift_api.md) | 학습, 점수 계산, 출력 파일 |
| | [../uplift/readme.md](../uplift/readme.md) | 모듈 설명서. 학습기, 평가, 최종 전략 인계 |
| Retention | [../retention/readme.md](../retention/readme.md) | 모듈 설명서. 추론 모델(기본 로지스틱 회귀 `linear`), 성능, AUC 확인 절차 |
| CLV | [../clv/model_spec.md](../clv/model_spec.md) | 모델 명세 |
| 최종 전략 | [retention_strategy.md](retention_strategy.md) | 고객군별 리텐션 전략(H0~H4) |
| | [final_strategy_run_spec.md](final_strategy_run_spec.md) | 실행 선언(Run Spec)과 단계별 명령 (영문) |
| | [final_strategy_blocked_experiment.md](final_strategy_blocked_experiment.md) | 50,000명 5군 블록 실험 (영문) |
| | [final_strategy_coupon_costs.md](final_strategy_coupon_costs.md) | 쿠폰 요청당 예상 비용 추정과 Simulator 게시본 연결 |
| | [final_strategy_cost_reserve_v2.md](final_strategy_cost_reserve_v2.md) | V2 고객별 비용과 예비비 검증 |
| | [final_strategy_exact_optimality.md](final_strategy_exact_optimality.md) | MILP·Greedy의 정확 최적성 검증 |
| | [retention_model_impact_validation.md](retention_model_impact_validation.md) | Retention 교체 전후 B01의 위험군과 발송 대상 검증 |
| | [final_strategy_policy_comparison.md](final_strategy_policy_comparison.md) | H0 기준 정책 비교 |
| | [final_strategy_policy_sensitivity.md](final_strategy_policy_sensitivity.md) | 전략 민감도와 선정 안정성 |
| | [final_strategy_policy_value.md](final_strategy_policy_value.md) | 고정 로그 정책 평가 |
| | [final_strategy_policy_persistence.md](final_strategy_policy_persistence.md) | 선택한 정책의 저장과 재사용 (영문) |
| | [final_strategy_development_history.md](final_strategy_development_history.md) | 개발 단계별 기록 |
| 발표 자료 | [midpresentation.pdf](midpresentation.pdf), [ch5.pptx](ch5.pptx), [mermaid-diagram.png](mermaid-diagram.png) | 중간 발표와 그림 |

요구사항이 `docs/`에 두라고 한 문서 가운데 `feature_dictionary.md`, `model_report.md`, `uplift_analysis.md`, `ab_test_report.md`는 아직 여기에 없다. `feature_dictionary.md`, `ab_test_report.md`와 모델 비교(`retention_comparison.md`)는 파이프라인이 `results/`나 Retention 출력 폴더에 만든다.

## 기간 정의

기준시점 `t0`는 서울 월요일 00:00이다. 모든 창은 주 단위이고 일 수는 시각 계산에만 쓴다.

| 모듈 | 항목 | 값 |
|---|---|---|
| 시뮬레이터 | 전체 생성 | 104주 |
| | t0 이전 / 이후 | 52주 / 52주 |
| | 최소 고객 이력 | 13주 (91일) |
| | 적격 (최근 방문) | 4주 |
| | 쿠폰 유효 | 4주 |
| | 정답 `future_revenue_12m` | 52주. 컬럼 이름은 그대로 둔다 |
| Uplift | 적격 | `[t0−4주, t0)` |
| | 결과 | `[t0, t0+4주)` |
| | 최근 창 피처 | 4주 (`_4w`) |
| | 변화량 피처 | 8주 |
| | 방문 간격 피처 (F13·F14) | 13주 (`_13w`) |
| CLV | 입력 | `[t0−13주, t0)`. 기본 피처 세트 `extended`는 52주 이력 피처도 쓴다 |
| | 정답 | `[t0, t0+52주)` |

```
t0-52 ──────── t0-13 ── t0-8 ── t0-4 ── t0 ── t0+4 ─────────── t0+52
│ 가입 분포 구간 │← 최소 이력·CLV 입력·Uplift 간격 13주 →│
                         │← Uplift 변화량 8주 →│
                                 │← 적격·최근 4주 →│
                                                  │← Uplift 결과·쿠폰 4주 →│
                                                  │← CLV 정답 52주 ──────────────→│
```

- 공개 Feature Store 버전은 `kit39-weekly-4-8-13w-v2`다.
- 달력 월 기준(24개월, 30·60·90일 창, `_30d`·`_90d` 이름)은 시뮬레이터의 `--months` 옵션과 과거 모델용 호환 경로에만 남아 있다.

## 최종 전략 출력

### 고객별 CSV (`results/strategy/weekly_plan/customers.csv`)

| 컬럼 | 내용 |
|---|---|
| `customer_id` | 고객 ID |
| `churn_prob` | 이탈 확률 |
| `p0` | 미발송 시 4주 내 구매 확률 |
| `p1` | 발송 시 4주 내 구매 확률 |
| `uplift_score` | `p1 − p0` |
| `clv` | 예상 CLV |
| `segment` | 6세그먼트 |
| `priority_score` | 발송 우선순위 |
| `send` | 발송 여부 (0/1) |
| `expected_net_value` | 예상 순이득 |

### 요약 표

| 표 | 항목 |
|---|---|
| 세그먼트별 | 고객 수, 비율, 평균 CLV, 평균 이탈확률, 평균 uplift, 발송 수 |
| 예산 배분 | 공식 예산, 계획 한도(예비비 45% 제외), 발송 수, 예상 비용(발송비 + 할인), 예상 증분 매출, 예상 ROI |
| What-if | 예산 50%·100%·200%별 발송 수, 비용, 증분 매출, ROI |
| 전략 평가 | 군별 고객 수, 전환율, 이탈률, 고객당 순매출, 비용, ROI, A 대비 차이(95% 신뢰구간), 보정된 p값 |

### 그래프 (`final_strategy/plots.py`)

| 그래프 | 내용 |
|---|---|
| 이탈 위험 분포 | 이탈 확률 분포 |
| Uplift 4분면 분포 | Persuadables, Sure Things, Lost Causes, Sleeping Dogs |
| 6세그먼트 산점도 | x = uplift, y = CLV, 색 = 이탈확률 |
| Qini 곡선 | 모델별 Qini와 random targeting 비교 |
| 예산–ROI 곡선 | What-if 예산별 ROI |
| 전략별 주 지표 | 막대그래프, 신뢰구간 포함 |

- 전략 평가는 두 방식 모두 구현돼 있다. 시뮬레이터에 배정표를 넣어 다시 실행하는 5군 실험은 [블록 실험](final_strategy_blocked_experiment.md)에, 1:1 무작위 데이터의 IPW 오프라인 평가는 `final_strategy/evaluation.py`에 있다.
- `python src/main.py --mode optimize`는 위 고객별 CSV를 계획 폴더에 두고 `segments_6plus.csv`, `segments_6plus_summary.csv`, `strategy_segment_summary.csv`, `strategy_budget_summary.json`, `strategy_budget_what_if.csv`를 `results/`로 복사한다.
