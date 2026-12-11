# Final Strategy V2 비용 및 예비비 개발 검증

V2는 기존 Weekly 적격성과 4주 예상 순가치 목적함수를 사용한다. 고객별 견적은 요청 시 발송비 + 28일 내 사용 확률 × 사용 조건부 할인액이다. 예비비를 사용하면 공식 예산과 Solver에 전달하는 계획 예산을 구분한다. 이 경로는 탐색용이며 기존 Run Spec, Runner, V1 영수증이나 확증 실험 선언을 변경하지 않는다.

## 비용 모델과 동결

`customer_coupon_costs.load_archived_cost_cohort()`는 공식 Simulator 비용 Adapter로 이미 원천 대조한 게시본의 보존 SHA를 확인한다. 새 SQLite 원장이나 Feature는 생성하지 않는다. Schema 6의 균형 1:1 auto 설계, 전체 초기 명부, 출처 및 무검열 관측을 확인한다. 현재 학습 입력은 기존 Adapter의 원천 대조 범위인 `purchase_count_4w` 하나다. 사용 라벨은 요청 고객 전체에서, 할인액 라벨은 28일 내 실제 사용 고객에서 얻는다.

세 계열을 비교한다.

- 전체 평균은 V1과 동일한 비용 성분 추정 방식이다.
- 구매 횟수 그룹은 임계값 1·2·3을 비교하며 기존 요청 100건/사용 20건 최소 표본, 성분별 전체 평균 fallback, 올림 정밀도를 재사용한다.
- Two-part 모델은 로그 변환한 구매 횟수를 입력으로 Logistic Regression과 Ridge를 학습하며 할인액은 0 아래를 절단한다. 각 성분은 기존 0/4/2자리 정밀도로 올리고 최종 비용을 정확한 6자리 정수 tick으로 검증한다.

COST-FIT의 Seed 27101 층화 5-fold 안에서만 하이퍼파라미터를 선택한다. 분할별 요청당 비용 Bias 절댓값의 평균을 우선하고, Brier와 비용 MAE를 순서대로 비교한다. 구매 횟수 그룹과 two-part 중 같은 기준의 후보 하나를 개발 시나리오에 사용한다. 후보 선택은 COST-EVAL이나 POLICY-DEV 결과를 읽기 전에 기록되며 실험용 견적에 한할 뿐 생산 모델을 확정하지 않는다. 현재 비용 연구의 지원 범위에 맞춰 XGBoost 비교는 추가하지 않았다.

비용 정보의 가상 동결 시각과 실제 실행 시각은 구분한다. 동결 아티팩트는 예상 비용 산식, 학습 출처, 고객 명부, 계수, CV 결과, 정밀도와 내용 지문을 보존하지만 그 기록이 과거 시점에 모델이 실제 게시됐다는 증거는 아니다. COST-EVAL은 V1의 기존 기술 평가에 사용한 게시본이다.

## 예비비 및 선정 집단의 비용 근거

`run_what_if(..., reserve_percentages=[0, 5, 10, 15, 20, 25, 30])`는 공식 예산의 정수 tick을 기준으로 각 계획 한도를 내림한다. 기존 50%·100%·200% 경로는 기본값으로 유지되고 Greedy·MILP·Hybrid의 수치·해 승인 규칙도 기존과 동일하다. 예상 순가치 차이는 같은 Solver의 0% 결과를 기준으로 표시한다. 유효한 해가 없으면 비용 및 효과를 보류한다. 유효하지만 미승인인 Hybrid 결과는 진단에만 사용한다.

POLICY-DEV의 고정 P0 계획과 같은 균일 비용에서 Uplift-only 상위 고객을 선정하고, 각 모델의 동일 선정 집단 비용을 비교한다. 예비비 검토에서는 비용표를 바꾼 P0로 각 한도에서 다시 최적화한다. 균형 무작위 로그의 실제 발송과 선택이 일치한 요청만 사용해 Horvitz–Thompson 총비용을 추정하고 실현 예산 초과 추정 금액은 공식 예산을 기준으로 계산한다. 일치 요청과 전체 행동 일치의 표본·ESS는 따로 표시한다. 관측된 비발송 비용 0은 발송 비용의 정답으로 사용하지 않는다.

한 코호트에서 계산한 비용과 초과분은 독립 반복 실험의 초과 확률이 아니다. 따라서 초과 확률은 보류한다. 실제 실행 가능한 정책을 결정하려면 독립 블록의 예측 상방 오차와 초과 빈도를 추가 검증해야 한다. 0~30% 범위의 위험 기준을 설정할 자료가 없으면 최종 비율도 보류한다. 기대비용과 예비비는 실현 예산 상한을 보장하지 않는다.

## 실행 및 범위

`python -B -m final_strategy.run_cost_reserve_study --help`로 입력 인수를 확인한다. 실행에는 보존 자료 위치(`--archive-home`), V1 증거 색인 및 그 SHA, 기존 COST-FIT/COST-EVAL/POLICY-DEV, 원본 및 교체 예측 디렉터리, 검증된 POLICY-DEV 비용 감사 자료와 Run Spec, 새 출력 디렉터리가 필요하다. 저장된 공식 예측 배치를 Weekly Adapter로 다시 연결하며 모델 추론은 수행하지 않는다. 출력은 비용 모델 동결, COST-FIT CV, COST-EVAL, POLICY-DEV 고정 정책 대조, 예비비별 Solver와 비용 결과로 나뉜다. 새 FINAL-EVAL 실행과 V1 결과 재사용을 통한 V2 튜닝은 이 경로에서 수행하지 않는다.

향후 엄격한 상한에는 요청별 최대 비용이 필요하다. 이 최대 비용은 고정 카탈로그의 최대 유효 단가, 한 단위 할인율과 반올림, 한 번 사용, 발송·실패 청구 조건을 모두 검증한 것이어야 한다. 그 값으로 추가 제약을 적용하거나 발송 직전 미정산 최대 비용을 원자적으로 예약하는 방안을 검토할 수 있지만 이번 변경에서는 두 가지 모두 적용하지 않는다.

보존된 POLICY-DEV 원장의 상품 최고 단가는 32,051 minor다. 해당 카탈로그, 최고가 상품 한 단위의 10% 할인과 half-up 반올림, 요청당 발송비 100 minor 및 1회 사용을 고정하면 산술상 요청당 상한은 3,305 minor다. COST-FIT과 COST-EVAL의 상품 최고 단가는 서로 다르므로 이 값을 다른 게시본이나 배포 운영의 고정 상한으로 승격할 수 없다.

## 사전 Feature 확장 모드

`--baseline-models`와 `--baseline-models-sha256`을 함께 지정하면 기존 V2의 전체 평균·구매 횟수 그룹·단일 Feature two-part 모델을 재적합 없이 복원한다. 확장 Logistic + Ridge와 깊이 2, 48개 트리의 XGBoost two-part는 COST-FIT에서 학습하며 두 모델 모두 사용 확률과 할인액에 서로 다른 입력 열을 사용한다.

사용 확률 후보는 4·8·13주 구매 횟수, 4주 세션, 구매·방문 recency, 관측 가입 기간 중 사전에 정한 두 가지 조합이다. 할인액 후보는 4·13주 평균 주문 금액, 최근 세션 조회 최고가에 13주 순구매액·장바구니 금액·평균 장바구니 수량을 추가하는 구성을 비교한다. 8·13주 값은 게시된 `clv_weekly_inputs.parquet`에서 cutoff 앞 13개 주를 합계해 만든다. 동일 고객·스냅샷에 13개의 고유한 과거 주가 있는지 검사하고 4주 구매·세션·지출 합계를 KIT39와 대조한다. 결측값은 학습 fold 내 중앙값과 결측 표시로 처리한다. 배정이나 Outcome은 Feature에 사용하지 않는다.

COST-FIT fold의 전체 요청과 구매 이력 보유 요청 집단에서 비용 Bias 절댓값을 함께 비교하고, 동률이면 조건부 할인액 MAE를 비교한다. 구매 이력 집단은 사전 활동 대리 집단이고 실제 P0·Uplift-only 선정 집단은 동결 후 POLICY-DEV에서 분리해 검증한다. COST-FIT과 COST-EVAL에 사전 검증된 모델 예측 배치가 없으므로 확장 비용 학습에는 Retention·Uplift·CLV 예측을 추가하지 않지만 POLICY-DEV 정책 선정에는 기존 공식 예측 배치를 재사용한다.

확장 모드는 POLICY-DEV 20,000명에서 Greedy로만 7개 예비비 비율을 실행한다. Seed 27103의 고정 2,000명 진단은 동일한 고객·견적을 사용해 Greedy·MILP·Hybrid를 비교한다. 20,000명 평가 결과와는 별개이며 하위 표본의 실현 비용이나 초과 확률을 추정하지 않는다.

## 기대 할인비용 보정과 경제 평가

`fit_discount_calibration()`은 기존 동결 확장 모델의 COST-FIT 출처와 고객 명부를 확인하고, 기록된 5-fold 구성으로 각 요청자의 외부 fold 예측을 재현한다. 학습 전체에 적합한 기존 추론 모델의 계수·Booster는 그대로 유지한다. 보정표는 기존 예상 총비용 125·150·200 구간을 사용하며 구간당 요청 100건과 사용 20건을 요구한다. 충분한 구간의 보정 비율도 전체 풀 쪽으로 수축하며 표본 또는 예상 할인이 부족한 구간은 전체 풀 비율을 사용한다.

`apply_discount_calibration()`은 봉인된 기본 모델·보정 지문을 확인한 뒤 할인 성분만 변경한다. 발송비와 사용 확률은 유지하며, 보정된 할인액과 총비용은 기존 Decimal 정밀도를 사용한다. 비용표는 전략과 무관하게 생성하고 실험 입력 공급자가 동일 비용표를 Runner에 한 번 전달한다. 새 Run Spec의 선택적 `stages.final_runner.reserve_percentage`는 네 발송군에 같은 비율을 적용한다. 공식 예산은 이전과 같으며 보고서의 실현 예산 사용률은 공식 예산으로 계산한다. 예비비를 선언하지 않은 기존 영수증·Run Spec은 기존 경로를 사용한다. 기존 V1 블록 실행 선언은 동결된 균일비용 계약이며 V2 운영 실행에는 별도 검증·승인된 선언이 필요하다.

단일 실험 보고서와 검증 블록 보고서는 A군 규모를 비교군과 맞춘 ITT 구매·매출 효율을 제공한다. 28일 할인 전 구매액은 검증 결제액과 해당 할인액의 합이다. 증분 결제액에는 쿠폰 할인이 이미 반영되어 있으므로 발송비 차감 지표에서 할인을 다시 빼지 않는다. 증분 지표는 관측이 불완전한 비교에서 보류한다. 예상 매출 기반 ROI 대리값은 계획에 검증된 4주 예상 순가치와 양의 예상 비용이 함께 있을 때만 계산하며 실제 ROI는 상품 원가와 정의가 확보될 때까지 보류한다.

## Official block declarations

V2 block declaration schema 2 binds each plan and receipt to the same pinned
calibrated cost model and calibration table. The Runner reconstructs the
customer-level table from verified Baseline Features and strict-past weekly
history. Receipt verification repeats that calculation. The reserve reduces
each planning limit, and realized expenditure is assessed against the full
official budget. V1 receipts continue to use their original uniform-cost
contract.

Use `python -m final_strategy.block_runner prepare-v2` to build a candidate
declaration from the pinned V1 template. Supply the calibrated-cost reference
with the two artifact paths, their file and content SHA-256 digests, and the
model family. Use `validate` with the resulting declaration SHA-256 before
launching. Prepare the declarations in the Python 3.12.3 environment with the
original Simulator runtime bytes, including LF line endings.

- `fixed_baseline_comparison` requires the SHA-pinned V1 report. The Runner
  checks each Baseline and original arm assignment against its pinned receipt.
  It places the new Replay and receipt in a fresh output directory. The
  historical cohort comparison does not supply an independent validation.
- `independent_simulator_cohort` uses a distinct pinned schedule and generates
  both worlds in the new output directory. It supports independent simulated
  evaluation under the existing design and approval limits.

The current Workflow consumes the official model inputs at execution time.
Reuse of a V1 Baseline does not imply reuse of an archived Prediction Batch.
The block report distinguishes planned value, realized marketing spend and
economic efficiency. Paid revenue already includes the coupon discount.
Realized profit and profit-based ROI remain withheld.

## 고정 Baseline 비교 실험의 최초 실행 기록

2026-12-07에 종료된 5블록 실행에서 B01~B04는 성공 영수증 검증을 통과했다. B05는
D2 MILP의 `gap_feasible` 상태에서 계획 승인을 받지 못해 Replay 전 중단됐다.
기존 고객·군 배정, 보정 Logistic + Ridge, 예비비 45%, P0 및 Solver 승인
조건은 유지했다. 전체 ITT 50,000명의 V1·V2 결과, 실현 예산 준수, Holm 검정과
최종 설정은 보류했다. 성공 블록과 실패 자료는 로컬에 보존했다.

검증 완료 4개 블록에서 기존 cutoff 이전 예측값과 고객별 비용표를 사용해
공식 예산 50%·100%·200% 계획을 비교했다. 100%는 공식 계획을 재사용했고,
나머지 시나리오는 같은 계획 알고리즘과 예비비를 적용했다. 결과 범위는
40,000명이며 48개 블록·군·시나리오 계획을 확인했다. 예상 ROI 대리지표는
(예상 증분 구매액 − 예상 쿠폰 비용) ÷ 예상 쿠폰 비용으로 계산한다. 결제액에는
할인액이 이미 반영된다. 상품 원가가 없어 실현 순이익 및 실현 ROI는 보류한다.

대시보드 디렉터리에는 README만 존재한다. 계획과 검증 보고서는 기존 CLI와
CSV·JSON 산출물로 제공하며 팀 UI 인터페이스는 변경하지 않았다.

### B05 numerical certificate and recovery

The MILP validator records an adjacent binary64 bound as a numeric certificate
only after successful Solver termination, exact arithmetic consistency of the
reported relative gap, and independently recomputing the normalized incumbent
from the selected binary vector. It retains raw Solver gap and bound, and the
original Decimal budget check still controls planning approval. Numeric
optimality and exact Decimal optimality are separate result fields.

The local `final_strategy.solver_recovery` entry point binds a one-time B05
restart to the original declaration, the preserved solver-rejection files,
the four prior success receipts, and approved runtime fingerprints. It reuses
the existing resource gate and supervisor lock. Legacy interruption recovery
and the standard technical-failure retry keep their existing scope.


## 고정 Baseline 비교 실험의 완료 결과

B05의 호환성 복구 후 다섯 블록의 성공 영수증과 동일 고객 50,000명, 군별
10,000명을 검증했다. V2의 20개 블록·발송군 모두 실현 비용이 공식 예산 이내였다.
구매율은 A 8.69%, B 9.01%, C 9.90%, D1 9.45%, D2 9.52%였다.
D2의 사전 지정 비교는 B 대비 +0.51%p, C 대비 −0.38%p였고,
두 Holm 보정 p값 모두 0.4271이었다. V2는 V1 모집단을 재사용한 비교다.
실제 순이익 및 실현 ROI는 보류한다.

동일 고객·비용·목적함수로 맞춘 30개 Greedy/MILP 계획 비교에서 MILP 29개가
수치 승인됐다. 승인 비교 중 28개에서 MILP의 Decimal 예상 순가치가 높았고
1개는 같았다. B02 D1의 100% 예산 대안 MILP는 비영 최적성 갭으로 보류됐다.
승인 해의 개선율 중앙값은 50%·100%·200% 예산에서 각각 0.1672%·0.0565%·0.0364%였다.
공식 What-if에서는 네 발송군의 세 예산 수준에 걸친 60개 블록 계획을 검증했다.

후속 [동일 입력 전역 최적성 검증](final_strategy_exact_optimality.md)은 30개
문제의 원본 Decimal 최적값을 증명했다. 공식 실험 계획의 수치 승인 상태는
기존과 같다.

## 최종 예산 최적화 설계 방향

예상 순가치 최대화를 우선해 MILP를 기본으로 선정했다. Greedy는 고속 대안과
성능 비교 기준으로 유지하고, 정확 분기 한정법은 독립 검증에 사용한다.
현재 공용 예산 API의 기본값 both와 V2의 D1 Greedy·D2 MILP 계약은 유지하고
전용 Weekly V2 CLI는 MILP를 기본으로 사용한다. Greedy 초기 해를 활용한
정확 탐색의 운영 결합은 후속 과제다. 선정 근거와 검증 범위는 위 전역 최적성
검증 문서에서 확인한다. [Weekly 운영 계약](../final_strategy/weekly_handoff.md)
