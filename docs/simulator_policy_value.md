# Simulator Weekly v2 고정 로그 정책 평가

`final_strategy.simulator_policy_value_inputs`는 raw schema 5, `weekly_104w_v1`, `kit39-weekly-4-8-13w-v2`의 공식 dataset·Feature 게시본을 읽는다. 기준 전후 각 52주와 28일 평가창을 확인하고, 원장·sidecar·Manifest·게시 로그와 39개 사전 Feature 전체를 대조한다. 로더와 소비 함수가 파일 해시와 원천 정합성을 다시 검증한다.

공식 `auto/fixed_1to1_randomized`의 최초 적격 명부, 1:1 정원, 주변 배정확률 0.5, 배정 지문이 일치해야 한다. `none`과 모든 `assign`은 거절한다. 저장 원장 검증으로 당시 RNG를 독립 재현하거나 모집단 독립성을 증명하지는 않는다. Adapter가 구성한 `ExperimentEvidence`를 공식 `experiment_log.parquet` 경로와 함께 기존 IPS에 전달한다.

## 공식 Weekly 계획 평가

```python
from final_strategy.simulator_policy_value_inputs import (
    compare_simulator_policy_values,
    evaluate_simulator_policy_value,
    load_simulator_policy_value_inputs,
    project_weekly_itt_policy,
)

source = load_simulator_policy_value_inputs(dataset_directory, feature_directory)
policy = project_weekly_itt_policy(
    source, plan, handoff, planning_inputs=planning_inputs,
)
value = evaluate_simulator_policy_value(source, policy)
difference = compare_simulator_policy_values(source, policy, another_projected_policy)
```

`plan`은 `build_strategy_decisions()`의 유효하고 승인된 `budget_100` 출력이고 `handoff`는 같은 Feature로 생성한 `adapt_weekly_predictions()` 결과다. `planning_inputs`에는 공식 계획을 만들 때 사용한 인수 중 `handoff`를 제외한 전체 설정과 적격성, 이력, 예산, 선언 비용 또는 비용 추정 입력을 전달한다. 기존 설정·선정·비용과 공식 scored 지문을 보존한다. 모델에서 명시적으로 제외되어 공식 계획상 `selected=NULL`, `send=0`인 고객에게 평가용 미발송 행동을 부여한다. 전체 ITT 행동표는 별도로 지문화한다. 계획 행 누락, 보류 및 전원 모델 제외는 오류로 처리한다. 이 규칙의 범위는 공식 Weekly Full Strategy다.

평가 결과는 최초 배정 고객 전원을 분모로 하는 28일 구매율·무세션율, 고객당 할인 후 결제액·발송비·할인비·총 마케팅 비용을 포함한다. 총 마케팅 비용은 발송비와 실험 할인액의 합이다. 검열 및 지표별 보류는 기존 IPS가 담당한다. 현재 공식 104주 게시본에는 28일 평가창 전체가 포함된다. 비용 추정의 `withheld`는 이미 유효한 계획의 관측 보상 평가와 별개다. 비교의 차이는 왼쪽 정책 − 오른쪽 정책이다.

계획의 내부 일관성을 확인한 뒤 기존 공식 계획 생성기와 Solver를 같은 사전 입력으로 실행한다. 고객별 결정·비용, 선정 집합, Solver 상태, 승인 상태와 공식 결정 지문을 대조한다. Greedy의 기존 정렬 규칙과 MILP의 기존 설정을 사용한다. 복수 최적해나 실행 제한으로 선정 고객이 다르면 평가를 거절한다. 목적함수나 비용 합계가 같아도 고객별 행동이 다르면 별개 정책이다.

소비 시 최초 투영에서 별도로 보관한 사전 입력 사본을 사용해 공식 계획과 전체 ITT 행동표를 다시 구성한다. 자체 seal은 내용 확인용이고 Solver 재현을 대체하지 않는다. 투영과 소비는 같은 프로세스에서 수행하며, 다른 프로세스에서는 원본 계획과 계획 입력으로 다시 투영한다. 이 검증은 제출한 사전 입력과 정책의 재현성을 확인한다. 입력 자체의 실제 모델 추론, 과거 발행 또는 실제 사전 동결 증거는 별도로 확보해야 한다.

scored 행의 후보 플래그 및 정수 행동은 투영 전에 검사한다. 공식 Feature, 통합 예측의 실제 모델 선언, 고객별 cutoff와 모델별 예측 기간을 검증한다.

## Phase C

공식 Weekly v2 게시본과 같은 cutoff의 `WeeklyStrategyInputs`를 `analyze_simulator_uplift()`에 전달한다. 이 함수는 원천 파일과 KIT39 및 예측 인계를 소비 시점에 다시 확인하고, 원본 `experiment_log.parquet` 경로와 Manifest의 체크섬에 연결된 `ExperimentEvidence`로 기존 `analyze_uplift()`를 실행한다. 분석에는 최초 배정 명부 전원의 scored 예측과 완전 관측된 28일 구매값이 필요하다. 혼합 명부는 거절된다. Phase D 평가에서는 별도의 기존 전체 ITT 투영으로 제외 고객을 보존한다.

```python
from final_strategy.policy_candidates import generate_candidates
from final_strategy.policy_model import ResidualConfig
from final_strategy.simulator_policy_value_inputs import (
    analyze_simulator_uplift,
    load_simulator_policy_value_inputs,
    search_simulator_weekly_fixed_log,
)

development = load_simulator_policy_value_inputs(dev_dataset, dev_features)
analysis = analyze_simulator_uplift(
    development, dev_handoff, roles=roles, split=split_evidence,
    cuts=(0.1,), min_arm=20, min_events=5,
    model_config=ResidualConfig(),
)
candidates = generate_candidates(
    analysis, version="phase-c-development-1", max_candidates=12,
    max_splits_per_feature=3, max_rule_groups=2,
)
evaluation = load_simulator_policy_value_inputs(eval_dataset, eval_features)
result = search_simulator_weekly_fixed_log(
    evaluation, candidates, handoff=eval_handoff,
    method="exhaustive", seed=7, max_evaluations=12,
    planning_inputs=eval_planning_inputs,
)
```

`roles`는 전체 고객마다 정확히 한 행의 `customer_id, role`을 제공하는 DataFrame이다. 호출자가 `SplitEvidence`에 namespace, 분할·상류 모집단 출처, 필요한 상류 고객 명부 및 OOF 근거를 선언한다. `train`으로 선택적 잔차 모델을 학습하고, `discovery`에서 임계값을 발견하며, `confirmation`에서 지지를 확인한다. `model_config=None`이면 구간 진단만 수행한다. 양수 구매 지지가 부족하면 생성기는 지지되지 않은 규칙을 제외하고 P0를 유지한다. 기존 P1~P4 탐색 규칙과 사람이 설계한 H 계열 프로필은 각각의 출처를 유지한다. `candidates.policies`를 `run_policy_search()`에 전달한 결과는 기존 `evaluate_policy_value()`·`compare_policy_values()`에서도 사용할 수 있다.

`selection`·`final` 역할이 개발 로그에 함께 있으면 초기 계약 검증이 해당 Outcome을 읽는다. 미열람 평가가 필요한 경우 개발에 포함하지 않은 공식 게시본을 따로 보관하고 후보를 동결한 뒤 평가한다. 동일한 개발 로그의 평가와 분할 선언은 탐색 근거로 해석한다. 위 표본·사건 기준은 호출 예시다.

8명 공식 게시본은 원천 연결과 0사건 보류를 검증하는 데 쓰였다. 양수 구매 및 후보 지지는 합성 fixture로 검증한다. 공식 CLV 추론을 사용한 경우에도 합성 Retention·Uplift 입력과 구분한다. 로컬 Weekly v2 Retention 추론, 공식 Weekly 호환 Uplift 인계, 독립 최종 평가 코호트는 추가 검증이 필요하다.

## Phase D

`search_simulator_fixed_log(source, candidate_set, handoff=..., method=..., seed=..., max_evaluations=..., search_inputs=...)`는 전원 scored인 경우 기존 Phase A와 Phase D를 호출한다. `search_inputs`는 기존 `run_policy_search()` 인수이며 `inputs`는 해당 handoff의 통합 예측이다.

```python
from final_strategy.simulator_policy_value_inputs import search_simulator_weekly_fixed_log

result = search_simulator_weekly_fixed_log(
    source, candidate_set, handoff=handoff,
    method="exhaustive", seed=7, max_evaluations=3,
    planning_inputs=planning_inputs,
)
```

새 진입점은 전원 scored와 scored/excluded 혼합 명부를 모두 지원한다. 후보마다 공통 계획 인수를 복사하고 `profile`만 해당 후보로 지정해 공식 `budget_100`을 만든다. 공식 계획을 재현하고 전체 ITT 행동표로 투영한 뒤 기존 IPS 및 P0 대응 비교를 호출한다. 기존 선정과 비용을 보존하고 명시적 모델 제외 행에만 평가용 미발송을 적용한다. `segmentation_eligibility`는 공식 Weekly 계획 인수가 아니므로 거절한다.

원천 검증 실패와 전원 모델 제외는 탐색 오류로 반환한다. 비용 보류, 무효·미승인 계획, Solver 재현 불일치는 후보의 `status="held"`, `hold_stage="planning"`으로 기록한다. 계획이 유효한 경우 IPS 지표의 기존 보류 사유를 유지한다. `p0_hold_reason`으로 P0 미등록, 미실행, 계획 또는 구매 지표 보류를 확인할 수 있다. P0의 평가가 가능해야 비교 입력으로 사용할 수 있고, 구매 지표만 보류된 경우 비교도 지표별로 보류한다. 비교 시 계획 재현이 보류된 쌍은 `comparison_holds`에 기록하며, 해당 시도도 `comparison_calls`에 포함한다.

고정 로그의 `independent_observations`는 0이다. 두 진입점은 같은 후보 등록·중복 제거·탐색 순서 및 P0 비교 루프를 사용한다. 독립 Bandit의 생산자 검증 차단이 적용된다.

`WeeklyITTFixation(scope, policy.content_sha256)`은 기존 `ScopedPolicyFixation` 선언을 평가용 행동표와 계획 요약의 정확한 지문에 연결한다. 실제 사전 동결과 Outcome 미접근의 독립 증거는 별도로 확보해야 한다. 이 연동 결과는 탐색적 점추정이며 인과 효과 및 발송 승인을 부여하지 않는다. 혼합 연결은 보존된 seed17 공식 1:1 게시본 8명에 합성 예측·비용을 연결해 검증했다. 이 게시본의 28일 구매는 0건이며, 양수 구매 보상은 별도의 합성 원장으로 검증했다. 실제 모델 성능, 비용 예측 성능, 자연 발생 실패 과금, ROI는 이 검증 범위 밖이다.
