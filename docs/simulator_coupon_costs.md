## Simulator 게시본 연결과 비용 검증

공식 104주 게시본은 `load_simulator_cost_inputs(dataset_directory, feature_directory)`로 읽는다.
현재 raw schema 5와 KIT39 Weekly v2(`kit39-weekly-4-8-13w-v2`)의 1:1 `auto` 배정, 완전 관측, 정상 발송·Control을 지원한다.
이 Adapter는 과거 Weekly v1, Legacy 및 혼합 버전 게시본을 거절한다. 범용 비용 추정기의 기존 입력 지원은 유지한다.
원천 SQLite와 sidecar를 감사하고 원천에서 다시 만든 실험 로그를 게시 Parquet와 비교한다.
비용 분류에 쓰는 구매 건수와 snapshot 키는 Simulator의 공식 Feature 생성기로 다시 계산해 대조한다.
추정이나 평가에서 자료를 소비할 때 게시본을 다시 읽고 노출, 주문, Feature, 코호트와 출처를 대조한다.
지정 배정 및 전원 미발송 원장은 `diagnostic=True`로 필드 매핑을 점검할 수 있다.
이 결과는 Simulator 비용 학습 및 성능 평가에서 거절된다. 범용 추정기는 일반 운영 비용의 계약을
그대로 유지하며, 진단 코호트의 출처로 계산된 비용은 공식 계획에서 거절된다.
사용 가능 범위는 Simulator의 기록 발송비이며,
실패 요청의 과금이나 별도 청구 확정 근거는 현재 입력 계약에 포함되지 않는다.

`estimate_simulator_coupon_costs(history, target_features, config=..., frozen_at=...)`는 검증된
Weekly 출처를 기존 추정기에 연결한다. `purchase_count_4w`는 직전 4주(28일)의 구매 횟수로,
원천 대조와 비용 Feature 지문에 사용한다. 구매 횟수로 그룹을 나누려면 `purchase_count_4w_threshold`를 지정한다.
기존 104주 관측 종료가 이미 지나고 평가 기준일 전인 동결시각을 지정한다.
서로 다른 생성 seed가 같은 고객 ID를 다시 발급할 수 있으므로 공식 명부 분리도 필요하다.
공식 계획용 비용을 만들려면 `target_source`에 검증 가능한 대상 게시본을 전달한다.
Replay의 미발송 baseline은 진단 모드로 읽어 대상 Feature의 원천 증거로만 사용한다.
대상 DataFrame만 전달하면 Weekly schema만 확인한 기술용 추정치가 생성되며 계획에서 거절된다.

`freeze_coupon_costs(estimate)`의 문서와 SHA는 추정 규칙, 출처, 대상 비용 Feature, 비용표와
결과 상태를 연결한다. `evaluate_coupon_costs(..., frozen_costs=...)`는 이 문서가 현재 추정치와
일치하는지 확인하고, 과거 입력과 검증 snapshot으로 추정치를 재현한 뒤 실제 요청 고객에서
지표를 계산한다. 로컬 문서와 선언한 날짜를 검증해도 실제 사전 동결이나 Outcome 미접근은
입증되지 않는다. 평가 결과는 `evaluation_scope="technical_only"`,
`pre_outcome_freeze="unverified"`, `confirmatory_approved=False`를 유지한다.
대상 게시본의 무결성 검증은 원장과 결과 로그를 읽지만, 비용 추정 함수에는 대상의 사전
Feature만 전달된다.

보고서의 편향은 예상값에서 관측값을 뺀 값이다. 예상 총액은 정확한 십진 문자열,
실제 총액은 정수 minor, 평균과 오차는 수치 지표로 반환한다. 실제 사용 0건이면 조건부
할인 지표는 NULL이다. 예산이 있으면 단일 코호트의 초과 여부와 금액 tick을 비교한다.
반복 캠페인의 초과 빈도와 모집단 독립성 증명은 별도의 증거가 필요하다.

보존된 Simulator 1:1 파일럿은 요청·발송비와 미사용 보류 계약을 검증했다. 양수 할인과 수치
정확성은 Fixture로 검증했다. 생성 시점 고객 ID 분리, 충분한 자연 사용 표본 및 실패 과금 증거는
후속 범위다. Simulator checkout과 장바구니 코드가 바뀌면 공식 게시본·비용 Feature·쿠폰 주문
참조, 자연 사용·할인 분포와 실현 예산 초과를 다시 검증한다.
