# 모델 예측을 연결하는 쿠폰 전략 출력

이 모듈은 기존 Retention·CLV와 외부 Uplift 예측을 같은 고객·같은 기준일에 맞춰 연결한다.
새 예측 모델이나 생성기의 잠재 반응 유형을 만들지 않는다. 필수 Churn/Uplift/CLV batch 자체가
없으면 입력 오류로 거절한다. batch가 제공한 미관측·산출 불가 값은 0으로 채우지 않고
`availability.csv`에 이유를 남기며 해당 고객에게는 발송하지 않는다.

## 입력과 시간 계약

`load_feature_store(features_dir)`는 기존 체크섬·원장과 공통 `time_spec`의 4/8/13주 정의를 검증한다.
달력월·30/60/90일 자료를 이 주간 계약으로 조용히 해석하지 않는다. `PredictionBatch`는 frame,
`PredictionMetadata`와 선택적인 `producer_metadata`를 받는다. 모델 frame은 대상 고객을
정확히 한 번씩 덮어야 하며 `(dataset_id, customer_id, as_of_at)`과 원장 체크섬·통화·단위를
바꿀 수 없다. 서울 월요일 00:00 기준이며 `input_cutoff_at == as_of_at`이다.

| 역할 | 허용 열 | 정답 의미·예측 종료 |
|---|---|---|
| churn | `churn_prob` 또는 `churn_probability` | 미래 4주 무방문 확률, `t0 + 4주` |
| uplift | `p0/p1` 또는 `purchase_probability_no_coupon/coupon` | 미발송/발송 시 4주 내 구매 확률, `t0 + 4주` |
| clv | `clv` 또는 `predicted_clv_12m` | 미래 52주 할인 후 실결제액, `t0 + 52주` |
| gross_4w | `predicted_gross_4w_if_purchase` | 4주 내 구매 조건부 할인 전 총매출, `t0 + 4주` |

`uplift_score`는 항상 `p1 - p0`이다. Retention의 이탈 확률을 구매 `p0/p1`로 바꾸지 않는다.
52주 CLV를 4주 매출 대신 쓰지 않는다. CLV·Retention이 제공하는 전략 handoff를 그대로
`PredictionBatch(frame, metadata, producer_metadata)`로 감쌀 수 있다. 모델 버전·대상 정의·기간을
각 batch에 선언한다. 관측 104주는 과거 52주·미래 52주, 최소 이력 13주, 적격·쿠폰 유효·Uplift
결과는 4주이며 CLV 입력은 기준일 직전 13주다. 관측 누락을 0매출로 해석하지 않는다.
CLV의 `policy_condition`이 선언되어 있으면 `control_no_coupon`만 허용한다. 오래된 5항목
handoff에 그 선언이 없으면 호환은 유지하되 무발송 조건이 검증되었다고 주장하지 않는다.

## 10개 고객 출력과 6개 업무 세그먼트

`customers.csv`의 열은 다음 10개로 고정한다. 출처 키와 상태는 별도 파일에 보존한다.

`customer_id, churn_prob, p0, p1, uplift_score, clv, segment, priority_score, send, expected_net_value`

main에는 전략 실행 코드가 없고 `docs/request.md`의 6개 분류 예시만 있다. 따라서 이 구현은
아래 완전한 업무 규칙을 명시하며, 경계와 발송 허용 그룹은 `DecisionConfig`로 반드시 입력한다.
데이터에 6개 유형이 모두 나타나도록 강제하지 않는다. Tianchi의 6개 행동 페르소나와도 다르다.

| segment | 규칙 |
|---|---|
| newly_observed | 관측 이력이 `new_history_weeks`보다 짧음. 실제 가입일·잠재 lifecycle을 추측하지 않음 |
| high_value_persuadable | 신규가 아니며 양의 구매 Uplift·설정한 이탈 위험 이상·고가치 |
| low_value_persuadable | 위 조건의 저가치 |
| high_value_sure_thing | 신규가 아니며 구매 Uplift가 0 근처·미발송 구매 확률 높음·고가치 |
| high_value_no_action | 나머지 고가치 고객 |
| low_value_no_action | 나머지 저가치 고객 |

Uplift 4유형은 양의 효과 Persuadables, 음의 효과 Sleeping Dogs, 0 근처에서 높은/낮은 `p0`를
Sure Things/Lost Causes로 구별한다. 이탈 위험은 별도의 업무 대상 필터로만 사용한다.
Sleeping Dogs는 다른 분류·예산과 관계없이 발송하지 않는다. 이 네 유형은 모델 예측에 대한
업무적 분류이며 개인의 반사실적 반응 유형을 식별했다는 뜻이 아니다.

## 비용·우선순위·예산

통화와 최소 금액 단위는 명시적으로 일치시킨다. `SOURCE_UNSPECIFIED/0.01`을 KRW로
바꾸지 않는다. 할인 기대비용은 발송비와 별개인 **발송 1회당 무조건부 기대 할인액**이다.
설정의 `expected_discount_per_send`로 시나리오 가정을 주거나, 같은 고객·기준일·4주 종료의
`expected_discount_if_sent` 예측표를 준다. 소매 쿠폰은 최고 단가 품목 1개에 10%를 적용하므로,
4주 총매출의 10%를 할인비로 임의 대입하지 않는다.

```
expected_incremental_revenue = (p1 - p0) * predicted_gross_4w_if_purchase
expected_coupon_cost = send_cost + expected_discount_if_sent
expected_net_value = expected_incremental_revenue - expected_coupon_cost
priority_score = max(p1 - p0, 0) * clv
ROI = (선택 고객의 예상 증분 매출 - 예상 쿠폰 비용) / 예상 쿠폰 비용
```

위 매출식은 쿠폰 유무의 구매 조건부 총매출이 같다는 계획 가정이다. 관측된 실제 이익이나
확인된 쿠폰 인과효과가 아니다. `expected_net_value`는 **발송한다면**의 값이며, 합계는 `send=1`
고객만 더한다. 발송 허용 그룹 중 양의 순가치 고객을 우선순위 순서로 예산 내 선택하는 그리디
근사다. 전역 최적해를 주장하지 않는다. 50%·100%·200% 예산에서도 같은 고정 예측을 사용한다.
비용 0의 ROI는 무한대로 만들지 않고 unavailable이다. 현금이 미관측인 Tianchi의 금전 ROI도
unavailable이며 구매일수 proxy를 돈으로 바꾸지 않는다.

## 실제 전략 평가와 그래프

실제 `strategy_group`과 4주 관측 결과를 `strategy_evaluation`에 넣으면 군별 고객 수·전환율·이탈률·
고객당 순매출·비용·ROI·A 대비 차이를 반환한다. 통계 추론에는 아래 선언을 검증해야 한다.

- 무작위 군 배정, 모델·전략 사전 동결 시각, 독립 평가용 cohort
- 모델 개발 고객 `(dataset_id, customer_id)` 목록과 평가 고객의 비중첩
- 배정 시각과 같은 t0, 완전히 관측한 동일 4주 결과
- 사전에 정한 A 기준 군·비교 군 목록·주 지표

평가 metadata에는 `strategy_randomized_assignment=true`로 고객 단위 전략군의 무작위 배정을
별도로 선언하고 `strategy_groups`와 `primary_metric`도 명시한다. 쿠폰 자체가 무작위 배정되었다는
선언만으로 사후 선택한 전략군을 RCT로 취급하지 않는다. 목록이나 주 지표 선언이 빠져도
추론을 제공하지 않는다. 기준 군은 A로 고정한다.

이 조건을 만족하지 않으면 관측 요약만 제공하고 인과 ROI·차이의 신뢰구간·p값을 만들지 않는다.
이항 지표는 큰 표본에서 기존 ITT의 두 비율 Z 검정을 사용하고 작은 기대빈도는 Fisher 정확 검정으로
처리한다. 95% 차이 구간은 Wilson 구간의 Newcombe 결합, 금액 지표는 Welch 구간·검정이다.
미리 선언한 모든 비-A 군의 주 지표 비교를 한 family로 두고 Holm 보정한다. 관측치가 없는 군도
비교 family에서 빼서 보정을 완화하지 않는다. ROI는 A와의 평균 `(gross-discount-send)` 차이를
평균 `(discount+send)` 비용 차이로 나누며 양의 증분 비용이 없으면 계산하지 않는다.
실제 금액 입력은 할인 전 `gross_revenue_minor`, 할인액 `discount_minor`, 발송비
`send_cost_minor`를 별도로 요구한다. main과 동일하게 `paid_revenue_minor`/`paid_minor`/
`net_revenue_minor`를 함께 주면 `gross-discount`, `net_after_marketing_minor`를 주면
`gross-discount-send`와 일치해야 한다. 전략 요약의 `net_revenue_per_customer`는 마케팅비까지
차감한 고객당 순가치다.
실결제액·순매출을 gross로 alias하지 않는다. 예를 들어 A의 gross 80·비용 0과 B의 gross 100·
paid 90·할인 10·발송비 1이면 증분 gross 20, 비용 11, 증분 순가치 9, ROI는 `9/11`이다.

Qini는 독립 평가의 실제 4주 구매·무작위 배정·알려진 propensity의 IPW 누적 구매 증가로 그린다.
모델별 곡선과 `fraction * 전체 IPW 효과`의 Random targeting 기준선을 함께 준다. 이것은 RL의
무작위 발송 정책과 다른 평가 기준선이다. 동점 score block 말미만 곡선에 넣으며 수치 동점은
소수 12자리로 구별한다. 상수 점수 모델의 Qini 면적은 0이며 입력 행 순서로 성능을 만들지 않는다.

`write_outputs`는 아래 6개 그래프를 PNG/PDF 및 CSV 데이터로 함께 저장한다. 필요한 실제 자료가
없으면 수치 0의 가짜 곡선 대신 unavailable 이유를 표시한다.

1. 이탈 위험 분포
2. Uplift 4유형 산점도(x=p0, y=p1-p0)
3. 6개 업무 세그먼트(x=Uplift, y=52주 CLV, 색=이탈 위험)
4. 모델별 Qini·Random targeting 기준선
5. 예산 50%·100%·200% ROI
6. 실제 전략군별 주 지표와 95% 구간

## 실행

### 팀 브랜치의 human profile 연결

`origin/feat/final_strategy`의 `11a1fcd`가 정의한
`strategy_profiles.build_strategy_profiles`와 선언 dataclass·구성 지문을 재사용한다.
`profiles.policies`에는 P0/H0/H1/H2/H3/H4-R/H4-V가 들어가며 P0와 H0는 행동 지문이 같다.
임계값·버전·출처는 호출자가 명시해야 한다. 검증된 효과나 자동 발송 권한을 뜻하지 않는다.

| profile | 엄격한 구매 Uplift 진입 기준 |
|---|---|
| P0, H0 | 0 초과 |
| H1 | 공통 기준 초과 |
| H2 | 고위험은 `risk_high`, 저위험은 `risk_low` 초과 |
| H3 | 고가치는 `high_value`, 나머지는 `standard_value` 초과 |
| H4-R | 고위험/고가치, 고위험/일반, 저위험/고가치, 저위험/일반에 a/b/c/d |
| H4-V | 같은 순서에 a/c/b/d |

팀 선언의 내부 분류는 이탈확률0.5 이상과 CLV 상위 `ceil(20%×고객 수)`를 사용한다.
동점 CLV는 고객 ID로 정렬한다. 완전한 예측이 있는 원래 cohort에서 한 번 계산하며
profile별 후보·예산에 따라 순위를 다시 매기지 않는다. 이12개 내부 분류는 최종6개 업무
세그먼트와 별개다. `build_decisions(..., profile=profile)`은 기존 업무 대상·금액·예산 조건에
해당 profile의 gate를 추가한다. 따라서 효과 비교는 같은 입력·비용·설정으로 해야 한다.

```python
from final_strategy import build_strategy_profiles, build_decisions
profiles = build_strategy_profiles(**declared_profile_thresholds)
profile = next(p for p in profiles.policies if p.policy_id == "H4-R")
result = build_decisions(features, predictions, config, profile=profile)
```

CLI에서는 `--profile-declarations profiles.json --profile H4-R`을 함께 지정한다.
JSON 키는 `version`, `threshold_source`, `common`, `risk_high`, `risk_low`, `high_value`,
`standard_value`, `h4_r`이며 마지막 값은 a/b/c/d 객체다. 선언·지문은 metadata에,
고객별 내부 분류·gate는 `graph_data/human_profile.csv`에 저장한다.

기존 `PredictionBatch(frame, metadata, producer_metadata)`와 DataFrame을 반환하는
`integrate_inputs` 계약은 유지한다. 원격의 score 단독 `IntegratedInputs`·solver/search API는
이 어댑터의 입력이 아니다. 예측 기간·출처가 검증된 구매 p0/p1을 제공해야 하며,
이탈확률이나 uplift score만으로 구매확률을 만들지 않는다. 팀 선언에 필요한 타입만
`profile_contract`에 두며, 새 학습기·solver를 실행하지 않는다.

```python
from final_strategy import PredictionBatch, DecisionConfig, load_feature_store, build_decisions, write_outputs

features = load_feature_store("DATA/features")
predictions = {
    "churn": PredictionBatch(retention.frame, retention.metadata, retention.producer_metadata),
    "clv": PredictionBatch(clv.frame, clv.metadata, clv.producer_metadata),
    "uplift": PredictionBatch(purchase.frame, purchase.metadata, purchase.producer_metadata),
    "gross_4w": PredictionBatch(clv.gross_4w, clv.gross_4w_metadata, clv.producer_metadata),
}
# 경계값·발송비·기대 할인액은 사업에서 사전에 정한 명시적 설정이다.
config = DecisionConfig(**CONFIG)
result = build_decisions(features, predictions, config)
write_outputs(result, "NEW_OUTPUT", qini=held_out_qini, strategy=held_out_strategy)
```

없는 `gross_4w` batch는 dict에서 빼면 된다. 예산 계산은 unavailable이고 다른 예측은 유지된다.
CLI는 기존 모델 파일을 새로 학습하지 않고 파일 handoff를 결합한다.

```sh
PYTHONPATH=simulator/src:. python -m final_strategy --features DATA/features \
  --predictions prediction_batches.json --config decision_config.json --output NEW_OUTPUT
PYTHONPATH=simulator/src:. python -m pytest -q final_strategy/tests
```

`prediction_batches.json`은 역할별 `frame`(CSV/Parquet 경로), `metadata` 5항목,
선택적 `producer_metadata`를 담는다. 최종 10열과 별개로 `customer_identity.parquet`,
`availability.csv`, `segment_summary.csv`, `budget_summary.json`, `budget_what_if.csv`,
`graph_data/`, `graphs/`, 체크섬 `manifest.json`을 저장한다. 기존 출력은 덮어쓰지 않는다.
다중 모델 Qini는 `--qini-outcomes factual.parquet --qini-predictions qini_batches.json`으로
지정하며 JSON 키를 역할 대신 모델명으로 둔다. 전략 결과는 `--strategy-outcomes`로 지정하고
전략 평가의 최초 배정표는 CLI의 `--strategy-assignments`, Python의
`strategy_evaluation(..., assignments=...)`로 전달한다. 고객·데이터셋·기준시각,
snapshot·원장 SHA, 배정 시각·전략군과 원래 배정 확률이 필요하다. 비교에 쓰는 결과는
`outcome_observed=True`이고 4주 관측이 완료되어야 한다. 최초 명부가 없거나 검열된
경우 A 대비 추론을 보류한다. 실현 비용은 실제 발송 상태와 정수 minor 금액으로 검증한다.
두 평가의 무작위 배정·동결·독립 표본 선언은 `--evaluation-metadata` JSON으로 제공한다.

`decision_config.json`의 작은 계약 검증 예시는 아래와 같다. 금액은 위에 선언한 단위이며
이 숫자를 실무 임계값·추정 할인 비용으로 채택한다는 의미는 아니다.

```json
{
  "budget": 60, "send_cost": 10, "expected_discount_per_send": 20,
  "currency": "SOURCE_UNSPECIFIED", "amount_unit": "0.01",
  "high_value_threshold": 100, "churn_threshold": 0.5,
  "uplift_tolerance": 0.05, "baseline_purchase_threshold": 0.5,
  "new_history_weeks": 13,
  "eligible_segments": ["newly_observed", "high_value_persuadable", "low_value_persuadable"]
}
```

## V2 공식 설정으로 Weekly 계획 실행

`weekly-v2`는 기존 공식 모델 API로 한 cutoff의 예측을 통합하고, 동결 P0와
`extended_linear`(Logistic + Ridge) 및 동결 할인비 보정표를 적용한다.
정책 세그먼트와 Priority Score는 52주 CLV를 계속 사용한다. 발송 후보 선정은
`expected_net_value_4w_v1`의 양수 예상 순가치를 최대화한다. 기본 MILP는
Weekly 운영 경로 전용 120초(시나리오당), 상대 Gap 0, `allow_unproven=False`이며 기존 전처리와
수치 승인 조건을 사용한다. 기존 공용 Solver 설정과 실험 Runner는 10초를
유지한다. 보존 B01 10,000명 진단에서는 10초 실행이 HiGHS 전처리 중 시간
제한에 도달해 후보 해를 얻지 못했다. 30초에서 50%·100%·200% 예산이 모두
기존 승인 기준을 충족했다. 이는 제한을 늘리기 전 보존된 진단이다. 실행 환경과 입력에 따라 120초 이내에도 승인되지 않을 수 있다.

Repository 루트에서 기존 공식 모델 런타임을 사용한다.

```bash
PYTHONPATH=simulator/src:. python -m final_strategy weekly-v2 \
  --config /path/to/weekly-v2.json --output /path/to/new-plan
```

설정 파일의 경로는 설정 파일 디렉터리 기준이다. 설정의 전체 필드는 다음과 같다.
예시의 테이블 SHA-256과 HistoryContext는 같은 cutoff의 실제 자료로 채운다.

```json
{
  "features": "publication/features",
  "raw_dataset": "publication/dataset",
  "models": {
    "retention_bundle": "artifacts/retention/bundle.joblib",
    "uplift_model": "artifacts/uplift/hlearner.pkl",
    "clv_model_dir": "artifacts/clv"
  },
  "policy": "artifacts/00-P0.json",
  "calibrated_cost": {
    "version": "calibrated_customer_cost_v2",
    "family": "extended_linear",
    "model_path": "artifacts/frozen-cost-models.json",
    "calibration_path": "artifacts/calibrators.json",
    "model_file_sha256": "6be579ef5c3bf8cf9bcf1a5172039e66b8776e537153545900d410ee4c752552",
    "calibration_file_sha256": "d981575abb49fae2a31b12fa33034ddba514751f676bbf0a3687a10b142443ba",
    "model_sha256": "75a3ed6e148743ba3e7720927dd7b0b064961a5d76405df1fde671a8206baa27",
    "calibration_sha256": "fdab55982115656ccad20075d1e491ac76d4368f64c379105f114dd92d203160"
  },
  "budget": {"amount": "55204.760000", "currency": "<snapshot currency>", "amount_unit": "<snapshot amount_unit>"},
  "eligibility": {"path": "eligibility.parquet", "sha256": "<SHA-256>"},
  "coupons": {"path": "coupons.parquet", "sha256": "<SHA-256>"},
  "redemptions": {"path": "redemptions.parquet", "sha256": "<SHA-256>"},
  "history_context": {
    "dataset_id": "<snapshot dataset_id>",
    "raw_database_sha256": "<source raw SHA-256>",
    "observed_until_at": "<snapshot UTC cutoff>",
    "known_at": "<snapshot UTC cutoff>",
    "source_id": "<pre-cutoff history producer>",
    "version": "<history contract version>"
  }
}
```

- `features`에는 공식 `feature_store.parquet`, `clv_weekly_inputs.parquet`와
  두 파일을 결합하는 manifest가 필요하다. `raw_dataset`의 schema 6 SQLite
  및 raw manifest는 동일한 데이터셋·cutoff·원장 SHA에 맞아야 한다.
- `eligibility`, `coupons`, `redemptions`는 기존 Retention Strategy의
  `ELIGIBILITY_COLUMNS`, `COUPON_COLUMNS`, `REDEMPTION_COLUMNS` 계약을 사용한다.
  적격성 자료는 모델 제외 고객까지 포함한 전체 Feature 명부를 정확히 덮어야 한다.
  쿠폰 이력·사용 자료는 cutoff 이전 범위의 검증된 게시본을 사용한다.
- 모델 번들, P0, 비용 모델과 보정표는 공식 V2 동결 기록의 외부 아티팩트다.
  검증된 원본을 배포하고 그 경로를 지정한다. 코드에 고정한 공식 선언,
  파일 및 버전 지문과 대조하며 CHURN·Uplift·52주 CLV·4주 조건부 구매액
  모델을 각각 확인한다. 새 모델 릴리스를 채택하려면 아티팩트와 운영 조건의 검증이 필요하다.

`budget.amount`는 공식 예산이다. What-if의 50%·100%·200% 공식 예산에
각각 45% 예비비를 적용한 뒤 기존 비용 tick으로 내린다. 기본 계획은 한 번
계산한 100% 결과를 그대로 사용한다. 시나리오 간 예측, P0 및 비용표는 유지된다.
예비비와 예상 비용 제약은 실현 지출의 상한을 보장하지 않는다.

| 출력 | 용도 |
| --- | --- |
| `policy_segment_summary.csv` | 12개 정책 세그먼트의 인원·비율과 평균 이탈확률·Uplift·52주 CLV. 비율 분모는 채점된 고객 |
| `segment_summary.csv` 및 기존 그래프 | 기존 6개 업무 그룹 |
| `decision_audit.csv`, `customers.csv`, `availability.csv` | 기본 100% 계획의 우선순위, 선정·제외·보류와 정책 지문 |
| `budget_summary.json`, `budget_what_if.csv` | 공식·계획·예약 예산, 예상 비용, 잔액, 선정 인원, 예상 순가치, ROI 대리지표, Solver 승인 및 Gap. 인접 승인 시나리오의 예상 비용이 증가한 경우 추가 예상 비용당 예상 순가치 증가량 제공 |
| `metadata.json`, `manifest.json` | 모델 제외 수, 원장·외부 아티팩트 지문 및 산출물 체크섬 |

종료 코드 0은 승인된 계획으로, 정상 0명 선정을 포함한다. 입력·아티팩트 오류는
코드 1로 실패한다. 목적함수 계산 불가 또는 Solver 미승인·예산 위반은 보류
상태로 기록하며 기본 계획이 보류되면 코드 2다. What-if에서 보류된 시나리오의
선정 수와 경제 지표는 비워 둔다. 승인 여부와 관계없이
`dispatch_authorized=False`다. 예상 ROI 대리지표는 예상 순가치 ÷ 예상 쿠폰
비용이며, 실현 ROI는 상품 원가와 정의가 없어 보류한다.

기존 `--engine-plan`, Python 계획 API 및 `run experiment`를 계속 사용할 수 있다.
`weekly-v2`는 공식 모델 호출과 계획 저장을 연결하며 Simulator 생성, Replay,
모델 학습, 정책 탐색 및 발송을 수행하지 않는다. Dashboard는 위 파일을 소비하며
실험 통계는 기존 공식 A/B 보고서를 사용한다.

### Dashboard 파일의 주요 필드와 표시 규칙

CSV에서 고객 ID와 지문은 문자열, 개수와 발송값은 정수로 읽는다.
비율과 확률은 0~1 범위이며 화면에서만 백분율로 변환한다.
금액과 점수에서 Decimal을 사용하는 필드는 CSV의 문자열 표현과 JSON의
문자열 표현을 유지한다. 금액은 해당 snapshot의 `currency` 및
`amount_unit`를 따르며, 예산·순가치 합산에는 이진 부동소수점을 쓰지 않는다.
CSV 빈 칸과 JSON `null`은 자료 없음 또는 보류를 뜻한다.

| 파일 | 주요 필드, 단위 및 분모 |
| --- | --- |
| `policy_segment_summary.csv` | `segment_id`는 정책 세그먼트 키, `customer_count`와 `population_count`는 사람 수다. `customer_ratio`의 분모는 해당 snapshot의 채점 고객 전체다. 평균 이탈확률·Uplift·52주 CLV는 해당 세그먼트 내 고객으로 계산하며 빈 세그먼트의 평균은 비워 둔다. |
| `segment_summary.csv` | `segment`는 기존 6개 업무 그룹, `customers`는 그룹 인원이다. `share`의 분모는 모델 제외를 포함한 전체 명부다. 모델 제외 등 분류할 수 없는 행이 있으면 표시된 그룹 비율 합계가 1보다 작을 수 있다. 기본 계획이 보류되면 `sends`는 비워 둔다. |
| `decision_audit.csv` | `customer_id`, `snapshot_id`, UTC `as_of_at`으로 계획 행을 식별한다. `segment_id`와 `priority_score`는 정책 분류와 52주 가치 점수다. `selected`와 `send`는 0·1 또는 빈 값이다. `status`, `row_state`, `plan_state`, 모델·적격성·정책 제외 사유를 함께 표시한다. 빈 발송값은 유효한 미선정 0과 구분한다. 모델 제외 행의 `send=0`은 모델 제외 상태와 함께 표시한다. |
| `budget_summary.json` | `official_budget`, `planning_budget`, `reserved_amount`, `expected_cost`, `remaining_budget`, `expected_net_value`는 금액이다. `send_count`는 승인된 계획의 선정 인원이다. `accepted_for_planning`은 Boolean이며 `status`, `solver_status`, `optimality_gap`으로 승인 또는 보류의 근거를 확인한다. |
| `budget_what_if.csv` | `scenario_id`는 `budget_050`, `budget_100`, `budget_200`이다. `budget_ratio`는 0.5·1·2 배율이다. 각 행에 공식·계획·예약 예산, 남은 계획 예산 및 승인 상태를 기록한다. `marginal_net_value_per_additional_expected_cost`는 연속한 두 시나리오가 승인되고 예상 비용이 늘었을 때만 계산한다. |
| `metadata.json` 및 `manifest.json` | `model_excluded_count`, 모델·정책·비용·원장 지문과 시나리오별 Solver 근거는 metadata에 있다. manifest의 `file_sha256`과 `customers`로 파일 무결성과 전체 명부 행 수를 확인한다. manifest의 `complete`는 파일 작성 완료 상태다. 계획 승인은 budget summary에서 확인한다. |

`expected_roi`의 분모는 승인된 선정안의 예상 쿠폰 비용이다. 예상 비용이
0이면 비워 둔다. 상품 원가 기반의 실현 순이익 ROI는 보류하며, 실험에서 관측한
비용 효율과 계획의 예상 ROI 대리지표는 화면에서 각각 표시한다.

#### 배포 입력 확인 순서

1. 공식 실험과 같은 Python 3.12 환경을 준비하고 Simulator 패키지와
   Retention·Uplift·CLV의 기존 Requirements를 설치한다. 공식 V2 고정 Baseline
   선언의 SHA-256은
   `6ef65644fc3ad02d24fad1ca82533a799cda2f499da8064b8a93566cfd1a79a7`이다.
   해당 선언에 고정된 패키지 버전과 런타임을 확인한다.
2. 해당 동결 기록의 Retention 번들, Uplift 학습기, CLV 디렉터리 전체(레지스트리,
   학습 고객 분할, 52주·4주 모델 파일 포함), `00-P0.json`, 비용 모델 JSON과
   보정표를 검증된 외부 보관소에서 배포한다. 파일 내용을 재저장하지 않고
   배포 경로만 설정에 적는다.
3. 동일 cutoff의 Weekly Feature·SQLite 원장 게시본과 검증된 cutoff 이전 적격성·
   쿠폰·사용 이력 Parquet를 연결한다. 이력 파일의 SHA-256 및
   `history_context`를 설정하고, 입력 경로 외부의 새 출력 디렉터리를 선택한다.
4. 실행 후 `manifest.json` 체크섬을 검증하고 `budget_summary.json`의
   `accepted_for_planning`을 확인한다. 시나리오별 승인 상태는
   `budget_what_if.csv`에서 각각 확인한다.
