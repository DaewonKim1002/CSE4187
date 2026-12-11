# Final Strategy 입력 통합, Segmentation 및 예산 최적화

> 개발 단계별 기록이다. 각 절은 작성 당시의 코드 기준이며 다음은 현재와 다르다.
>
> - Feature 버전: 본문의 `behavior_review_cart_v2`·`kit39-review-cart-v2`와 30일 적격·쿠폰 창은 당시 값이다. 현재 코드는 `behavior_review_cart_v3`·`kit39-review-cart-v3` 또는 Weekly `kit39-weekly-4-8-13w-v2`와 4주(28일) 창을 쓴다.
> - 설계서: 본문의 `KIT_feature_simulator_design_v4.pdf`는 저장소에 없다. 현재 설계서는 [KIT_feature_simulator_design_v5_daewon.pdf](KIT_feature_simulator_design_v5_daewon.pdf)다.
> - 실행 환경: PowerShell 예시의 `.venv/Scripts/python.exe`와 `.venv/solver-lab`, `.venv/solver-research`, `.venv/verification` 경로는 작성자의 Windows 로컬 환경이다. 저장소에는 없다. 지금은 루트에서 `python -m pip install -r requirements.txt -c requirements-lock.txt`로 설치한다.
> - Uplift 경로: `common/schema.py`, `common/base.py`는 `uplift/common/` 아래에 있다.

WBS 5.1.1~5.1.2의 소비자 측 입력 계약과 로딩·검증·결합 기능이다.
기준은 `KIT_feature_simulator_design_v4.pdf`와 현재 시뮬레이터의
`FEATURE_KEYS`, `EXPANDED_FEATURES`다. WBS 5.2의 분류·Priority Score·통계·시각화는
아래 Segmentation 모듈에서 제공한다. 원시 데이터 생성·KIT39 재계산,
모델 학습, 실제 운영 비용의 추정·쿠폰 발송 실행·A/B 검정은 구현하지 않는다.
WBS 5.4.1은 외부에서 명시한 비용에 대한 독립 MILP 최적화와 Greedy 비교를 제공한다.
Phase C-1부터 명시적 `algorithm="hybrid"`로 Greedy·정확한 인증·제한된 개선도 실행할 수 있다.
WBS 5.4.2는 같은 입력에 대한 50%·100%·200% 예산의 독립 What-if 분석을 제공한다.

**모델의 외부 CSV/API 계약은 미확정이다.** 아래 모델 형식은 더미데이터와
향후 어댑터를 위한 내부 계약이며, 팀에서 확정한 모델 출력으로 간주하지 않는다.
실제 모델의 파일명·함수·컬럼 이름을 가정하는 로더는 없다.

## 기존 코드와 연결

- `simulate.v4.storage.FEATURE_KEYS`와 `simulate.v4.features.EXPANDED_FEATURES`를
  import하여 식별·출처 컬럼과 KIT39 허용 목록을 재사용한다.
- 이미 `materialize_features()`가 만든 `feature_store.parquet`와 같은 디렉터리의
  `manifest.json`을 읽는다. 원장이나 label·treatment·평가 파일은 읽지 않는다.
- `load_tables()`는 원시 데이터용이므로 이 모듈에서 모델/Feature Store 로더로
  사용하지 않는다. 시뮬레이터의 기존 API·스키마는 변경하지 않는다.

## 공개 함수

| 함수 | 역할 |
| --- | --- |
| `load_feature_store(path)` | 기존 Feature Store 파일 또는 디렉터리를 읽고 manifest·체크섬·출처·시각·스키마 검사 |
| `validate_feature_frame(frame)` | 메모리상의 KIT39 DataFrame 복사·검증·정규화 |
| `validate_prediction_frame(frame, metadata, model)` | 내부 모델 입력 검증·정규화 |
| `integrate_inputs(features, predictions)` | 세 모델의 전체 고객·스냅샷을 검증하여 일대일 결합 |

검증 오류는 `InputValidationError(ValueError)`로 보고한다. 파일 자체의 I/O 오류나
Parquet 엔진 미설치는 원래 예외가 전달될 수 있다. 입력 DataFrame은 수정하지 않는다.

## Feature Store 계약

현재 `FEATURE_KEYS` 12개와 등록된 predictor 39개만 허용하며 추가 컬럼은 거절한다.
label이 붙을 수 있는 `build_features()`의 전체 반환값을 직접 전달하지 않는다.

- 연결·검증 문맥: `customer_id`, `dataset_id`, `as_of_at`, `reference_week`,
  `snapshot_id`, `currency`, `amount_unit`, `raw_database_sha256`.
- 추가 출처: `source_model_sha256`, `feature_set_version=kit32-v1`,
  `behavior_feature_set_version=behavior_review_cart_v2`,
  `expanded_feature_set_version=kit39-review-cart-v2`.
- ID는 비어 있지 않은 문자열이다. `001`을 숫자 `1`로 변환하지 않는다.
  SHA256은 소문자 64자리이며 `UNSPECIFIED` 같은 미확인 출처는 거절한다.
- 한 입력은 한 데이터셋·원시 SHA·통화·금액 단위·생성 모형 SHA에 속해야 한다.
- `as_of_at`은 timezone-aware 시각만 받아 UTC로 정규화한다.
- `reference_week`는 서울 월요일 날짜 문자열 또는 월요일 00시 timestamp를 받으며,
  `as_of_at`이 속한 서울 주차와 대조하고 `YYYY-MM-DD`로 정규화한다.
  기준 시각 자체를 월요일로 강제하지 않아 같은 주의 여러 snapshot도 보존한다.
- `snapshot_id`는 불투명 문자열로 비교하며 파싱하지 않는다.
- Feature는 실수형 수치 또는 정상적인 NULL을 허용한다. NULL을 0으로 채우지 않는다.

파일 로더는 기존 manifest의 schema/version·허용 컬럼·시간대 선언,
Parquet SHA256·행 수·snapshot 목록·데이터 출처를 대조한다.
manifest에 함께 적힌 SQLite·label 등 다른 파일을 요구하거나 읽지는 않는다.
raw5 원장 자체를 다시 검증했다는 의미도 아니다.

## 모델용 내부 계약

`PredictionBatch(frame, metadata)`를 `churn`, `uplift`, `clv` 각각 제공한다.
`frame`은 아래 공통 8컬럼과 `input_cutoff_at`, `prediction_end_at`,
해당 모델의 예측 컬럼만 포함한다.

```text
dataset_id, customer_id, as_of_at, reference_week, snapshot_id,
currency, amount_unit, raw_database_sha256
```

`input_cutoff_at`은 과거 입력 범위의 **배타적 종료 시각**으로 `as_of_at` 이하여야 한다.
`prediction_end_at`은 결과 구간 `[as_of_at, prediction_end_at)`의 종료 시각이며,
메타데이터로 계산한 종료와 일치해야 한다. 두 시각도 timezone-aware여야 한다.
향후 어댑터는 생산자가 명시한 정보를 사용해야 하며 파일명이나 주차로 추론하지 않는다.

`PredictionMetadata`의 필드는 모두 필수다.

| 필드 | 내용 |
| --- | --- |
| `model_version` | 생산자가 선언한 예측 모델 버전 |
| `target_definition_id` | 방문/구매·유지/이탈·개입 정책 등 실제 예측 대상 정의의 식별자 |
| `horizon_value` | 양의 정수 |
| `horizon_unit` | `days`, `weeks`, `calendar_months` 중 하나 |
| `value_semantics` | 아래 모델별 수치 의미 |

| 모델 | 예측 컬럼 | 수치 의미·검증 |
| --- | --- | --- |
| Churn | `churn_probability` | `probability`, 유한한 `[0, 1]` |
| Uplift | `uplift_score` | `probability_difference`, 유한한 `[-1, 1]`, 음수 허용 |
| CLV | `predicted_clv_12m` | `amount`, 유한한 금액, 52 `weeks`. 명시적 비음수 계약은 `nonnegative_amount` |

이는 현재 지원하는 내부 수치 의미다. 다른 종류의 Uplift는 계약을 먼저 협의해야 한다.
공식 CLV 기간은 **52주(364일)**이며 `horizon_value=52`, `horizon_unit="weeks"`만 받는다.
`predicted_clv_12m`은 호환성을 위해 유지하는 기존 컬럼명이다. 52주는 달력 12개월과 같지 않으며
기존 `12 calendar_months`나 `364 days` 선언을 자동 변환하지 않는다.
종료시각은 UTC 기준 `as_of_at + pd.Timedelta(weeks=52)`다. 값의 비례 환산은 하지 않는다.
입력 검증과 빈 입력을 포함한 Segmentation에 적용하며, Budget 직접 호출의 검증은 이번에 강화하지 않았다.
기간 계약 변경과 실제 CLV 출력 Adapter의 완성은 별개다. 출처·snapshot·모델 버전 연결은 아직 별도 검증이 필요하다.
CLV는 `amount` 선언에서 부호를 제한하지 않으며, 생산자가 비음수 계약을 명시한 경우에만
`nonnegative_amount`로 음수를 거절한다. 음수를 허용한다고 미래 결제금액과 순이익을
같은 결과로 취급하지 않는다. 실제 목표는 `target_definition_id`로 별도 구분한다.
소수 금액은 허용하며 원시 주문처럼 정수로 강제하지 않는다.

각 모델의 대상 정의·기간은 별도로 보존한다. 28일·30일·4주·달력 12개월을
같다고 간주하지 않으며, 방문 이탈과 구매 유지가 같은 결과라고 판단하지 않는다.
같은 값의 기간도 `days`와 `weeks` 선언을 그대로 남긴다.
`target_definition_id`의 의미 자체나 모델 학습 중 누수 여부까지 자동 증명하지 않는다.

## 결합과 출력

결합 키는 `(dataset_id, customer_id, as_of_at)`이다. 각 모델의 키 집합이 Feature Store와
정확히 같아야 하며 누락·추가 고객, 다른 시각, 중복은 오류다. 동일 고객의 다른 시각은
정상 행으로 남긴다. `snapshot_id`, 주차·원시 SHA·통화·단위도 고객별로 대조한다.
통화는 변환하지 않는다. 현재 v4의 `SOURCE_UNSPECIFIED`, 단위 `0.01`을 KRW로
해석하지 않으며, `0.0100` 같은 동일 단위 표기만 Decimal로 정규화한다.

`IntegratedInputs` 반환값:

- `data`: 정규화된 Feature Store 51컬럼 + 예측 3컬럼. Feature Store 행 순서 유지.
- `prediction_metadata`: 모델별 대상·버전·기간·수치 의미.
- `prediction_context`: 모델별 결합 키·입력 cutoff·결과 종료 시각.

ID·시각·출처는 연결 문맥이며 predictor 자체가 아니다. 후속 모델/전략에 전달할 때도
등록 Feature와 예측값을 명시적으로 선택해야 한다. 모델 메타데이터와 결과 종료 시각을
predictor에 자동 병합하지 않는다.

미래 label·실현 매출·배정·발송·사용 결과·잠재 타입 등 등록되지 않은 컬럼은
조용히 삭제하지 않고 오류로 보고한다. `evaluation_only` 경로와 해당 DataFrame 속성도
거절한다. 정상 컬럼 안에 숨긴 미래 값이나 생산자의 잘못된 cutoff 선언은 이 소비자만으로
검출할 수 없다.

## 사용 예시

아래 `churn_frame`, `uplift_frame`, `clv_frame`은 위 내부 컬럼을 갖춘 DataFrame이다.
정의 식별자와 버전은 **더미 예시**이며 실제 팀 계약이 아니다.

```python
from final_strategy.inputs import PredictionBatch, integrate_inputs, load_feature_store
from final_strategy.validation import PredictionMetadata

features = load_feature_store("<existing_features_directory>")
predictions = {
    "churn": PredictionBatch(churn_frame, PredictionMetadata(
        "dummy-churn", "dummy_no_session_28d", 28, "days", "probability")),
    "uplift": PredictionBatch(uplift_frame, PredictionMetadata(
        "dummy-uplift", "dummy_purchase_retention_4w_coupon", 4, "weeks", "probability_difference")),
    "clv": PredictionBatch(clv_frame, PredictionMetadata(
        "dummy-clv", "dummy_paid_revenue_no_new_coupon", 52, "weeks", "amount")),
}
result = integrate_inputs(features, predictions)
```

## 환경과 검증

새 의존성은 없다. 저장소 루트와 `simulator/src`를 import 경로에 두고,
기존 `simulator/pyproject.toml`의 호환 환경(pandas, numpy, pyarrow, pytest 등)을 사용한다.
준비된 프로젝트 환경에서 저장소 루트 기준:

```powershell
python -B -m pytest -c simulator/pyproject.toml final_strategy/tests -q
python -B -m pytest -c simulator/pyproject.toml simulator/tests/test_v4_features_sqlite.py simulator/tests/test_v4_raw_store.py simulator/tests/test_v4_source_validation.py simulator/tests/test_v4_outcome_definitions.py -q
git diff --check
```

`python -m pytest`는 루트를 import 경로에 두고 기존 pytest 설정은 `simulator/src`를 추가한다.
가상환경을 새로 준비하는 경우에는 시스템 전역 대신 별도 환경에서 기존
`python -m pip install -e "./simulator[dev]"` 설치 절차를 사용한다.

테스트는 실제 모델 없이 세 고객·다중 snapshot·시간대·누락/추가/중복·출처·단위·기간·
확률·음수 Uplift·정상 NULL·금지 컬럼을 검증한다. 기존 publisher의 실제 Parquet와
manifest를 소비하는 검사에서는 raw 로딩과 Feature 계산만 더미로 대체한다.

외부 모델 계약이 미확정이므로 WBS 5.1.1 전체가 합의 완료된 것은 아니다.
실제 어댑터 연결 전에는 모델별 출력 형식, cutoff·결과 기간·대상 정의, 출처 정보,
CLV 정책·금액 단위를 담당자와 확정해야 한다.

## WBS 5.2: 고객 Segmentation

`segmentation.py`는 `IntegratedInputs`를 받아 메모리에서 분류한다. 파일 로더를
새로 만들지 않으며 SQLite publisher를 호출하지 않는다. 내부 DataFrame 변경 가능성을
고려해 컬럼·키·모델 context를 다시 대조하고, 기존 `integrate_inputs()`를 통해
Feature·예측값·기간 검증을 재사용한다. 기존 입력 Public API는 변경하지 않는다.

### 설정과 분류

`SegmentationConfig`의 개발용 기본값은 다음과 같다. 검증된 최종 사업 정책이 아니다.

| 필드 | 기본값 | 검증 |
| --- | --- | --- |
| `churn_threshold` | `0.5` | 유한한 `[0,1]` 실수, bool 거절 |
| `uplift_threshold` | `0.0` | 유한한 `[0,1]` 실수, bool 거절 |
| `high_clv_fraction` | `0.2` | 유한한 `[0,1]` 실수, bool 거절 |
| `segmentation_version` | `segmentation-12-v1` | 비어 있지 않은 문자열 |

분류 축은 아래와 같으며 2 × 3 × 2 = 12개다.

- Churn: `high`는 확률이 임계값 이상, `low`는 미만.
- Uplift: `negative`는 0 미만, `neutral_low`는 0 이상 임계값 이하,
  `positive`는 임계값 초과. 기본 임계값 0에서는 중립은 정확히 0뿐이다.
- CLV: `high_value`는 기준 시각별 상위 고객, `standard_value`는 나머지.

ID는 `high__positive__high_value`처럼 세 축을 조합한다. 이름도 같은 축으로 생성하며
Uplift 4분면이나 내부 잠재 반응 유형을 의미하지 않는다. 빈 세그먼트도 통계에 남긴다.

상위 CLV와 순위는 `(dataset_id, as_of_at)`별로 계산한다. 입력의 단일 데이터셋 계약은
유지하고 같은 주의 다른 기준 시각을 합치지 않는다. 상위 인원은
`ceil(N × high_clv_fraction)`이며 CLV 내림차순, 문자열 고객 ID 오름차순으로 선택한다.
동점 때문에 인원이 늘지 않는다. 작은 모집단은 실제 상위 비율이 20%를 넘을 수 있으므로
실제 인원·비율을 메타데이터에 기록한다. fraction 0은 아무도, 1은 전원을 선택한다.

CLV는 이 모듈에서 미래 실결제금액 예측이라는 도메인 계약을 사용하므로 비음수여야 한다.
범용 입력의 `amount`가 음수를 허용해도 Segmentation은 명확한 오류로 거절하며,
0·절댓값으로 보정하지 않는다. 예측 결측·무한대도 오류이며 정상 Feature NULL은 보존한다.

### Priority Score와 분석 대상

`priority_score = uplift_score * predicted_clv_12m`이다. 음수 점수를 보존하고 0 Uplift나
0 CLV는 0이다. 정렬 전 반올림하거나 양수로 보정하지 않는다. 점수 내림차순·고객 ID
오름차순으로 순위를 1부터 연속 부여한다. 결과 기간은 그대로 보존하며 점수·점수 합계는
실제 증분 매출·이익이 아닌 우선순위 대리 지표다.

`segment_customers(inputs, config=None, eligibility=None)`:

- eligibility 미제공: 검증된 모든 입력 고객을 분석한다. 쿠폰 발송 적격이라고 주장하지 않는다.
- eligibility 제공: 모든 입력 키를 정확히 한 번 포함하는 내부 결정표를 전달한다.
  컬럼은 `dataset_id, customer_id, as_of_at, eligible, exclusion_reason`이다.
  `eligible`은 명시적 bool이며 False 행은 비어 있지 않은 제외 사유가 필수다.
  True 행의 사유는 NULL이어야 한다. 일부 키 누락·추가·중복은 오류로 보고한다.
- 적격 집합은 미래 행동·실험 배정으로 추론하지 않는다. 제외 고객과 전달받은 사유를
  별도 보존하며 상위 CLV·순위·통계 분모에서 제외한다.

모든 고객이 제외되면 해당 기준 시각의 통계 12행은 0명·비율 0으로 남기고 평균은 NULL이다.
정상 스키마·모델 선언을 유지한 빈 `IntegratedInputs`도 빈 결과로 처리한다. 그 경우에는
기준 시각을 추정하지 않아 통계도 빈 표다. 기존 `integrate_inputs()`의 비어 있지 않은
입력 계약은 바꾸지 않는다.

### 결과와 사용 예시

`SegmentationResult`에는 아래 결과가 분리돼 있다.

| 속성 | 내용 |
| --- | --- |
| `customers` | 원본 Feature·출처·예측값 복사 + 분류 축·ID·이름·상위 CLV 여부·점수·순위 |
| `excluded` | 제외된 입력 행과 원래 제외 사유, 분류·순위 없음 |
| `summary` | 모집단별 12개 세그먼트의 인원·비율·세 예측 평균·점수 평균 및 합계·통화·단위 |
| `metadata` | 설정·규칙 버전, 원래 모델 정의·기간·버전, 입력 snapshot·context, 모집단별 분석/제외/상위 인원·비율 |

고객 수 합계는 분석 모집단과 대조한다. 빈 세그먼트는 평균 NULL·점수 합계 0이다.
입력 DataFrame과 메타데이터는 변경하지 않는다. 식별·출처·시각을 predictor로 취급하지 않는다.

```python
from final_strategy.segmentation import SegmentationConfig, segment_customers, export_segments, plot_segments

# inputs는 기존 integrate_inputs()가 만든 IntegratedInputs다.
result = segment_customers(inputs, SegmentationConfig(), eligibility=None)
files = export_segments(result, "<caller_output>/segments_6plus.csv")
if result.metadata["cohorts"]:
    cohort = result.metadata["cohorts"][0]  # 표시할 모집단을 명시적으로 선택
    figure = plot_segments(result, cohort["dataset_id"], cohort["as_of_at"])
    figure.savefig("<caller_output>/segments.png", dpi=120)
```

`export_segments()`는 호출자 지정 CSV 옆에 `_summary.csv`, `_excluded.csv`, `_metadata.json`을
저장하며 기존 파일은 덮어쓰지 않는다. 고객 CSV는 식별·출처 8개, 예측값 3개와 파생 분류·점수·
순위만 명시적으로 선택한다. Feature 39개 전체를 CSV로 전달하지 않는다.
CSV 재로딩 시 고객 ID·데이터셋 ID·금액 단위는 문자열 dtype으로, 시각은 timezone-aware로
읽어야 한다. 그래야 `001`과 단위 표기를 유지할 수 있다.

`plot_segments(result, dataset_id, as_of_at)`은 한 모집단만 선택하여 고객 수·비율,
평균 CLV·평균 Priority Proxy의 4개 그래프를 만든다. 빈 그룹의 평균을 0으로 그리지 않는다.
기존 선택 의존성인 Matplotlib이 필요하며 설치는 프로젝트 가상환경에만 수행한다.

### Segmentation 검증

기존 가상환경을 사용하고 Windows 저장소 루트에서 실행한다.

```powershell
$env:PYTHONPATH = (Resolve-Path 'simulator/src').Path
$env:MPLCONFIGDIR = (Join-Path (Resolve-Path '.venv').Path 'verification/mplconfig-segmentation')
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests/test_segmentation.py -q -p no:cacheprovider
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests/test_inputs.py -q -p no:cacheprovider -k "not loader_reads_actual_simulator_publication and not loader_detects_parquet_tampering and not loader_checks_manifest_contract"
```

신규 테스트는 SQLite·실제 모델 없이 `integrate_inputs()`로 더미 입력을 만든다.
분류 조합·임계값·상위 20% 동점·다중 snapshot·제외 사유·통계·NULL·결정성·입력 비변경성,
CSV 재로딩·메타데이터·PNG 생성을 검증한다. 기존 입력 테스트의 위 7개 매개변수 사례는
SQLite publisher fixture에 의존하므로 별도 통합 검증 대상으로 남는다.
Windows publisher 연결 종료 문제는 이 모듈에서 수정하거나 우회하지 않는다.

실제 모델 연결 후에는 예측 대상·개입 정책·기준 시각·기간·통화·단위와 임계값을 다시
확인해야 한다. Segmentation 자체는 쿠폰 발송 정책·비용 추정·최적화·A/B 검정을 수행하지 않는다.

## WBS 5.4.1: MILP 예산 최적화 및 Greedy 비교

`budget.py`는 `SegmentationResult`를 소비한다. 모델·Feature를 다시 계산하지 않으며
기존 입력·Segmentation API와 공통 스키마를 변경하지 않는다. 실제 발송 승인 엔진이 아니다.
각 호출은 명시한 `(dataset_id, as_of_at)` 하나만 사용한다. 같은 주의 다른 시각은 별도 모집단이다.

### 내부 비용 계약과 API

`costs` DataFrame의 컬럼은 다음 8개로 한정한다. `reference_week`는 비용 표에 요구하지 않는다.

```text
dataset_id, customer_id, as_of_at, snapshot_id, raw_database_sha256,
currency, amount_unit, expected_cost
```

선택한 모집단의 분석 후보마다 정확히 한 비용이 필요하다. 누락·추가·중복과 다른 모집단 혼입은 오류다.
기존 제외 고객은 비용 표에 넣지 않는다. 제외 사유와 `selected=0`, 비용 NULL로 출력에 남긴다.
시간대가 있는 시각은 UTC로 정규화하며 snapshot 문자열 구조를 해석하지 않고 원본과 비교한다.
원시 SHA, 통화 및 금액 단위도 비교한다. 한 모집단에 서로 다른 원시 SHA를 허용하지 않는다.
입력의 Feature·미래 결과·실험 컬럼은 결과로 전달하지 않고 명시한 식별자·예측·분류·점수만 복사한다.
`evaluation_only`로 표시된 입력은 거절한다.

```python
from final_strategy.budget import Budget, CostMetadata, SolverConfig, optimize_budget

allocation = optimize_budget(
    result,                       # 기존 SegmentationResult
    costs,                        # 호출자가 제공한 위 8개 컬럼의 DataFrame
    Budget("100.00", currency="SOURCE_UNSPECIFIED", amount_unit="0.01"),
    CostMetadata("caller_expected_cost", "cost-v1", decimal_places=2,
                 as_of_at="2024-03-03T15:00:00Z"),
    dataset_id="caller-dataset", as_of_at="2024-03-03T15:00:00Z",
    config=SolverConfig(time_limit=3.0, mip_rel_gap=0.0),
)
milp = allocation.results["milp"]
greedy = allocation.results["greedy"]
# 계획에 사용하기 전에 milp.summary["accepted_for_planning"] 등을 확인한다.
```

예제의 통화·단위·시각·비용 정의는 호출자 값으로 바꿔야 한다. 실제 외부 비용 API 합의가 아니다.
`expected_cost`와 `Budget.amount`는 같은 `amount_unit`의 개수다. 단위가 `0.01`이면 비용 `100`은
원통화 1에 해당한다. `decimal_places`는 그 개수의 소수 정밀도다. 비용 기준 시각은 모집단 시각을 넘을 수 없다.
`algorithm="both"`가 기본이며 `"milp"`, `"greedy"`로 독립 실행할 수 있다.
`both`의 계산 순서는 **공통 준비 → Greedy → MILP → 비교**다. Greedy를 MILP 실행 전에 계산해 보존하며
`metadata.execution_order`에 실제 순서를 기록한다. 반환 `results`의 표시 순서는 기존 MILP·Greedy 순서를 유지한다.
이 함수는 동기 호출이므로 MILP가 반환하기 전 Greedy를 스트리밍하지 않는다. 선실행이 전체 API 시간 상한을 만들지는 않는다.

`SolverConfig.presolve`는 Python bool이며 기본 `True`로 SciPy의 기존 기본 동작을 유지한다.
`SolverConfig(presolve=False)`로 비활성화할 수 있고 공식 `presolve` 옵션으로 전달한다.
기존 위치 인자 네 개의 순서를 유지하며 새 옵션을 마지막에 추가했다. 전달 설정은 `metadata.solver_config`에 남긴다.
문제 크기에 따른 자동 선택은 하지 않는다. Presolve 설정은 최적해·좋은 incumbent·응답시간을 보장하지 않는다.

반환 객체 `BudgetComparison`:

- `results[name].decisions`: 식별자·출처·예측값·분류·원래 점수·Decimal 비용·선정 여부·사유·알고리즘.
- `results[name].summary`: 유효성·계획 수용 여부·종료 상태·선정 수·점수 합·Decimal 비용/잔액·시간·메모리·gap/bound/node.
- `comparison`: MILP−Greedy 점수/인원/비용/실행시간 차이. 상대 개선율은 유효 MILP와 양수 Greedy 점수가 있을 때만
  `(MILP 점수 - Greedy 점수) / Greedy 점수`다. 미확정 해의 차이도 최적성 증명이 아니다.
- `metadata`: 원본 Segmentation 메타데이터 복사(모델별 정의·기간·버전 포함), 비용 정의·버전·정밀도·시각,
  단위·모집단·후보/제외 수, 알고리즘 설정, SciPy 버전, 스케일 및 준비/전체 실행시간.

모델별 다른 결과 정의와 기간을 보존한다. Priority Score 합계는 우선순위 대리 지표이며 실제 증분 매출·이익·ROI가 아니다.
적격 정보가 없는 `validated_inputs` 모집단은 분석 후보이며 쿠폰 적격성을 추론하지 않는다.
입력 DataFrame·메타데이터는 수정하지 않는다.

### 선정과 금액 정밀도

MILP는 `max sum(score*x)`, `sum(cost*x)<=budget`, 이진 `x`를 SciPy 최소화 문제로 바꾼다.
희소 1×N 예산 제약, 정수 변수와 `[0,1]` bounds를 명시한다. 양수 점수·0비용은 별도 선정하고,
0 이하 점수와 예산보다 큰 비용은 미선정한다. 원래 목적함수에 동점 처리용 교란을 더하지 않는다.
복수 최적해의 MILP 선정 ID까지 버전 간 동일하다고 보장하지 않는다.

Greedy는 동일 후보·점수·비용·예산을 사용한다. 양수 점수·0비용을 먼저 선정하고
정확한 유리수 Score/Cost 내림차순, Score 내림차순, 문자열 고객 ID 오름차순으로 정렬한다.
잔액에 들어가지 않는 고객을 건너뛰고 다음 고객을 확인한다. 전역 최적성을 보장하지 않는다.

지원하는 입력 금액은 유한한 0 이상 `1e18` 이하이며 십진 유효 숫자 최대 64개다.
금액 단위는 양수여야 한다. `decimal_places`는 정수 0~9다. 명시 정밀도로 정확한 정수 tick을 만들 수 없으면
거절한다. 문자열 또는 Decimal을 권장하며 float는 **`Decimal(str(value))`**로 해석한다.
`0.1 + 0.2`가 소수 둘째 자리 계약에 맞는 `0.30`으로 복원된다고 주장하지 않으며 해당 입력은 거절한다.
비용·예산을 임의 반올림하지 않는다.

활성 양수 비용 tick만의 최대공약수 `g`로 비용을 정확히 나누고, 솔버의 예산 우변은 `budget_tick // g`로 만든다.
모든 가능한 정수 지출이 `g`의 배수이므로 이 변환은 이진 선택의 실행 가능 집합을 유지한다.
원래 Decimal 예산·비용을 반올림하는 것이 아니며 최종 비용은 계속 원래 값으로 재검증한다.
활성 후보가 없으면 기존 별도 처리 경로를 유지한다. 축소 예산 및 활성 비용 합은 `2**53-1` 이하,
개별 활성 비용 계수는 `10**12` 이하여야 한다. 목적함수는 양수 최대값으로 정규화하고 최소 계수 `1e-9` 미만은
거절한다. 이 한계는 보수적인 구현 지원 범위이며 모든 수치 문제를 없앤다는 보장이 아니다.
Greedy 단독 호출도 공통 검증 범위를 사용한다.
기존 `metadata.integer_gcd`는 호환성을 위해 예산과 활성 비용을 함께 포함한 공약수라는 의미를 유지한다.
실제 솔버 축소는 추가 필드 `constraint_cost_gcd`, `constraint_budget_tick_remainder`,
`constraint_reduction`으로 기록한다. 활성 후보가 없으면 앞 두 필드는 NULL이고 방식은 `no_active_variables`다.
활성 후보가 있으면 방식은 `cost_gcd_floor_rhs`이며, `budget_tick = g * 축소우변 + 나머지`다.

솔버 이진값은 기본 `1e-7` 이내의 오차만 0/1로 정규화한다(`binary_tolerance`는 0~`1e-6`).
이 정책은 금액 오차 허용과 별개다. **최종 선정 비용을 원래 Decimal로 다시 합산하고 예산을 초과하면
전체 MILP 해를 무효화한다. epsilon·고객 삭제로 보정하지 않는다.** Greedy도 동일하게 재검증한다.
`0.050000025` 두 건과 예산 `0.1`은 둘 다 선정할 수 없다.

### 솔버 상태와 실패 정책

현재 환경은 SciPy 1.18.1이다. 공통 프로젝트 의존성 하한을 변경하지 않고 실행 시 `optimize.milp` 지원을 확인한다.
미지원이면 MILP 오류를 명시하고 Greedy는 독립 반환한다. 별도 솔버 패키지를 설치하지 않는다.

| `summary.status` | 의미 |
| --- | --- |
| `optimal_numeric` | status=0, success=True, 실제 gap=0, 유한 bound/fun과 반환 목적값 일치, 이진/금액 검증 통과 |
| `optimal_preprocessed` | 유료 후보 변수가 남지 않아 전처리로 결정 |
| `gap_feasible` | 양수 gap을 가진 유효 해, 최적성 미확정 |
| `limit_feasible` | 시간/자원 제한 후 유효 incumbent 있음 |
| `feasible_uncertified` | 유효 해지만 최적성 정보 부족/불일치 |
| `limit_no_incumbent` | 제한 종료, 해 없음 |
| `infeasible`, `unbounded`, `solver_error` | 원래 솔버 종료 상태 또는 실행 오류 |
| `invalid_binary_solution`, `invalid_budget_solution` | 반환 해 검증 실패 |
| `baseline_feasible` | Greedy 실행 가능 기준선, 최적성 미보장 |

HiGHS는 부동소수점 솔버다. gap=0인 `optimal_numeric`도 기호적·임의 정밀도 최적성 증명이 아니다.
`mip_rel_gap=0`만으로 솔버의 모든 내부 허용 오차가 0이 되지 않는다.
최적성 미확정 incumbent는 보존하되 기본 `accepted_for_planning=False`다.
호출자가 `allow_unproven=True`를 명시해야 계획에 수용된다. 무효 해는 이 옵션으로 수용할 수 없다.
유효한 MILP 해가 없으면 후보 `selected`와 목적값·비용·선정 수는 NULL이다. Greedy로 대체 표시하지 않는다.
원래 status/message/success, 가능한 gap/bound/node를 그대로 함께 보고한다. Greedy gap은 `None`이다.
`summary.gap_within_tolerance`는 유효 해의 유한 gap이 요청한 `mip_rel_gap` 이내인지 나타낸다.
정보가 없으면 NULL이다. `gap_feasible`의 양수 gap이 요청 허용값을 벗어날 수도 있으므로 이 필드를 함께 확인한다.
허용 gap 이내인 해도 `optimal_numeric`으로 승격하거나 기본 승인하지 않는다.
`summary.budget_compliant`는 원래 Decimal 금액 재검증을 통과한 유효 해에서만 True, 무효/해 없음에서는 NULL이다.
유효한 MILP 점수가 Greedy보다 낮아도 두 원래 점수·비용·gap과 음수 목적값 차이를 보존한다.

Windows 메모리는 OS의 프로세스 working set 및 peak working set 실측값이다. 네이티브 라이브러리와
입력·준비 비용을 포함하며 알고리즘 단독 할당량이 아니다. 다른 플랫폼/측정 실패는 `unavailable`이다.
한 프로세스에서 두 알고리즘을 실행한 API는 peak 차이를 비교하지 않아 `memory_usage_difference=None`이다.

### 독립 테스트와 성능 측정

저장소 루트의 기존 가상환경에서 실행한다. 테스트는 실제 모델·SQLite publisher를 사용하지 않는다.
상태별 모의 솔버 테스트와 실제 SciPy/HiGHS 호출 테스트를 구분한다.

```powershell
$env:PYTHONPATH = (Resolve-Path 'simulator/src').Path
$env:PYTHONDONTWRITEBYTECODE = '1'
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests/test_budget.py -q -p no:cacheprovider
.venv/Scripts/python.exe -B -m final_strategy.tests.test_budget --benchmark --time-limit 3 --output .venv/verification/budget-performance.json
# 공개 Presolve 옵션을 바꾼 별도 실험 (기존 결과를 덮어쓰지 않는 출력 경로)
.venv/Scripts/python.exe -B -m final_strategy.tests.test_budget --benchmark --time-limit 3 --presolve false --output .venv/verification/budget-performance-presolve-off.json
```

벤치마크는 일반 단위 테스트와 분리되어 명시 실행한다. 고정 seed 541, 비용과 점수 각각 정수 균등 `[1,1000]`,
예산은 총비용의 30% 정수 내림으로 만든 합성 데이터다. 10·100·1,000·5,000·20,000명 각각을
알고리즘별 새 Python 프로세스에서 실행한다. 동일 분포/seed로 동일 후보를 재생성하고 MILP에 3초 제한을 준다.
데이터 생성, 공통 검증 준비, 솔버, 알고리즘, 전체 API 시간과 프로세스 peak 메모리, gap·상태·예산 준수를 기록한다.
전체 API 시간에는 import/프로세스 시작·입력 생성시간이 포함되지 않는다. 입력 생성시간은 별도 기록한다.
import와 프로세스 시작시간은 측정 대상에서 제외한다.
프로세스 peak는 같은 측정 조건의 참고 비교이며 최적화 알고리즘 자체의 메모리 차이로 해석하지 않는다.

What-if는 아래 WBS 5.4.2 모듈에서 예산만 변경해 독립 호출한다. ROI는 구현하지 않는다.

### 1차 개선 전 검증 기록 (2026-11-17)

Windows CPython 3.12.10, SciPy 1.18.1의 기존 `.venv`를 사용했다. 패키지를 추가 설치하지 않았다.
최종 합동 실행은 신규 예산 77개 + 기존 Segmentation 69개 + 독립 입력 89개로 235개 통과,
실패·건너뛰기 0개였다. 기존 SQLite publisher 의존 입력 테스트 7개는 명시적으로 제외했다.
NumPy/Pandas timedelta DeprecationWarning 2,410건은 남아 있다. 전체 시스템과 실제 모델·비용 데이터는 검증하지 않았다.
실행 로그와 JUnit XML은 `.venv/verification/budget-final.log`, `budget-final.xml`에 남겼다.
소규모 8개 seed(3~10명)의 실제 MILP 점수가 전수탐색과 일치했다. 반례의 MILP 점수는 220,
Greedy는 160이었다. 실제 소수 비용 문제와 모의 과다 선정 결과의 Decimal 재검증을 각각 테스트했다.
미확정 incumbent, 오류·infeasible·unbounded·잘못된 이진값은 제어한 모의 솔버 테스트다.

아래는 단일 합성 실행의 실측값이며 일반적인 성능 보장이 아니다. 시간 단위는 초,
메모리는 새 프로세스 전체 peak MiB다. `time_limit=3`은 솔버 옵션이며 엄격한 실제 실행시간 상한이 아니었다.

| 고객 수 | MILP 준비 | MILP 솔버 | MILP 전체 API | Greedy 준비 | Greedy 실행 | Greedy 전체 API | peak MiB MILP / Greedy | MILP 상태 / gap |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 10 | .0179 | .0191 | .0413 | .0179 | .0035 | .0216 | 126.71 / 123.85 | optimal_numeric / 0 |
| 100 | .0336 | .0847 | .1226 | .0217 | .0066 | .0285 | 127.91 / 123.63 | optimal_numeric / 0 |
| 1,000 | .0590 | .5617 | .6262 | .0540 | .0377 | .0919 | 138.89 / 124.36 | optimal_numeric / 0 |
| 5,000 | .2084 | 18.9475 | 19.1765 | .2085 | .2112 | .4199 | 133.83 / 131.20 | limit_no_incumbent / NULL |
| 20,000 | 3.3983 | 29.4264 | 32.8775 | .5051 | .5211 | 1.0264 | 158.27 / 158.25 | limit_no_incumbent / NULL |

Greedy는 모든 규모에서 예산 준수를 확인했다. MILP는 해가 있는 10~1,000명에서 예산 준수를 확인했다.
5,000·20,000명은 MILP 해가 없어 예산 준수도 NULL이며 최적성·실용적인 응답시간을 확인하지 못했다.
해가 없는 결과를 0명 선정 또는 Greedy 성공으로 대체하지 않는다. 원시 결과는 실행자가 지정한
`.venv/verification/budget-performance.json`에 남으며 Git 추적 대상이 아니다.

### 1차 성능·실행 안정성 개선 검증

변경은 Greedy 선실행, 기존 기본값을 유지하는 Presolve 선택, 점수·고객 ID 배열 재사용이다.
Decimal 변환·정수 tick·허용 범위·이진값 검사·원래 금액 재합산 규칙은 변경하지 않았다.
반복 pandas 위치 조회를 제거했고 Fraction 비율 정렬과 동점 처리 순서는 유지했다.
변경 전 코드를 메모리에서 불러와 0·3·1,000·20,000명에서 준비 결과의 기존 모든 필드,
목적계수, Greedy 선정표·점수·비용이 정확히 일치함을 확인했다.

기존 235개와 추가 18개로 **253개 통과, 실패·skip 0개, publisher 의존 7개 제외**였다.
추가 테스트는 선실행·실패 후 보존, Presolve 전달/기본값/잘못된 타입, 고정 준비 결과,
양쪽 Presolve의 실제 소수 비용 검사, 낮은 품질의 MILP 보고·승인 금지, 단일 알고리즘 호출을 검증한다.
기존 입력·Segmentation 테스트와 파일은 수정하지 않았다. SQLite publisher 문제를 해결한 결과가 아니다.
NumPy/Pandas timedelta 경고 2,410건은 남아 있다. 로그/XML은
`.venv/verification/budget-stability-v1.log`, `budget-stability-v1.xml`이다.

```powershell
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests/test_budget.py final_strategy/tests/test_segmentation.py final_strategy/tests/test_inputs.py -k "not loader_reads_actual_simulator_publication and not loader_detects_parquet_tampering and not loader_checks_manifest_contract" -q -ra -p no:cacheprovider
```

성능 비교는 변경 직전 소스를 메모리에서 실행한 before와 변경 후 after를 각각 새 프로세스로 실행했다.
기존 seed 541, 점수·비용 정수 균등 `[1,1000]`, 총비용의 30% 정수 내림 예산을 유지했다.
호출은 모두 `algorithm="both"`, 솔버 `time_limit=3`, `mip_rel_gap=0`이다. before의 Presolve는 기존 SciPy 기본값,
after는 명시한 True/False다. 각 프로세스 50초 외부 상한, 다음 실험 시작 전 총 240초 경과 확인으로 제한했다.
총 9회 모두 정상 종료했으며 아래 시간은 초, 단일 실행 관측값이다. 최적성·속도 개선의 일반적 보장은 아니다.

| 구현 | 고객 수 | Presolve | 공통 준비 | Greedy 실행 | 실제 SciPy MILP 호출 | 전체 API | MILP 상태 / gap |
| --- | --- | --- | --- | --- | --- | --- | --- |
| before | 1,000 | 기본 | .0690 | .1451 | 1.2363 | 1.4724 | optimal_numeric / 0 |
| after | 1,000 | True | .0479 | .0182 | 1.1403 | 1.2163 | optimal_numeric / 0 |
| before | 5,000 | 기본 | .2134 | .4899 | 13.8818 | 14.6252 | limit_no_incumbent / NULL |
| after | 5,000 | True | .1433 | .1572 | 13.2905 | 13.6147 | limit_no_incumbent / NULL |
| after | 5,000 | False | .1400 | .0892 | 2.0749 | 2.3465 | optimal_numeric / 0 |
| before | 20,000 | 기본 | 1.5173 | 2.0506 | 21.6153 | 25.2770 | limit_no_incumbent / NULL |
| after | 20,000 | True | .8099 | .6938 | 21.9384 | 23.5022 | limit_no_incumbent / NULL |
| after | 20,000 | False | .7466 | .6577 | 14.8294 | 16.3206 | limit_feasible / 9905.8338 |

전체 API는 공통 준비·두 알고리즘·검증·출력을 포함하고 import·입력 생성·프로세스 시작은 제외한다.
실제 SciPy 호출시간은 일회성 호출 래퍼로 측정했다. API의 `solver_time`은 행렬 구성도 포함하므로 이 값과 다르다.
일부 before/after의 솔버 시간 차이는 시스템 변동을 포함하며 전처리 변경의 효과로 단정하지 않는다.

| after 조건 | MILP 점수 | Greedy 점수 | MILP−Greedy | MILP 예상 비용 / 예산 | 승인 |
| --- | --- | --- | --- | --- | --- |
| 1,000명 True | 320,006 | 319,963 | 43 | 144,133 / 144,133 | True |
| 5,000명 True | NULL | 1,580,489 | NULL | NULL / 755,892 | False |
| 5,000명 False | 1,580,495 | 1,580,489 | 6 | 755,891 / 755,892 | True |
| 20,000명 True | NULL | 6,340,936 | NULL | NULL / 3,009,269 | False |
| 20,000명 False | 1,011 | 6,340,936 | -6,339,925 | 630 / 3,009,269 | False |

유효한 모든 MILP·Greedy 해는 Decimal 기준 예산을 준수했다. 해가 없는 MILP의 예산 준수는 NULL이다.
추가 seed 77·동일 비용 100·1,000명·Presolve False에서는 준비 .0425초, Greedy .0158초,
MILP 호출 .0275초, 전체 .0922초, 양쪽 점수 257,242, 비용/예산 30,000, gap 0이었다.
원시 설정·종료 상태·gap·점수·비용·시간은 `.venv/verification/budget-stability-performance.json`에 기록했다.
이 비교는 최소 합성 SegmentationResult를 사용하므로 실제 모델 출력 및 대형 고객별 메타데이터 비용을 검증한 것은 아니다.

20,000명에서 Presolve True는 여전히 해가 없고, False는 Greedy보다 크게 낮은 점수의 해였다.
`time_limit=3`이 전체 API 또는 실제 솔버 호출시간의 엄격한 상한은 아니었다.
프로세스 강제 종료는 이번 성능 실험의 외부 보호 장치이며 제품 API에 구현하지 않았다.
엄격한 응답시간이 필요하면 후속 별도 프로세스 실행 제어와 자원 회수 검증이 필요하다.

## WBS 5.4.2: 예산별 What-if 분석

`what_if.py`는 동일한 `SegmentationResult`, 비용표, 비용 메타데이터, `SolverConfig`로 예산만 바꿔
기존 `optimize_budget()`을 독립 호출한다. 고객 분류·점수·비용 추정·MILP·Greedy를 다시 구현하지 않는다.
`budget.py`, `segmentation.py`, `inputs.py`, `validation.py`와 기존 공개 API는 변경하지 않았다.

### 공개 함수와 실행 정책

```python
from final_strategy.what_if import run_what_if, export_what_if, plot_what_if
from final_strategy.budget import Budget, CostMetadata, SolverConfig

analysis = run_what_if(
    result, costs,  # 기존 SegmentationResult와 외부에서 명시한 비용표
    Budget("100.00", "SOURCE_UNSPECIFIED", "0.01"),
    CostMetadata("caller_expected_cost", "cost-v1", 2, "2024-03-03T15:00:00Z"),
    dataset_id="caller-dataset", as_of_at="2024-03-03T15:00:00Z",
    config=SolverConfig(time_limit=3, presolve=True),
    algorithm="both",  # "greedy", "milp"도 가능
    scenarios=None,    # 전체; 또는 ["budget_100"] 등 중복 없는 list/tuple
)
paths = export_what_if(analysis, "<caller-output-directory>")
figure = plot_what_if(analysis)
figure.savefig("<caller-output-directory>/what_if.png", dpi=120)
```

예제의 통화·단위·시각·비용 정의는 호출자가 제공한 실제 계약으로 바꿔야 한다. 실험용 더미 계약을 팀 합의로 간주하지 않는다.
알 수 없는 알고리즘·시나리오 ID, 빈/중복 시나리오 선택은 명확한 입력 오류다. 실행 순서는 선택 목록을 따른다.
모든 시나리오는 같은 원본 입력으로 시작하며 선정 집합·잔액·정렬·솔버 상태를 누적하지 않는다.
알고리즘의 자동 전환이나 시나리오별 다른 솔버 설정은 없다.

`build_budget_scenarios(base_budget, cost_metadata)`는 다음 고정 정의를 만든다.

| Scenario ID | Decimal 배율 |
| --- | --- |
| `budget_050` | `0.5` |
| `budget_100` | `1` |
| `budget_200` | `2` |

금액 계산은 충분한 정밀도의 독립 Decimal context를 사용하며 호출자의 낮은 context 정밀도로 반올림되지 않는다.
기존 엔진의 Decimal·tick 검증을 재사용한다. 소수 2자리에서 기본 `0.05`의 절반 `0.025`는 오류다.
정밀도를 자동 확대하거나 예산을 반올림하지 않는다. 200% 예산도 금액 상한 `1e18`과 지원 스케일 범위 안이어야 한다.

선택한 시나리오가 하나뿐이어도 **세 예산 모두 사전검증**한다. 기존 공개 API에는 검증 전용 함수가 없으므로
내부 `_prepare()`를 사전검증에만 사용하고 결과를 폐기한다. 예산별 고객·출처·단위·활성 후보·스케일 오류를
어떤 알고리즘 실행보다 먼저 거절하기 위한 선택이다. 이후 공개 `optimize_budget()`의 기존 검증도 그대로 실행된다.
이 내부 함수 의존성은 예산 엔진 변경 시 회귀 검증이 필요하다. 사전검증 캐시나 공개 인터페이스 변경은 추가하지 않았다.

입력·사전검증 오류는 전체 최적화 시작 전에 예외로 반환하며 시나리오 ID를 함께 표시한다.
실행 중 기존 엔진이 반환한 MILP 제한 종료·해 없음·infeasible·오류·무효 해는 결과로 보존하고 다른 시나리오를 계속한다.
예상 밖의 wrapper 코드 예외나 고객별 합계 불일치는 전파한다. 모든 예외를 솔버 실패로 바꾸지 않는다.
미확정 해의 승인 여부는 기존 `allow_unproven`을 따르며 Greedy 값으로 대체하지 않는다.

### 반환 구조와 해석

`WhatIfResult`의 속성은 다음과 같다.

| 속성 | 내용 |
| --- | --- |
| `summary` | 시나리오×알고리즘 긴 형식. 예산·선정 수·비용·잔액·사용률·원래 `objective_value`와 모든 종료/승인 상태 |
| `decisions` | 원래 고객별 선정표·출처·snapshot·제외 사유 + scenario ID·배율·예산 |
| `comparisons` | 각 시나리오의 기존 MILP−Greedy 차이·상대 개선율, 준비·전체 실행시간 |
| `metadata` | 선택 모집단·고객별 snapshot, 전체 원본 Segmentation 메타데이터, 비용·모델·알고리즘·시나리오별 엔진 설정 |
| `results` | scenario ID별 원래 `BudgetComparison` |

요약은 기존 필드명 `objective_value`, `status`, `solver_status`, `solver_message`, `has_valid_solution`,
`accepted_for_planning`, `optimality`, `optimality_gap`, `gap_within_tolerance`, `budget_compliant`를 유지한다.
고객별 선정 수·Decimal 비용·점수 합계를 유효한 알고리즘 요약과 대조한다. 해 없음의 후보 `selected`는 NULL이며
기존 제외 고객의 0·제외 사유는 유지한다. 해 없음의 점수·인원·비용·사용률을 0으로 만들지 않는다.

`budget_utilization`은 원래 Decimal 비용/예산을 34 유효 자릿수로 계산한 표시용 비율이다.
예산 0 또는 유효 해 없음은 NULL이다. 이 비율의 표시 정밀도는 비용 검증·예산 허용 오차와 무관하다.
MILP−Greedy 차이는 양쪽 유효 해가 있을 때만, 상대 개선율은 Greedy 점수가 양수일 때만 계산한다.
음수 차이와 미확정 gap을 그대로 남긴다. 전체 원본 메타데이터와 `selected_cohort`·`selected_snapshots`를 구분한다.

선정 인원이나 집합이 예산과 함께 증가/누적된다고 가정하지 않는다. 실제 5명 더미 예제에서 예산 50·100·200의
선정 수는 2·1·5, 점수는 48·100·196, 사용 비용은 50·100·200이었다. 작은 실제 MILP는 모두 수치적 최적이었다.
이 점수는 전략 우선순위 대리 지표이며 실제 증분 매출·순이익·ROI가 아니다.

### CSV·JSON 및 시각화

내보내기는 호출자 디렉터리에 `what_if_summary.csv`, `what_if_decisions.csv`, `what_if_metadata.json`을 생성한다.
기존 파일 하나라도 있으면 거절하고 `x` 모드로 열어 덮어쓰기를 방지한다. 직렬화를 먼저 완료하며 쓰기 실패 시
이번 호출이 생성한 파일만 정리한다. JSON에 모델·비용·알고리즘 버전과 시나리오 비교도 포함한다.
Decimal 금액·배율은 정확한 십진 문자열, 시각은 UTC ISO, NULL은 CSV 빈 필드/JSON null로 저장한다.
비유한 솔버 진단값 Infinity는 JSON 문자열로 기록하고 NaN은 null로 기록한다.

재로딩 시 pandas 기본 NA 해석으로 고객 ID `NA` 등이 사라지지 않도록 한다.

```python
from decimal import Decimal
import pandas as pd
summary = pd.read_csv(paths["summary"], dtype=str, keep_default_na=False)
decisions = pd.read_csv(paths["decisions"], dtype=str, keep_default_na=False)
summary["budget"] = summary["budget"].map(Decimal)
summary["total_expected_cost"] = summary["total_expected_cost"].map(lambda v: Decimal(v) if v else None)
decisions["as_of_at"] = pd.to_datetime(decisions["as_of_at"], utc=True)
decisions["selected"] = pd.array([int(v) if v else None for v in decisions["selected"]], dtype="Int64")
```

`plot_what_if()`는 Matplotlib Figure를 반환하며 선정 고객 수·예상 개입 비용·Priority Proxy 합계 세 패널을 그린다.
통화·단위·데이터셋·시각 혼입을 거절한다. 해 없음은 빈 점과 unavailable 설명으로 표시하고,
MILP 최적 해는 사각형, 미확정 incumbent는 x 마커로 구분한다. float 변환은 그래프 표시 단계에만 사용한다.
그림 저장 경로와 덮어쓰기 여부는 기존 Figure 방식대로 호출자가 관리한다.

### 검증과 실행 범위

실제 모델·SQLite publisher 없이 기존 예산 테스트의 더미 입력을 재사용한다. 실제 HiGHS 전수탐색 비교와
모의 솔버의 해 없음·미확정·오류 테스트를 구분한다. 계약 오류 사전 거절, 역순 독립 호출, 원본 보존,
고객별 합계, CSV·JSON 재로딩·덮어쓰기 방지, PNG 생성·혼입 거절도 검증한다.

```powershell
$env:PYTHONPATH = (Resolve-Path 'simulator/src').Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = (Join-Path (Resolve-Path '.venv').Path 'verification/mplconfig-segmentation')
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests/test_what_if.py final_strategy/tests/test_budget.py final_strategy/tests/test_segmentation.py final_strategy/tests/test_inputs.py -k "not loader_reads_actual_simulator_publication and not loader_detects_parquet_tampering and not loader_checks_manifest_contract" -q -ra -p no:cacheprovider
```

수정 전 검증에서 비용 `0.050000025` 세 건·점수 10/20/30·예산 `0.1`을 원래 예산 엔진에 직접 전달해도
Presolve True는 `infeasible`, False는 `invalid_binary_solution`을 반환했다. Greedy는 비용 `0.050000025`의
유효 해를 반환했다. 수학적으로 가능한 모집단이지만 해당 솔버 결과를 wrapper가 수정/성공 처리하지 않는다.
이 기록은 아래 비용 공약수 수정 전의 관측이다. 현재는 이 사례의 정상 최적해를 두 Presolve 설정에서 적극 검증한다.
다른 해 없음·무효 해는 계속 NULL과 상태를 보존하며 성공으로 바꾸지 않는다.

최대 세 번의 사전검증에 선택한 시나리오별 기존 검증이 추가된다. 반복 검증·정렬·메타데이터 복사 비용이 있으며
공개 API를 유지한 안전성 우선 구현이다. 대규모는 Greedy 단독을 우선 선택할 수 있다.
`time_limit`은 전체 응답시간 상한이 아니다. 20,000명 MILP 반복 검증이나 제품의 프로세스 강제 종료는 수행하지 않는다.

이번 합동 실행은 What-if 42개 + 기존 Budget 95개 + Segmentation 69개 + 독립 입력 89개,
**295개 통과, 실패·skip 0개, publisher 의존 7개 제외**였다. 경고 2,411건은 남아 있다.
합동 로그/XML은 `.venv/verification/what-if-regression.log`, `what-if-regression.xml`이다.
그림에서 같은 값의 MILP와 Greedy가 겹칠 때도 구별되도록 선·마커를 조정한 후 그림 테스트 2개를 다시 통과했다.
데모 CSV·JSON·3패널 PNG는 `.venv/verification/what-if-example-v1/`에 생성·재로딩하고 그림을 직접 확인했다.

20,000명 합성 데이터는 Greedy 단독으로 한 번 실행했다. 별도 프로세스 50초 외부 상한 아래,
seed 541, 점수/비용 정수 균등 `[1,1000]`, 기본 예산 3,009,269, **호출자가 선언한 소수 정밀도 1자리**를 사용했다.
소수 1자리는 홀수 기본 예산의 절반을 정확히 표현하기 위한 이번 실험의 명시 계약이며 자동 확대가 아니다.
사전검증 5.197초, 전체 What-if API 15.527초가 관측됐으며 import·입력 생성·파일 출력은 제외한 시간이다.

| 시나리오 | 예산 | 선정 수 | 예상 비용 | 점수 합계 | Greedy 실행 |
| --- | --- | --- | --- | --- | --- |
| 50% | 1,504,634.5 | 6,715 | 1,504,628 | 4,485,317 | 1.133초 |
| 100% | 3,009,269 | 9,466 | 3,009,267 | 6,340,936 | 1.207초 |
| 200% | 6,018,538 | 13,998 | 6,018,535 | 8,826,835 | 1.102초 |

세 결과 모두 예산을 준수했다. 이 실행은 최소 합성 메타데이터를 사용한 단일 관측이며 실제 모델·비용·운영 성능 보장이 아니다.
원시 결과는 `.venv/verification/what-if-greedy-20000.json`에 남겼다. 대규모 MILP나 실제 ROI는 검증하지 않았다.
실제 ROI에는 개입별 비용·사용 확률, Uplift 결과/개입/기간과 CLV 기간의 경제적 관계, 공헌이익률 및 ROI 정의가 추가로 필요하다.

### 소수 비용 MILP 제약 축소 수정

기존 비용·예산 공약수 25를 이용한 제약 `2000001 * sum(x) <= 4000000` 대신,
비용 공약수 50,000,025와 정수 우변 내림으로 `sum(x) <= 1`을 구성한다.
원래 예산 `0.1`, 고객별 Decimal 비용 `0.050000025`, 목적계수·변수·허용 오차는 변경하지 않는다.
이진 정수 지출에서 `sum(cost_tick*x) <= budget_tick`과
`sum((cost_tick//g)*x) <= budget_tick//g`는 정확히 동등하다.
예산이 `g`로 나누어떨어지지 않아도 가능한 지출 값 사이의 빈 구간만 제거하므로 예산 초과 조합을 허용하지 않는다.

Budget의 실제 HiGHS 회귀는 Presolve True/False 모두 `[0,0,1]`, 점수 30,
비용 `0.050000025`, gap 0과 `optimal_numeric`을 요구한다. What-if의 해당 소수 경계 테스트도
기존 실패 허용을 제거하고 50% 시나리오에서 같은 정상 해를 요구한다.
예산 나머지 유무·공약수 1·여러 비용·0비용·빈 활성 집합·예산 0·최대 정밀도와
임의 소규모 부분집합의 변환 전후 실행 가능성을 검사한다. 기존 범위 경계 테스트는 공약수 1인 비용으로
실제 솔버 계수 상한의 수락/거절을 계속 검증한다.

원래 Decimal 재합산·이진값 거절·강제 예산 초과 무효화·Greedy 보존·미확정 승인 금지는 유지한다.
새 상태 문자열이나 공개 API 변경은 없다. 비용 공약수가 1이면 축소 효과가 없으며,
이 수정으로 모든 HiGHS 수치 한계나 대규모 실행시간·최적성이 해결됐다고 보장하지 않는다.

수정 후 선택 테스트는 기존 295개 + 신규 Budget 19개로 **314개 통과, 실패·skip 0개**였다.
전체 321개 중 SQLite publisher 의존 7개는 계속 제외했다. Budget 114개, What-if 42개,
Segmentation 69개, 독립 입력 89개다. 테스트 로그/XML은 `.venv/verification/cost-gcd-fix.log`,
`cost-gcd-fix.xml`에 남겼다. 두 Presolve 설정에서 이번 3명 사례의 원시 이진값 `[0,0,1]`도 확인했다.

추가 고정 seed 541·점수/비용 정수 균등 `[1,1000]`·예산 30%·Presolve False·시간 설정 3초 실험을
각각 새 프로세스의 30초 외부 상한 아래 실행했다. 1,000명은 전체 1.440초·점수 320,006,
5,000명은 전체 3.966초·점수 1,580,495로 모두 gap 0과 Decimal 예산 준수를 확인했다.
두 비용 공약수는 1로 이번 축소의 효과가 없었고, 시간은 단일 관측으로 성능 개선 근거가 아니다.
원시 결과는 `.venv/verification/cost-gcd-fix-performance.json`에 있다. 20,000명 MILP는 재실행하지 않았다.

## WBS 5.3: 리텐션 정책·발송 계획·명시 기대비용

`retention_strategy.py`는 기존 Segmentation의 분류·상위 CLV 여부·Priority Score·순위를 보존하고,
업무 적격성, 관측 가능한 쿠폰 이력, 설정형 세그먼트 정책을 평가해 후보 전용 Budget 입력을 만든다.
실제 발송·모델 학습·사용 확률 추정·미래 basket 예측·ROI·A/B 기능은 포함하지 않는다.
기존 입력·Segmentation·Budget·What-if 공개 API와 시뮬레이터 파일은 변경하지 않았다.

### v5 문서와 현재 코드의 차이

최종 문서는 로컬 `KIT_feature_simulator_design_v5_daewon.pdf`를 확인했다. 문서는 28일 실험 적격 창·쿠폰
유효기간·성과 창과 `kit39-review-cart-v3`를 명시한다. 현재 체크아웃/로컬 origin/main은 여전히
`engine.py`의 30일 쿠폰·30일 과거 적격 창과 `kit39-review-cart-v2`다. 설정의 Gaussian 경로도 v5의
기본 null 설명과 다르다. 이번에는 원격 병합이나 시뮬레이터 변경을 하지 않았고, **실제 v5 연동 완료가 아니다.**
v5의 28일 이력·10% 최고 단가 한 unit 회계는 독립 DataFrame fixture로 검증한다.

### 정책과 출력

`default_segment_policies()`는 12개 ID 각각에 `SegmentPolicy`를 반환한다. 기본은 `uplift_score > 0`만 후보 가능,
0·음수는 미발송이며 Churn·CLV 분류를 다시 계산하지 않는다. 개발용 기본값이며 검증된 사업 정책이 아니다.
정책은 `segment_id`, `policy_id`, `version`, `allow_candidate`, `min_uplift`(0~1, 엄격한 초과 기준),
`exclusion_reason`, `send_delay`를 갖는다. 12개 정책의 누락·중복, 잘못된 값·음수 지연은 거절한다.
세그먼트별 설정은 `dataclasses.replace()`로 수정할 수 있다. 잠재 반응 타입이나 Uplift 4분면은 읽지 않는다.

반환 객체 `RetentionResult`:

| 속성 | 내용 |
| --- | --- |
| `evaluation` | 원래 고객 정보·분류·점수, 업무 적격 입력, 이력 완결성, `eligible_for_coupon`, `policy_candidate`, `budget_candidate`, 사유·계획 시각·정책 |
| `cost_estimates` | 명시 발송 비용·사용 확률·조건부 할인액·출처와 정확한 `expected_cost` |
| `budget_inputs` | 후보 customers와 원래/정책 제외 고객을 보존한 새 `SegmentationResult` |
| `costs` | 기존 Budget 계약의 8개 컬럼, 후보와 정확히 같은 고객 집합 |
| `cost_metadata` | 호출자가 제공한 `CostMetadata` |
| `metadata` | 관측 출처·설정·정책·비용 정의·원본/후보/제외 수와 독립 v5 계약 상태 |

`analyzed`·업무상 적격성·정책 후보·예산 후보·Budget 선정·실제 발송은 별개다. 이 모듈은 예산 선정이나 실제
`sent_at`/`actual_sent`/발송 완료 결과를 생성하지 않는다. 기본 `decision_at=planned_sent_at=as_of_at`은 계획값이다.
양수 지연을 설정하면 `requires_eligibility_recheck=True`를 남긴다. 실행 전 새 관측으로 적격성을 다시 확인해야 한다.
관측된 활성 미사용·사용·만료 미사용 쿠폰 수는 `observed_*_count`로 출력하며 이력의 완결성과 함께 읽어야 한다.

### 내부 입력 계약

`build_retention_strategy()`는 하나의 명시한 dataset·UTC 기준 시각·원시 SHA·통화·금액 단위만 처리한다.
다른 snapshot 문맥의 이력·적격성·비용은 거절하고 `snapshot_id` 문자열 구조는 해석하지 않는다.
아래 형식은 전략 소비자 내부 계약이며 외부 모델/실제 업무 API 합의가 아니다.

- `eligibility`: `CONTEXT_COLUMNS` 8개와 `business_eligible`, `business_reason`, `history_complete`.
  모든 분석 고객이 정확히 한 번 필요하다. 업무 적격성은 bool 또는 NULL이며 False/NULL에는 비어 있지 않은 사유,
  True에는 NULL 사유가 필요하다. `history_complete`는 명시 bool이다.
- `coupons`: `coupon_id, customer_id, sent_at, expires_at, discount_rate, policy_id, send_cost_minor`.
- `redemptions`: `coupon_id, customer_id, purchased_at`. 실제 orders를 purchase Event의 고객·시각과 연결한
  관측 결과만 제공한다. 쿠폰 중복·복수 사용·소유자 불일치·유효기간 밖 사용을 거절한다.
- `cost_inputs`: **실제 후보마다 한 행**, `CONTEXT_COLUMNS`와 `send_cost`, `redemption_probability`,
  `expected_discount_if_redeemed`, `source_id`, `source_version`, `source_as_of_at`.
  원래 제외 고객·정책 비후보의 비용을 요구하거나 0으로 만들지 않는다. 누락·추가·중복·예상 밖 컬럼을 거절한다.

쿠폰과 주문의 원시 customer/snapshot/source 문맥은 `HistoryContext(dataset_id, raw_database_sha256,
observed_until_at, source_id, version, known_at)`로 명시한다. 관측 종료는 결정 시각과 같고 지식 기준 시각은
이를 넘지 않아야 한다. 빈 이력만으로 관측이 완전하다고 추론하지 않는다. `history_complete=True`는 발송 제한 판정에
필요한 모든 과거 발송·사용 기록이 해당 시각까지 완전하다는 호출자 선언이다. 실제 자료의 coverage 근거가 필요하다.

`HistoryPolicy`의 활성 미사용 쿠폰 제한·기존 사용 쿠폰 제한·최소 발송 간격은 호출자가 명시해야 한다.
`incomplete_history`는 기본 `unknown`(NULL 적격성·후보 제외), `exclude`(명시 미적격), `error`(입력 오류) 중 선택한다.
현재 실험의 추가 발송 금지를 일반 정책으로 복사하지 않는다. 기간 경계는 `[sent_at, expires_at)`이며 예측에는
sent/purchased 시각이 `as_of_at` **미만**인 기록만 사용한다. 미래 원시 기록은 계약 무결성 검증 후 판정에서 제외한다.

`expected_validity_days=28`은 기본 v5 **관측 이력 검사**다. 30일 등의 과거 정책을 읽으려면 그 기간을 명시하거나
변동 유효기간을 명시적으로 허용하는 None을 제공한다. 어느 경우에도 만료는 발송 이후여야 한다.
이 호환 선언을 v5 연동 완료로 표시하지 않으며 새 전략의 미래 쿠폰 유효기간을 영구 고정하지 않는다.

### 기대비용과 관측 회계

`expected_cost = send_cost + redemption_probability * expected_discount_if_redeemed`다.
세 값은 모두 명시적 입력이며 0 이상 유한 값, 확률은 `[0,1]`을 요구한다. bool·결측·비유한 값·잘못된 통화/단위·
미래 기준 시각은 거절한다. 숫자 문자열/Decimal을 권장하고 float는 기존 Budget의 `Decimal(str(value))` 정책을 따른다.
계산은 충분한 Decimal context에서 반올림/정밀도 손실을 trap하며 최종 금액은 기존 `_prepare()`로 정밀도·범위를 검증한다.
이때 실제 비용표와 예산 0을 사용하는 검증만 수행하고 선정 알고리즘은 실행하지 않는다. 실행할 예산의 추가 수치 범위는
후속 Budget 호출에서 다시 확인한다. 추정 입력 시각 ≤ 비용 메타데이터 시각 ≤ 결정 시각이어야 한다.

예를 들어 발송 비용 2, 사용 확률 .25, 조건부 할인액 10이면 기대비용은 정확히 4.50이다.
확률·할인액이 없으면 오류이며, 실제로 명시된 0비용과 구별한다. 확률과 조건부 할인액은 같은 정책·기간의 정의여야 하며
그 정의·버전은 `CostMetadata` 및 입력 provenance로 추적한다. 이 모듈은 해당 추정의 현실 타당성을 학습/증명하지 않는다.
Uplift를 사용 확률로 쓰거나 CLV에 10%를 곱하지 않는다. `paid_minor`를 비용 입력으로 받거나 다시 할인액을 차감하지 않는다.

`audit_observed_coupon_order()`는 기준 시각 이전 **실제 주문**만 검사한다. 최고 단가·동률 최소 line_no의
한 unit을 골라 기존 `discount_minor()`의 half-up 계산을 재사용하고 실제 할인·paid가 회계와 일치하는지 확인한다.
미래 basket 예측이나 기대 할인액 산정 함수가 아니다.

### 호출 및 Budget 연결

```python
from final_strategy.retention_strategy import (
    build_retention_strategy, HistoryContext, HistoryPolicy,
)
from final_strategy.budget import CostMetadata, Budget, optimize_budget

strategy = build_retention_strategy(
    segmentation, eligibility, coupons, redemptions, cost_inputs,
    CostMetadata("caller-28d-send-plus-discount", "cost-v1", 3, as_of_at),
    dataset_id=dataset_id, as_of_at=as_of_at, currency=currency, amount_unit=amount_unit,
    history_context=HistoryContext(dataset_id, raw_sha, as_of_at, "caller-history", "v1", as_of_at),
    history_policy=HistoryPolicy(
        block_active_unused=True, block_previously_redeemed=False,
        minimum_send_interval="0d", incomplete_history="unknown", expected_validity_days=28,
    ),
)
# 위 이력 제한은 예시의 명시적 선택이며 팀의 확정 사업 정책이 아니다.
allocation = optimize_budget(
    strategy.budget_inputs, strategy.costs, Budget("100", currency, amount_unit), strategy.cost_metadata,
    dataset_id=dataset_id, as_of_at=as_of_at,
)
```

`run_what_if()`에도 같은 `budget_inputs`, `costs`, `cost_metadata`를 전달할 수 있다.
원래 고객 분류·상위 CLV band·점수·순위를 재산출하지 않으므로 후보 순위에는 간격이 있을 수 있다.
후보 범위의 수·비율·평균·점수 합계를 갱신하고 원본 메타데이터는 `retention_source_metadata`로 별도 보존한다.
원래 제외와 새 제외는 `exclusion_stage=upstream/retention`으로 구분한다. Budget이 요구하는 고객 집합과 실제 비용표는
정확히 일치한다. 기존 `_table`, `_decimal`, `_ticks`, `_prepare` 등의 내부 검증 재사용은 향후 엔진 변경 시 회귀 대상이다.

### 검증

SQLite publisher·실제 모델·대규모 MILP 없이 DataFrame fixture로 정책·미래 차단·관측 완결성·계획 시각·비용 계산·
주문 회계·Budget/What-if 연결·원본 비변경성을 검증한다. 기존 파일과 공개 인터페이스를 변경하지 않았다.

```powershell
$env:PYTHONPATH = (Resolve-Path 'simulator/src').Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = (Join-Path (Resolve-Path '.venv').Path 'verification/mplconfig-segmentation')
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests/test_retention_strategy.py final_strategy/tests/test_budget.py final_strategy/tests/test_what_if.py final_strategy/tests/test_segmentation.py final_strategy/tests/test_inputs.py -k "not loader_reads_actual_simulator_publication and not loader_detects_parquet_tampering and not loader_checks_manifest_contract" -q -ra -p no:cacheprovider
```

최종 실행은 신규 Retention 50개 + 기존 Budget 114개 + What-if 42개 + Segmentation 69개 + 독립 입력 89개,
**364개 통과, 실패·skip 0개, publisher 의존 7개 제외**였다. 3,728개 경고는 남아 있다.
로그/XML은 `.venv/verification/retention-final.log`, `retention-final.xml`이며 Git 추적 대상이 아니다.
더미 001은 양수 Uplift로 후보가 되고 명시 비용 `2 + .25 * 10 = 4.50`을 반환했다.
0·음수 Uplift의 002·003은 업무상 적격이어도 정책 비후보로 남았다. 후보 어댑터를 실제 기존 Budget에 전달해
MILP·Greedy 모두 1명·예상 비용 4.50·점수 20을 확인했고, Greedy What-if 연결도 검증했다.
기존 입력·Segmentation·Budget·What-if 및 기존 테스트 파일의 해시를 유지했다. import·문법·공백 검사를 통과했다.
실제 v5 데이터·업무 사용 확률·조건부 할인액의 추정 타당성·발송 실행·대규모 성능은 검증하지 않았다.
실제 사용에는 관측 coverage, 업무 적격성, 재발송 제한, 비용 과금 기준과 같은 정책·기간의 확률/할인 추정 계약 확정이 필요하다.

## WBS 5.6.1: 담당 기능 End-to-End 통합 테스트

`tests/test_integration.py`는 기존 공개 API를 순서대로 호출하는 pytest 테스트다.
운영 Orchestrator·Pipeline·서비스를 추가하지 않으며 입력·정책·최적화 API를 변경하지 않는다.
실제 모델 파일, 원시 SQLite, publisher, 실제 v5 Feature Store는 사용하지 않는다.

### 공개 API 호출 순서와 필요한 입력

```text
Feature DataFrame + churn/uplift/clv PredictionBatch
  → integrate_inputs(features, predictions): IntegratedInputs
  → segment_customers(inputs, config, eligibility): SegmentationResult
  → build_retention_strategy(...): RetentionResult
      ├─ budget_inputs: 후보 SegmentationResult + 전체 제외 고객
      ├─ costs: 후보와 정확히 같은 키 집합의 명시 비용표
      └─ cost_metadata: 정의·버전·소수 정밀도·관측 시각
  → optimize_budget(budget_inputs, costs, budget, cost_metadata, ...)
  → run_what_if(budget_inputs, costs, budget, cost_metadata, ...)
```

마지막 두 호출은 동일한 Retention 후보·비용표를 받는다. What-if에 기본 Budget의 최종 선정 고객을
다시 후보로 전달하지 않는다. 50%·100%·200% 시나리오는 독립 호출이며 이전 시나리오의 선정 상태를
누적하지 않는다. 테스트에서는 반대 시나리오 순서로 실행해도 Greedy 결정이 같은지 확인한다.
고객 연결은 `dataset_id + customer_id + as_of_at`이며 UTC 시각과 snapshot·주차·통화·단위·SHA를 대조한다.
같은 주의 다른 시각은 서로 다른 스냅샷이다. Retention에는 한 데이터셋·기준 시각의 모집단을 전달한다.

Retention에는 별도의 업무 적격성·관측 완결성, 쿠폰/사용 이력과 그 관측 출처, 명시적인 HistoryPolicy,
12개 SegmentPolicy, 후보 비용 근거가 필요하다. 후보 비용 근거를 제공할 책임은 호출자에게 있다.
현재 API에는 비용 없이 후보만 먼저 반환하는 공개 단계가 없다. 전체 고객 비용표나 불필요한 비후보 행도
거절하며 후보 누락을 0비용으로 대체하지 않는다. 테스트는 정책을 복제하지 않고 고정된 기대 후보 ID를
선언한 뒤 실제 Retention 평가와 정확히 일치하는지 검사한다. 운영 후보·비용 제공 방식은 팀 합의가 필요하다.

### 고정 더미 모집단과 기대값

난수 생성이나 seed 없이 고객 `000`~`059`를 고정 순서로 열거한다. Churn `.2/.8`, Uplift `-.1/0/.2`의
여섯 조합마다 10명씩 배치하고 각 조합의 첫 두 고객 CLV는 1000, 나머지는 100이다.
기존 `make_inputs()`를 재사용하며 세 모델의 정의·버전과 28 days / 4 weeks / 52 weeks 선언을
유지한다. Feature의 정상 NULL을 보존한다. 기준 시각은 `2024-03-03T15:00:00Z`(서울 월요일 00시)다.
Segmentation 설정은 Churn `.5`, Uplift `0`, CLV 비율 `.2`, 버전 `segmentation-12-v1`이다.

- `009`: Segmentation 이전 제외, 사유 `dummy_upstream_exclusion`.
- `029`: 업무상 부적격, 사유 `dummy_business_exclusion`.
- `059`: 이력 완결성 미확정, 기본 `unknown` 정책에 따라 후보에서 제외.
- 기본 정책: `default_segment_policies()`의 개발용 strict-positive Uplift 기준, `retention-dev-v1`.
- 기본 이력: 명시적으로 빈 쿠폰·사용 표, 관측 종료/known 시각은 기준 시각, `dummy-history/v1`.
  활성 미사용·기사용 쿠폰 차단은 False, 최소 발송 간격은 0, 이력 쿠폰 유효기간 선언은 28일이다.
- 기대 후보: `020`~`028`, `050`~`058`의 18명. 비용 출처는 `explicit-dummy/v1`, 기준 시각까지 알려진 정보다.
- 비용: 명시 더미 `2 + .25 × 10 = 4.50`; `CostMetadata`는
  `expected-send-plus-redemption-28d/v1`, 소수 3자리다. 실제 운영 비용이나 검증된 사용률이 아니다.

전체 60명 = 분석 59명 + 기존 제외 1명이다. 분석 59명 = 후보 18명 + Retention 제외 41명이며,
전체 60명 = Budget 후보 18명 + 전체 제외 42명이다. 분석 고객은 12개 세그먼트를 모두 포함한다.
원래 Segmentation summary(59명)와 Retention 후보 summary(18명)는 서로 다른 모집단이다.
후보 필터 이후 분류·CLV 상위 집단·Priority Score·원래 순위를 재계산하지 않는다.
별도 사례에서는 원래 상위 CLV 후보 세 명을 제외해, 남은 후보 15명 중 원래 상위 고객 한 명만 유지되는지 검사한다.

기준 예산은 10이며 세 시나리오에서 MILP와 Greedy를 모두 실행한다.

| 예산 | 기대 선정 수 | 원래 Decimal 예상 비용 | 잔여 예산 | Priority Score 합계 |
| --- | --- | --- | --- | --- |
| 5 (50%) | 1 | 4.50 | 0.50 | 200 |
| 10 (100%) | 2 | 9.00 | 1.00 | 400 |
| 20 (200%) | 4 | 18.00 | 2.00 | 800 |

실제 HiGHS의 상태·gap·예산 검증을 검사하며, 별도의 세 고객 문제에서는 Presolve True/False 결과를
정확한 Decimal 비용의 8개 부분집합 전수탐색과 비교한다. 솔버 실패·해 없음·미확정 incumbent는 모의 솔버로
구분해 검증한다. Greedy 결과는 별도로 유지하며 미확정 MILP를 승인하거나 최적해로 표시하지 않는다.
Priority Score 합계는 우선순위 대리 점수이며 실현 매출·이익·ROI가 아니다.

### 결과 객체별 추적 정보와 파일 재로딩

| 정보 | 보존 위치 |
| --- | --- |
| 모델 정의·버전·기간·cutoff/종료 시각 | IntegratedInputs → 원래 Segmentation metadata → Budget/What-if source metadata |
| Feature 버전·모델 SHA·raw SHA·snapshot | Segmentation `input_snapshots`, 고객별 문맥, What-if `selected_snapshots` |
| 원래 분류·상위 CLV·점수·순위 | 원래 Segmentation 및 Retention `budget_inputs.customers` |
| 정책 ID/버전·발송 계획·적격성·제외 사유 | Retention `evaluation`, `metadata.policies` |
| 쿠폰 이력 관측 설정·정책 기간 | Retention `metadata.history_context/history_policy` |
| 비용 구성·사용 확률·조건부 할인액·근거 출처 | Retention `cost_estimates` |
| 비용 정의·버전·정밀도 | `cost_metadata` 및 Budget/What-if metadata |
| 알고리즘·유효성·승인 여부·gap·시나리오 | Budget `results` 및 What-if `summary/results/metadata` |

각 단계의 원본 반환 객체를 테스트 안에 함께 보관한다. `retention-adapter-v1`은 어댑터 버전이며 실제
정책 ID/버전 전체를 대신하지 않는다. 최종 Budget·What-if에는 정책·관측 설정·비용 근거 전체가 자동 복사되지 않는다.
또한 최종 결정 표는 원래 순위·상위 CLV flag·`exclusion_stage`를 전달하지 않으므로 원래 객체로 추적한다.
제외 고객과 원래 `exclusion_reason`은 최종 결정에도 유지된다. 선정은 실제 발송 승인이 아니다.

공개 `export_what_if()`와 `export_segments()`를 pytest `tmp_path`에서 호출하고 실제 파일을 다시 읽는다.
CSV는 `dtype=str, keep_default_na=False`로 읽어 `001`·`NA` ID를 보존한다. 금액은 문자열에서 Decimal로,
시각은 UTC로, 선정 여부와 순위는 정수로 명시적으로 복원한다. NULL과 솔버 해 없음의 빈 선정값을 0으로 바꾸지 않는다.
메타데이터 JSON의 모델 선언·비용 정밀도·시나리오와 입력 원본 비변경성도 검사한다.

기존 exporter가 지원하는 metadata만 정상 저장한다. Retention의 `Timedelta`가 든 전체 metadata는
현재 What-if JSON 변환기가 지원하지 않는다. 분리된 부정 테스트에서 TypeError를 확인하며 기존 결과에
합치거나 exporter API를 확장하지 않는다. 전체 정책 설정을 통합 파일로 저장하려면 기간의 직렬화·복원 계약이 필요하다.

### 실행과 미검증 범위

저장소 루트의 기존 가상환경에서 실행한다. 실제 모델·SQLite publisher는 필요하지 않는다.

```powershell
$env:PYTHONPATH = (Resolve-Path 'simulator/src').Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = (Join-Path (Resolve-Path '.venv').Path 'verification/mplconfig-segmentation')
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests/test_integration.py final_strategy/tests/test_retention_strategy.py final_strategy/tests/test_budget.py final_strategy/tests/test_what_if.py final_strategy/tests/test_segmentation.py final_strategy/tests/test_inputs.py -k "not loader_reads_actual_simulator_publication and not loader_detects_parquet_tampering and not loader_checks_manifest_contract" -q -ra -p no:cacheprovider
```

현재 체크아웃은 KIT39 v2·30일 실험 적격/쿠폰 창이며 기본 이탈은 28일 재정의다. v5 문서의 raw5·KIT39 v3,
28일 적격/쿠폰 창, 30일 Feature 창, 최고 단가 한 unit 할인, SQLite 연결 명시 종료를 실제 v5와 연동했다고
주장하지 않는다. v5 병합 후 실제 Feature Store 버전·출처, Windows publisher 관련 기존 7개 테스트,
쿠폰·주문 회계와 시간 경계를 재검증해야 한다. 실제 모델 출력 API·비용 추정 근거·운영 정책도 미확정이다.
이번 테스트는 대규모 성능, 실제 발송, A/B 테스트, ROI, Dashboard를 검증하지 않는다.

2026-11-17 기존 Python 3.12.10 가상환경에서 신규 통합 테스트는 **40개 통과, 실패·skip 0개**였다.
실제 HiGHS로 60명 fixture의 위 세 예산 결과와 세 고객 전수탐색(Presolve True/False)을 확인했다.
기존 364개와 함께 실행한 전체 선택 테스트는 **404개 통과, 실패·skip 0개, publisher 의존 7개 명시 제외**였으며
93.52초가 걸렸다. 경고 20,798건은 남아 있다. 전체 411개 중 7개 제외는 publisher 오류 해결을 뜻하지 않는다.
공개 exporter의 실제 CSV·JSON 재로딩, 입력·원본 metadata 비변경성, Timedelta의 명시적 직렬화 실패를 검증했다.
신규 파일을 포함한 Python 12개 파일의 메모리 내 문법 검사, 7개 모듈 import, `git diff --check`도 통과했다.
로그/XML은 Git에서 제외되는 `.venv/verification/integration-full.log`, `integration-full.xml`에 기록했다.
기존 운영 모듈 6개와 기존 테스트 5개는 변경하지 않았고 새로운 의존성도 설치하지 않았다.

## 대규모 예산 최적화: 별도 품질 인증과 솔버 실험

`budget_quality.py`는 기존 `optimize_budget()`/`run_what_if()`를 변경하지 않는 선택적 보조 모듈이다.
기존 `algorithm="both"`는 여전히 Greedy와 SciPy MILP를 모두 실행한다. 새로운 인증이나 솔버가
기존 MILP 상태·gap·승인 여부를 덮어쓰거나 MILP 실행을 자동 생략하지 않는다.

### 정확한 입력별 품질 인증

- `prepare_quality_problem(...)`: 기존 Budget의 `_prepare()`를 재사용하여 고객·cohort·출처·시간·단위,
  Decimal/tick/GCD와 수치 범위를 검증한다. 입력을 변경하지 않는 immutable 숫자 뷰를 만든다.
  원래 메타데이터의 직렬화 사본과 고객·스냅샷·점수·비용·예산을 묶은 SHA-256을 보존한다.
- `fractional_upper_bound(problem)`: 정확한 비용 GCD 축소와 내림한 정수 우변을 사용한 Fractional
  Knapsack 상한 U를 계산한다. 양수 0비용 고객은 포함하고 비양수 점수와 개별 비용 초과 고객은 제외한다.
- `certify_selection(problem, selected_customer_ids)`: 중복·알 수 없는 고객·부적격 선택을 거절하고,
  원래 Decimal 비용과 정수 tick 모두로 예산을 재검증한 뒤 실행 가능한 목적값 L을 계산한다.
- `QualityCertificate.meets("0.0001")`: 정확한 유리수 비교로 0.01% 목표를 확인한다.
  기본 보고 목표는 1%, 0.1%, 0.01%이며 운영 SLA가 아니다.
- `improve_selection(...)`: 기존 Greedy 결과를 보존한 별도 Best Single/잔여 예산 채우기/1↔1·1↔2 교환이다.
  기본 pool 32, 최대 2회, 교환 탐색 0.5초이다. 실험은 pool 24·2회·0.15초를 사용했다.
  정렬·검증·상한 계산·전체 API 시간은 이 제한에 포함되지 않는다. 시간에 의해 중단되는 개선 결과는
  실행 환경에 따라 달라질 수 있고 전역 최적성이나 일반적인 근사비를 보장하지 않는다.
- `exact_integer_objective(problem)`: binary64 목적함수를 오차 없이 비례 정수 계수로 바꿀 수 있는지 확인한다.
  전체 계수 합 등 int64 범위를 넘으면 명시적으로 거절한다. 임의 반올림은 하지 않는다.

인증 점수는 Budget이 받아들인 **실제 binary64 값**을 `as_integer_ratio()`로 표현한다.
알 수 없는 원래 CSV 십진수나 모델의 실수 값을 복원한 것이 아니다. 인증용 L/U/오차는 `Fraction`이며
`to_dict()`에는 분자·분모를 문자열로 저장한다. `display_*` float는 표시 전용으로 인증에 사용하지 않는다.
U>0에서 `(U-L)/U <= epsilon`이면 `L >= (1-epsilon) OPT`이다. U=L일 때만 이 상한으로 최적성을 증명한다.
U=L=0의 오차는 0이다. 입력별 인증은 FPTAS의 최악 실행시간 보장이나 실제 증분 이익/ROI와 다르다.
예를 들어 60/100/120점, 10/20/30 비용, 예산 50의 최적값은 220이지만 Fractional U=240이므로
상한만으로 최적성을 증명할 수 없다. 원래 MILP의 수치적 최적 판정과 이 인증은 별도 정보다.

```python
from final_strategy.budget_quality import prepare_quality_problem, certify_selection

# segmentation/costs/budget/cost_metadata는 기존 검증 계약을 만족하는 입력이다.
problem = prepare_quality_problem(segmentation, costs, budget, cost_metadata,
                                  dataset_id=dataset_id, as_of_at=as_of_at)
greedy = comparison.results["greedy"]
ids = greedy.decisions.loc[greedy.decisions.selected.eq(1), "customer_id"].tolist()
certificate = certify_selection(problem, ids)
report = certificate.to_dict()  # 기존 comparison/solver_status/optimality_gap는 수정하지 않는다.
```

### 독립 환경과 실험 범위

실험 환경은 Git ignore 대상 `.venv/solver-lab/`, 실험 코드·로그·입력·보고서는
`.venv/solver-research/`에 있다. 운영 `.venv`의 패키지와 requirements는 변경하지 않았다.
실험 파일은 Git에 포함되지 않으므로 다른 체크아웃에 자동 배포되지 않는다.

Windows/Python 3.12.10에서 실제 설치·실행한 패키지는 highspy 1.16.0(HiGHS 1.16.0, MIT),
OR-Tools 9.15.6755(Apache-2.0), PySCIPOpt 6.3.0(MIT, 포함된 SCIP 10.0.2는 Apache-2.0)이다.
Gurobi는 실험 환경 패키지와 확인한 기본 라이선스 표시가 없어서 실행하지 않았으며 라이선스 발급도 하지 않았다.
Pisinger/core 구현은 배포 라이선스를 확인하지 못하여 복사·빌드하지 않았다. FPTAS/GPU/학습 기반 솔버도
구현·성능 검증 완료로 취급하지 않는다.

`adapters.py`는 공통 검증·축소된 계수로 SciPy, highspy, OR-Tools Knapsack B&B/Divide-and-Conquer,
CP-SAT, SCIP를 실행한다. 정수 전용 솔버는 정확한 정수 변환이 불가능한 범위를 거절한다.
`benchmark.py`는 부모에 Greedy를 먼저 보존하고 자식 결과를 기존 1e-7 이진 허용 오차와 원래 Decimal로
재검증한다. 자식은 기본 외부 30초에 종료한다. Windows Job Object에 suspended 상태로 등록한 다음 실행하므로
venv launcher와 자손 프로세스도 종료 대상이다. 종료 후 active process 0을 확인하고 process/thread/job handle을 닫는다.
솔버 내부 3초는 전체 실행시간 상한이 아니다. `batch_runner.py --phase ... --limit 300`으로 전체 배치도
별도의 Job Object 외부 상한으로 실행할 수 있다. 내부 batch deadline만으로는 부모의 입력 준비·직렬화를 강제 중단하지 않는다.
`hybrid.py`는 **별도 실험 함수**로, Greedy 인증이 목표를 만족하면 추가 탐색을 생략한다. 만족하지 않으면
별도 개선 해와 자식 솔버를 비교한다. 실제 발송 승인이나 기존 미확정 MILP 해의 자동 승인 기능은 없다.

측정은 합성 데이터이며 seed 541/77/2026, 균등·동일·이산·lognormal·혼합 비용, 동점·집중·양/음 상관 점수,
예산 비율 10/30/50/80%의 제한된 조합을 사용했다. 모든 조합을 실행한 것은 아니다.
입력 checksum, 준비/구성/호출/검증/프로세스 포함 시간, 점수·상한·원래 비용·상태·gap·노드·메모리는
실험 JSONL/로그에 기록한다. 메모리는 Windows 전체 프로세스 peak이며 순수 알고리즘 추가 메모리가 아니다.
반환 없는 강제 종료 사례의 peak, 일부 솔버의 첫 incumbent 시각과 상세 presolve 시간은 미측정이다.

잠정 권장 방식은 **기존 Greedy + 정확한 입력별 인증을 우선하고, 인증이 부족하거나 정확 최적성이 필요한
경우에만 명시적인 별도 탐색을 요청**하는 것이다. 이번 작업은 운영 알고리즘을 교체하지 않는다.
What-if에 도입하려면 알고리즘 선택값·품질 상태·실패 시 반환 정책을 먼저 합의해야 한다.

공식 근거: [SciPy MILP API](https://docs.scipy.org/doc/scipy/reference/generated/scipy.optimize.milp.html),
[HiGHS 옵션](https://ergo-code.github.io/HiGHS/dev/options/definitions/),
[HiGHS 병렬 실행](https://ergo-code.github.io/HiGHS/dev/parallel/),
[OR-Tools Knapsack](https://developers.google.com/optimization/pack/knapsack),
[OR-Tools 라이선스](https://github.com/google/or-tools/blob/stable/LICENSE),
[PySCIPOpt 설치](https://pyscipopt.readthedocs.io/en/stable/install.html),
[SCIP 라이선스 안내](https://github.com/scipopt/PySCIPOpt/blob/master/README.md).

### 2026-11-17 실제 검증 결과

프로젝트 전체 수집 468개 중 **461개 통과(기존 404 + 신규 인증 57), 실패·skip 0, publisher 7개 제외**였다.
100.66초, 경고 20,799건이며 publisher 오류를 해결한 것은 아니다. 독립 솔버/프로세스 테스트는 최종
**21개 통과, 실패·skip 0**(29.29초)였다. `taskkill /T` 기반 초기 배치 종료 테스트 1개 실패를 기록한 뒤
Job Object로 수정했고, 자손 종료 테스트와 전체 실험 테스트를 재실행했다. 실패 로그도 보존했다.

최종 별도 Hybrid 함수, seed541 균등분포, 예산 총비용의 30%, 목표 epsilon=0.0001의 실측:

| 고객 수 | 전체 시간(초) | 점수 | 인증 오차 상한(%) | 추가 솔버 |
|---:|---:|---:|---:|---|
| 1,000 | 2.721 | 320,006 | 0.001867325 | highspy 1회 |
| 5,000 | 0.830 | 1,580,489 | 0.000494463 | 없음 |
| 10,000 | 1.587 | 3,173,338 | 0.000042801 | 없음 |
| 20,000 | 3.116 | 6,340,936 | 0.000064476 | 없음 |
| 50,000 | 8.100 | 15,847,557 | 0.000008477 | 없음 |

이 표는 정확 최적해나 실행시간 SLA를 보장하지 않는다. 동일 입력의 세 예산 50%/100%/200%를 독립 적용한
별도 실험 함수 시간의 합은 20,000명 9.387초, 50,000명 24.323초였다. 기존 `run_what_if()`의
대규모 성능으로 해석하지 않는다. 반복 분산·실제 모델·실제 비용 자료는 검증하지 않았다.

최신 highspy는 20,000명에서 초기해 수락으로 6,340,936점을 보존했지만, cold start의 968,668점과 달리
좋은 해를 확보한 사실이 곧 최적성 증명은 아니다. 50,000명에서는 최종 Job Object 실행에서도 30초 외부 종료였다.
OR-Tools B&B는 같은 50,000명 입력에서 15,847,558점과 OPTIMAL을 반환했으나 입력 reduction/init 비용이 컸다.
reduction을 끈 사례는 빠른 준비와 제한 내 최적성 미확정 사이의 교환 관계를 보였다.
CP-SAT는 5,000~50,000명에서 3초 설정으로 UNKNOWN/반환 해 없음, SCIP는 큰 입력에서 좋은 해를 보존하되
Greedy 대비 점수 이득을 확인하지 못했다. Local Improvement도 큰 균등분포에서는 점수 개선이 없었다.
분포가 다른 사례에서는 이 순위가 달라지므로 전용 솔버의 일반적 우월성을 주장하지 않는다.

실제 solver child 벤치마크는 78회이며 정확한 입력·설정·상태·비용·메모리·시간 표는
`.venv/solver-research/report.md`와 각 JSONL/로그에 있다. 최종 실제 솔버 재검증 배치는 외부 상한 120초에서
68.022초에 정상 종료했고 job active process는 0이었다. 원래 Decimal 예산을 위반한 해는 채택하지 않았다.

```powershell
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests/test_budget_quality.py -q -ra -p no:cacheprovider
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml .venv/solver-research/test_lab.py -q -ra -p no:cacheprovider
.venv/Scripts/python.exe -B .venv/solver-research/batch_runner.py --phase screen --limit 300
```

품질 모듈은 Budget의 내부 `_prepare()`에 의존하므로 해당 내부 구조 변경 시 함께 회귀 검증해야 한다.
모든 비용 GCD가 1이거나 점수의 정확한 int64 변환이 불가능한 데이터, 느슨한 Fractional 상한,
상관이 강한 어려운 Knapsack은 남은 한계다. 실제 운영 적용은 명시적 알고리즘/인증/승인 정책 합의 후 별도 작업이다.

## Phase A: 기존 Greedy 결과의 별도 품질 인증

`budget_quality_integration.py`는 실제 Budget 입력과 이미 계산된 결과를 연결한다.
최적화·Retention 정책·Local Improvement·외부 솔버를 다시 실행하지 않는다.
기존 `optimize_budget()`/`run_what_if()`의 시그니처, 결과 스키마 및 `"both"` 실행 의미는 그대로다.
품질 인증이 필요하면 명시적으로 다음 함수를 호출한다.

```python
from final_strategy.budget_quality_integration import (
    certify_budget_result, certify_what_if_result,
)

options = dict(dataset_id=dataset_id, as_of_at=as_of_at)
comparison = optimize_budget(segmentation, costs, budget, cost_metadata,
                             algorithm="greedy", **options)
evidence = certify_budget_result(segmentation, costs, budget, cost_metadata,
                                comparison, epsilon="0.0001", **options)

scenarios = run_what_if(segmentation, costs, budget, cost_metadata,
                        algorithm="both", **options)
by_scenario = certify_what_if_result(segmentation, costs, budget, cost_metadata,
                                    scenarios, epsilon="0.0001", **options)
```

Retention의 `budget_inputs`, `costs`, `cost_metadata`를 그대로 위 인자로 사용할 수 있다.
`BudgetQualityResult`는 기존 결과와 별도 객체이며 `certificate`에 정확한 L/U/오차, 원래 Decimal 비용,
선정 ID 및 입력 fingerprint를 보존한다. metadata에는 cohort·비용 선언·스냅샷별 출처·모집단 수와
입력에 묶인 `selection_fingerprint`가 있다. 기존 모델·정책 metadata와 승인 필드는 원래 결과에 그대로 남는다.
입력/결과의 고객 집합, snapshot, 금액 단위, 비용, 원래 예산, 점수, 제외 고객 및 요약 합계를 대조한다.

`certification_status`의 의미:

- `proven_optimal`: 정확한 L=U. 정상적인 L=U=0도 포함한다.
- `epsilon_certified`: 실행 가능한 선택이며 지정 epsilon을 만족한다.
- `feasible_uncertified`: 실행 가능하지만 품질 목표는 미인증. 솔버 실패가 아니다.
- `unavailable`: Greedy가 없거나 기존 Greedy가 무효 상태다. 다른 알고리즘을 대신 인증하지 않는다.
- 입력 또는 결과 계약 불일치는 `InputValidationError`로 발생하며 성공 결과를 만들지 않는다.

epsilon 문자열 `"0.0001"`은 **0.01%**다. 점수는 저장된 binary64의 정확한 Fraction을 사용하고
비용은 기존 Decimal/tick/GCD 계약을 유지한다. `to_dict()`의 인증 수치는 기존 certificate 직렬화를 재사용하여
분자·분모를 문자열로 보존한다. 전체 Retention metadata를 내보내는 exporter가 아니며 기존 Timedelta 직렬화
한계나 What-if exporter를 변경하지 않는다. 품질 인증은 기존 `accepted_for_planning`을 변경하지 않는다.

What-if는 실행된 시나리오 또는 명시적으로 선택한 일부 시나리오만 반환한다. 각 실제 예산에 대해
검증 팩토리를 다시 호출하므로 활성 후보·GCD·우변·U를 공유하지 않는다. 기존 결과의 summary/decisions에
인증 컬럼을 추가하지 않는다. Greedy 없는 `"milp"` 모드는 시나리오별 `unavailable`이다.

기존 실행 후 `prepare_quality_problem()`에서 `_prepare()`가 한 번 더 실행된다. 이는 Phase A의 의도적인
비용이며 준비 데이터 공유 최적화는 하지 않았다. `timings`는 문제 생성, 결과 연결 검사,
선택 검증+정확한 상한, 결과 구성, 전체 인증 시간을 구분한다. 기존 공개 `certify_selection()` 내부의
선택 검증과 상한은 결합돼 있으므로 두 구간을 별개로 측정했다고 표시하지 않는다.
필요한 세부 성능 조사는 일회성 프로세스에서 상한 함수만 계측하여 구분할 수 있다.

Phase A 사후 인증 함수에는 Hybrid 자동 탐색·highspy·Job Object가 포함되지 않는다. 실제 v5·모델 출력·실제 비용 추정은
여전히 미연동이며 이번 검증의 실제 입력은 기존 계약을 따르는 더미데이터다.

Phase A 당시에는 명시적 `algorithm="hybrid"` 필요성과 별도 결과 스키마, What-if CSV/JSON/plot 확장,
외부 솔버·라이선스·의존성, Greedy 초기해 제출, Windows 실행기의 추적 소스 이전, 단계별 시간 계측,
품질 인증 해의 계획 승인 정책을 후속 과제로 남겼다. 아래 C-1은 별도 명시적 실행 경로를 추가하며 Phase A 함수는 유지한다.

Phase A 검증 결과: 신규 테스트 42개를 포함해 **503 passed, failed/skip 0, publisher 7 deselected**
(전체 수집 510개, 102.93초, 경고 21,223건)였다. 기존 461개 회귀를 포함하며 별도 solver/process lab은
이번 변경 대상이 아니어서 재실행하지 않았다. import·메모리 내 문법 검사·`git diff --check`도 통과했다.
새 의존성은 없고 원본 Budget/What-if/Segmentation/비용표 비변경성을 검사했다.

기존 60명 fixture는 분석59명, Retention 후보18명, 제외42명을 유지했다. 비용4.50에서:

| 시나리오 | 예산 | 선정 수 | 원래 Decimal 비용 | L | U | 상태 |
|---|---:|---:|---:|---:|---:|---|
| budget_050 | 5 | 1 | 4.50 | 200 | 200 | proven_optimal |
| budget_100 | 10 | 2 | 9.00 | 400 | 400 | proven_optimal |
| budget_200 | 20 | 4 | 18.00 | 800 | 800 | proven_optimal |

시나리오별 fingerprint는 독립적이며 기존 선정 고객을 그대로 인증했다. 인증용 `to_dict()` 결과는
이 fixture에서 JSON 변환도 확인했다. 전체 Retention metadata exporter 검증을 대체하지 않는다.
What-if 인증의 선정 원본은 `WhatIfResult.results[scenario].results["greedy"]`이며, 기존 집계 테이블을
다시 생성하거나 덮어쓰지 않는다.

기존 환경에서 seed541 균등 정수 점수·비용1..1000, 총비용30% 예산으로 일회성 실측했다.
데이터 생성은 표의 연결 시간에서 제외했다. 외부 솔버·실험용 Hybrid 실행기는 사용하지 않았다.

| 구간(초) | 1,000명 | 50,000명 |
|---|---:|---:|
| 기존 Greedy API | 0.0525 | 3.8882 |
| 품질 문제 생성(반복 준비 포함) | 0.0496 | 4.3734 |
| 원본 결과 연결 검사 | 0.0269 | 2.2556 |
| 선택 검증·L 계산¹ | 0.0006 | 0.0651 |
| 정확한 U 계산¹ | 0.0087 | 1.4612 |
| 인증 결과 구성 | 0.0117 | 1.1953 |
| 별도 인증 API 외부 측정 | 0.0977 | 9.3750 |
| Greedy + 별도 인증 | 0.1502 | 13.2632 |

¹ 수정하지 않은 상한 함수를 일회성 프로세스에서 감싸 계측했다. 선택 검증·L 시간은 기존 결합 구간에서
상한 시간을 뺀 값이다. 함수 내부 total과 외부 API 시간은 반환/정리 비용 때문에 소폭 다르다.
1,000명은 L=319963, U=144645413/452로 기본 목표 미달(`feasible_uncertified`),
50,000명은 L=15847557, U=6830297646/431로 `epsilon_certified`였다.
이는 Phase A의 입력 재준비·전체 결과 대조 비용을 포함한 측정이며 이전 Hybrid 8.100초와 동일한 경로가 아니다.
실측 한 번으로 실행시간 SLA나 실제 모델 분포의 인증 성공을 보장하지 않는다.

실행한 회귀 명령(기존 가상환경):

```powershell
$env:PYTHONPATH = (Resolve-Path 'simulator/src').Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = (Join-Path (Resolve-Path '.venv').Path 'verification/mplconfig-segmentation')
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests -k "not loader_reads_actual_simulator_publication and not loader_detects_parquet_tampering and not loader_checks_manifest_contract" -q -ra -p no:cacheprovider --disable-warnings
```

## Phase C-1: 명시적 Hybrid 운영 실행

기존 기본 `algorithm="both"`는 Greedy 후 MILP를 실행하고 `results`에는 MILP·Greedy 순서로 반환한다.
`"milp"`, `"greedy"`의 선정·승인·출력 의미도 유지한다. 인증 성공에 따른 MILP 생략은 기존 모드에 적용하지 않는다.
새 `"hybrid"`를 선택한 경우에만 다음 경로를 사용한다. 추가 솔버는 실행하지 않는다.

```python
from final_strategy.budget import optimize_budget
from final_strategy.hybrid import HybridConfig
from final_strategy.what_if import run_what_if, export_what_if, plot_what_if

hybrid = HybridConfig(epsilon="0.0001")  # 정확히 0.01%
options = dict(dataset_id=dataset_id, as_of_at=as_of_at,
               algorithm="hybrid", hybrid_config=hybrid)
allocation = optimize_budget(retention.budget_inputs, retention.costs, budget,
                             retention.cost_metadata, **options)
plan = allocation.results["hybrid"]
evidence = allocation.metadata["hybrid"]

scenarios = run_what_if(retention.budget_inputs, retention.costs, budget,
                        retention.cost_metadata, **options)
paths = export_what_if(scenarios, "new-output-directory")  # 기존 파일 덮어쓰기 금지
figure = plot_what_if(scenarios)
```

`HybridConfig` 기본값과 허용 범위:

| 필드 | 기본값 | 범위/의미 |
|---|---|---|
| epsilon | `"0.0001"` | 문자열·Decimal·Fraction·정수로 정확히 표현한 0~1. float/bool 거절 |
| local_improvement | True | bool. False면 미인증이어도 Greedy 보존 |
| pool_size | 32 | 정수 0~64 |
| max_passes | 2 | 정수 0~8 |
| time_limit | 0.5 | 유한한 0~5초. 교환 탐색 구간만 제한 |

상한은 비정상적인 탐색량을 방지하는 C-1 실행 제한이며 사업 정책이 아니다.
pool/횟수/시간 0도 기존 개선 구현의 best-single/refill까지 끄지는 않는다. 개선 전체를 끄려면
`local_improvement=False`를 사용한다. `hybrid_config`를 다른 모드에 넘기면 오류다.
`SolverConfig`의 기존 의미는 유지하지만 C-1 Hybrid는 솔버를 실행하지 않는다.
`allow_unproven=True`도 Hybrid의 계획 승인을 켜지 않는다. C-1 기본 경로에는 backend가 없으며,
C-2의 명시적 highspy 선택 방법은 아래 절을 참고한다. 승인 활성화 옵션은 제공하지 않는다.

### 실행과 검증

1. 기존 `_prepare()`로 키·출처·시점·단위·고객 집합·예측값·Decimal·tick·GCD/floor를 검증한다.
2. 기존 `_execute(..., "greedy", ...)`로 최초 해를 만든다. 기존 Decimal(str(score)) 비율 정렬을 유지한다.
3. 호출 내부에서만 `_from_prepared()`로 정확한 binary64 Fraction 점수와 입력 fingerprint를 만든다.
4. 정확한 Fractional U를 한 번 계산하고, 실제 Greedy 결정 행·출처·비용·합계를 대조해 L을 구한다.
5. `L=U` 또는 `(U-L)/U <= epsilon`이면 개선을 생략한다. `L=U=0`도 정상 최적성 인증이다.
6. 목표 미달일 때만 기존 `improve_selection()`과 공유하는 내부 개선 구현을 호출한다.
   best-single/refill 및 제한된 1:1·1:2 교환을 사용한다. 개선 전·후 검증은 동일 U를 재사용한다.
7. 개선 결과의 주장된 점수/비용을 신뢰하지 않고 ID 선택을 재인증한다. 정확한 L이 증가할 때만 교체한다.
   동점·낮은 점수·무효 선택은 이전 해를 유지하며 이유를 기록한다.
8. 최종 고객별 결정 행의 키·시점·출처·점수·제외 사유·이진값 및 원래 Decimal 비용과 요약을 다시 검증한다.

공개 `improve_selection()`·`certify_selection()`의 시그니처는 유지한다. 내부 helper만 추출했다.
공개 Phase A 인증 함수는 외부 결과를 재검증하는 기존 동작을 유지하며, Hybrid 결과를 대신 인증하지 않는다.
`results["greedy"]`가 없는 Hybrid 결과를 Phase A 함수에 넘기면 `greedy_result_missing`으로 unavailable이다.
Hybrid의 인증은 자체 `metadata["hybrid"]["quality"]`에서 확인한다.

외부 QualityProblem 또는 임의 cached bound를 받는 공개 Hybrid 인터페이스는 없다. prepared state는
해당 호출에서 생성한 사본만 사용하고, 인증 수치는 tuple/Fraction/Decimal로 보존한다. 전역 캐시는 없다.
fingerprint는 입력 연결 정보이며 검증 완료를 증명하는 보안 토큰으로 취급하지 않는다.
기존 입력의 미래/실험 컬럼은 기존 허용 컬럼 선택 정책대로 전달하지 않는다.

### 결과·품질·승인

반환 클래스는 `BudgetComparison`/`AllocationResult` 그대로이며 Hybrid 단독은 `results["hybrid"]`만 가진다.
`decisions.algorithm`은 hybrid, 실제 최종 해 출처는 metadata의 `selection.source`이다.
기존 Budget 출력 계약에 없는 `is_high_clv`·`priority_rank`를 새로 추가하지 않는다.
원본 Retention/Segmentation 분류·점수·순위는 변경하거나 후보 집합에서 재계산하지 않는다.

| 상태 | 의미 |
|---|---|
| proven_optimal | 정확한 L=U. 표시용 float나 솔버 상태에 의존하지 않음 |
| epsilon_certified | 실행 가능한 해의 지정 상대 오차 목표를 인증 |
| feasible_uncertified | 실행 가능하지만 목표 미인증. 오류나 infeasible이 아님 |
| unavailable | 유효한 선정 결과 없음. 고객 선택/비용을 0으로 꾸미지 않음 |

입력 계약 오류는 예외다. 인증은 저장된 binary64 Priority Score 목적함수에 대한 것이며
원래 모델의 미지의 정밀도·실현 매출·이익·ROI 보장이 아니다. 모든 Hybrid 결과의
`accepted_for_planning=False`이며 실제 발송을 승인하지 않는다.
`solver_status`, `optimality_gap`, `solver_dual_bound`, `objective_upper_bound`는 솔버 미실행이므로 NULL이다.
인증 오차와 정확한 U를 해당 솔버 필드에 넣지 않는다.

`metadata.hybrid`:

- `quality`: status, certificate(정확한 L/U/상대 오차·Decimal 비용·선정 ID·입력 SHA), epsilon, 증명 여부·인증 방법
- `selection`: 최초 Greedy 정확한 점수·선정 ID, 최종 정확한 점수, source, 선정 수·비용, 정확한 개선량
- `attempts`: 실행/생략·미달·개선·거절 사유와 제한된 탐색 설정
- `timings`: 입력 준비·Greedy·인증용 변환/fingerprint·U·최초 인증·실제 개선·재인증·출력 구성·최종 검증·전체 시간
- `config`: 실제 적용 설정. backend=None, planning_policy=no_automatic_approval
- `additional_solver_used`: False

Fraction은 분자·분모 문자열로 저장하며 display float는 판정에 사용하지 않는다.
현재 전체 비용 검증과 MILP 계수 범위 제한도 유지하므로 Hybrid라고 입력 수치 범위를 넓히지 않는다.
개선은 최적해 보장 알고리즘이 아니다. 시간 제한 때문에 중단 위치가 달라질 수 있지만 유효한 최상 해는 보존한다.

### What-if와 내보내기

세 예산은 알고리즘 실행 전에 모두 사전 검증한다. Hybrid에서만 선택된 시나리오의 검증 결과를
호출 내부에 보관해 실행 시 재준비를 피한다. 각 시나리오는 별도 `_prepare()`를 사용하므로 고객/비용 검증을
세 번 수행하는 비용은 남아 있다. 활성 후보·GCD·우변·U·인증을 다른 시나리오와 공유하지 않는다.
큰 입력의 세 준비 DataFrame을 잠시 보관하므로 시간 절감과 함께 메모리 증가 가능성도 있다.
기존 모드는 사전 검증 후 공개 Budget API를 호출하는 기존 경로를 유지한다.

기존 CSV 컬럼은 유지하고 Hybrid에만 `final_selection_source`, `quality_status`,
`local_improvement_executed` 및 다음 수치의 `_numerator`/`_denominator` 문자열 컬럼을 추가한다:
`quality_epsilon`, `quality_relative_error`, `quality_lower_bound`, `quality_upper_bound`,
`hybrid_objective_improvement`. 기존 `objective_difference`/`relative_improvement`는
MILP−Greedy 비교 의미이므로 Hybrid에서는 NULL이다. 계획 승인은 기존 컬럼에 False로 표시한다.

JSON에는 시나리오별 전체 Hybrid metadata를 보관한다. 기존 Decimal 문자열·UTC·NULL 직렬화를 유지한다.
고객 ID `001`, `NA`를 재로딩할 때는 `dtype=str, keep_default_na=False`를 사용한다.
기존 Retention metadata의 Timedelta 미지원 제약은 우회하지 않는다.
plot은 Hybrid를 별도 선으로 표시하고 정확 최적/epsilon 인증/미인증을 각기 사각형/마름모/십자로 구분하며
시나리오별 상태를 표시한다. 기존 MILP·Greedy plot의 의미는 유지한다.

아래 C-1 결과는 추가 솔버 없이 측정했다. C-2는 선택적 highspy/worker/Windows Job Object를 연결하며,
OR-Tools/SCIP는 운영 경로에 추가하지 않는다.
실제 v5·모델 출력·실제 비용 추정은 여전히 미연동이다.

### C-1 성능 실측 (2026-11-17)

Windows 11 / Python 3.12.10 / pandas 2.3.3 / NumPy 2.5.5 / SciPy 1.18.1,
Intel64 Family 6 Model 154 Stepping 3, 논리 CPU 16개인 현재 PC에서 측정했다.
각 사례는 기존 `.venv`의 새 프로세스에서 실행했다. 데이터 생성·import는 아래 API 시간에서 제외하고
별도 프로세스 전체 시간에 포함했다. `time.perf_counter()`를 사용했으며 각 사례는 한 번씩 측정했다.
다른 프로세스 부하·cold start·환경 차이가 있으므로 SLA 또는 통계적 평균 개선율이 아니다.

기존 seed 541 생성 순서(점수 1..1000 → 비용 1..1000)와 총비용 30%의 정수 내림 예산을 유지했다.
seed 77·2026도 1,000/5,000/10,000/20,000/50,000명에서 측정했다. 추가로 양의 상관
(`score=cost+100`), 이산 값(10/100/1000), lognormal 편향 분포를 두 seed의 1,000/50,000명에서 확인했다.
Hybrid 27회와 동일 입력의 Phase A 2회, 총 29회다. 비용·점수·고객 ID·예산 checksum을 결과에 기록했다.

| seed 541 고객 수 | 전체 Hybrid API(초) | 인증 | 개선 실행 |
|---|---:|---|---|
| 1,000 | 0.1638 | feasible_uncertified | 실행, 개선 없음 |
| 5,000 | 0.3518 | epsilon_certified | 생략 |
| 10,000 | 0.6701 | epsilon_certified | 생략 |
| 20,000 | 2.2247 | epsilon_certified | 생략 |
| 50,000 | 6.6610 | epsilon_certified | 생략 |

단계별 시간(초, 같은 seed 541):

| 고객 수 | 입력 검사 | 수치 준비 | Greedy | Fraction 변환·fingerprint | 정확한 U | 최초 인증·행 대조 | 실제 개선 | 재인증 | 최종 검증 | 결과 구성 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1,000 | .0379 | .0029 | .0130 | .0202 | .0083 | .0053 | .0657 | .0005 | .0042 | .0017 |
| 5,000 | .0963 | .0126 | .0624 | .1004 | .0494 | .0115 | 0 | 0 | .0097 | .0038 |
| 10,000 | .2048 | .0243 | .1289 | .1524 | .1079 | .0205 | 0 | 0 | .0173 | .0062 |
| 20,000 | .3833 | .0482 | .3691 | .7453 | .4777 | .0845 | 0 | 0 | .0743 | .0269 |
| 50,000 | 1.0061 | .3151 | 1.6803 | 1.7124 | 1.4670 | .1946 | 0 | 0 | .1850 | .0589 |

입력 검사는 계약·키·출처·시각·예측값 검사를 포함하고, 수치 준비는 고객별 Decimal/tick·활성 후보·GCD·목적계수
생성을 포함한다. 전체 준비 시간에는 추가 metadata/사본 구성 등이 포함된다. 공통 준비는 위 두 구간의 상위 구간이며
중복 합산하지 않는다. 전체 API와 부분 구간 합의 차이는 호출·반환·정리·metadata 구성 비용이다.
개선 구간은 실제 공유 개선 함수를 호출한 시간이며 내부 선택 검증·정렬·refill도 포함한다. 교환 시간 제한과 다르다.

50,000명 seed 541의 최초 Greedy 유효해는 API 시작 후 약 3.017초, L=15847557,
U=6830297646/431, 정확한 상대 오차 상한=193/2276765882였다. 원래 Decimal 비용=7491149,
예산=7491149이며 정확 최적성 증명은 아니다.

같은 checksum으로 이번 환경에서 Phase A(`greedy` 후 별도 인증)를 다시 실행했다:

| 고객 수 | Phase A API 합계 | C-1 API | 관측 차이 |
|---|---:|---:|---|
| 1,000 | .1419초 | .1638초 | 약 15.5% 증가. 미인증 입력에서 .0657초 개선 탐색을 추가했지만 점수 개선 없음 |
| 50,000 | 13.0345초 | 6.6610초 | 약 48.9% 감소. 반복 준비·외부 결과 연결 비용을 줄임 |

과거 Phase A 13.263초·실험 Hybrid 8.100초와는 실행일/경로가 다르다. C-1에는 highspy가 없으므로
과거 실험에서 추가 솔버로 인증했던 1,000명 사례를 같은 품질로 해결했다고 표현하지 않는다.

Hybrid 27회 중 `proven_optimal` 4회(이산분포), `epsilon_certified` 20회,
`feasible_uncertified` 3회였다. 정확 최적성 증명 4/27, 0.01% 목표 인증(정확 최적 포함) 24/27이다.
이는 선택한 합성 입력의 관측 비율이며 실제 고객 데이터의 성공 확률이 아니다. 미달 사례는:

- 1,000명 균등 seed 541: 오차 상한 약 0.0153043%
- 1,000명 양의 상관 seed 77: 약 0.208997%
- 1,000명 양의 상관 seed 2026: 약 0.154228%

세 사례 모두 제한 개선을 실행했지만 더 높은 해를 찾지 못해 Greedy를 유지했다.
전체 29회 원래 Decimal 예산 검증 통과, 외부 timeout 0회, 자식 정리 확인 29회였다.
Hybrid 최대 API 시간은 7.1518초, 관측 최대 전체 자식 프로세스 peak working set은 약 262.05MiB였다.
이는 알고리즘 단독 메모리가 아니다. 별도 Job peak commit은 로그에 구분해서 기록한다.

재현 스크립트/결과/로그는 Git 제외 `.venv/verification/phasec1/benchmark.py`, `results.jsonl`에 보존했다.
스크립트는 기존 Git 제외 `solver-research/batch_runner.py`를 실험 외부 제한에만 재사용했다.
프로세스별 30초, 전체 실험 300초 상한이며 운영 코드에는 이 실행기를 import하지 않는다.
솔버 의존성 설치는 없었다. 이 실험 스크립트·실행기는 Git 배포 소스가 아니라 로컬 검증 자료다.

### C-1 회귀 검증

최종 관련 테스트는 **576 passed, failed/skip 0, publisher 7 deselected**였다.
기존 503개와 신규 Hybrid 73개를 포함한다(총 583개). 실행시간 112.85초, 경고 21,648건이다.
publisher 오류 해결이나 실제 모델/v5 연동 완료를 뜻하지 않는다.
기존 테스트를 수정하지 않았으며 신규 테스트에서 조기 종료·개선·나쁜/동점/무효 해 보존,
단일 준비·단일 U 계산, 정확한 전수탐색 대조, 계약 오류, 변조된 출력 거절, 비변경성,
세 예산 독립성, 실제 CSV/JSON 재로딩·plot을 검증했다.
60명 통합 fixture는 분석59/후보18/제외42를 유지했고 예산5/10/20에서 각각
1/2/4명, 비용4.50/9.00/18.00, 점수200/400/800, proven_optimal을 반환했다.
계획 승인은 모두 False이고 원래 분류·점수·순위를 바꾸지 않았다.

초기 신규 테스트의 잘못된 fixture 필드 참조와 기존 Budget 출력에 없는 컬럼 요구를 수정했다.
운영 출력 계약을 확장하거나 기존 테스트를 약화해 통과시키지 않았다.
최종 import, 전체 final_strategy Python 소스의 메모리 내 문법 검사, `git diff --check`도 통과했다.

```powershell
$env:PYTHONPATH = (Resolve-Path 'simulator/src').Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = (Join-Path (Resolve-Path '.venv').Path 'verification/mplconfig-segmentation')
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests -k "not loader_reads_actual_simulator_publication and not loader_detects_parquet_tampering and not loader_checks_manifest_contract" -q -ra -p no:cacheprovider --disable-warnings --junitxml=.venv/verification/phasec1/tests.xml
# 로컬 Git 제외 실험 자료를 보존한 환경에서만 실행 가능
.venv/Scripts/python.exe -B .venv/verification/phasec1/benchmark.py
```

C-1 기록의 solver 필드 NULL과 Fraction 인증/승인 분리는 아래 C-2에서도 유지한다.

## Phase C-2: 선택적 highspy backend

기존 `both`/`milp`/`greedy` 및 기본 Hybrid 실행은 유지한다. `HybridConfig.backend=None`이면
highspy 설치 검색·import·자식 프로세스 실행을 하지 않는다. 명시적으로 highspy를 선택해도
Greedy와 제한 개선 이후 정확한 품질 목표를 달성했다면 추가 실행을 생략한다.

```python
from final_strategy.hybrid import HybridConfig

hybrid_config = HybridConfig(
    backend="highspy",       # 기본 None
    solver_time_limit=3.0,    # HiGHS 내부 제한, 전체 API timeout 아님
    external_timeout=30.0,    # 자식 실행 제한; 정리/검증 시간은 별도
    presolve=False,
    threads=1,
    mip_rel_gap=0.0,
)
# 기존 인자에 algorithm="hybrid", hybrid_config=hybrid_config를 전달한다.
# run_what_if(..., algorithm="hybrid", hybrid_config=hybrid_config,
#             backend_time_budget=10.0)
```

솔버/외부 제한은 각각 유한한 0~3600초, gap은 0~1, threads는 정수 1~64이다.
외부 제한 0은 추가 실행 생략, 내부 제한 0은 실제 솔버의 0초 제한을 뜻한다.
기존 local `time_limit`은 교환 탐색 제한이며 두 신규 시간 설정과 다르다.

### 선택적 설치와 실행 환경

`requirements-highspy.txt`에 검증 버전 `highspy==1.16.0`만 선언했다. Python 3.12.10,
Windows AMD64에서 기존 선택적 환경을 사용해 검증했으며 일반 `.venv`에는 설치하지 않았다.
기본 기능에는 필요 없다. backend를 사용할 별도 가상환경에서만 다음을 실행한다:

```powershell
python -m pip install -r final_strategy/requirements-highspy.txt
```

highspy의 NumPy 의존성은 프로젝트 환경에도 필요하다. MIT 및 배포물의 제3자 라이선스 고지를 유지한다.
운영 코드는 실험 가상환경 경로를 하드코딩하거나 import하지 않는다. 부모와 같은 Python 실행 파일을
사용하므로 선택한 실행 환경에 highspy와 기존 프로젝트 의존성이 있어야 한다.
미설치는 `backend_not_installed`, Windows 이외는 `unsupported_platform`으로 기존 해를 보존한다.

### 초기해·프로토콜·프로세스 소유권

부모의 최상 해를 활성 후보 순서의 0/1 벡터로 제출한다. 기존 정수 tick/GCD/floor 비용과 예산,
`float.hex()`로 왕복 가능한 binary64 점수, 최대 점수로 나눈 음수 최소화 목적함수를 사용한다.
양수 점수·0비용 고객은 부모가 계속 포함하고 비양수/개별 예산 초과 고객은 기존 정책대로 제외한다.

`setSolution()` 반환값은 `initial_solution_api_status`이다. `initial_solution_acceptance`는
실제 HiGHS 로그의 MIP start feasible/infeasible 근거를 확인할 때만 accepted/rejected이며 그 외 unknown이다.
제출 성공만으로 수락을 추정하지 않는다. warm start 없는 실행은 테스트용 내부 worker 옵션으로만 비교한다.

`_highspy_worker.py`와 `_solver_process.py`는 비공개 모듈이다. `kit-highspy-v1` JSON은 요청 ID,
입력 SHA, 변수 순서 SHA를 대조하고 응답 필드·길이·타입·유한성·이진성을 검사한다. 요청/응답과 로그는
각각 16MiB 제한이며 중복 키·NaN/Infinity·잘린 JSON을 거절한다. stdout은 JSON 전용이고 native 로그도
stderr로 분리한다. 요청별 진행 journal은 실행/초기해 근거만 기록하며 선택 결과로 신뢰하지 않는다.

자식은 숨김·suspended 상태로 생성하여 kill-on-close Job에 등록한 뒤 resume한다. 상속 handle은
요청 입출력 3개로 제한한다. timeout/crash/정상 종료 후에도 소유 Job의 자손을 정리하고 active process 0,
root wait, handle 및 요청별 임시파일 정리를 확인한다. 다른 사용자 프로세스를 종료하지 않는다.
Job 등록 실패 시 실행하지 않은 suspended root를 종료한다. 정리 API 실패는 `launch_error`와
`cleanup_errors`로 남기며, Job 조회 실패 시 root 종료만 확인하고 자손 정리 확인을 성공으로 꾸미지 않는다.
OS가 지속적으로 종료/handle 작업을 거부하는 경우까지 정리를 보장하지 않는다.
메모리 제한은 구현하지 않았고 관측한 Job peak commit만 보고한다.

### 최상 해와 인증 계약

응답 검증 → 기존 tolerance의 이진 검사 → ID 연결 → 원래 Decimal 비용/tick 합계 검사 →
원래 binary64 점수의 정확한 Fraction 합계를 거친다. 부모보다 정확한 L이 **엄격히 클 때만** 교체한다.
동점·낮은 점수·무효 해·timeout·crash는 부모 해를 유지한다. 최종 고객별 출력도 다시 검증한다.
동일 문제의 정확한 Fractional U를 재사용하며 솔버 dual bound로 대체하지 않는다.

기존 Hybrid 품질 상태와 `accepted_for_planning=False`는 유지한다. highspy `Optimal`은 수치 솔버 상태이며
정확한 `proven_optimal`을 자동 부여하지 않는다. summary의 기존 solver 필드는 NULL/solver_time=0으로
유지하고 C-2 수치 솔버 진단은 `metadata.hybrid.backend.solver`에 별도로 기록한다.
그 primal/dual은 **정규화된 음수 활성 점수 목적함수**이며 0비용 고객의 상수 점수를 포함하지 않는다.
`objective_scale_hex`와 `objective_semantics`를 함께 보관한다. 정확한 L/U와 인증 오차는 quality에 있다.

backend 상태는 `skipped`, `backend_not_installed`, `unsupported_platform`, `launch_error`,
`external_timeout`, `child_crash`, `invalid_response`, `invalid_solution`, `completed`이다.
`completed`는 유효성/개선/품질 인증 성공을 뜻하지 않는다. `candidate_valid`, `candidate_adopted`,
quality 상태를 각각 확인한다. `selection.source`는 채택했을 때만 highspy이다.

backend 요청, child 생성, solver 실행, 초기해 제출/수락, 후보 유효/채택은 별도 필드다.
`additional_solver_used`는 실제 solver 실행 확인 여부(True/False)이며 조기 crash/응답 손실로
실행 여부를 확인할 수 없으면 None이다. 자식 생성만으로 실행 성공을 선언하지 않는다.

### 계측·What-if

기존 준비/Greedy/U/인증/최종 검증 시간에 backend 전체 시간을 추가한다. transport에는 모델 전달,
worker 생성, 프로세스 대기·정리, 응답 수신, 전체 외부 시간을 기록하고 worker에는 모델 구성(NumPy/highspy
import 포함), 초기해 제출, `Highs.run()` 호출 wall time, worker 전체 시간을 기록한다.
후보 Decimal 검사와 Fraction L 재인증은 `candidate_certification_seconds`의 합산 구간이다.
최종 검증은 `final_validation_seconds`이며 상위 시간과 부분 시간을 중복 합산하지 않는다.

Local Improvement에는 examined/accepted exchanges, iterations, termination_reason, elapsed_seconds를 추가했다.
종료 원인은 no_improvement/iteration_limit/time_limit/pool_exhausted이며 기존 알고리즘에 없는
target_reached 조기 종료를 새로 도입하지 않았다. accepted_exchanges는 교환만 세며 best-single/refill과 다르다.

What-if의 `backend_time_budget=None`은 추가 backend 합산 제한 없음이다. 유한한 비음수 값을 설정하면
이전 backend 시도 실측 시간을 차감하고 남은 시간을 다음 자식 외부 제한에 반영한다. 소진 후에도 각
시나리오의 C-1 실행과 결과는 유지한다. 준비·수신·정리·재검증 때문에 합산 시간이 허용량을 넘을 수 있으며
이는 What-if 전체 API의 강제 timeout이 아니다. 각 50/100/200% 시나리오는 별도 요청·예산·U·최상 해를 사용한다.

backend 선택 시에만 summary CSV에 backend_requested/status/seconds/child_created/solver_executed,
initial_solution_submitted/acceptance, backend_candidate_adopted를 추가한다. 기존 컬럼의 타입/의미는 유지한다.
JSON에는 시나리오별 상세 증거를 보존하며 기존 plot은 최종 정확한 품질 상태를 표시한다.
실제 v5·모델 출력·실제 비용 추정과의 연동은 이번 범위에 포함하지 않았다.

### C-2 실측 (2026-11-18, 합성 입력)

기존 선택적 환경의 Python 3.12.10 / pandas 3.1.1 / NumPy 2.5.5 / SciPy 1.18.1 / highspy 1.16.0,
Windows 11에서 Greedy/C-1/C-2를 모두 같은 인터프리터로 각각 새 프로세스에서 한 번 측정했다.
epsilon=.0001, local pool32/pass2/교환 .5초, highspy 내부3초/presolve=False/threads1/gap0/외부30초이다.
외부 벤치마크 프로세스당45초, 배치300초 제한을 적용했다. 데이터 생성·import는 API 시간에서 제외했다.
각 입력의 ID·점수·비용·예산 checksum이 세 모드에서 일치함을 확인했다. 비용 균등 1..1000,
균등 점수 1..1000 또는 양의 상관 `score=cost+100`, 총비용30% 내림 예산이다.

| 고객 수 / seed / 분포 | Greedy API 초 | C-1 API 초 | C-2 API 초 | C-1 → C-2 점수 | 최종 정확한 오차 상한(%) | C-2 상태 |
|---|---:|---:|---:|---:|---:|---|
| 1,000 / 541 / 균등 | .0631 | .1788 | 1.2899 | 319963 → 320006 | .00186733 | epsilon_certified |
| 1,000 / 77 / 양의 상관 | .0589 | .1810 | 3.8381 | 203454 → 203813 | .03291288 | feasible_uncertified |
| 1,000 / 2026 / 양의 상관 | .0604 | .1838 | 3.8509 | 210246 → 210523 | .02268056 | feasible_uncertified |
| 5,000 / 541 / 균등 | .2009 | .4409 | .4306 | 1580489 → 동일 | .00049446 | epsilon_certified, backend 생략 |
| 20,000 / 541 / 균등 | .7573 | 2.3030 | 2.6850 | 6340936 → 동일 | .00006448 | epsilon_certified, backend 생략 |
| 50,000 / 541 / 균등 | 3.3666 | 8.8902 | 9.1548 | 15847557 → 동일 | .00000848 | epsilon_certified, backend 생략 |

기존 미인증 3건은 모두 초기해 accepted 근거와 API kOk를 확인했다. 제한 개선은 각각 교환16896회,
수락0회/반복1회/no_improvement였다. highspy 개선량은 +43/+359/+277이며 기존 별도 실험의 점수와 같다.
541은 수치 Optimal/gap0/11노드, 77은 Time limit reached/gap .0003280109/762노드,
2026은 Time limit reached/gap .0002232535/1390노드였다. 마지막 두 건은 목표 미달을 그대로 표시했다.
세 원래 Decimal 비용/예산은 144133/144133, 149313/149313, 157023/157023으로 모두 준수한다.
Fractional U는 각각 144645413/452, 21815171/107, 6106552/29이며 수치 Optimal인 541도 정확한 L=U는 아니다.

| 미인증 입력 seed | 입력 준비 | Greedy | local 전체 | worker 생성 | 전달 | 모델 구성 | 초기해 제출 | highspy 호출 | 수신 | 후보 Decimal+재인증 | 최종 검증 | C-2 API |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 541 | .0431 | .0150 | .0662 | .0315 | .0029 | .1815 | .000108 | .4144 | .0695 | .0026 | .0175 | 1.2899 |
| 77 | .0451 | .0155 | .0668 | .0195 | .0028 | .1782 | .000116 | 3.0078 | .0732 | .0019 | .0180 | 3.8381 |
| 2026 | .0447 | .0143 | .0648 | .0209 | .0030 | .1937 | .000091 | 3.0097 | .0693 | .0025 | .0250 | 3.8509 |

시간 단위는 초이며 위 부분 구간 외에 최초 인증/정확 U/출력 구성 등이 있다. backend 전체는
1.0940/3.6389/3.6459초였다. API 전체를 감싼 프로세스 시간은 3.696/6.856/6.620초다.
50,000 C-2의 준비1.6292, Greedy1.7579, Fraction 준비3.7363, U1.3930, 최초 인증.2858,
최종 검증.2447초이며 추가 솔버 호출0이다. 최초 유효해는 API 시작 약3.3871초에 확보했다.

50,000명의 전체 부모 프로세스 peak working set은 Greedy224.71/C-1 350.73/C-2 349.60MiB였다.
3개 실제 backend 자식 Job peak commit은 약552.77/524.93/540.32MiB였다. 두 메모리 지표는 범위와
정의가 다르며 알고리즘 단독 메모리나 메모리 상한이 아니다. 벤치마크 전체18회 예산 준수,
외부 timeout0/18, 자손 종료 확인18/18이며 highspy 실제 호출3회도 정리 확인했다.

현재 C-1과 C-2 시간 비교는 동일 환경이지만 단회 실측이다. 과거 C-1 50,000명6.661초는 pandas2.3.3
환경의 다른 실행이며 이번8.890/9.155초와 직접적인 코드 성능 개선율로 비교하지 않는다.
인증에 이미 성공한 입력에서는 C-2도 같은 경로를 사용하므로 표의 차이를 추가 솔버 비용으로 해석하지 않는다.
대규모 미인증 입력의 highspy 성능, 운영 SLA, 모든 입력의 목표 달성은 보장하지 않는다.

로컬 재현 자료는 Git 제외 `.venv/verification/phasec2/benchmark.py`, `results.jsonl`이다.
운영 코드/requirements/테스트는 `final_strategy/`에 있고 실험 경로에 의존하지 않는다.
실험 스크립트는 로컬 검증 자료로, Git 배포에 포함되지 않는다.

### C-2 테스트·경고 진단

최종 전체 수집656개 중 publisher 의존7개를 제외했다. 일반 `.venv`에서는 **644 passed, 0 failed,
5 skipped, 7 deselected**(116.05초), 기존 선택적 환경의 실제 highspy 검사에서는 **5 passed,
68 deselected**(5.46초)였다. 기존576개와 신규73개를 포함하며 일반 환경의5개 skip은 highspy 미설치에 따른 것이다.
publisher7개, 실제 모델/v5 연동은 검증 완료로 처리하지 않는다. 21개 Python 파일의 메모리 내 문법 검사와
highspy 없는 기본 import, `git diff --check`도 통과했다.

중간 실행에서 신규 What-if crash 테스트의 기대 점수를100으로 잘못 작성해1건 실패했다.
예산25에서 기존 Greedy는 점수60을 보존하는 것이 맞으므로 기대값을60으로 고쳤고 기존 알고리즘은 변경하지 않았다.
실패 로그는 `tests-before-fixture-fix.log`에 보존했으며 위 결과는 수정 후 전체 재실행 결과다.

신규 테스트는 mock backend와 실제 Windows 프로세스 검사, 선택적 실제 highspy 검사를 구분한다.
정상/미설치/인증 성공 생략, 엄격한 개선 채택, 동점/낮은 점수/예산 초과/비이진 거절, fingerprint,
JSON, timeout/crash, Job 생성/등록/resume/wait/종료/handle/query 실패, 실제 자손 종료를 검사한다.
What-if의 개별 실패 후 다른 시나리오 실행, 추가 시간 소진, CSV/JSON 재로딩, 원본 비변경성을 포함한다.
실제 highspy는 160→220 사례와 .050000025 비용 반례를 presolve True/False 및 warm/cold로 검증한다.

경고 audit는 pytest hook으로 유형·메시지·파일·라인·테스트·phase별 횟수를 수집하며 경고를 숨기지 않는다.
이번 진단에서 NumPy generic timedelta `DeprecationWarning`21648건, pandas dtype `FutureWarning`1건을 확인했다.
전자는 `validation.py:224`의 시간 기간 변환17846건, 기존 segmentation fixture34행3109건/52행302건,
입력 fixture52행172건, 기존 retention 시간 처리 등에서 반복됐다. 후자는 기존 `test_hybrid.py:182`의
정수 비용표에 `inf`를 주입하는 거절 테스트1건이다. C-2 highspy/runner의 경고를 같은 원인으로 추정하지 않았다.
현재 전체 로그의 분포이며 과거21648건의 소실된 로그를 복원했다고 주장하지 않는다.
향후 NumPy timedelta/pandas dtype 변환 호환성 검토가 필요하지만 다른 모듈이나 기존 테스트를 수정하지 않았다.
`warnings.json`은 파일/라인/테스트별765그룹을 포함하며 `tests.log`, `tests.xml`도 같은 Git 제외 경로에 보존한다.

```powershell
$env:PYTHONPATH = (Resolve-Path 'simulator/src').Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = (Join-Path (Resolve-Path '.venv').Path 'verification/mplconfig-segmentation')
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests -k "not loader_reads_actual_simulator_publication and not loader_detects_parquet_tampering and not loader_checks_manifest_contract" -q -ra -p no:cacheprovider
# 실제 highspy를 이미 설치한 선택적 환경에서 실행 (이번에는 기존 solver-lab 사용)
.venv/solver-lab/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests/test_highspy_backend.py -k "real_highspy or real_worker" -q -ra -p no:cacheprovider
# 아래 두 명령은 로컬 Git 제외 검증 자료를 보존한 환경에서만 실행 가능
.venv/Scripts/python.exe -B .venv/verification/phasec2/diagnose.py
.venv/solver-lab/Scripts/python.exe -B .venv/verification/phasec2/benchmark.py
```

## WBS 5.6 Retention Prediction Adapter — 독립 검증

`adapt_retention_predictions(predictions, features, *, expected_policy_condition="observed_experiment_mix")`
는 Retention 공개 API 반환 DataFrame을 기존 입력 계약으로 변환한다. 모델 패키지를 import하거나
학습·추론을 실행하지 않는다. 독립 fixture 검증이며 실제 모델 연동 완료를 의미하지 않는다.

### 모집단과 반환값

하나의 dataset/as_of_at 모집단을 받는다. Feature는 기존 `validate_feature_frame()`으로 검증하고,
scored·unscored 모두 포함한 모델 출력과 고객 집합을 대조한다. 누락·추가·중복·출처·시점·snapshot
불일치는 오류다. 여러 기준 시각의 Store는 호출자가 먼저 명시적으로 모집단을 선택해야 한다.
원시 모집단과 Feature 모집단이 다르면 별도 모집단 계약을 정해야 하며 고객을 조용히 버리지 않는다.

`RetentionPredictionResult`의 필드:

- `features`: scored 고객만 포함하는 검증된 Feature 복사본. NULL과 문자열 ID를 보존한다.
- `batch`: 기존 Churn `PredictionBatch`. scored 고객이 없으면 `None`이다.
- `excluded`: 부적격 행의 원래 status, NULL 확률, 식별·출처, 모델 정의, reference_week,
  `exclusion_stage="retention_prediction"`, `exclusion_reason=status`를 보존하는 감사표.
- `producer_metadata`: 원래 model_version, definition_id, target, horizon_days,
  policy_condition, expanded_feature_set_version.
- `input_customer_count`, `scored_customer_count`, `unscored_customer_count`: 입력 수 = scored + unscored.

`not_signed_up_at_cutoff`와 `no_recent_session`의 NULL 확률은 0이나 평균으로 대체하지 않는다.
전체 unscored이면 감사표·메타데이터를 보존하고 입력 통합을 호출하지 않는다. 빈 입력 자체는 오류다.
이 scored-only 연결은 기술적 검증 범위이며 전체 고객에 대한 최종 마케팅 정책이 아니다.

### 의미·시간·출처

기본 계약은 target=visit, horizon_days=28, definition_id=future_no_session_28d_active28d,
policy_condition=observed_experiment_mix이다. no_new_coupon 출력은 호출자가 같은 값을
`expected_policy_condition`에 명시한 경우에만 받는다. 혼합 정책·모델 버전은 거절한다.
기본 mix 예측을 쿠폰 미발송 기준 이탈 확률로 재해석하지 않는다.

기존 `PredictionMetadata.target_definition_id`에는 원래 definition_id를 그대로 사용한다.
기존 클래스에는 target/policy_condition 필드가 없으므로 **producer_metadata와 excluded를
downstream 결과와 함께 별도로 보관해야 한다**. 기존 `integrate_inputs()` 결과에는 자동 전파되지
않으며 Batch만으로 정책 조건을 구별할 수 없다. 기존 공개 API나 정의 이름을 변경하지 않았다.

시간 변환 근거는 main d12db90f84ca0582374198f46b9b21ef5eda84d6의
`retention/simulator_input.py:read_prediction_raw()/prediction_inputs()`와 `pipeline.infer()`다.
생산자는 as_of_at 이전 기록으로 예측하며 결과 기간은 [as_of_at, as_of_at + 28일)이다.
이 확인된 계약에 따라 input_cutoff_at=as_of_at, prediction_end_at=as_of_at+28일을 선언한다.
임의 DataFrame의 실제 생산 경로나 모델의 학습 누수를 증명하는 것은 아니다.

reference_week는 같은 검증된 Feature에서 가져온다. 시각을 UTC로 정규화하고 snapshot_id,
raw_database_sha256, 통화·금액 단위를 대조한다. Snapshot ID는 재구성하지 않는다.
생산자가 제공하지 않은 source_model_sha256은 만들어 넣지 않으며 Feature의 기존 출처는 유지한다.
Feature v3를 요구하고 선택적 as_of가 있으면 as_of_at과 같은지도 확인한다.
파일의 manifest·Parquet checksum 검증은 기존 `load_feature_store()`의 책임이다.
이 어댑터는 DataFrame의 계약과 출처 값을 대조하며 원시 SQLite 파일을 다시 읽지 않는다.

model, threshold, predicted_churn, snapshot_scope 등 공개 API 진단 컬럼은 전략 입력에서 제외한다.
알려지지 않은 추가 컬럼·evaluation_only 입력은 오류다. 새 출력 컬럼은 생산자 계약 확인이 필요하다.

### 사용 및 테스트

```python
from final_strategy.inputs import integrate_inputs
from final_strategy.retention_prediction_adapter import adapt_retention_predictions

adapted = adapt_retention_predictions(retention_dataframe, validated_features)
# 두 더미 Batch도 adapted.features와 동일한 고객·시점·출처로 준비한다.
if adapted.batch is not None:
    integrated = integrate_inputs(adapted.features, {
        "churn": adapted.batch,
        "uplift": dummy_uplift_batch,
        "clv": dummy_clv_batch,
    })
# adapted.excluded와 adapted.producer_metadata는 integrated와 함께 별도로 보관한다.
```

독립 테스트는 더미 Uplift와 52주 CLV를 사용한다. 실제 추론은 승인된 번들,
run_status.json, 동일 v5 원시 자료·Feature Store, Retention 호환 환경 확보 후 별도로 검증한다.
부적격 고객의 운영 정책, 정책 조건, snapshot 일치, 실제 Uplift 출력,
CLV 실제 출력의 출처·모델 버전 연결은 별도 검증 대상이다.

```powershell
$env:PYTHONPATH = (Resolve-Path 'simulator/src').Path
$env:PYTHONDONTWRITEBYTECODE = '1'
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests/test_retention_prediction_adapter.py -q -ra -p no:cacheprovider
# 최신 로컬 v5에서는 과거 publisher 제외 조건을 사용하지 않는다.
.venv/Scripts/python.exe -B -m pytest -c simulator/pyproject.toml final_strategy/tests -q -ra -p no:cacheprovider
```

이번 독립 검증은 신규 83 passed(4.55초), 전체 739개 수집 중 734 passed·5 skipped·0 failed
(156.32초)였다. 전체 실행에 기존 publisher 7개도 포함됐으며, skip 5개는 highspy 미설치에 따른
선택적 실제 솔버 검사다. 앞 절 C-2의 publisher 제외 결과는 당시 기록이며 현재 로컬 v5 결과와 구분한다.
전체 경고 21,753개는 숨기지 않았고 기존 NumPy timedelta/pandas dtype 경고를 포함한다.
어댑터 import 시 Retention·학습 라이브러리 미로딩, 메모리 내 문법 검사, 공백 검사도 확인했다.
실제 모델 추론이나 CLV/Uplift 실제 연결은 이번 결과에 포함되지 않는다.
로그와 초기 테스트 실패 기록은 Git 제외 `.venv/verification/retention-adapter-20261118/`에 보존한다.

## Uplift Prediction Adapter: 주입 모델 독립 검증

`uplift_prediction_adapter.py`는 호출자가 검증한 모델 객체의 `predict(X)`를 호출하고,
결과를 기존 Uplift `PredictionBatch`로 변환한다. 학습, pickle 로딩, Uplift 패키지 import는
수행하지 않는다. 실제 모델 번들 없이 mock으로 검증한 범위이며 실제 모델 연동 완료가 아니다.

### 모델 선언과 Feature 계약

`UpliftModelMetadata`는 다음 정보를 호출자가 명시하도록 한다.

- `model_version`: 고유 버전. `T-learner`, `X-learner`, `H-learner`라는 계열 이름만으로는 부족하다.
- `feature_names`: 학습에 사용한 정확한 이름과 순서. `UPLIFT_FEATURES`와 일치해야 한다.
- `target_definition_id`, `policy_condition`: 생산자의 실제 목표·쿠폰 배정 정책 식별 선언.
  Adapter가 공식 팀 합의 ID를 만들지 않는다.
- `target="purchase_occurrence"`, `horizon_days=28`, `treatment="coupon_assignment"`,
  `control="no_coupon_assignment"`: 이번 Adapter의 의미 검사용 내부 토큰이다.
  쿠폰 사용 확률, 미방문 이탈, CLV 증가액을 의미하지 않는다.
- `training_source_version`, `feature_set_version="kit39-review-cart-v3"`, `currency`, `amount_unit`.
  금액 Feature의 단위는 입력 Store와 같아야 한다.
- `model_artifact_sha256`: 선택적인 소문자 SHA256. 없으면 `None`으로 보존하며 생성하지 않는다.

Feature 순서·출력 index 근거는 Uplift 참고 커밋
`6f9de092cb0fa84494d2e8d3f0efd0659270de84`의 `common/schema.py`, `common/base.py`다.
`UPLIFT_FEATURES`는 공식 시뮬레이터 `EXPANDED_FEATURES` 순서를 유지하면서
`coupon_uses_30d`, `coupon_redemption_recency_days`, `coupon_discount_amount_30d`만 제외한 36개다.
39개 전부를 학습한 모델, 다른 순서·Feature 버전은 추론 전에 거절한다.
이 이름·순서 검증만으로 생산자의 자체 Feature 계산값과 공식 v3 값의 수치적 동일성이 증명되지는 않는다.

### 키·시각·예측값 검증

```python
adapt_uplift_predictions(
    model, features, metadata, *, input_cutoff_at, eligibility=None
)
```

`features`는 `load_feature_store()`로 읽은 v3 Store 또는 같은 계약의 DataFrame이다.
Adapter는 `validate_feature_frame()`을 재사용하며 한 dataset·기준 시각만 받는다.
빈 원본 입력, 중복 키, 출처 혼합, 알 수 없는 추가 컬럼, `evaluation_only` 입력은 거절한다.
Manifest·파일 checksum 검증은 파일 로더의 책임이다. Adapter는 DataFrame 선언을 검증하며
원시 파일을 다시 읽거나 모델 아티팩트의 실제 해시를 계산하지 않는다.

`input_cutoff_at`은 호출자가 확인한 Feature의 배타적 과거 입력 경계를 반드시 전달한다.
시간대가 있어야 하며 UTC 정규화 후 Store의 `as_of_at`과 일치해야 한다. 학습 시각을 추정하지 않는다.
`prediction_end_at=as_of_at+28일`, `horizon_value=28`, `horizon_unit="days"`,
`value_semantics="probability_difference"`로 기존 `validate_prediction_frame()`을 거친다.

모델에는 36개 Feature만 전달하고 정상 NULL은 유지한다. ID·출처·Treatment·정답 컬럼은 전달하지 않는다.
고객 키와 별도로 `uplift-row-*` 고유 index를 생성해 검증된 `(dataset_id, customer_id, as_of_at)` 및
고객별 snapshot·주차·통화·raw SHA에 연결한다. 반환 DataFrame은 `p0`, `p1`, `uplift_score` 순서,
입력과 동일한 행 수·고유 index·순서를 요구한다. 재정렬·reset·누락을 자동 보정하지 않는다.
검증 후 index 기반 결합으로 키를 복원하며 snapshot ID를 재구성하지 않는다.

확률은 유한한 0~1, Uplift는 유한한 -1~1이어야 한다. 음수·0을 그대로 보존한다.
`uplift_score == p1-p0`는 `rtol=0`, `atol=8*np.finfo(float).eps`(약 1.78e-15)로 검사한다.
이는 float64 뺄셈 오차만 허용하려는 기준이며 값을 clip·대체·재계산하지 않는다.
모델 입력은 복사해 전달하고 값·index·컬럼·attrs 변경을 검출한다. 모델 예외는 원인을 연결한
`InputValidationError`로 전달하며 대체 예측값을 만들지 않는다.

### 제외 고객과 반환값

기본적으로 전달한 모든 고객을 예측한다. 별도 적격 규칙을 추정하지 않는다.
명시적 `eligibility`가 있으면 `CONTEXT_COLUMNS` 전체와 `eligible`(bool), `exclusion_reason`을 요구한다.
입력 전체 고객 집합 및 출처·snapshot·시각을 대조한다. 제외 행은 비어 있지 않은 실제 이유,
적격 행은 NULL 이유를 요구한다. 생산자별 적격 정책은 호출자가 확인해야 한다.

`UpliftPredictionResult` 필드는 Retention Adapter와 같은 형태다.

- `features`: 예측 대상만 포함하는 검증된 Feature 복사본.
- `batch`: 기존 Uplift `PredictionBatch`. 전원 명시적 제외이면 `None`이며 모델을 호출하지 않는다.
- `excluded`: 식별·출처, `eligible=False`, 선언한 이유, `exclusion_stage="uplift_prediction"` 감사표.
- `producer_metadata`: 모델 선언 전체와 검증된 `input_cutoff_at`. 정책·학습 출처를 삭제하지 않는다.
- `input_customer_count`, `scored_customer_count`, `unscored_customer_count`: 입력 수 = 예측 수 + 제외 수.

모델의 누락 출력은 제외 사유로 해석하지 않는다. `producer_metadata`와 `excluded`는 downstream과
함께 별도로 보관해야 한다. 기존 `integrate_inputs()`에 새 필드를 추가하거나 자동 전파하지 않는다.

### 연결 예시와 검증 범위

다음 예시는 모델 객체·학습 선언·과거 입력 경계를 호출자가 검증했다는 전제의 호출 형태다.
실제 번들이 제공되거나 승인됐다는 의미는 아니다. 독립 테스트는 모든 예측을 mock/더미로 준비한다.

```python
from final_strategy.inputs import integrate_inputs
from final_strategy.uplift_prediction_adapter import adapt_uplift_predictions

adapted = adapt_uplift_predictions(
    trusted_model, validated_features, declared_model_metadata,
    input_cutoff_at=verified_feature_cutoff,
    eligibility=declared_eligibility_or_none,
)
if adapted.batch is not None:
    # 다른 두 Batch도 adapted.features의 동일 고객·시점·출처에 맞춰 준비한다.
    integrated = integrate_inputs(adapted.features, {
        "churn": dummy_churn_batch,
        "uplift": adapted.batch,
        "clv": dummy_clv_52_week_batch,
    })
# adapted.excluded와 adapted.producer_metadata를 별도 보존한다.
```

`test_uplift_prediction_adapter.py`는 Feature 순서·NULL, index 연결·변조, 확률·음수 Uplift,
정책·기간 선언, 출처, 제외 고객, 입력 비변경성, 더미 Churn·52주 CLV와 기존 입력 통합을 검사한다.
실제 학습 번들/SHA·모델 버전·학습 Feature 계약 확인, v3 Feature 값 대조, 실제 추론,
CLV 실제 출력 Adapter 및 세 모델 결합 실행은 후속 실연동 검증으로 남는다.

```powershell
$env:PYTHONPATH = (Resolve-Path 'simulator/src').Path
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:MPLCONFIGDIR = Join-Path (Resolve-Path '.venv').Path 'verification/mplconfig-segmentation'
$baseTemp = Join-Path (Resolve-Path '.venv').Path (
    'verification/pytest-clv52-uplift-' + [guid]::NewGuid().ToString('N')
)
.venv/Scripts/python.exe -B -m pytest `
    -c simulator/pyproject.toml final_strategy/tests `
    --basetemp="$baseTemp" -q -ra -p no:cacheprovider
# 신규 Adapter만 실행하려면 tests 대신 final_strategy/tests/test_uplift_prediction_adapter.py를 지정한다.
# Publisher 테스트는 제외하지 않는다. 선택적 highspy가 없으면 해당 검사만 skip된다.
```

2026-11-19 CLV 52주 변경 후 입력·Segmentation은 175 passed(36.17초), Phase A 전체는
744 passed·5 skipped·0 failed(207.48초)였다. Uplift mock Adapter는 최종 100 passed(9.04초),
최종 전체는 849개 중 844 passed·5 skipped·0 failed였다. 기존 739개 대비 110개가 추가됐다.
Publisher 7개를 포함했고, skip 5개는 선택적 highspy 미설치다. 실제 Uplift 모델 추론은 실행하지 않았다.
최종 pytest 경과시간은 6,012.42초로 기록됐으며 개별 테스트 지연 원인은 계측하지 않았다.
이 결과를 모델·알고리즘 성능 벤치마크로 해석하지 않는다.
경고 30,991개는 NumPy timedelta DeprecationWarning과 pandas dtype FutureWarning이며 숨기지 않았다.
최초 신규 테스트의 index 이름 변경 mock이 입력 index까지 공유해 변조 오류가 먼저 발생한 기록도 보존했다.
출력 index 오류와 입력 변조를 분리해 검사하며 두 검증을 완화하지 않았다.
명령·로그·변경 전 파일의 해시 검증 백업은 Git 제외
`.venv/verification/clv52-uplift-ccadad341844438a8b33476b848b539a/`에 보관한다.

## 2026-12-07 V2 동일 입력 정확 최적성 검증

고정 Baseline V2의 5개 블록, D1·D2, 예산 세 수준을 조합한 30개 계획 문제를
정확한 정수·분수 분기 한정법으로 검증했다. 정확 최적값은 30건에서 증명됐고,
기존 MILP는 29건에서 일치했다. B02 D1 100%는 Solver 미승인 상태에서도
기존 후보 해의 정확 최적성이 증명됐으며, B04 D1 100%에서는 수치 승인 해와
정확 해의 Decimal 목적함수가 미세하게 달랐다. 운영 Solver 및 공식 실험을
유지했다. 수치, 선정 근거와 실행 계약은 [전역 최적성 검증](final_strategy_exact_optimality.md)에 기록했다.
