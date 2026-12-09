# Retention

시뮬레이터의 고객 행동으로 **향후 28일 미방문 확률**을 예측한다. 학습·배치 추론·독립 실행 평가·분포 모니터링을 제공하고, 전략 파트가 Uplift·CLV와 같은 고객·시점으로 결과를 연결할 수 있게 한다.

**2026-12-04 상태** — 팀 표준 환경(Python 3.12, numpy 2.5.5)과 2026-12-03 기준 `main`의 시뮬레이터로 자료를 다시 생성하고 다시 학습했다. 대표 모델은 seed 42·44·45·47·48의 100,000명을 합쳐 학습한 결합 모델(`stack`, `model_version` `232e2575…`)이다. ROC-AUC는 보류 테스트 20,000명에서 **0.8002**(트리 3종 0.7985–0.7993), 학습에 쓰지 않은 독립 실행 두 곳(각 10,000명)에서 **0.7923**과 **0.7956**(트리 0.7915–0.7943)이다. 세 평가 모두 요구 기준 0.78 이상이고 요구사항 점검 8개 항목이 모두 참이다. 수치의 근거와 한계는 7절에 있다.

**2026-12-09 통합** — 설치와 설정이 저장소 루트로 합쳐졌다(루트 `requirements.txt`·`requirements-lock.txt`, `config/config.yaml`의 `retention` 섹션, 통합 진입점 `src/main.py`). Retention 코드에서 바뀐 것은 공용 설정을 읽는 `read_config`뿐이고, 대표 모델과 위 수치는 그대로다. 루트 설치 파일로 만든 새 가상환경에서 테스트가 통과하고 대표 모델의 예측이 이전 환경과 같다(7.6절).

## 1. 예측 문제와 데이터 계약

| 항목 | 현재 기준 |
| --- | --- |
| 적격 고객 | 기준시각 `t0` 직전 28일에 방문했고 `t0` 전에 가입한 고객 |
| 정답 | `[t0, t0+28일)`에 새 세션 시작이 없으면 이탈 1, 있으면 0 |
| 입력 경계 | `t0` 이전 기록. 진행 중 세션의 미래 종료 결과는 완료 세션 통계에서 제외 |
| 학습 입력 | 동일 실행의 공식 피처 디렉터리와 `raw.sqlite`·`raw.manifest.json` |
| 피처 기간 | 기본104주 자료는 최근4주·변화8주·간격13주이고 피처 이름과 값이 주 단위(v2). 명시적 legacy 월간 자료는30/60/90일. 예측 기간은4주(28일) |
| 실험 조건 | 자동1:1 배정·전체 미발송·고객 지정/인원·비율 고정 배정을 지원. 발송군은 기준일 쿠폰1회,28일 유효, 결과 구간 추가 발송 없음 |
| 라벨 관측 | 결과 28일을 모두 관측한 고객으로 학습·성능 평가 |
| 시간·금액 | 시간대가 있는 기준시각을 UTC로 정규화. 금액은 원천 통화·최소 단위 유지 |

학습은 시뮬레이터 공개 API `load_retention_inputs()`의 KIT39와 성숙한 라벨을 사용한다. 데이터셋 ID·원장 체크섬·피처 버전·고객·snapshot·기준시각·통화·단위를 대조하고, 실제 미래 세션과 쿠폰 발송으로 라벨·정책을 확인한다.

raw schema 5는 전체 SQLite 체크섬을 확인한 뒤 필요한 행·열을 조회한다. 학습은 추가 피처와 라벨 확인에 필요한 구간을 읽고, 추론은 공식 피처 재구성에 필요한 과거 이력을 읽는다. 이전 raw schema는 공식 전체 로더를 사용한다.

**세션 종료 기록.** 현재 시뮬레이터의 자료는 원장 manifest에 세션 완료 규칙(`session_completion`)을 선언하므로 `raw.sqlite`와 `raw.manifest.json`만으로 학습 때와 같은 피처가 계산된다. 병합 전 시뮬레이터의 자료에는 이 선언이 없어, `raw.sqlite` 옆의 `session_diagnostics.parquet`를 생성 manifest의 체크섬으로 확인한 뒤 사용한다. 그 파일도 없으면 기록된 `ended_at`으로 완료를 판단하며 완료 세션 기반 KIT 피처 9개가 학습 때와 달라질 수 있다. 사용한 기준은 `runtime_profile.json`의 `session_completion_basis`에 남는다.

## 2. 빠른 실행

모든 명령은 **프로젝트 루트**에서 실행한다. 프로젝트 `.venv`의 Python을 명시한다. 의존성은 저장소 루트에서 `python -m pip install -r requirements.txt -c requirements-lock.txt`로 설치한다. 범위는 [requirements.txt](../requirements.txt), 프로젝트 공통의 정확한 버전은 [requirements-lock.txt](../requirements-lock.txt)에 있다. numpy는 팀 표준인 2.5.5다. Windows에서는 시뮬레이터가 체크섬으로 확인하는 설정 파일이 LF여야 생성이 시작된다. 2026-12-07부터 루트 `.gitattributes`가 이를 맞춰 준다(7.2절).

다음 명령은 500명·104주(과거52주·미래52주) 데이터를 두 seed로 생성하고, 첫 실행에서 학습한 모델을 다음 실행에 고정 적용한다. 기준시점은 실행마다13주씩 이동한다.

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -m retention experiment --config config/config.yaml --output retention/artifacts/demo --customers 500 --weeks 104 --seeds 42 43
```

주요 결과는 `demo/model/`과 `demo/seed_43/evaluation/`에 생성된다. 기존 실험을 재실행하면 설정·원천이 일치하는 완성 데이터를 재사용한다. 설정을 바꾼 실험에는 새 출력 경로를 사용한다.

**생성 모드.** Retention의 생성 조건은 `source`로 확정했다. `source`는 시뮬레이터 기본 설정(`population.yaml`)의 재방문 모형을 그대로 쓰고, 생성된 이탈률을 측정해 기록한다. 다른 파트가 `ecommerce-sim v4 generate`로 만드는 자료와 같은 조건이다. `--retention-mode target`은 재방문 확률을 이동시켜 이탈률을 20%에 맞추는 이전 방식이다. 두 모드는 이탈률과 도달 가능한 AUC가 다르므로(7.5절) 한 모드로 학습한 모델의 확률을 다른 모드 자료에 그대로 쓰지 않는다. 현재 시뮬레이터 자료의 대표 모델은 source 모드로 학습했고, target 모드의 모델은 병합 전 시뮬레이터 자료로 학습한 것만 있다.

기본 `--coupon-mode auto`는 기존1:1 무작위 배정을 유지한다. 전체 미발송은 `--coupon-mode none`, 별도 무작위25% 발송은 `--coupon-mode assign --coupon-ratio .25 --coupon-assignment-seed 7`이다. 비율 대신 `--coupon-count 100` 또는 `--coupon-customer-ids id1 id2`를 지정할 수 있다. 명시적 `--months`는 이전 월간 자료 재현용이다.

원장으로 배치 추론할 때는 실제 데이터셋의 기준시각을 지정한다.

```powershell
$retentionAsOf = (Get-Content -Raw -Encoding UTF8 retention/artifacts/demo/seed_42/dataset/raw.manifest.json | ConvertFrom-Json).metadata.as_of_at
.\.venv\Scripts\python.exe -m retention predict --bundle retention/artifacts/demo/model/bundle.joblib --input retention/artifacts/demo/seed_42/dataset --as-of $retentionAsOf --output retention/artifacts/demo/prediction
```

이미 생성된 데이터로 학습하려면 공용 설정 파일 [config/config.yaml](../config/config.yaml)에서 `data`의 `dataset_dir`, `feature_dir`와 `retention`의 `output_dir`을 지정한다([설정 안내](../config/readme.md)). 경로는 프로젝트 루트 기준이다. `retention` 섹션에 `input_dir`, `feature_dir`를 적으면 `data` 대신 그 값을 쓰고, 섹션 없이 Retention 값만 적은 기존 YAML도 그대로 읽는다. 여러 seed의 자료를 합쳐 학습하려면 `retention` 섹션의 `additional_inputs`에 나머지 실행을 나열한다. 합친 자료에서는 고객을 `dataset_id`와 `customer_id`로 구분하고, 피처 버전·통화·단위·기간 계약·생성 모드가 같은 실행만 허용한다. 학습에 쓴 모든 실행은 독립 평가 대상에서 제외된다.

주간 v2 피처는 경과 시간·세션 간격·집계창을 주 단위로 공개한다. 예를 들어 `visit_recency_weeks`, `session_count_4w`, `history_active_weeks`, 활동 이력의 `second_visit_recency_weeks`·`sessions_last_1w`를 쓰며 예측 기간은 `horizon_weeks: 4`이다. 과거 주간 v1 모델은 버전을 확인한 호환 경계에서 원래 입력을 복원하고 사용한 어댑터를 결과에 기록한다. 활성 주 수에서 활성 일 수를 추정하지 않고 원장에서 별도로 계산한다. 기존 달력 기반 모델을 주간 모델로 바꾸어 표시하지 않는다.

```powershell
.\.venv\Scripts\python.exe -m retention validate --input data/dataset --features data/features --output retention/artifacts/validation
.\.venv\Scripts\python.exe -m retention train --config config/config.yaml
```

**통합 진입점.** 저장소의 `src/main.py`도 위와 같은 명령을 실행한다([루트 README](../README.md)).

| 모드 | 실행하는 Retention 명령 | 복사되는 결과 |
| --- | --- | --- |
| `--mode train` | `retention train --config config/config.yaml --output <retention.output_dir>` | `models/retention/<model_version>/`에 `bundle.joblib`·`run_status.json`, `results/`에 `retention_metrics.json`·`retention_comparison.md`·SHAP 결과 |
| `--mode monitor` | 다른 seed의 실행을 새로 생성한 뒤 `retention evaluate` | `results/`에 `monitoring_report.json`·`retention_independent_evaluation.json`·A/B 보고서 |

기본 설정의 `train`은 `data`의 실행 하나(seed 42, 20,000명)로 새 모델을 학습한다. 7절의 대표 모델(다섯 실행 100,000명, `232e2575…`)과 다른 모델이고, `model_version`은 학습할 때마다 새로 정해진다. `--mode optimize`의 계획도 이 새 모델을 쓴다. 대표 모델을 쓰는 공식 계획은 전략 파트의 `weekly-v2`다.

대표 모델과 같은 설정으로 다시 학습하려면 `retention` 섹션에 다섯 실행을 적은 설정 파일을 `python -m retention train --config <파일>`에 넘긴다. 이렇게 적은 설정이 대표 모델에 저장된 `config.json`과 같은 것을 확인했다.

```yaml
retention:
  input_dir: retention/artifacts/weekly_std/source_seed42/dataset
  feature_dir: retention/artifacts/weekly_std/source_seed42/features
  additional_inputs:
    - {input_dir: retention/artifacts/weekly_std/source_seed44/dataset, feature_dir: retention/artifacts/weekly_std/source_seed44/features}
    - {input_dir: retention/artifacts/weekly_std/source_seed45/dataset, feature_dir: retention/artifacts/weekly_std/source_seed45/features}
    - {input_dir: retention/artifacts/weekly_std/source_seed47/dataset, feature_dir: retention/artifacts/weekly_std/source_seed47/features}
    - {input_dir: retention/artifacts/weekly_std/source_seed48/dataset, feature_dir: retention/artifacts/weekly_std/source_seed48/features}
  output_dir: retention/artifacts/weekly_std/model_pooled5
  # 나머지 값은 config/config.yaml의 retention 섹션과 같다
```

## 3. 설정과 학습 방식

| 설정 | 기본값과 의미 |
| --- | --- |
| `policy_condition` | `observed_experiment_mix`는 발송·미발송군을 함께 학습한 관측 정책의 위험. `no_new_coupon`은 실제 미발송군으로 별도 학습 |
| `calibration` | `auto`. 보정용 고객에서 sigmoid를 학습하고, 별도 선택 고객의 Log Loss·Brier가 모두 개선될 때 적용. `none`·`sigmoid`도 지원 |
| `extra_features` | `true`. KIT39에 구매 주기 이상·여정 단계·시퀀스 요약·상대 변화율 10개를 추가 |
| `activity_features` | 설정 파일에서 `true`(코드 기본값 `false`). 원장의 전체 과거에서 방문·행동 이력 요약 45개를 추가해 94개 후보 생성 |
| `sequence_scope` | 설정 파일에서 `sessions`(코드 기본값 `events`). `sessions`는 과거 세션마다 한 토큰, `events`는 최근 창의 timestamp 행동 그룹 |
| `additional_inputs` | 미설정. 같은 계약으로 생성한 다른 실행의 `{input_dir, feature_dir}` 목록. 각 실행을 단일 실행과 같은 방식으로 검증한 뒤 고객을 합쳐 학습 |
| `history_features` | 미설정 시 `false`. `activity_features` 이전의 장기 이력 실험 후보 9개 |
| `max_length` | 최근 64개 세션(`sessions`) 또는 행동 그룹(`events`) |
| `trials / iterations / epochs` | 20 / 200 / 30. 트리별 Optuna 후보 수, 부스팅 기본 횟수(탐색에서 1·2·4배), 순환 모델 최대 epoch |
| `psi_threshold / ks_alpha` | 0.2 / 0.01. 분포 변화 알림 기준 |
| `max_metric_drop` | 검증 AUC·Precision·Recall 대비 0.05 초과 하락 시 알림 |

**피처.** 활동 이력 요약([activity.py](activity.py))은 데이터셋이 선언한 창(주간 자료는 4/8/13주)만 사용한다. 최근 1·2주와 직전 창의 방문 수, 전체 방문 간격, 최근 방문의 순서별 경과 주, 기준일에서 4주 단위로 거슬러 센 기간별 활동(활동 기간 비율·미방문 기간 수·최장 미방문), 행동 종류별 누적 비율, 마지막 세션의 행동 수·조회 가격 등이다. 라벨·쿠폰 배정·생성기 진단값은 읽지 않는다. 주간 자료에서는 경과 시간을 주로 표현하고 이름도 주 단위다(`cart_recency_weeks`, `visit_gap_mean_weeks_lifetime`). 최근 4주의 활동 일 수는 7로 나누지 않고 활동한 주 수(`active_weeks_recent_window`)로 따로 센다. 달력 기반 자료와 v2 이전에 학습한 모델에는 일 단위 형태를 그대로 쓴다.

**비교 모델.** 상수 확률·방문 최근성 로지스틱(기준선), 로그 선형 로지스틱(`linear`), LightGBM·CatBoost·XGBoost, PyTorch LSTM·GRU, 선택한 트리·순환 모델의 1:1 평균(`ensemble`), 보류 고객에서 가중치를 정한 결합(`stack`)이다.

- `linear`는 학습 분할의 분위수로 클리핑한 값을 `sign(x)·log1p(|x|)`로 변환하고 표준화한 뒤 L2 로지스틱 회귀를 적합한다. 횟수·금액·경과일의 가산적 효과를 직접 표현한다.
- 순환 모델은 세션별 행동 4종의 수, 직전 방문과의 간격, 기준일까지의 경과 시간(주간 자료는 주 단위)을 입력으로 받는다. Early Stopping은 학습과 같은 클래스 가중 Log Loss로 판단한다.
- `stack`은 `linear`·트리 3종·LSTM·GRU의 보정 전 로그 오즈를 음이 아닌 가중치로 결합한다. 가중치는 어떤 구성 모델도 학습에 쓰지 않은 보정용 고객에서 정하므로 결합 자체가 확률 보정을 겸한다.

**분할과 선택.** 고객을 60/20/20으로 분리한다. 60% 안에서 `linear`의 규제 강도와 트리의 5-fold 튜닝, DL의 내부 Early Stopping을 수행한다. 기본 `auto` 보정은 선택용 20%를 보정용 10%·최종 선택용 10%로 나눈다. 우승 모델은 **두 절반을 합친 20%의 ROC-AUC**로 고르고 동률이면 선택용 Log Loss로 정한다. 단일 모델의 순위 점수는 단조 보정으로 바뀌지 않으므로 보정 전 점수를 쓰고, `ensemble`·`stack`은 한 절반에서 적합해 다른 절반에 적용한 교차 예측으로 평가한다. 임계값은 선택용 고객의 F1로 정한다. 최종 테스트 20%는 결과 보고에 사용한다.

검증 예측을 생성한 학습 모델을 최종 저장한다. 학습 분할의 0.5%·99.5% 분위수로 수치를 클리핑하고, 중앙값 대체·결측 지시자·시퀀스 정규화도 학습 자료에서 적합한다. 미관측, 분모 0, 간격 표본 부족은 결측으로 표현한다.

피처 사전, 학습 표본의 결측·상수 통계, KIT39·전체 후보·리뷰 제외·활동 이력 제외·최근 방문일의 개발 비교를 저장한다. 최종 사용 피처 수는 학습 자료의 전체 결측 여부에 따라 달라진다.

## 4. 독립 평가와 모니터링

```powershell
.\.venv\Scripts\python.exe -m retention evaluate --bundle retention/artifacts/demo/model/bundle.joblib --input retention/artifacts/demo/seed_43/dataset --features retention/artifacts/demo/seed_43/features --output retention/artifacts/demo/manual_evaluation
```

기본 평가 경로는 다른 데이터셋·생성 seed를 요구한다. 같은 학습 실행의 재현에는 `--allow-training-data`를 명시한다. `--features`를 생략하면 원장에서 피처와 정답을 계산하며, `--as-of`로 시각을 지정할 수 있다. 결과 기간이 덜 관측되면 확률·분포와 라벨 대기 상태를 기록한다.

평가에는 모델별 AUC·bootstrap 구간·PR-AUC·Log Loss·Brier, 고정 임계값의 Precision·Recall·F1·혼동행렬·대상 인원, 정책·이력 길이별 결과를 포함한다. ML AUC 0.78 달성 여부는 검증에서 선택한 트리로 판정한다.

모니터링은 학습 자료에서 고정한 분포와 새 실행을 PSI·KS로 비교한다. 결측률도 PSI에 포함하고 KS는 Benjamini–Hochberg로 다중 검정을 보정한다. 같은 모델 버전의 시점별 성능을 기록한다. seed 변경은 표본 변동을, 시작일 변경은 다른 기준시점의 결과를 확인하는 데 사용한다. 분포 변화 탐지는 통제된 변화 시나리오로 별도 확인한다.

실제 배정군과 미래 방문 기록으로 A/B 이탈률 차이·p-value·95% 구간을 계산한다. 기본 표본 설계는 이탈률 20%, 절대 감소 5%p, 유의수준 0.05, 목표 검정력 0.8이다.

## 5. Uplift·CLV 연결과 Python API

`--integrate`를 추가하면 별도로 설치한 Uplift T/X/H와 CLV 공개 API로 모델을 학습하고 새 실행의 결과를 연결한다. 기본104주 자료가 CLV의 미래52주 평가 기간을 포함한다. Uplift는 기록된 실제 배정확률을 사용하며, 양쪽 군의 관측이 없는 미발송·전원발송이나 고객ID 지정 배정에는 인과 효과 학습을 허용하지 않는다. 이 경우 Retention·CLV는 각 공개 API로 실행한다.

```powershell
.\.venv\Scripts\python.exe -m retention experiment --config config/config.yaml --output retention/artifacts/integration_demo --customers 500 --weeks 104 --seeds 101 102 103 --integrate
```

| 파트 | 전달하는 값 |
| --- | --- |
| Retention | 정책 조건이 명시된 28일 미방문 확률 |
| Uplift | 28일 구매확률의 발송 효과. `p0`는 미발송 구매확률 |
| CLV | 향후 52주 할인 후 실결제금액. 출력명은 `predicted_clv_12m` |

`dataset_id`·`customer_id`·실제 기준시각·통화·금액 단위를 맞춰 결합한다. Retention의 `as_of_at`, Uplift의 `t0`, CLV 출력의 `reference_week`를 같은 순간으로 정규화한다. 시뮬레이터 주간 행의 `reference_week`는 그 주의 시작이다.
Uplift는 공식 `load_feature_dataset(feature_dir, ledger=raw_dir)`로 같은 Feature Store의 공개39개 피처·4주 구매 정답·실제 배정확률을 읽고 원장 배정 설계와 체크섬을 대조한다. 주간 자료를 과거30/90일 raw 피처로 다시 계산하지 않는다.
저장 모델은 실제 학습 창·피처 계약을 기록하고, 캐시 재사용과 예측은 공식 `predict_for_strategy` 검증을 거친다. 출처 없는 모델을 주간 모델로 해석하지 않는다. `--integrate`는104주 주간 자료만 지원하며, 명시적 legacy 월간 자료와 SQL 모델은 각 모델의 호환 API에서 별도로 사용한다.
동결 모델의 예측은 전원 발송 자료에도 가능하지만, Control-only CLV의 성숙한 평가 고객이 없으면 CLV 평가는 unavailable로 남기며 예측을 버리지 않는다.

```python
from pathlib import Path
import pandas as pd
from retention.api import predict_retention, evaluate_retention

root = Path("retention/artifacts/demo")
bundle = root / "model" / "bundle.joblib"
as_of = pd.read_parquet(root / "model" / "samples.parquet").as_of_at.iloc[0]

predictions = predict_retention(bundle, root / "seed_42" / "dataset", as_of)
report = evaluate_retention(
    bundle, root / "seed_43" / "dataset", root / "api_evaluation",
    feature_dir=root / "seed_43" / "features",
)
```

`predict_retention()`은 파일 저장 없이 DataFrame을 반환한다. 학습 API `train_retention(config)`도 제공하며, 설정 읽기는 `retention.pipeline.read_config()`를 사용한다.

전략 결합에는 `retention.api.predict_for_strategy(bundle, dataset, as_of)`를 쓴다.
반환값의 `frame`은 같은 고객·기준시각·snapshot·원장 체크섬에 `churn_prob`,
`input_cutoff_at`, `prediction_end_at`을 붙이고, `metadata`는4주 이탈확률의 대상·기간·모델 버전을 선언한다.
`producer_metadata`에 관측 혼합/무발송 정책 조건과 제외 수를 기록하며 부적격 고객의 확률은 결측으로 유지한다.
기존 `predict_retention()`의 `churn_probability` 출력 이름은 유지한다. 출력 열과 호출 방식은 이전 모델과 같다.

주간 KIT39 버전과 legacy 버전은 혼용하지 않는다. 주간 자료의 추가 피처·활동 이력·시퀀스도4/13주 창을 사용하고
주 단위 이름으로 피처 사전에 기록한다. `_30d`·`_90d`·`_days` 이름은 달력 기반 자료와 v2 이전 모델의 호환 경계에서만 쓴다.

예측에는 식별 키, `churn_probability`, `predicted_churn`, `status`, 타깃·기간(`horizon_weeks`)·정책 조건·임계값·모델 버전이 포함된다. 부적격 고객은 확률을 비워 두고 제외 상태를 반환한다.

## 6. 결과 파일과 코드 위치

모든 출력은 `retention/` 아래에 저장한다. `artifacts/`·`input/`은 Git 제외 대상이므로 새 checkout에서는 데이터를 준비하거나 생성한다.

| 파일 | 내용 |
| --- | --- |
| `bundle.joblib`, `run_status.json` | 모델·전처리·보정기·결합 가중치·모니터링 기준과 완료 상태. 새 학습의 완료 표시는 `complete`, 번들 `schema_version`은 4 |
| `config.json`, `input_validation.json`, `run_manifest.json` | 설정·원천·체크섬·버전·환경·시간·메모리 |
| `samples.parquet`, `split_membership.parquet`, `splits.json` | 라벨·고객 키·튜닝/보정/선택/테스트 분할 |
| `feature_dictionary.md`, `feature_quality.csv`, `feature_ablation.csv` | 피처 산식·결측 규칙·학습 분포·개발 비교 |
| `metrics.json`, `requirements_report.json`, `comparison.md` | 모델 성능·수치 기준 달성 여부·선택 근거 |
| `selection.json`, `cross_validation.csv`, `best_params.json` | 순위 점수(`ranking_roc_auc`)·보정·결합 가중치·임계값·튜닝 결과 |
| `lstm.pt`, `gru.pt`, 학습·Early Stopping 로그 | DL 모델과 epoch 선택 기록 |
| `shap_*.csv/json/png` | 설명 모델·고객·시각·기준값·출력 척도와 트리 기여 |
| `predictions.parquet`, `runtime_profile.json` | 배치 예측과 입력·피처·추론 처리 비용, 세션 완료 판단 기준 |
| `evaluation.json`, `monitoring_report.json`, `ab_test_report.json/md` | 독립 평가·분포/성능 알림·실제 A/B 분석 |
| `combined_predictions.parquet`, `monitoring_history.csv` | 파트별 점수 결합과 반복 실행의 성능 이력 |

학습은 작업 디렉터리에서 완성한 뒤 최종 경로에 공개한다. 실패한 작업에는 오류 상태를 남긴다. 기존 완성 모델의 경로로 새 학습을 실행하면 새 경로를 요구한다. SHAP은 선택한 트리의 보정 전 출력을 설명하며, 실제 우승 모델과 설명 모델을 각각 기록한다. 이전 `schema_version` 3 번들도 그대로 추론할 수 있다.

| 코드 | 역할 |
| --- | --- |
| [simulator_input.py](simulator_input.py) | 공식 입력·원장 검증, SQL 조회, 세션 종료 기록, 추가 피처·시퀀스 조립 |
| [activity.py](activity.py) | 원장 전체 과거의 활동 이력 요약 45개(주 단위·일 단위 형태)와 세션 단위 시퀀스 |
| [dataset.py](dataset.py) | 고객 분할·내부 5-fold, 기존 시간순 분할 |
| [models.py](models.py), [sequence.py](sequence.py) | 선형·트리·기준선·전처리·확률 보정·결합, LSTM·GRU |
| [feature_dictionary.py](feature_dictionary.py) | 피처별 산식·결측·비즈니스 의미 |
| [pipeline.py](pipeline.py), [evaluate.py](evaluate.py) | 학습·선택·저장·추론·지표·SHAP |
| [api.py](api.py), [monitoring.py](monitoring.py), [experiments.py](experiments.py) | 공개 API·분포 모니터링·반복 생성·파트 연결 |
| [data.py](data.py), [features.py](features.py), [fixture.py](fixture.py) | 기존 7종 CSV/Parquet 계약과 fixture 경로 |
| `MODEL_HANDOFF.md` (Git에 없음, 모델 파일과 함께 전달) | 대표 모델의 파일·버전·입력·성능과 전략 담당자 확인 사항(2026-12-04 기준) |

## 7. 확인된 결과와 남은 작업

현재 대표 모델과 실측 결과는 `retention/artifacts/weekly_std/`에 있다. 2026-12-03 기준 `main`의 시뮬레이터(데이터셋 ID `...-v15-...`, 원장 스키마 6)로 새로 생성한 주간 104주 자료이고, 모두 시뮬레이터 기본 설정(source 모드)이다. 생성·학습·평가는 팀 표준 환경(Python 3.12, numpy 2.5.5, pandas 2.3.3, scipy 1.18.1, pyarrow 26.0.1, xgboost 3.4.1, scikit-learn 1.9.1)에서 했다. 이전 시뮬레이터의 자료와 그때의 모델·결과는 `artifacts/weekly_v2/`(2026-11-30)와 `artifacts/weekly/`(2026-11-27)에 그대로 있으며 7.3–7.5절에 기록으로 남긴다.

### 7.1 대표 모델: 표준 환경, 100,000명 합친 학습 (`weekly_std/model_pooled5`)

seed 42·44·45·47·48의 20,000명씩을 `additional_inputs`로 합쳐 학습했다(적합 60,000명, 보정 10,000명, 선택 10,000명, 보류 테스트 20,000명). 피처 버전은 `kit39-weekly-4-8-13w-v2`이고 후보 94개가 모두 주 단위다. 순위 기준이 고른 우승 모델은 `stack`이고 `model_version`은 `232e2575bcac49e9baf29a909c243f66`이다. 독립 실행은 학습에 쓰지 않은 seed와 다른 기준시점으로 새로 생성한 자료다.

| 평가 자료 | 고객 수 | 이탈률 | 대표 모델 `stack` | 선택 트리 CatBoost | 과거 행동으로 결정되는 부분의 AUC | 참 확률의 AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 보류 테스트 (학습 실행 다섯 개) | 20,000 | 49.5% | **0.8002** | 0.7993 | 0.7992 | 0.8068 |
| 독립 실행 seed 43 (기준시점 13주 뒤) | 10,000 | 49.6% | **0.7923** | 0.7916 | 0.7913 | 0.7953 |
| 독립 실행 seed 46 (기준시점 26주 뒤) | 10,000 | 49.9% | **0.7956** | 0.7943 | 0.7945 | 0.8007 |

| 모델 | 보류 테스트 | 독립 seed 43 | 독립 seed 46 |
| --- | --- | --- | --- |
| 방문 최근성 로지스틱 | 0.7361 | 0.7233 | 0.7300 |
| 로그 선형 로지스틱 `linear` | 0.8000 | 0.7918 | 0.7951 |
| LightGBM | 0.7985 | 0.7916 | 0.7937 |
| CatBoost | 0.7993 | 0.7916 | 0.7943 |
| XGBoost | 0.7987 | 0.7915 | 0.7938 |
| LSTM | 0.7977 | 0.7896 | 0.7943 |
| GRU | 0.7981 | 0.7904 | 0.7944 |
| 트리+순환 평균 `ensemble` | 0.7996 | 0.7919 | 0.7953 |
| 보류 고객 결합 `stack` (우승) | **0.8002** | **0.7923** | **0.7956** |

- **요구 기준 0.78.** 대표 모델과 트리 3종이 세 평가 모두에서 0.78 이상이고, `requirements_report.json`의 8개 항목이 모두 참이다(선택 트리의 보류 테스트 0.7993).
- **상한과의 거리.** 세 평가 모두에서 대표 모델은 과거 행동으로 결정되는 부분의 AUC보다 0.001 높고, 참 확률의 AUC와는 0.003–0.007 차이다.
- 고객 bootstrap 95% 구간은 보류 테스트 0.796–0.805, seed 43 0.785–0.800, seed 46 0.787–0.804이다. 선택 트리의 보류 테스트 구간은 0.794–0.804다.
- 보류 테스트의 Log Loss는 0.5401, Brier는 0.1814이고 임계값 0.381에서 Precision 0.662, Recall 0.868, F1 0.751이다. 독립 실행에서도 같은 임계값으로 F1 0.747과 0.750이다.
- 순위 점수(보정용+선택용 20,000명)는 `stack` 0.7947, `linear`·`ensemble` 0.7943, CatBoost 0.7939, XGBoost 0.7933, LightGBM 0.7932, LSTM·GRU 0.7929다.
- `stack`의 가중치는 `linear` 0.42, CatBoost 0.17, XGBoost 0.14, LSTM 0.12, GRU 0.12, LightGBM 0.05다.
- 활동 이력의 기여: 같은 CatBoost 설정의 선택 고객 AUC가 KIT39만 0.7901, 활동 이력 제외 0.7906, 전체 0.7936이다.
- 두 독립 실행 모두 PSI·KS 분포 변화 알림과 성능 하락 알림이 0건이다.
- 실제 배정군의 4주 이탈률은 seed 43에서 미발송 52.6%, 발송 46.6%(차이 -6.0%p), seed 46에서 53.7%와 46.2%(차이 -7.5%p)이고 둘 다 p < 0.001이다.

참 확률의 AUC는 미발송 조건의 재방문 확률로 계산했다. 고객이 실제로 배정된 군의 확률로 계산하면 보류 테스트 0.8055, seed 43 0.7992, seed 46 0.8028이다. 모델은 기준시각 이후의 배정을 입력으로 받지 않는다.

### 7.2 표준 환경과 시뮬레이터 변경의 영향

2026-11-30 이후 시뮬레이터에 쿠폰 수령 규칙(다음 방문에서 수령), 방문 강도의 지속성, 유형 표본 추출 등의 변경이 들어왔고, 팀이 저장 환경을 CLV 번들 기준(numpy 2.5.5)으로 통일했다. 팀 확인에 따르면 numpy 버전이 다르면 같은 seed라도 원장이 달라진다. 그래서 자료 7개를 표준 환경에서 모두 다시 생성했다.

| 독립 자료 (현재 시뮬레이터, 각 10,000명) | 2026-11-30 모델 (`weekly_v2/model_pooled5`) | 현재 대표 모델 | 참 확률의 AUC |
| --- | --- | --- | --- |
| seed 43: 우승 모델 AUC | 0.7892 (`stack`) | **0.7923** (`stack`) | 0.7953 |
| seed 43: 트리 3종 AUC | 0.7873–0.7887 | 0.7915–0.7916 | |
| seed 43: 분포·성능 알림 | 53건 | 0건 | |
| seed 46: 우승 모델 AUC | 0.7938 (`stack`) | **0.7956** (`stack`) | 0.8007 |
| seed 46: 트리 3종 AUC | 0.7917–0.7929 | 0.7937–0.7943 | |
| seed 46: 분포·성능 알림 | 58건 | 0건 | |

- **자료의 상한이 올랐다.** 참 확률의 AUC가 2026-11-30 자료에서는 보류 테스트 0.7900, 독립 0.7933·0.7931이었고 현재 자료에서는 0.8068, 0.7953·0.8007이다. 이탈률은 약 47%에서 약 50%로 올랐다. 보류 테스트가 0.7786에서 0.8002로 오른 것은 주로 이 변화 때문이다.
- **다시 학습한 효과.** 같은 독립 고객에서 2026-11-30 모델 대비 AUC가 +0.002–0.003이고, 53–58건이던 분포 변화 알림이 0건이 됐다.
- **팀 자료와의 일치.** seed 42·20,000명의 `dataset_id` 끝 세션 완료 해시(`d7f3a3a5…`)가 Uplift 팀의 같은 seed 자료와 같다. 표 단위 대조는 하지 않았다. 원장 SHA-256은 다르다(`57fe3fb8…`와 `73da481a…`). SQLite 파일 머리에 라이브러리 버전이 기록되기 때문에 환경이 다르면 내용이 같아도 바이트가 달라진다.
- **`dataset_id`의 지문.** 가운데 16자리가 팀 자료와 다르다(`78508c99…`와 `c5fa611c…`). 시뮬레이터가 자신의 소스 파일 바이트를 ID에 넣는데 이 PC의 작업 트리는 `.py` 파일이 CRLF다. 40명 시험 생성에서 소스 줄바꿈은 이 지문만 바꾸고 원장 바이트는 바꾸지 않았다.
- **Windows에서의 생성 조건.** Git이 `simulator/src/simulate/v4/config/`의 JSON을 CRLF로 내려받으면 고정 체크섬과 달라져 생성이 `reward GMM requires its exact frozen base_model_sha256`으로 실패한다. 이 폴더의 파일을 LF로 둔 상태에서 생성했다. 2026-12-07에 루트 `.gitattributes`가 체크섬에 묶인 세 파일(`population_shopping.json`, `population_gmm.json`, `population_return.json`)을 LF로 고정했다. 그 뒤에 새로 내려받은 Windows 작업 폴더에서는 따로 손대지 않아도 Retention 테스트(작은 생성 포함)가 통과한다(2026-12-09 확인). 그 전에 내려받은 작업 폴더에는 CRLF 파일이 남아 있을 수 있다.
- **세션 종료 기록.** 원장 manifest가 세션 완료 규칙을 선언하므로 `raw.sqlite`와 manifest만 전달해도 예측이 같다(10,000명, 최대 차이 0.0).

### 7.3 이전 시뮬레이터 자료의 결과 (2026-11-30, 2026-11-27 기록)

**2026-11-30 모델** (`weekly_v2/model_pooled5`, 우승 `stack`, `model_version` `c95cfa84578b47ab9a9866dff702f110`). 2026-11-29에 병합한 시뮬레이터(`...-v14-...`)의 자료를 numpy 2.3.5 환경에서 생성해 학습했다. 공개 피처가 주 단위 v2로 바뀐 첫 모델이다.

| 평가 자료 | 고객 수 | 이탈률 | `stack` | 선택 트리 CatBoost | 과거 행동으로 결정되는 부분의 AUC | 참 확률의 AUC |
| --- | --- | --- | --- | --- | --- | --- |
| 보류 테스트 | 20,000 | 46.8% | 0.7786 | 0.7782 | 0.7775 | 0.7900 |
| 독립 seed 43 | 10,000 | 47.2% | 0.7832 | 0.7830 | 0.7802 | 0.7933 |
| 독립 seed 46 | 10,000 | 47.2% | 0.7796 | 0.7797 | 0.7779 | 0.7931 |

그 자료에서는 `requirements_report.json`의 8개 항목 중 `ml_test_auc_078`이 거짓이었다(선택 트리의 보류 테스트 0.7782). 같은 자료에서 일 단위 입력으로 학습한 2026-11-27 모델은 0.7814와 0.7788이어서, 주 단위 전환으로 잃은 성능은 없었다.

이 절의 나머지와 7.5절까지는 2026-11-29 병합 전 시뮬레이터 자료(`artifacts/weekly/`, 피처 v1)에서 잰 값이다. 코드 변경과 학습 규모의 효과를 같은 고객에서 비교한 기록이며, 현재 시뮬레이터의 자료에는 7.1–7.2절의 값이 해당한다.

**당시 대표 모델** (`weekly/model_pooled5`, 우승 `linear`, `model_version` `74a8d9a0787e41229474e4b0e8d505c4`)

| 평가 자료 | 고객 수 | 이탈률 | `linear` | 선택 트리 CatBoost | `stack` | 과거 행동으로 결정되는 부분의 AUC | 참 확률의 AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 보류 테스트 | 20,000 | 44.6% | 0.7853 | 0.7851 | 0.7856 | 0.7828 | 0.7974 |
| 독립 seed 43 | 10,000 | 45.0% | 0.7805 | 0.7814 | 0.7817 | 0.7807 | 0.7929 |
| 독립 seed 46 | 10,000 | 44.6% | 0.7921 | 0.7918 | 0.7924 | 0.7901 | 0.8038 |

그 자료에서는 `requirements_report.json`의 8개 항목이 모두 참이었고 두 독립 실행의 알림은 0건이었다.

**이전 코드와의 비교.** 같은 독립 고객에서 비교했다. 이전 코드는 커밋 `d1992c4`의 Retention을 seed 42의 20,000명에 그대로 실행해 학습한 모델이다. 값은 각 학습의 우승 모델 ROC-AUC다.

| 평가 자료 | 이전 코드 (20,000명) | 개선 코드 20,000명 | 개선 코드 60,000명 | 개선 코드 100,000명 |
| --- | --- | --- | --- | --- |
| 독립 seed 43, 10,000명 | 0.7721 | 0.7786 | 0.7816 | **0.7805** |
| 독립 seed 46, 10,000명 | 0.7814 | 0.7892 | 0.7913 | **0.7921** |

이전 코드 대비 +0.008과 +0.011이다. 우승 모델의 Log Loss는 seed 43에서 0.5681→0.5609, seed 46에서 0.5581→0.5471로 낮아졌다. seed 42의 20,000명만으로 학습했을 때의 보류 테스트 4,000명(참 확률의 AUC 0.7915)에서 모델별로 보면 다음과 같다. 코드 변경만의 효과다.

| 모델 | 이전 코드 | 개선 코드 |
| --- | --- | --- |
| 로그 선형 로지스틱 `linear` | — | **0.7828** (우승) |
| LightGBM | 0.7763 | 0.7809 |
| CatBoost | 0.7763 | 0.7819 |
| XGBoost | 0.7752 | 0.7814 |
| LSTM | 0.7509 | 0.7776 |
| GRU | 0.7604 | 0.7790 |
| 트리+순환 평균 `ensemble` | 0.7748 (우승) | 0.7818 |
| 보류 고객 결합 `stack` | — | 0.7827 |

순환 모델의 개선이 가장 크다(GRU 0.7604→0.7790). 입력을 세션 단위 이력으로 바꾸고 Early Stopping 기준을 학습 목적과 맞춘 결과다.

**학습 고객 수의 효과.** 같은 설정으로 학습 고객만 늘렸을 때 독립 실행의 AUC다.

| 모델 | 독립 자료 | 20,000명 | 60,000명 | 100,000명 |
| --- | --- | --- | --- | --- |
| `linear` | seed 43 | 0.7786 | 0.7801 | 0.7805 |
| `linear` | seed 46 | 0.7892 | 0.7915 | 0.7921 |
| CatBoost | seed 43 | 0.7774 | 0.7808 | 0.7814 |
| CatBoost | seed 46 | 0.7893 | 0.7904 | 0.7918 |
| `stack` | seed 43 | 0.7798 | 0.7816 | 0.7817 |
| `stack` | seed 46 | 0.7897 | 0.7913 | 0.7924 |

20,000명 안에서는 3,000명 0.7724, 6,000명 0.7756, 12,000명 0.7780, 20,000명 0.7789(`linear`, seed 43, 무작위 부분 표본 평균)로 올랐다. 60,000명에서 100,000명으로 늘린 이득은 0.001 안팎으로 줄었다.

### 7.4 도달 가능한 상한

시뮬레이터가 평가용으로 남기는 고객별 참 재방문 확률(`diagnostics.parquet`, 예측 입력에는 사용하지 않음)로 계산한 AUC가 위 표의 '참 확률의 AUC'다. 여기서 생성 시 고객마다 고정되는 잠재 성향을 뺀 것이 '과거 행동으로 결정되는 부분의 AUC'다. 대표 모델은 현재 자료에서 뒤의 값보다 0.001 높고(2026-11-30 자료에서는 +0.001~+0.003, 병합 전 자료에서는 -0.0002~+0.0025), 참 확률과는 0.003–0.007 차이가 난다(이전 두 자료에서는 0.010–0.014). 남은 차이는 잠재 성향에서 온다. 현재 시뮬레이터의 진단 자료에는 28일 확률만 있어 '과거 행동으로 결정되는 부분'을 미발송 28일 재방문 확률의 로짓에서 잠재 성향을 뺀 값으로 계산했다.

잠재 성향을 과거 기록에서 추정하려고 병합 전 자료에서 네 가지를 시험했지만 보류 고객에서 개선이 없어 채택하지 않았다: 과거 스냅샷을 추가한 순환 모델 사전학습, 과거 기간별 재방문의 예측 대비 잔차 피처, 행동 전이의 비지도 군집(혼합 마르코프) 피처, 표 피처를 함께 입력받는 순환 모델. 트리 쪽도 세 가지를 시험했고 보류 고객의 AUC가 오르지 않았다: 부스팅 횟수를 탐색 범위의 2~4배로 늘리기, `linear`의 로그 오즈에서 출발하는 잔차 부스팅, LightGBM 선형 잎 트리(SHAP 미지원). 이후의 시뮬레이터 자료에서 이 시험들을 다시 하지는 않았다.

### 7.5 생성 모드에 따른 차이

병합 전 시뮬레이터 자료에서 잰 값이다.

| 자료 (주간 104주) | 이탈률 | 참 확률의 AUC | 과거 행동으로 결정되는 부분 | 이전 코드 | 개선 코드 |
| --- | --- | --- | --- | --- | --- |
| source 모드, 독립 seed 43의 10,000명 | 45.0% | 0.7929 | 0.7807 | 0.7721 | 0.7805 |
| source 모드, 독립 seed 46의 10,000명 | 44.6% | 0.8038 | 0.7901 | 0.7814 | 0.7921 |
| target 20%, seed 42 실행의 보류 테스트 4,000명 | 18.9% | 0.7591 | 0.7479 | 0.7397 | 0.7503 (`model_target42`) |

target 행은 `--retention-mode target`으로 생성한 20,000명에 이전 코드와 개선 코드를 각각 학습한 결과다. 이탈률을 20%로 맞추는 target 모드는 재방문 확률 전체를 한쪽으로 이동시키므로 주간 계약에서 참 확률로도 AUC가 약 0.76에 머문다. **주간 target 자료에서는 어떤 모델도 0.78에 도달할 수 없다.** 요구사항 조정안(이탈률 범위 조건 삭제)과 다른 파트의 생성 방식에 맞춰 Retention의 생성 조건을 source 모드로 확정했다. 병합 이후 시뮬레이터의 target 모드 자료와 모델은 만들지 않았다.

### 7.6 처리 비용과 검증

| 검증 | 확인 결과 |
| --- | --- |
| 테스트·환경 | 테스트 83개 통과 (2026-12-09, Windows·Python 3.12.6). 루트 `requirements.txt`와 `requirements-lock.txt`로 만든 새 가상환경과 기존 `.venv` 모두에서 확인 |
| 루트 설치 환경의 대표 모델 | 새 가상환경에 설치된 외부 패키지 60개가 모두 잠금 파일의 버전과 같다(잠금 파일의 `nvidia-nccl-cu13`은 Windows에 설치되지 않는다). 대표 모델이 그대로 로드되고 독립 seed 43의 10,000명 예측이 재학습 때의 환경과 같다(최대 차이 0.0, 이탈 표시·상태 동일). 재학습 때와 버전이 다른 패키지는 cloudpickle, filelock, fonttools, narwhals, packaging, plotly, setuptools, SQLAlchemy, threadpoolctl 9개이고, torch는 같은 2.15.0의 CPU 빌드(`+cpu`)로 설치된다 |
| 통합 진입점 | 300명으로 줄인 공용 설정에서 `src/main.py`의 `simulate`, `train`, `monitor`가 Windows에서 완료되고 2절의 표에 적은 파일이 `models/`와 `results/`에 복사됨(2026-12-09, 탐색 횟수를 줄인 연결 확인) |
| 생성 | 현재 시뮬레이터에서 20,000명 약 90분(생성 81–88분, 피처 약 9분), 10,000명 약 44분. 30분 간격 점검에서 본 생성 프로세스의 최대 커밋 메모리 약 6.5 GB. 한 번에 하나씩 실행 |
| 학습 | 100,000명 합친 학습 약 31분, 최대 RSS 약 2.3 GiB |
| 원장 재추론 | 독립 실행 두 곳의 10,000명씩에서 공식 피처 경로의 예측과 원장 추론이 일치(최대 차이 0.0, 각 약 2분 50초). `predict_for_strategy`의 확률도 같음 |
| 학습·추론 피처 일치 | 주 단위 94개 열과 세션 시퀀스가 공식 피처 경로와 원장 경로에서 동일 |
| 이전 모델 | 2026-11-30 번들(numpy 2.3.5에서 저장)은 표준 환경에서 그대로 로드돼 현재 자료를 채점한다(7.2절). v1 번들은 호환 경계에서 병합 전과 같은 확률을 낸다(2026-11-30 확인, 병합 전 자료 10,000명, 최대 차이 0.0) |
| 독립 평가 보호 | 합친 학습에 쓴 모든 실행은 `evaluate`의 독립 평가에서 거절됨 |
| CLI 전체 흐름 | 600명·2 seed의 `experiment`(생성→학습→독립 평가)가 주간 v2 자료에서 완료(2026-11-30 확인, 현재 시뮬레이터에서는 다시 돌리지 않음) |

### 7.7 남은 작업과 주의

- 팀 공통 평가 자료의 seed·기준시각이 확정되면 그 자료의 `dataset_id`·체크섬과 함께 대표 모델을 그대로 적용한다. 공통 자료를 현재 시뮬레이터의 seed 42·44·45·47·48로 생성하면 그 고객은 학습에 쓰였으므로 다른 seed를 쓰거나 해당 실행을 빼고 다시 학습한다.
- 대표 모델의 확률은 이탈률 약 50% 자료에 맞춰져 있다. 전략 쪽 이탈 임계값은 이 수준에 맞춘다.
- 대표 모델은 발송·미발송군을 함께 학습한 `observed_experiment_mix`다. 미발송 조건의 위험이 필요하면 `policy_condition: no_new_coupon`으로 별도 학습한다.
- Uplift·CLV와의 `--integrate` 실행은 2026-11-29 병합 이후 다시 돌리지 않았다. 예측 출력의 기간 열은 `horizon_days`에서 `horizon_weeks`로 바뀌었다.
- 학습 자료의 `dataset_id` 지문은 이 PC의 소스 줄바꿈 때문에 팀 자료와 다르다(7.2절). 독립 평가 보호는 seed 번호로도 학습 실행을 거절한다.
- 통합 실행(`src/main.py`, Docker)의 Retention 작업 폴더는 기본 설정에서 `retention/artifacts/simulator_run_001`과 `retention/artifacts/monitor`다. 루트 README의 "처음부터 다시 만들기" 명령은 `retention/artifacts` 전체를 지운다. 대표 모델과 그 학습 자료(`retention/artifacts/weekly_std/`)는 Git에 없으므로, 통합 실행의 결과만 지울 때는 위 두 폴더만 지운다.
- 최종 전략의 대상 선정·ROI는 전략 파트의 실행 코드에서 검증한다.

`artifacts/implementation_verification/`에는 2026-11-18의 월간 legacy 결과가 남아 있다. 현재 성능은 위 표와 실행별 `metrics.json`·`evaluation.json`을 기준으로 확인한다.

## 8. 테스트와 작업 재개

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
$retentionTestTemp = Join-Path $env:TEMP ("retention-tests-" + [guid]::NewGuid().ToString("N"))
.\.venv\Scripts\python.exe -m pytest retention/tests -q -p no:cacheprovider --basetemp $retentionTestTemp
```

작업을 재개할 때는 현재 설정, 위 검증 상태, 마지막 실행의 `run_status.json`을 먼저 확인한다. 변경 범위는 Retention 내부이며 외부 파트의 공개 계약을 사용한다. 외부 변경이 필요한 장애는 원인과 필요한 변경을 사용자에게 먼저 설명한다. 기간 기준은 합의된 28일을 적용한다.

기존 fixture는 `python -m retention fixture --output retention/input/fixture --customers 120`으로 생성할 수 있다. 생성된 설정은 과거 30일 타깃·시간순 평가를 점검하는 별도 경로다. 현재 기본 설정과 제출 검증은 위의 28일 시뮬레이터 경로를 사용한다.
