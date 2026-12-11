# 신규 학습 모델로 Weekly 계획 실행

`weekly-v2`는 공식 모델 버전과 파일 지문, P0와 비용 지문, 공식 선언을 고정해 승인된 실험·운영 결과를 재현하는 경로다. `weekly-plan`은 운영자가 승인한 별도 선언의 모델로 새 코호트를 계획한다. P0, `extended_linear` 보정 비용, 공식 예산의 45% 예비비, `expected_net_value_4w_v1`, MILP 120초(시나리오당), 상대 Gap 0, 기존 수치 승인 검사와 Decimal 예산 검증을 공유한다. 공식 결과의 경제적 효과나 실현 예산 준수는 새 모집단에서 다시 확인해야 한다. 두 경로 모두 `dispatch_authorized=false`다.

## 설치 및 실행

팀 누적 변경이 있는 환경은 루트에서 `python -m pip install -r requirements.txt -c requirements-lock.txt`를 사용한다. 해당 파일이 아직 없는 기존 main은 [Weekly 환경 계약](weekly_handoff.md)과 공식 모델 런타임 핀을 적용한다.

```bash
PYTHONPATH=simulator/src:. python -m final_strategy weekly-plan \
  --config planning.json \
  --model-declaration-sha256 "$APPROVED_MODEL_DECLARATION_SHA256" \
  --output results/strategy/RUN_ID
```

`--model-declaration-sha256`은 배포 담당자가 **실행 설정과 독립된 신뢰 경로에서** 제공한 소문자 SHA-256이다. 실행 직전에 임의의 파일을 해시해 신뢰하면 안 된다. 모델 릴리스와 설정은 쓰기 권한이 제한된 경로에 배치한다. 서비스에서는 변경되지 않는 read-only 마운트를 사용한다.

### planning.json 예시

다음 seed·접두어·날짜는 설명용이며 운영 기본값이 없다. 앱이 지정한 새 실행 폴더와 겹치지 않는 실제 입력을 넣는다. 이 문서의 예시는 선언 값과 모델 지문을 채운 뒤에 실행할 수 있다.

```json
{
  "schema_version": 1,
  "features": "cohort/features",
  "raw_dataset": "cohort/dataset",
  "cohort": {
    "seed": 93001,
    "customer_id_prefix": "PLAN-DEMO",
    "start_at": "2030-01-07T00:00:00+09:00",
    "as_of_at": "2031-01-06T00:00:00+09:00"
  },
  "model_declaration": "releases/models.json",
  "policy": "final_strategy/artifacts/policy/00-P0.json",
  "calibrated_cost": {
    "version": "calibrated_customer_cost_v2",
    "family": "extended_linear",
    "model_path": "final_strategy/artifacts/cost/frozen-cost-models.json",
    "calibration_path": "final_strategy/artifacts/cost/calibrators.json",
    "model_file_sha256": "6be579ef5c3bf8cf9bcf1a5172039e66b8776e537153545900d410ee4c752552",
    "calibration_file_sha256": "d981575abb49fae2a31b12fa33034ddba514751f676bbf0a3687a10b142443ba",
    "model_sha256": "75a3ed6e148743ba3e7720927dd7b0b064961a5d76405df1fde671a8206baa27",
    "calibration_sha256": "fdab55982115656ccad20075d1e491ac76d4368f64c379105f114dd92d203160"
  },
  "budget": {
    "amount": "50000000",
    "currency": "SOURCE_UNSPECIFIED",
    "amount_unit": "0.01",
    "input_unit": "minor"
  }
}
```

예시는 공식 예산 50,000,000 minor, 원천 표시 단위 500,000이다. 내부 cost와 budget은 Decimal minor 단위로 처리한다. 팀 UI가 major 단위를 사용하기로 정하면 호출 경계에서만 환산한다. Simulator 통화는 `SOURCE_UNSPECIFIED`로 기록한다.

### 승인 모델 선언 예시

`planning.json`의 입력 경로는 이 설정 파일 기준이다. 아래 `models.json`의 모델·코호트 경로는 **선언 파일 기준**, CLV의 `files` 키만 **CLV 디렉터리 기준**이다. 예시의 `<...>`를 실제 승인 값으로 교체한다. CLV `files`에는 `model_card.json`과 카드의 `files_sha256` 전체를 넣는다. 아래는 카드가 baseline과 mean gross만 포함한 예시다.

```json
{
  "schema_version": 1,
  "models": {
    "retention": {
      "path": "retention/bundle.joblib",
      "sha256": "<bundle SHA-256>",
      "version": "<Retention bundle model_version>",
      "policy_condition": "observed_experiment_mix",
      "sources": ["training"]
    },
    "uplift": {
      "path": "uplift/hlearner.pkl",
      "sha256": "<H-learner file SHA-256>",
      "version": "kit36-purchase28d:<first 16 hex digits of the file SHA-256>",
      "learner": "H-learner",
      "feature_set": "kit36",
      "sources": ["training"]
    },
    "clv": {
      "path": "clv",
      "version": "<CLV model version from card>",
      "gross_4w_version": "<selected 4-week model version from card>",
      "sources": ["training"],
      "files": {
        "model_card.json": "<SHA-256>",
        "registry.json": "<SHA-256>",
        "splits.csv": "<SHA-256>",
        "models/baseline.json": "<SHA-256>",
        "models/mean_gross_4w.json": "<SHA-256>"
      }
    }
  },
  "protected_cohorts": {
    "training": {
      "raw_manifest": {"path": "sources/train/raw.manifest.json", "sha256": "<SHA-256>"},
      "feature_store": {"path": "sources/train/feature_store.parquet", "sha256": "<SHA-256>"}
    },
    "evaluation": {
      "raw_manifest": {"path": "sources/eval/raw.manifest.json", "sha256": "<SHA-256>"},
      "feature_store": {"path": "sources/eval/feature_store.parquet", "sha256": "<SHA-256>"}
    }
  }
}
```

`protected_cohorts`에는 배포 승인자가 확인한 **학습, 선택, 개발, 평가에 사용된 모든 코호트**를 등록한다. 예시는 세 모델이 하나의 학습 데이터셋을 공유하는 경우다. 모델별 실제 출처가 다르면 각각 별도 키로 등록하고 `sources`에 연결한다. 풀링한 Retention은 모든 학습 원천을 선언한다. Uplift와 CLV의 현재 API는 각각 단일 학습 dataset의 출처를 제공한다. 전체 Feature 명부의 고객 ID·dataset ID·raw SHA와 raw manifest의 행 수를 대조한다. 신고되지 않은 훈련·평가 이력까지 자동으로 찾을 수는 없다.

Uplift의 version에는 학습 CSV의 공통 버전 대신 공개 predict_for_strategy()가 반환한 prediction metadata의 model_version을 넣는다. `weekly-plan`은 선언에 적힌 Uplift 파일 SHA-256을 `model_file_sha256`으로 API에 넘기고, API는 그 값의 앞 16자리로 버전을 만든다(`<feature_set>-purchase28d:<SHA-256 앞 16자리>`). 같은 파일이면 어느 프로세스에서 읽어도 버전이 같으므로, 모델 배포자는 승인된 학습 외 데이터로 같은 SHA-256을 주고 공개 Uplift API를 한 번 호출해 얻은 버전을 선언에 고정한다(`src/model_versions.py`). 번들을 읽는 순서는 버전에 영향을 주지 않는다. 파일 SHA와 API 버전을 모두 검증한다. `model_file_sha256` 없이 부르면 API는 이전 방식(모델을 다시 직렬화한 값의 해시)으로 버전을 만든다. 이 값은 같은 파일에서도 프로세스에 따라 달라질 수 있으며, 공식 버전을 고정한 `weekly-v2`만 이 방식을 그대로 쓴다. 범용 경로는 `kit36`과 `shopping-funnel-v2`를 지원한다. KIT36은 공식 학습기가 기록한 Weekly 계약 전체와 순서가 있는 36개 입력 목록, fitted H-learner 트리의 입력 폭을 검증한다. 명시적 `uplift_feature_set` 키가 없는 KIT36 계약도 이 검증을 모두 통과해야 한다. Shopping Funnel V2는 명시적 Feature set과 순서가 있는 41개 입력을 검증한다. 런타임은 선언 SHA로 확인한 번들을 공식 Uplift API에 넘기고, 반환한 버전·Feature 계약·학습 명부와 원장 검증 결과를 다시 대조한다.

Retention·Uplift 직렬화 파일은 외부 선언과 파일 지문 검증을 통과한 후에만 읽는다. Retention 번들 학습 provenance, H-learner 종류·fitted Feature 계약·추론 버전, CLV 카드·registry·파일·출처를 대조한다. CLV는 `control_no_coupon` 및 `gross_4w.status=trained`가 필요하다. 팀 래퍼 `src/main.py --mode clv`는 `--require-gross-4w`를 전달하지 않는다. 4주 모델 생성이 필수인 배포 준비에서는 기존 CLV CLI를 직접 호출하고 생성된 카드의 4주 모델 상태를 확인한다. 운영은 `require_gross_4w=True`로 추론한다.

### 팀 설정으로 신규 모델 학습

`training-config.yaml`은 공용 `config/config.yaml`의 실행용 사본이다. `data.dataset_dir`와 `data.feature_dir`에 학습 게시본 경로를 넣고 팀 설정의 4주 방문 타깃과 CLV 통제군 조건을 유지한다.

```bash
python -m retention train --config training-config.yaml --output retention/artifacts/RUN_ID
python -m uplift.train --config training-config.yaml --learner hlearner \
  --feature-set shopping-funnel-v2 --out models/uplift/RUN_ID
python -m clv train --config training-config.yaml --require-gross-4w --output models/clv/RUN_ID
```

4주 조건부 총구매액 학습에는 CLV 분할에서 구매한 학습 고객 20명과 검증 고객 2명 이상이 필요하다. 승인자는 모델 파일을 고정하고 Retention의 `run_status.json`, Uplift 공개 추론 API 메타데이터, CLV 카드와 registry, 학습 및 선택 자료의 전체 출처를 대조한 뒤 선언을 작성한다.

### KIT36과 XGBoost CLV를 고정하는 팀 설정

공식 V2의 Uplift·CLV 모델 계열로 신규 학습할 때 공용 설정의 실행용 사본에 다음 값을 적용한다. Retention은 기존 자동 선택을 사용한다.

```yaml
uplift:
  feature_set: kit36
clv:
  population_policy: control_no_coupon
  feature_set: extended
  final_model: xgboost_two_part
  gross_4w_final_model: xgboost_gross_4w
```

위 학습 명령에서 Uplift는 `--feature-set kit36 --learner hlearner`, CLV는 `--require-gross-4w`를 사용한다. 선언의 Uplift `feature_set`은 `kit36`으로 적고 공개 API가 반환한 `kit36-purchase28d:<파일 SHA-256 앞 16자리>` 버전을 고정한다. CLV는 지정한 두 모델이 카드와 registry에 기본 모델로 기록됐는지 확인한다. 기존 카드나 registry를 직접 바꾸지 않는다. CLV에 `auto`를 사용하는 번들과 Shopping Funnel V2 경로도 지원한다.

## 계획 코호트와 동결 아티팩트

- 팀이 승인한 seed·접두어·시작 시각을 먼저 선택한다. 서울 월요일 자정 시작, 104주, 52주 시점 cutoff, schema 6과 `none` 배정이 필요하다. 계획 원장·Feature는 같은 출처이며 전체 명부를 대조한다. 선언한 보호 자료와 dataset ID·raw SHA·seed·고객 ID가 겹치면 거부하며, 계획 cutoff는 모델 학습·선택 자료의 마지막 관측 시각과 비용 동결 시각 **2025-12-29 00:00 KST** 이후 또는 같아야 한다. `monitor` 기본 출력은 날짜와 쿠폰 모드를 그대로 상속하므로 자동 승인 대상이 아니다.
- 별도 생성이 승인됐을 때의 팀 실행 예시는 아래와 같다. `PLAN_CONFIG`는 승인된 시작 시각이 적용된 Simulator 설정 사본이다. `SIMULATOR_ASSETS`는 번들 자산 디렉터리이며 기본 예시는 `simulator/src/simulate/v4/config`다.

```bash
export PYTHONPATH=simulator/src:.
python -m cli v4 generate --config "$PLAN_CONFIG" --assets-root "$SIMULATOR_ASSETS" --weeks 104 --mode full \
  --n-customers "$APPROVED_N" --seed "$APPROVED_SEED" --customer-id-prefix "$APPROVED_PREFIX" \
  --coupon-mode none --output cohort/dataset
python -m cli v4 validate --data cohort/dataset/raw.sqlite
python -m cli v4 features --data cohort/dataset --output cohort/features
```

- 독립 실행 검증 예시는 `APPROVED_N=2000`, `APPROVED_SEED=381202`, `APPROVED_PREFIX=WK38-E2E-PLAN`, 시작일 2026-01-05 00:00 KST다. 별도 신규 계획에는 승인된 미사용 seed와 접두어를 사용한다.
- 실행기가 읽기 전용 SQLite에서 cutoff 전 최근 28일 세션과 최소 이력, 과거 쿠폰 발송 및 사용 내역을 준비한다. 미래 Outcome을 정책에 연결하지 않는다. `none`은 이력표를 빈 것으로 가정하는 설정이 아니다. metadata에는 실제 조회한 표의 정규화 CSV SHA-256, 행 수, `HistoryContext`와 원장·Feature manifest 해시가 남는다.
- P0와 비용 파일은 [저장소 동결 아티팩트](artifacts/readme.md)에서 제공한다. 위 경로는 설정 JSON이 저장소 루트에 있을 때의 예시다. 다른 위치에서는 설정 파일을 기준으로 상대 경로를 조정한다. 원본 바이트와 [SHA-256 목록](artifacts/SHA256SUMS)을 유지한다. 비용 모델의 고객 명부는 Simulator 가상 식별자다.

## 출력, 종료 코드 및 통합

| 대상 | 계약 |
| --- | --- |
| `segments_6plus.csv` | 기존 `export_segments()`의 고객별 12개 정책 세그먼트와 `priority_score`·`priority_rank`, 원천 키 및 예측 필드. 채점 대상 행만 포함한다. `segments_6plus_summary.csv` 등 동반 파일은 기존 export 형식이다. 모델 제외는 `availability.csv`에서 조회한다. |
| `customers.csv`, `segment_summary.csv` | 기존 6개 업무 분류와 결과. `policy_segment_summary.csv`는 12개 정책 세그먼트 집계다. |
| `budget_summary.json`, `budget_what_if.csv` | 기본과 100% 계획은 같은 결과다. 50%·100%·200%는 같은 예측과 비용표를 사용한다. 미승인 시나리오는 보류 상태가 남는다. 예상 ROI는 예상 순가치 ÷ 예상 비용이며, 실현 ROI는 산출하지 않는다. |
| `decision_audit.csv`, `availability.csv`, `metadata.json`, `manifest.json` | 감사·가용성·신규 모델 버전/지문·출처와 파일별 SHA. `manifest.status=complete`는 게시 완료 상태다. |

- **0** 승인. 선정 0명도 가능하며 `accepted_for_planning=true`로 판별한다.
- **1** 입력·아티팩트 오류. CLI는 `status=input_error`를 JSON으로 출력하며 상세 오류는 stderr에 기록한다.
- **2** 계획 보류. `accepted_for_planning=false`와 결과 manifest가 있는지 확인한다. argparse 인자 오류도 2를 반환하지만 계획 결과 JSON과 manifest가 없다.

통합 담당자가 팀 YAML에 연결할 값의 예시는 다음과 같다. 현재 팀 YAML과 `src/main.py`는 이 섹션을 읽지 않는다.

```yaml
final_strategy:
  planning_config: planning.json
  output_root: results/strategy
  budget_input_unit: minor
```

`src/main.py --mode optimize`에서 저장소 루트를 작업 디렉터리로 설정해 아래와 같은 인자 목록으로 서브프로세스를 실행한다. `planning_config`는 위 YAML에 연결하고 `run_directory`는 `output_root` 아래에 생성할 새 경로다. 승인 SHA는 운영자의 배포 설정 또는 CI 파라미터처럼 독립된 경로에서 전달한다.

```python
[
    sys.executable, "-m", "final_strategy", "weekly-plan",
    "--config", str(planning_config),
    "--model-declaration-sha256", approved_model_declaration_sha256,
    "--output", str(run_directory),
]
```

종료 코드, 계획 승인 상태와 manifest의 파일별 SHA를 확인한 뒤 검증된 `segments_6plus.csv` 및 예산·감사 파일을 팀 `results/` 계약에 게시한다. Docker는 팀 모델과 선언을 `./approved-model-release:/app/releases:ro` 같은 방식으로 연결한다. 저장소에 포함된 동결 정책·비용은 Docker 이미지의 `/app/final_strategy/artifacts`를 사용한다. 실행 설정과 코호트는 각각 ./planning.json:/app/planning.json:ro, ./cohort:/app/cohort:ro에 연결하면 위 예시 상대 경로가 그대로 동작한다.

Final Strategy는 새 출력 경로에만 쓴다. 팀 `--resume`은 설정·모델 선언·데이터 지문 및 완료 manifest가 일치하는 경우에만 재사용한다. 팀 `--overwrite`는 공식 산출물이나 입력에 손대지 않고 새 실행 폴더를 생성해 게시 포인터를 갱신한다.

CLI의 동작과 실제 학습 모델을 사용하는 전체 실행 실적은 별도 증거다. 배포 전 팀의 신규 번들과 별도 계획 원장으로 전체 추론·계획·게시를 한 번 검증한다. [Dashboard 화면 계약](dashboard_handoff/GUIDE.md) · [출력 필드 설명](dashboard_handoff/SCHEMA.md)

## 독립 통합 검증 기록

2026-12-08에 누적 PR #38 `9bae3f238398dc0f8256ee2a04e56fee676a116a`의 격리 환경과 Python 3.12.3에서 신규 학습 모델을 검증했다. 학습은 2,000명·Seed `381201`·`auto`, 계획은 별도 2,000명·Seed `381202`·`none`이었다. 학습 자료 관측은 2025-12-29 00:00 KST에 종료됐고 계획 cutoff는 2027-01-04 00:00 KST였다. 4주 모델에 사용 가능한 구매 고객은 학습 47명, 검증 14명이었다.

계획 CLI는 1분 41.87초에 종료 코드 0을 반환했다. 기본 공식 예산은 55,204.760000 minor, 계획 한도는 30,362.618000 minor였다. 세 What-if 모두 기존 MILP 수치 승인 기준을 충족했고 100% 결과는 기본 계획과 일치했다. 선택 인원은 50% 133명, 100% 265명, 200% 525명이었다. 2,000명 모두 채점됐으며 12개 정책 세그먼트, 6개 업무 그룹과 33개 출력 파일의 지문을 확인했다. 이 수치는 로컬 통합 테스트 결과이며 팀 배포 모델 승인이나 실현 경제적 성과를 나타내지 않는다.

팀 연동 시 `--mode optimize`에서 위 CLI를 호출하고, 종료 코드 0과 완료 manifest를 확인한 뒤 `segments_6plus.csv`와 필요한 요약 파일을 게시한다. 팀 PR에서 Dashboard 인계 가이드가 달라지면 최종 파일 기준으로 `FILES.md`의 크기와 `SHA256SUMS`를 다시 대조한다. [팀 진입점 PR #37](https://github.com/HansDavidKim/CSE4187/pull/37) · [Dashboard 인계 PR #35](https://github.com/HansDavidKim/CSE4187/pull/35)

### KIT36·XGBoost 구성 추가 검증

같은 학습·계획 원장과 기존 자동 선택 Retention을 사용해 KIT36 H-learner 및 지정한 XGBoost CLV 번들을 검증했다. CLI는 2분 0.71초에 종료 코드 0을 반환했다. 세 What-if 모두 `optimal_numeric`, Gap 0이었고 Decimal 비용이 계획 한도를 지켰다. 선택 인원은 50% 111명, 100% 218명, 200% 435명이었다. 4주 조건부 구매액의 2,000행 중 고유값은 1,332개였다. Shopping Funnel V2와 Mean 번들도 변경된 로더에서 재실행했고 이전 결정 지문과 What-if가 일치했다.

| 예산 | Shopping Funnel V2 + Mean 예상 순가치 | KIT36 + XGBoost 예상 순가치 |
| --- | ---: | ---: |
| 50% | 118774.07 | 149563.12 |
| 100% | 216173.14 | 248473.11 |
| 200% | 389622.55 | 400010.07 |

표의 단위는 `minor`다. 두 계획은 동일한 독립 2,000명 계획 코호트에 서로 다른 예측값을 적용한 통합 검증이다. Uplift 입력과 4주 구매액 모델이 동시에 달라, 이 차이로 개별 모델의 우월성이나 실현 경제적 성과를 판단할 수 없다. 공식 V2의 50,000명 A/B 결과는 기존 별도 실험 기록에 있다.
