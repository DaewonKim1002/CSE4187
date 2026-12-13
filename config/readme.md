# 설정

설정 파일은 [config.yaml](config.yaml) 하나다. 통합 진입점 [src/main.py](../src/main.py)가 이 파일을 읽어 각 모듈을 실행하고,
Uplift, Retention, CLV도 같은 파일을 `--config config/config.yaml`로 읽는다.
명령은 저장소 루트에서 실행하고, 파일 안의 경로도 저장소 루트 기준이다.

```bash
python src/main.py --mode all          # simulate, train, uplift, clv, monitor, optimize를 순서대로. 기본 설정 파일이 config/config.yaml이다

python -m uplift.train    --config config/config.yaml
python -m retention train --config config/config.yaml
python -m clv run         --config config/config.yaml
```

## 섹션

| 섹션 | 읽는 모듈 | 내용 |
| --- | --- | --- |
| `data` | `src/main.py`, Uplift, Retention, CLV | 시뮬레이터 실행 하나의 출력 위치. `dataset_dir`(`raw.sqlite`가 있는 폴더)와 `feature_dir`(Feature Store, 주간 패널). `--mode simulate`가 여기에 쓴다 |
| `simulator` | `src/main.py --mode simulate` | 데이터 생성 조건. 시뮬레이터 기본 설정 파일(`config`), 규모 표기(`mode`), 고객 수(`customers`), 주 수(`weeks`), 생성 seed(`seed`), 쿠폰 배정 방식(`coupon_mode`) |
| `monitor` | `src/main.py --mode monitor` | Retention 모델을 평가할 독립 실행. 생성 seed(`seed`), 고객 수(`customers`), 데이터 위치(`dataset_dir`, `feature_dir`), `retention evaluate`의 출력 폴더(`output_dir`). 나머지 생성 조건은 `simulator`와 같다 |
| `optimize` | `src/main.py --mode optimize` | 최종 전략 계획. 계획 코호트의 생성 seed(`seed`), 고객 수(`customers`), 고객 ID 접두어(`customer_id_prefix`), 생성 시작 시각(`start_at`, 서울 월요일 0시), 데이터 위치(`dataset_dir`, `feature_dir`)와 예산(고객 1명당 `budget_per_customer`, 총예산 `budget`). 나머지 생성 조건은 `simulator`와 같고 쿠폰은 보내지 않는다(`none`) |
| `outputs` | `src/main.py` | 모듈의 결과를 모으는 폴더. `models_dir`(`models/<모듈>/<모델 버전>/`)와 `results_dir`(예측 CSV, 지표, 그림) |
| `uplift` | `uplift.train` | 피처 묶음, 분할 seed와 평가 비율, 출력 폴더, base model과 H-learner 하이퍼파라미터 |
| `retention` | `retention train`, `retention experiment` | 타깃과 정책 조건, 보정, 모니터링 임계값, 탐색 횟수와 신경망 크기, 출력 폴더 |
| `clv` | `clv train`, `clv run` | 학습 모집단, 피처 묶음, 분할 비율, BG/NBD와 XGBoost 설정, 모델 선택 규칙 |
| `dashboard` | `src/dashboard_data.py`, `dashboard/app.py` | 대시보드 데이터 폴더(`data_dir`)와 받을 Release 주소(`release_url`), 화면 설정(이탈 분포 구간 폭 `churn_bin_width`, 4분면 분포의 칸 크기 `quadrant_grid_step`와 축 끝 `quadrant_grid_limit`, CLV 상위 비율 `clv_top_fraction`). 모르는 항목이나 0~1 밖의 값이 있으면 멈추고 `--data-dir`, `--release-url`이 우선한다. 고위험 기준·예비비·금액 단위·검정력 설계 같은 실험 조건은 Release 파일에서 읽는다 |

- 모든 모듈이 `data`의 같은 실행을 읽는다. 시뮬레이터로 만든 데이터를 `data/dataset`, `data/features`에 두거나 두 경로를
  바꾼다.
- `uplift`, `clv` 섹션의 값은 코드 기본값과 같다(테스트가 확인한다). 예외는 CLV의 `final_model: xgboost_two_part`와
  `gross_4w_final_model: xgboost_gross_4w`다. 최종 전략의 계획이 쓰는 모델 계열로 고정했다(코드 기본값은 둘 다 `auto`).
  두 모델은 학습 분할에 구매 고객이 20명 이상 있어야 학습되므로, 고객이 수백 명인 실행은 둘 다 `auto`로 둔다.
  `gross_4w_final_model`이 `auto`가 아니면 `src/main.py`가 `clv run`에 `--require-gross-4w`를 붙여, 4주 모델을 학습하지
  못한 CLV는 아무것도 저장하지 않고 멈춘다. `clv/tests/test_shared_config.py`는 이 두 값만 코드 기본값과 다른 것을
  확인한다. `retention` 섹션은 기존 `retention/config.yaml`의 값이다. 값을 바꾸면 그 모듈의 다음 학습부터 적용된다.
- 각 모듈은 `data`와 자기 섹션만 읽는다. Uplift와 CLV는 자기 섹션에 모르는 항목이 있으면 멈춘다. `src/main.py`도 `simulator`,
  `monitor`, `optimize`, `outputs`에 모르는 항목이나 값이 빈 항목(`null`)이 있으면 멈춘다. 기본값을 쓰려면 항목을 지운다.
- 예산은 시뮬레이터 금액의 최소 단위(minor, 단위 0.01, 통화 `SOURCE_UNSPECIFIED`)다. 총예산은 `--budget` >
  `optimize.budget`(총예산) > `optimize.budget_per_customer` x `optimize.customers` 순서로 정하고, 곱은 반올림하지 않는다.
  공용 설정은 `budget_per_customer: "27.60238"`(최종 전략이 Weekly V2에서 확인한 고객 1명당 예산)만 적어, 계획 코호트
  10,000명의 총예산은 276023.8(표시 단위 2,760.238)이다. 고객 수를 바꾸면 총예산도 같은 비율로 바뀐다(2,000명이면
  55204.76). `optimize.budget`은 주석으로만 보여 준다. 두 항목 모두 따옴표로 감싼 숫자나 정수로 적는다. 따옴표 없는
  소수(`27.60238`)는 YAML이 부동소수점으로 읽으므로 받지 않는다. 두 항목이 모두 없고 `--budget`도 없으면 `--mode all`은
  `optimize`를 빼고 다섯 단계만 실행한다. 코드 기본값이 없는 항목은 이 둘이다.
- `optimize.seed`는 `simulator.seed`, `monitor.seed`와 달라야 한다. 기본값 49는 Retention의 기존 대표 모델이 학습(42, 44,
  45, 47, 48)과 독립 평가(43, 46)에 쓴 seed를 피한 값이다([retention/readme.md](../retention/readme.md)). 계획 기준
  시점(`start_at`의 52주 뒤)은 학습 데이터의 관측 종료 시각과 최종 전략의 비용 동결 시각(2025-12-29 서울 0시)보다 앞서면 안 된다.
- `optimize.customers`의 기본값은 10,000명이다. weekly-plan은 계획 코호트 전체를 MILP 하나로 시간 제한(예산 시나리오당
  120초) 안에 풀어야 계획을 승인하는데, 최종 전략이 확인한 크기가 10,000명이다. 더 크면 계획이 보류될 수 있다
  ([실행 가이드](../docs/run_guide.md#최종-전략-계획optimize)).
- `simulator`의 기본값은 팀 표준 실행(20,000명, 104주, seed 42, `coupon_mode: auto`)이다. `coupon_mode`는 `auto`(1:1 무작위 배정),
  `none`(미발송), `assign`(일부 고객에게 배정)이다. `assign`이면 `coupon_ratio`(배정 비율)를 함께 적고, 필요하면
  `coupon_assignment_seed`를 적는다. Uplift는 배정군과 미배정군이 모두 있어야 학습한다.
- `src/main.py`는 `retention.output_dir`, `uplift.output_dir`도 읽는다. 모듈이 거기에 쓴 결과를 `outputs`의 두 폴더로 복사한다.
  CLV는 `<results_dir>/clv`에 학습하고 `<results_dir>/clv_predictions.csv`를 쓴다. 단계마다 무엇으로 만들었는지는
  `<results_dir>/pipeline_state.json`에 적는다([실행 가이드](../docs/run_guide.md#실행)).
- `src/main.py`의 `train`과 `monitor`는 `retention` 섹션, `clv`는 `clv` 섹션이 있어야 실행한다. 없으면 아무것도 실행하기 전에
  멈춘다(Retention과 CLV는 자기 섹션이 없으면 파일 전체를 자기 설정으로 읽는다). `uplift` 섹션이 없으면 Uplift는 코드 기본값으로
  실행한다.
- `src/main.py`가 쓰는 폴더(`data`의 두 폴더, `monitor`의 세 폴더, `optimize`의 두 폴더, `retention.output_dir`, `uplift.output_dir`, `outputs`의 두 폴더)는
  서로 같거나 한 폴더가 다른 폴더 안에 있으면 안 되고, 저장소 루트나 소스 폴더(`src`, `config`, 모듈 폴더 등)와 그 상위 폴더도 안
  된다. `retention.output_dir`와 `monitor.output_dir`는 `retention/` 안이어야 한다. `--dry-run`도 이 배치를 확인한다.

## 우선순위

명령행 인자 > `config.yaml` > 코드 기본값 순이다.

- Uplift와 CLV는 `--config` 없이 실행하면 지금까지처럼 명령행 인자와 코드 기본값만 쓴다. Retention은 `--config`가 필수다.
- 명령행에 준 값은 설정 파일보다 우선한다. 예: `python -m uplift.train --config config/config.yaml --seed 7`,
  `python -m retention train --config config/config.yaml --output retention/artifacts/run_002`
- Uplift와 CLV는 `data`의 두 경로를 한 쌍으로 써서, 피처 경로(`--data`, `--weekly`)를 명령행에 주면 원장은 `--ledger`로만
  받고 `data.feature_dir`를 쓰면 원장도 `--ledger`가 없을 때 `data.dataset_dir`를 쓴다.
- Retention은 `retention` 섹션에 `input_dir`, `feature_dir`를 적으면 `data` 대신 그 값을 쓴다.
- CLV의 출력 위치는 `--output`, `--predictions`로 준다(기본 `results/clv`, `results/clv_predictions.csv`).
- `src/main.py`는 `--customers`, `--seed`(`simulator`), `--models-dir`, `--results-dir`(`outputs`), `--budget`(총예산. `optimize`의 두 예산 항목보다 우선)을
  받는다. 예: `python src/main.py --mode simulate --customers 300`. 모듈 섹션의 값은 파일에서 바꾼다.
- 섹션 없이 한 모듈의 값만 적은 기존 설정 파일(Retention의 평면 YAML, `clv/configs/*.json`)도 그대로 읽는다.

## 이 파일에 없는 설정

| 대상 | 위치 | 이유 |
| --- | --- | --- |
| 시뮬레이터의 모형과 기본 설정 | [simulator/src/simulate/v4/config/population.yaml](../simulator/src/simulate/v4/config/population.yaml)과 같은 폴더의 JSON | 시뮬레이터 패키지에 함께 들어가는 기본 설정과 데이터로 적합한 모형이다. `simulator.config`가 이 파일을 가리킨다. 고객 수, 주 수, seed, 쿠폰 배정처럼 `python -m cli v4 generate`의 인자로 주는 값만 `simulator` 섹션에 있다 |
| 최종 전략 | 실행 선언([docs/final_strategy_run_spec.md](../docs/final_strategy_run_spec.md)), Weekly V2 설정([final_strategy/dashboard_handoff/config.example.json](../final_strategy/dashboard_handoff/config.example.json)), 주간 계획 설정([final_strategy/weekly_plan_handoff.md](../final_strategy/weekly_plan_handoff.md)) | 실행마다 입력 파일의 체크섬과 버전을 고정하는 JSON 선언이다. 정해진 항목만 허용하고 경로를 그 파일 위치 기준으로 읽는다. `--mode optimize`는 `optimize` 섹션과 학습한 모델로 주간 계획 설정(`<results_dir>/strategy/planning.json`)과 모델 선언을 실행마다 새로 쓴다 |
| 기간 계약(입력 13주, 예측 52주·4주·28일) | 각 모듈의 코드 상수 | 모듈 사이에 합의해 고정한 값이다. 설정으로 바꾸는 값이 아니다 |
| CLV 비교 실험용 설정 | [clv/configs/](../clv/configs) | 기본 17개 피처, 배정군 혼합 등 한 항목만 바꾸는 미리 만든 파일 |
