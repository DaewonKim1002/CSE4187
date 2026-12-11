### 규칙
- 각자의 기능은 feat/기능명 브랜치에서 개발
    - 고장은 fix/기능명
- conflict 없을 시 메인에 병합알아서. conflict 나면 카톡방에 보고
- 웬만하면 자신의 디렉토리에서 작업. 
- docs, common은 필요하다 싶으면 추가 가능.
- 라이브러리는 루트 `requirements.txt`에만 추가하고, 확인한 버전을 `requirements-lock.txt`에 적는다. 모듈 폴더에 requirements 파일을 따로 두지 않는다.
- 설정값(경로, 하이퍼파라미터, 임계값)은 `config/config.yaml`의 자기 섹션에만 추가한다.

### 빠른 시작

처음 받았으면 이 순서대로 하면 된다. Python 3.12가 필요하다. Docker가 있으면 1, 2 대신 `docker-compose up` 한 줄로 된다([Docker](#docker)).

**1. 설치**([설치](#설치))

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt -c requirements-lock.txt
```

**2. 실행**: 데이터 생성 → 모델 3개 학습 → 모니터링 → 예산 계획

기본 설정은 팀 표준 크기(학습 고객 20,000명)라서 **몇 시간** 걸린다. 연결만 빨리 확인하려면 먼저 [작게 실행하기](#작게-실행하기)를 본다.

```bash
python src/main.py --mode all
```

결과는 `results/`, 학습한 모델은 `models/`에 모인다([결과 파일](#결과-파일)).

### 설치

Python 3.12에서 저장소 루트에 가상환경을 만들고 아래 명령으로 설치한다. 시뮬레이터, Uplift, Retention, CLV, 최종 전략이 모두 이 환경 하나를 쓴다. CI도 같은 명령으로 설치한다.

```bash
python -m venv .venv
. .venv/bin/activate          # Windows: .venv\Scripts\activate
python -m pip install -r requirements.txt -c requirements-lock.txt
```

| 파일 | 내용 |
| --- | --- |
| [requirements.txt](requirements.txt) | 프로젝트가 직접 쓰는 라이브러리. 라이브러리는 여기에만 추가한다 |
| [requirements-lock.txt](requirements-lock.txt) | 확인한 정확한 버전. Retention, Uplift, CLV, 최종 전략을 함께 실행해 확인한 환경(Ubuntu 22.04 WSL2, Python 3.12.3)의 버전에, 시뮬레이터 패키지와 pytest가 더 설치하는 패키지를 더했다. `-c`로 주면 이 버전으로 설치된다 |

- PyTorch는 CPU 버전으로 설치된다. 설치 주소가 `requirements.txt`에 들어 있어서 옵션을 따로 붙이지 않는다.
- 최종 전략의 선택 기능인 HiGHS backend만 [final_strategy/requirements-highspy.txt](final_strategy/requirements-highspy.txt)로 따로 설치한다.

### 설정

실행 설정은 [config/config.yaml](config/config.yaml) 한 파일에 모여 있다. 값을 바꾸려면 이 파일만 고친다.

| 섹션 | 내용 |
| --- | --- |
| `data` | 학습 데이터 위치. 세 모델이 같은 데이터를 읽는다 |
| `simulator` | 학습 데이터 생성 조건(고객 수, 주 수, seed, 쿠폰 배정) |
| `monitor` | 모니터링용 데이터(학습에 쓰지 않은 고객)와 평가 결과 위치 |
| `optimize` | 예산 계획용 고객 데이터와 예산 |
| `outputs` | 결과를 모을 폴더(`models/`, `results/`) |
| `uplift`, `retention`, `clv` | 각 모델의 학습 설정 |

- 명령행 옵션(`--customers` 등)을 주면 파일 값보다 우선한다.
- 파일 안의 경로는 저장소 루트 기준이다.
- 항목별 설명과 최종 전략의 설정 위치는 [config/readme.md](config/readme.md)에 있다.

모듈을 따로 실행할 때도 같은 파일을 넘긴다.

```bash
python -m uplift.train    --config config/config.yaml
python -m retention train --config config/config.yaml
python -m clv run         --config config/config.yaml
```

### 실행

[src/main.py](src/main.py)가 설정 파일을 읽어 각 모듈의 명령을 차례로 실행하고, 결과를 `models/`와 `results/`에 모은다.

```bash
python src/main.py --mode all         # 아래 여섯 단계를 순서대로
python src/main.py --mode simulate    # 1. 시뮬레이터 데이터 생성, 검증, 피처
python src/main.py --mode train       # 2. Retention(이탈 예측) 학습
python src/main.py --mode uplift      # 3. Uplift 학습과 4분면 분류
python src/main.py --mode clv         # 4. CLV 학습, 평가, 예측
python src/main.py --mode monitor     # 5. 학습에 쓰지 않은 데이터로 Retention 평가, 분포 변화(PSI/KS) 점검
python src/main.py --mode optimize    # 6. 학습한 세 모델로 최종 전략의 예산 계획
```

`all`은 설정에 예산이 없고 `--budget`도 주지 않으면 6단계를 빼고 다섯 단계만 실행한 뒤, 예산 계획을 실행하지 않았다고 한 줄로 알린다.

#### 결과 파일

| 모드 | 주요 결과 |
| --- | --- |
| `simulate` | `data/dataset/`, `data/features/` |
| `train` | `results/retention_metrics.json`(모델별 ROC-AUC), `results/shap_summary.png` |
| `uplift` | `results/uplift_predictions.csv`(고객별 uplift 점수와 4분면) |
| `clv` | `results/clv_predictions.csv`(고객별 CLV와 상위 20% 표시) |
| `monitor` | `results/monitoring_report.json`(피처별 PSI·KS와 임계값 초과 알림) |
| `optimize` | `results/segments_6plus.csv`(고객별 세그먼트와 우선순위), `results/strategy_budget_summary.json`(발송 수, 예상 비용, 예상 ROI) |

모델은 `models/<모듈>/<모델 버전>/`에 저장된다. `models/`와 `results/`에는 마지막 실행의 결과만 남는다. `data/`, `models/`, `results/`는 Git에 올리지 않는다.

<details>
<summary>모드별 전체 결과 파일</summary>

모드 이름 뒤 괄호는 그 모드가 실행하는 모듈 명령이다.

- `simulate`(`python -m cli v4 generate`, `validate`, `features`): `data/dataset/`, `data/features/`
- `train`(`python -m retention train`)
  - `models/retention/<버전>/`: `bundle.joblib`, `run_status.json`
  - `results/`: `retention_metrics.json`(모델별 ROC-AUC), `retention_comparison.md`, `shap_summary.png`, `shap_importance.csv`
- `uplift`(`python -m uplift.train`)
  - `models/uplift/<버전>/`: T/X/H 모델
  - `results/`: `uplift_predictions.csv`(고객·모델별 `p0`, `p1`, `uplift_score`, 4분면 `segment`), `uplift_evaluation.csv`, `uplift_qini_curve.csv`, `uplift_qini_decile_curve.csv`
- `clv`(`python -m clv run`)
  - `models/clv/<버전>/`: 번들
  - `results/`: `clv_predictions.csv`(고객별 CLV와 상위 20% 표시), `clv/`(CLV 작업 폴더. 평가 리포트는 `reports/`)
- `monitor`(다른 seed로 `python -m cli v4 generate`, `validate`, `features`, 이어서 `python -m retention evaluate`)
  - `data/monitor/`
  - `results/`: `monitoring_report.json`(피처별 PSI·KS와 임계값 초과 알림), `retention_independent_evaluation.json`, `ab_test_report.json`, `ab_test_report.md`
- `optimize`(계획용 고객으로 `python -m cli v4 generate`, `validate`, `features`, 이어서 `python src/model_versions.py`, `python -m final_strategy weekly-plan`)
  - `data/plan/`
  - `results/strategy/`: 계획 입력(`planning.json`, `model_declaration.json`)과 weekly-plan의 결과 폴더 `weekly_plan/`
  - `results/segments_6plus.csv`: 고객별 6+ 세그먼트, `priority_score`, `priority_rank`
  - `results/segments_6plus_summary.csv`: 세그먼트별 고객 수와 우선순위 점수
  - `results/strategy_segment_summary.csv`: 업무 세그먼트별 고객 수와 발송 수
  - `results/strategy_budget_summary.json`: 예산, 계획 한도, 발송 수, 예상 비용, 예상 순가치, 예상 ROI
  - `results/strategy_budget_what_if.csv`: 예산 50%, 100%, 200%일 때의 발송 수와 예상 ROI

실제로 실행할 명령은 `--dry-run`으로 미리 볼 수 있다.

</details>

#### 자주 쓰는 옵션

| 옵션 | 하는 일 |
| --- | --- |
| `--resume` | 끝난 단계는 건너뛰고 나머지만 실행한다. 중간에 멈춘 실행을 이어 갈 때 쓴다 |
| `--overwrite` | 그 모드의 이전 결과를 지우고 다시 만든다 |
| `--dry-run` | 실행하지 않고 설정만 검사한 뒤 실행할 명령과 결과 위치를 보여 준다 |
| `--config <파일>` | 다른 설정 파일을 쓴다 |
| `--customers`, `--seed` | 학습 데이터의 고객 수와 seed(`simulate`, `all`에서만). 모니터링·계획용 데이터와 Retention 탐색은 그대로다 |
| `--budget <총예산>` | 예산 계획의 총예산(minor 단위, `optimize`, `all`에서만). 설정보다 우선한다 |
| `--models-dir`, `--results-dir` | 결과를 모을 폴더를 바꾼다 |

이미 결과가 있으면 아무것도 하지 않고 멈춘다. 이어서 하려면 `--resume`, 새로 만들려면 `--overwrite`를 붙인다(둘을 함께 줄 수는 없다).

#### 작게 실행하기

기본 설정은 데이터를 세 번 만든다(학습 20,000명, 모니터링 10,000명, 계획 10,000명). 데이터를 만드는 데만 4시간 가까이 걸린다. 20,000명에 생성 99분, 검증과 피처 16분이 걸린 [기록](uplift/models/population-104w-n20000-seed42-562b16e/README.md)에서 10,000명을 그 절반으로 잡아 어림한 값이고, 기본 크기로 직접 재지는 않았다. 모델 학습과 계획 시간은 따로 든다. 연결만 빨리 확인하려면 `config/config.yaml`을 복사해 아래처럼 고치고 `--config`로 준다.

1. `simulator.customers`, `monitor.customers`, `optimize.customers`를 줄인다.
2. `clv.final_model`, `clv.gross_4w_final_model`을 `auto`로 바꾼다. 기본으로 고정한 두 모델은 학습 분할에 구매 고객이 20명 이상 있어야 학습돼서, 수백 명이면 CLV가 멈춘다.
3. `optimize.budget_per_customer`를 지운다(`optimize.budget`을 적었다면 그것도). 그러면 `all`은 예산 계획을 빼고 다섯 단계만 실행한다.
4. `retention`의 `trials`, `iterations`, `epochs`, `bootstrap_repeats`를 낮추고 `ablation: false`로 둔다.

```bash
python src/main.py --mode all --config my-config.yaml
```

- 예산 계획까지 확인하려면 2와 3은 하지 말고 세 고객 수를 2,000명 이상으로 둔다. 300명이면 CLV가 4주 구매액 모델을 학습하지 못해서 `optimize`가 할 일을 알려 주고 멈춘다. 2,000명은 예산 계획까지 끝나는 것을 확인한 크기다.
- CI는 이렇게 줄인 설정(300명, Retention 탐색 1회)으로 실행한다([smoke.yml](.github/workflows/smoke.yml)).

<details>
<summary>자세한 동작(필요한 입력, 이어서 실행과 실행 기록 pipeline_state.json, 덮어쓰기, 폴더 규칙, 종료 코드)</summary>

**필요한 입력**

- `train`, `uplift`, `clv`는 `data`에 데이터가 있어야 한다. `simulate`로 만들거나 이미 있는 데이터의 위치를 `data`에 적는다.
- `train`과 `monitor`는 설정 파일에 `retention` 섹션이, `clv`는 `clv` 섹션이 있어야 한다.
- `monitor`는 `train`이 만든 Retention 모델을 학습에 쓰지 않은 새 데이터(`monitor` 섹션: seed 43, 10,000명)로 평가한다. `monitor.seed`는 학습 데이터의 seed와 달라야 한다. 같은 실행에서 데이터를 만들면 `simulator.seed`와, 아니면 `data.dataset_dir`의 `raw.manifest.json`에 적힌 seed와 비교한다.

**이어서 실행(`--resume`)**

- 끝난 단계는 건너뛰고, 끝나지 않은 첫 단계부터 뒤 단계까지 다시 만든다.
- 끝나지 않은 **첫** 단계에서는 다 만든 데이터셋·피처와 학습이 끝난 Retention 작업 폴더(`run_status.json`이 `complete`)를 그대로 쓴다. 데이터셋만 있으면 `validate`와 `features`부터 하고, Retention 학습이 끝났으면 복사만 한다. 그 뒤 단계는 처음부터 다시 만든다.
- Uplift, CLV, Retention 평가는 마지막 파일을 끝까지 썼는지 파일로 알 수 없어서 다시 만든다.
- 끝난 단계를 만든 설정이나 데이터가 지금과 다르면 아무것도 실행하지 않고, 바뀐 단계와 항목(simulator 설정, 학습 데이터 등)을 보여 주고 멈춘다. 그 모드를 `--overwrite`로 다시 만들거나 설정을 되돌린다.
- 비교 기준은 단계가 끝날 때마다 `results/pipeline_state.json`에 적는다.
  - `simulate`: `simulator` 설정
  - `train`, `uplift`, `clv`: 학습 데이터(`raw.manifest.json`의 `database_sha256`)와 `data`, 자기 섹션
  - `monitor`: `monitor` 설정, seed와 고객 수를 뺀 `simulator` 설정, 평가한 Retention 모델 버전
  - `optimize`: [최종 전략 계획](#최종-전략-계획optimize)의 자세한 동작 참고
- 기록이 없는 결과(이 파일이 생기기 전의 결과, 직접 넣은 데이터, 따로 학습한 Retention 결과)는 그대로 쓴다.

**덮어쓰기(`--overwrite`)**

- 그 모드의 이전 결과(모듈의 작업 폴더, `models/<모듈>/`, `results/`의 해당 파일)를 지우고 다시 만든다.
- 이전 결과로 보이지 않는 폴더, 링크, 소스 코드나 `.git`이 있는 폴더는 지우지 않는다.
- 폴더 자체를 지울 수 없는 마운트 지점(Docker의 bind mount)은 안만 비우고 그대로 쓴다.
- 이전 결과를 남기려면 설정의 경로를 바꾼다.

**폴더 규칙**(설정을 읽을 때 확인한다)

- `main.py`가 쓰는 폴더(`data`, `monitor`, `optimize`의 폴더, `retention.output_dir`, `uplift.output_dir`, `outputs`의 두 폴더)는 서로 같거나 한 폴더가 다른 폴더 안에 있으면 안 된다. 저장소 루트, 소스 폴더(`src`, `config`, 모듈 폴더 등)와 그 상위 폴더도 안 된다.
- `retention.output_dir`와 `monitor.output_dir`는 `retention/` 안이어야 한다.
- 모듈은 자기 작업 폴더(`retention.output_dir`, `monitor.output_dir`, `uplift.output_dir`, `results/clv`, `results/strategy`)에 쓰고, `main.py`가 거기서 `models/`와 `results/`로 복사한다.

**잠금 파일**

Retention 학습이 중간에 멈추면 잠금 파일 `<retention.output_dir>.lock`이 남는다. 이 파일이 있으면 `train`은 실행하지 않고 멈춘다. 다른 학습이 실행 중이 아니면 이 파일을 지운다.

**`--dry-run`**

설정(폴더 배치, 모드에 필요한 섹션, monitor와 optimize의 seed, optimize의 예산)만 검사하고 실행할 명령과 결과 위치를 보여 준다. 입력 데이터가 있는지, 이미 결과가 있는지는 확인하지 않는다. weekly-plan 명령의 모델 선언 SHA-256은 실행할 때 정해지므로 `<모델 선언의 SHA-256>`으로 보인다.

**종료 코드**

| 코드 | 뜻 |
| --- | --- |
| 0 | 완료 |
| 1 | `main.py`가 멈춤(설정 오류, 이미 있는 결과, 없는 입력, 설정이 바뀐 결과, `optimize`에 쓸 수 없는 모델) |
| 2 | 명령행 사용 오류(`--resume`과 `--overwrite`를 함께 준 경우, `optimize`와 `all`이 아닌 모드에 준 `--budget` 등) |
| 모듈의 코드 | 모듈 명령이 실패하면 그 명령의 종료 코드로 끝난다. weekly-plan이 계획을 보류하면 2다 |

**모듈을 따로 실행해도 된다**

모듈의 명령은 지금처럼 따로 실행해도 된다. `main.py`는 같은 명령을 `PYTHONPATH`(`simulator/src`와 저장소 루트)만 맞춰 실행하고 파일을 복사하므로 결과가 같다. 모듈 명령이 실패하면 그 명령을 보여 주고 멈춘다.

</details>

#### 최종 전략 계획(`optimize`)

`optimize`는 이 실행이 학습한 세 모델로 [최종 전략](final_strategy/readme.md)의 주간 예산 계획(`python -m final_strategy weekly-plan`, [인계 문서](final_strategy/weekly_plan_handoff.md))을 만든다. 공식 모델과 공식 자료로 하는 실행(`weekly-v2`)과는 다른 명령이다.

먼저 `models/`의 세 모델을 계획에 쓸 수 있는지 확인하고, 아니면 아무것도 만들지 않고 멈춘다. 그다음 순서는 이렇다.

1. 학습과 모니터링에 쓰지 않은 **계획용 고객**을 새로 만든다(`data/plan/`).
2. 세 모델의 버전을 읽어 모델 선언과 계획 입력(`planning.json`)을 `results/strategy/`에 쓴다.
3. weekly-plan을 실행한다. 계획이 승인되면 결과를 `results/`에 복사하고 계획을 한 줄로 요약해 보여 준다.

**기본값**(`config/config.yaml`의 `optimize` 섹션)

| 항목 | 기본값 | 설명 |
| --- | --- | --- |
| `customers` | 10,000 | 계획용 고객 수. 최종 전략이 확인한 크기다 |
| `seed` | 49 | 학습, 모니터링, Retention의 기존 대표 모델이 쓴 seed(42~48)를 피한 값 |
| `start_at` | 2026-01-05 서울 0시 | 계획용 데이터의 생성 시작. 계획 기준 시점은 52주 뒤(2027-01-04)다 |
| `customer_id_prefix` | `PLAN` | 계획용 고객 ID 접두어 |
| `budget_per_customer` | `"27.60238"` | 고객 1명당 예산(최종 전략이 Weekly V2에서 확인한 값). 총예산은 이 값 × `customers`라서 10,000명이면 276,023.8, 2,000명이면 55,204.76이다 |

**예산 정하기**

- 우선순위는 `--budget` > `optimize.budget`(총예산, 설정 파일에 주석 처리된 줄) > `budget_per_customer` × `customers`다. 실행할 때 쓴 총예산과 출처를 한 줄로 보여 준다.
- 금액은 시뮬레이터 금액의 최소 단위(minor, 단위 0.01)다. `--budget 50000000`은 표시 단위로 500,000이다.
- weekly-plan은 예산의 45%를 예비분으로 남기고(최종 전략 코드의 고정값), 나머지 계획 한도 안에서 발송 고객을 고른다.

```bash
python src/main.py --mode optimize --budget 50000000   # 총예산을 직접 줄 때
```

**계획이 보류되면**

weekly-plan은 계획용 고객 전체를 MILP 하나로 풀고, 예산 시나리오마다 120초 안에 최적임을 증명하지 못하면 계획을 보류한다(상태 `limit_feasible`이나 `limit_no_incumbent`, 종료 코드 2). 10,000명은 확인된 크기(MILP 11~20초)지만, 더 큰 코호트는 확인하지 않아 제한 안에 끝나지 않을 수 있다. 이렇게 보류되면 `main.py`가 알려 준다. 그때는 `optimize.customers`를 줄이고 다시 만든다.

```bash
python src/main.py --mode optimize --overwrite
```

보류된 결과는 `results/strategy/weekly_plan/`에만 남고 `results/`에는 복사하지 않는다.

**예산만 바꿔 다시 계획하기**

이미 계획이 있으면 멈춘다. 예산만 바꾸려면 계획 폴더만 지우고 `--resume`으로 실행한다. 계획용 고객(데이터셋, 피처)은 그대로 쓰고 모델 버전 읽기와 계획만 다시 한다.

```bash
rm -rf results/strategy/weekly_plan
python src/main.py --mode optimize --resume --budget <총예산>
```

`--overwrite`를 쓰면 계획용 고객부터 다시 만든다.

**알아 둘 점**

- 계획은 실제 발송을 승인하지 않는다(`dispatch_authorized: false`).
- 모델 선언의 SHA-256은 계획이 어떤 모델 파일을 썼는지 기록할 뿐, 독립된 승인이 아니다. `main.py`가 자기가 학습한 모델로 선언을 쓰고 그 값을 스스로 넘기기 때문이다. 선언을 따로 검토해 승인한 SHA-256으로 계획해야 하면 `python -m final_strategy weekly-plan`을 직접 실행한다(인계 문서의 절차).
- 고객 수를 줄인 실행의 계획(발송 고객, 예상 비용, 예상 ROI)은 단계가 이어지는지 확인한 결과이고 전략 결과가 아니다.

<details>
<summary>자세한 동작</summary>

- **계획용 데이터**: 104주, 쿠폰 미발송으로 만들고, 나머지 생성 조건은 `simulator`와 같다. 시뮬레이터는 시작 시각을 설정 파일에서만 읽으므로 `simulator.config`의 사본(`results/strategy/planning_simulator.yaml`)에 시작 시각만 바꿔 쓴다.
- **멈추는 조건**: 계획 기준 시점이 학습 데이터의 관측 종료 시각(기본 설정으로 2025-12-29)이나 최종 전략의 비용 동결 시각(2025-12-29)보다 앞서면 멈춘다. `optimize.seed`가 학습 데이터의 seed, `monitor.seed`, 이미 있는 monitor 데이터의 seed 중 하나와 같아도 멈춘다.
- **모델 확인**: 아무것도 만들기 전에 `models/`의 Retention 번들(`bundle.joblib`), Uplift H-learner(`hlearner.pkl`), CLV 폴더가 있는지, CLV에 4주 구매액 모델이 학습됐는지(`model_card.json`의 `gross_4w.status: trained`), CLV의 학습 모집단이 `control_no_coupon`인지, 모델 카드가 적은 파일이 모두 있는지 확인한다. 아니면 할 일을 알려 주고 멈춘다.
- **모델 선언**: `src/model_versions.py`가 Retention 번들의 버전을 읽고, 계획용 고객으로 Uplift 공개 API를 모델 파일의 SHA-256과 함께 불러 Uplift의 버전을 읽는다. Uplift 버전은 `hlearner.pkl`의 SHA-256 앞 16자리로 정해지므로(`kit36-purchase28d:<16자리>`) 같은 파일이면 항상 같다. `main.py`는 그 버전과 모델 파일의 SHA-256으로 `results/strategy/model_declaration.json`을 쓰고, 선언의 SHA-256을 weekly-plan에 넘긴다. 보호 코호트(계획용 고객과 겹치면 안 되는 고객)는 학습 데이터와, 있으면 monitor 데이터다. 정책과 비용 모형은 저장소에 고정된 파일(`final_strategy/artifacts/`)을 쓴다.
- **예산 전달**: `planning.json`에는 반올림 없이, 지수 표기 없는 십진수 문자열로 넘긴다(`5e7`은 `50000000`). 통화는 `SOURCE_UNSPECIFIED`다.
- **승인됐을 때 출력**: 계획 요약 한 줄 다음에, 모델 선언은 이 실행이 쓴 것이라 독립된 승인이 아니고 계획이 발송을 승인하지 않는다는 줄을 출력한다.
- **`--resume`**: 승인된 계획이 있으면 건너뛰고, 계획이 없으면 끝난 계획용 데이터(데이터셋, 피처)를 그대로 쓴다. 아래 기록 값이 바뀌었으면 아무것도 바꾸지 않고 멈춘다. 예산은 두 예산 항목이나 `--budget` 중 무엇을 바꿔도 "예산(총액)"으로 알리고, `optimize.customers`를 바꾸면 계획 코호트와 총예산이 함께 바뀌어 둘 다 알린다.
- **기록 값**(`results/pipeline_state.json`): 예산을 뺀 `optimize` 설정, `simulator`의 `config`, `mode`, `weeks`, 실제로 쓴 총예산(설정이나 `--budget`), 세 모델의 버전(Retention 모델 버전, Uplift `hlearner.pkl`의 SHA-256, CLV 모델 버전).

</details>

### Docker

Docker와 Docker Compose가 있으면 [설치](#설치) 없이 저장소 루트에서 한 줄로 전체를 실행한다. 컨테이너 안에서 `python src/main.py --mode all --resume`을 실행하고, 끝나면 종료한다.

```bash
docker-compose up            # Compose v2: docker compose up
docker-compose up --build    # 코드를 바꾼 뒤 이미지를 다시 만들 때
```

- 결과는 컨테이너가 아니라 **저장소 폴더**에 남는다(`data/`, `models/`, `results/`, `retention/artifacts/`, `uplift/artifacts/`). 파일 위치는 [결과 파일](#결과-파일)과 같다.
- 설정은 저장소의 `config/config.yaml`을 그대로 읽는다. 값을 바꿔도 이미지를 다시 만들 필요가 없다. 단, 경로 항목(`data`, `monitor`, `optimize`, `outputs`, `retention.output_dir`, `uplift.output_dir`)은 기본값으로 둔다. 다른 곳을 가리키면 결과가 컨테이너 안에만 남는다.
- 기본 설정은 예산 계획까지 여섯 단계를 실행하고 몇 시간이 걸린다. 빨리 확인하려면 [작게 실행하기](#작게-실행하기)의 1~4를 `config/config.yaml`에 직접 적용한다. Compose는 이 파일만 읽으므로 복사본과 `--config`는 쓰지 않는다.

**다시 실행하기**

- 다시 `docker-compose up`을 하면 끝난 단계는 건너뛰고(`[simulate] 이미 끝나 건너뛴다`) 남은 단계만 실행한다.
- 끝난 단계의 설정이나 학습 데이터가 바뀌었으면 실행하지 않고 바뀐 것을 알려 주며 멈춘다. 고객 수나 모델 설정을 바꿔 다시 만들려면 이렇게 한다.

  ```bash
  docker-compose run --rm pipeline python src/main.py --mode all --overwrite
  ```

- 처음부터 다시 만들려면 결과를 지우고 실행한다(Linux에서는 `sudo rm -rf ...`).

  ```bash
  rm -rf data/dataset data/features data/monitor data/plan models results retention/artifacts uplift/artifacts
  docker-compose up
  ```

- 예산 계획만 실행하려면(예: 예산 항목을 지운 설정으로 다섯 단계를 마친 뒤) 이렇게 한다. 예산은 minor 단위다.

  ```bash
  docker-compose run --rm pipeline python src/main.py --mode optimize --budget <총예산>
  ```

  이미 계획이 있으면 멈추므로, 다른 예산으로 다시 계획하려면 [최종 전략 계획](#최종-전략-계획optimize)의 "예산만 바꿔 다시 계획하기"처럼 `results/strategy/weekly_plan/`을 지우고 `--resume`을 붙이거나 `--overwrite`를 붙인다.

**문제가 생기면**

| 증상 | 해결 |
| --- | --- |
| Ctrl+C로 멈춘 뒤 다음 실행이 잠금 파일 `retention/artifacts/simulator_run_001.lock`을 알리며 멈춘다 | 그 파일을 지우고 다시 실행한다. Compose는 Ctrl+C 10초 뒤 컨테이너를 강제 종료해서, Retention 학습 중이었다면 이 파일이 남는다 |
| Linux에서 결과 파일을 열거나 지울 수 없다 | 컨테이너가 root로 실행돼 파일 주인이 root다(`data/`의 데이터와 Retention 작업 폴더는 root만 읽을 수 있다). 아래 명령으로 주인을 바꾼다 |

```bash
sudo chown -R "$(id -u):$(id -g)" data models results retention/artifacts uplift/artifacts
```

<details>
<summary>이미지 구성</summary>

- [Dockerfile](Dockerfile): Python 3.12.3 이미지에 [설치](#설치)와 같은 명령으로 라이브러리를 설치하고, 시스템 패키지는 LightGBM이 쓰는 OpenMP 런타임(`libgomp1`)만 더한다. 이미지는 첫 실행에서 만든다.
- [docker-compose.yml](docker-compose.yml): 서비스는 `pipeline` 하나다. 여섯 단계(예산 항목이 없으면 다섯 단계)가 끝나면 종료한다. 설정 폴더는 읽기 전용으로 연결한다.
- 예산 계획이 읽는 정책과 비용 모형(`final_strategy/artifacts/`에서 Git이 추적하는 파일)은 이미지에 들어 있다.
- CI의 `docker` 작업은 300명에 Retention 탐색 횟수도 줄여 실행하고, 예산 계획은 실행하지 않는다.

</details>

#### 대시보드 추가

과제의 통합 대시보드(http://localhost:8501)는 아직 없다. 대시보드 담당자는 앱이 준비되면 아래 세 가지를 한다.

1. **라이브러리 추가**: 고른 라이브러리(Streamlit, Dash, Gradio 중 하나)를 루트 [requirements.txt](requirements.txt)에 넣고, 깨끗한 가상환경에 설치해 확인한 버전을 [requirements-lock.txt](requirements-lock.txt)에 적는다([규칙](#규칙)). 이미지는 이 두 파일로만 설치하므로 Dockerfile은 바꾸지 않는다.
2. **앱 위치**: 앱을 `dashboard/`에 두고, `results/`(필요하면 `models/`)의 파일을 읽게 한다. 컨테이너는 저장소 루트(`/app`)에서 실행되므로 경로는 `results/uplift_predictions.csv`처럼 루트 기준으로 쓴다.
3. **서비스 추가**: 아래 블록 중 하나를 `docker-compose.yml`의 `services:` 아래에 `pipeline`과 같은 들여쓰기로 붙인다. 그러면 `docker-compose up` 한 번으로 파이프라인이 끝난 뒤 대시보드가 뜬다.

블록에 대해 알아 둘 점:

- 파이프라인과 같은 Dockerfile로 만든 이미지(`build: .`)로 실행하고, `pipeline`이 성공해 끝난 뒤 시작한다.
- `results/`를 읽기 전용으로 연결하고 8501 포트를 연다. `models/`도 필요하면 `volumes`에 `- ./models:/app/models:ro`를 더한다.
- 컨테이너 밖에서 접속하려면 서버가 `0.0.0.0`에서 받아야 해서 주소를 함께 준다.
- 각 라이브러리 문서의 실행 방법을 옮긴 예시이고, 이 저장소에서 실행해 보지는 않았다. 앱 파일 이름 `dashboard/app.py`는 예로 든 것이다.

<details>
<summary>Streamlit</summary>

```yaml
  dashboard:
    build: .
    command: ["streamlit", "run", "dashboard/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
    ports:
      - "8501:8501"
    volumes:
      - ./results:/app/results:ro
    depends_on:
      pipeline:
        condition: service_completed_successfully
```

</details>

<details>
<summary>Dash</summary>

앱은 `app.run()`으로 서버를 시작한다. 주소와 포트를 인자로 주지 않으면 환경 변수 `HOST`, `PORT`를 읽는다.

```yaml
  dashboard:
    build: .
    command: ["python", "dashboard/app.py"]
    environment:
      HOST: "0.0.0.0"
      PORT: "8501"
    ports:
      - "8501:8501"
    volumes:
      - ./results:/app/results:ro
    depends_on:
      pipeline:
        condition: service_completed_successfully
```

</details>

<details>
<summary>Gradio</summary>

앱은 `demo.launch()`로 서버를 시작한다. 주소와 포트를 인자로 주지 않으면 환경 변수 `GRADIO_SERVER_NAME`, `GRADIO_SERVER_PORT`를 읽는다.

```yaml
  dashboard:
    build: .
    command: ["python", "dashboard/app.py"]
    environment:
      GRADIO_SERVER_NAME: "0.0.0.0"
      GRADIO_SERVER_PORT: "8501"
    ports:
      - "8501:8501"
    volumes:
      - ./results:/app/results:ro
    depends_on:
      pipeline:
        condition: service_completed_successfully
```

</details>

### 시뮬레이터

시뮬레이터 코드·설정·테스트는 [simulator/](simulator/README.md)에서 관리한다.
기존 `simulator_etc/`의 실행 코드는 이 디렉터리로 통합했다.

위 설치에 시뮬레이터 패키지가 들어 있다.

```bash
cd simulator
PYTHONPATH=src python -m pytest -q
```

### 주 단위 모델 연결

기본 생성은 104주(기준 시점 이전 52주 + 이후 52주)다. 최소 고객 이력은
13주이며, 최근 방문·쿠폰 유효기간·Uplift 결과는 4주다. 최근 특징은
4/8/13주로 집계하고 CLV는 과거 13주에서 미래 52주를 예측한다.
`--months`를 명시한 기존 월간 생성은 해당 manifest의 기간을 유지한다.

- [시뮬레이터](simulator/README.md): `auto`는 기존 1:1 무작위 배정,
  `none`은 미발송, `assign`은 고객 ID·인원·비율 지정이다. 데이터 생성 모드는
  t0에 한 번 발송하며 주간 RL 정책과 구별한다.
- [Uplift](uplift/readme.md): 4주 구매확률 `p0`, `p1`과 `p1-p0`를 제공한다.
- [Retention](retention/readme.md): 같은 고객·스냅샷의 4주 미방문 확률을 제공한다.
- [CLV](clv/readme.md): 미발송 학습 모집단과 52주 예측 범위를 확인한다.
- [최종 전략](final_strategy/readme.md): 모델별 예측 시점·결과 기간·금액 단위를
  검증한 뒤 고객 10필드, 6세그먼트 요약, 예산별 분석과 그래프를 생성한다.

확률 예측은 실제 모델 출력을 연결한다. 금액 예측이나 무작위 실험의 관측 결과가
없으면 예상 이득·ROI·전략 평가를 계산할 수 없는 사유를 기록한다.
원자료와 원천별 학습 모형, 생성 산출물은 로컬에 보관한다.

[설치](#설치)를 마친 환경에서 저장소 루트의 전체 계약 검사를 실행한다.

```bash
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 PYTHONPATH=simulator:simulator/src:simulator/tests:. \
  python -m pytest -q --import-mode=importlib \
  tests simulator/tests clv/tests retention/tests uplift/tests final_strategy/tests
```

macOS에서는 트리 모델과 신경망을 함께 검증한 PyTorch 2.8.0을 사용한다.
루트 requirements.txt와 requirements-lock.txt에 이 버전을 반영했고, 학습기는 호출자의
1스레드 제한을 유지한다. 원천별 로컬 학습 파일이 없는 기존 검사는 사유를 표시한다.
